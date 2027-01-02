"""Adapt the graded distributed entry to per-slab setup and stepping."""
from functools import partial

import jax
import numpy as np
from jax.sharding import Mesh

from rfx.nonuniform import NonUniformGrid
from rfx.stepping.rank import mesh_ranks
from rfx.stepping.slab import Slab
from rfx.stepping.slab_setup import build_setup, finish as split, replicate_live_metrics
from rfx.stepping.slab_wrap import wrap, reduce, run_steps


def run_wrapped(sg, materials, pec_mask, n_steps, sources, probes, *,
                devices, occupancy, checkpoint_every, n_warmup,
                emit_time_series, gather_final_state, material_drive,
                debye=None, lorentz=None, cpml=False, cpml_state=None, port_plan=None,
                prepare_only=False, slab_records=None, rlc_metas=(),
                sheet_impedance=None, measurement=None, pmc_faces=None):
    """Prepare local invariants; optionally defer steps until cell inputs die."""
    devices = jax.devices()[:sg.n_devices] if devices is None else devices
    if len(devices) != sg.n_devices:
        raise ValueError(f'need {sg.n_devices} devices, got {len(devices)}')
    mesh = Mesh(np.asarray(devices), ('x',))
    layout = Slab.from_grid(sg)
    grid = sg.global_grid or NonUniformGrid(
        sg.nx, sg.ny, sg.nz, float(sg.dx_padded[0]), float(sg.dy_cells[0]),
        np.asarray(sg.dx_padded[:sg.nx]), np.asarray(sg.dy_cells), np.asarray(sg.dz_cells),
        sg.dt, 0, np.asarray(sg.inv_dx_global[:sg.nx]), sg.inv_dy, sg.inv_dz,
        np.asarray(sg.inv_dx_h_global[:sg.nx]), sg.inv_dy_h, sg.inv_dz_h)
    grid = replicate_live_metrics(grid, mesh)
    setup = build_setup(grid, materials, layout, mesh, n_steps, sources, probes,
        pec_mask=pec_mask, occupancy=occupancy, debye=debye, lorentz=lorentz,
        cpml=cpml, cpml_state=cpml_state, emit_time_series=emit_time_series,
        material_drive=material_drive, port_plan=port_plan, rlc_metas=rlc_metas,
        sheet_impedance=sheet_impedance,
        measurement=measurement, pmc_faces=pmc_faces)
    invariants, carry = split(setup.invariants, setup.carry_init, layout, mesh,
                               waveforms=setup.src_waveforms, dt=grid.dt)
    waves = invariants['drives'].waves
    invariants['drives'] = invariants['drives']._replace(waves=None)
    advance = wrap(setup.step_fn_inv, layout, mesh, table=setup.invariants['probe_table'],
                   port_table=setup.invariants.get('port_table'))
    from rfx.model.device_checks import checked_carry
    carry = checked_carry(carry, mesh)
    run = partial(run_prepared, setup, layout, mesh, invariants, carry, waves, advance,
        n_steps=n_steps, n_warmup=n_warmup, checkpoint_every=checkpoint_every,
        gather_final_state=gather_final_state, emit_time_series=emit_time_series, cpml=cpml,
        slab_records=slab_records)
    return run if prepare_only else run()


def run_prepared(setup, layout, mesh, invariants, carry, waves, advance, *,
                 n_steps, n_warmup, checkpoint_every, gather_final_state,
                 emit_time_series, cpml, slab_records=None):
    """Run after callers have released the stamped cell inputs (D6)."""
    from rfx.runners import distributed_nu as nu
    if slab_records is not None and slab_records.layouts:
        carry = dict(carry, records=slab_records.initial())
        invariants = dict(invariants, record_operands=slab_records.operands())
        field_advance = advance

        def advance(carry, xs, invariants, *, ranks):
            fields = {key: value for key, value in carry.items() if key != "records"}
            previous = slab_records.prepare(fields['fdtd'], ranks=ranks)
            field_inputs = {k: v for k, v in invariants.items() if k != "record_operands"}
            final, samples = field_advance(fields, xs, field_inputs, ranks=ranks)
            final['records'] = slab_records.update(carry['records'], final['fdtd'],
                slab_records.grid.dt, xs[0], ranks=ranks, previous=previous,
                operands=invariants["record_operands"], materials=field_inputs["materials"])
            return final, samples

    from rfx.model.host_assembly import stepping_scope
    with stepping_scope():
        final, records = run_steps(carry, invariants, waves, mesh_ranks(mesh), advance,
            n_steps=n_steps, n_warmup=n_warmup, checkpoint_every=checkpoint_every,
            compile_loop=nu.jax.jit)
    ts, state = reduce(records, final['fdtd'], layout, gather=gather_final_state)
    cpml_state = None
    if cpml:
        from rfx.stepping.slab_cpml import export_state
        cpml_state = export_state(final['cpml'], setup.step_fn_inv.context.cpml_grid, layout,
                                  native=True)
    from rfx.stepping.slab_measurements import sum_partials
    from rfx.measurement.port_s import assemble_graded_ports_result
    final = sum_partials(final, mesh, mesh_ranks(mesh))
    port_result = assemble_graded_ports_result(final.get('wire_sparams'),
        setup.step_fn_inv.context.wp_meta, final.get('sparam_time_records', ()), setup.step_fn_inv,
        dt=setup.step_fn_inv.context.dt)
    measurements = (slab_records.assemble(final['records'],
        multi_process=any(d.process_index != jax.process_index() for d in mesh.devices.flat))
        if 'records' in final else {})
    return dict(**port_result, **measurements, time_series=ts if emit_time_series else None, final_state=state,
                final_state_sharded=final['fdtd'], cpml_state_sharded=cpml_state,
                debye_state_sharded=final.get('debye'), lorentz_state_sharded=final.get('lorentz'))
