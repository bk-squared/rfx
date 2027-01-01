"""Placement and exchanges around the canonical uniform step."""
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import PartitionSpec as P

from rfx.boundaries._face_frame import write_plane
from rfx.core.drives import StepDrives, stored_samples
from rfx.model.terminal_readback import active_terminal_preparation
from rfx.stepping.rank import rank_shard_map
from rfx.stepping.sequence import HookPoint
from rfx.stepping.slab_exchange import exchange_e_yee_shmap, exchange_h_yee_shmap
from rfx.stepping.uniform import make_uniform_step


_PORT_CARRY = ('wire_sparam_accs', 'lumped_sparam_accs', 'sparam_time_records')
_COMP_CARRY = ('_wire_sparam_comp', '_lumped_sparam_comp')
_RANK_CARRY = (*_PORT_CARRY, *_COMP_CARRY, 'rlc_states')


def _eager_cpu_linearization(materials, mesh):
    """A concrete primal with a staged tangent identifies eager linearization.

    In this form the one-device CPU scan divides by dx. Folding the slab
    curl into multiplication by a rounded reciprocal moves a weak probe
    beyond the cross-trace tolerance. A plain call, JVP or outer JIT keeps
    its usual scalar spacing on both paths.
    """
    from rfx.backend import backend_class
    from rfx.core.jax_utils import is_tracer
    return backend_class(mesh.devices.flat[0].platform).name == 'cpu' and any(
        is_tracer(getattr(a, 'tangent', None)) and not is_tracer(a.primal)
        for a in jax.tree.leaves(materials))


def wrap_uniform(context, layout, mesh, *, table, port_table=None, exchange_interval=1,
                 preserve_division=False):
    """Attach exchanges to each local uniform step, retaining owner samples.

    E exchange follows the PEC mask and sources: a neighbour's next H update
    reads the completed seam plane. H exchange precedes the local E update.
    """
    from rfx.stepping.slab_measurements import local_table, table_metadata
    table, port_table = table_metadata(table), table_metadata(port_table)
    context = replace(context, x_face_frame={'x': (
        layout.ghost_width, layout.ghost_width + layout.nx_per_rank - layout.pad_x)})

    def local(carry, xs, invariants, *, rank):
        def exchange(frame, kernel, components):
            if exchange_interval == 1:
                frame.st = kernel(frame.st, mesh, layout.n_devices, ranks=rank, local=True)
                return

            def full(state):
                fields = {}
                for name in components:
                    field = getattr(state, name)
                    left = jax.lax.ppermute(field[-2], 'x',
                        [(r, r + 1) for r in range(layout.n_devices - 1)])
                    right = jax.lax.ppermute(field[1], 'x',
                        [(r, r - 1) for r in range(1, layout.n_devices)])
                    field = write_plane(field, 0, 0, left, rank > 0)
                    fields[name] = write_plane(field, 0, -1, right, rank < layout.n_devices - 1)
                return state._replace(**fields)

            frame.st = jax.lax.cond(frame.step_idx % exchange_interval == 0,
                                    full, lambda state: state, frame.st)

        def h(frame):
            exchange(frame, exchange_h_yee_shmap, ('hx', 'hy', 'hz'))

        def e(frame):
            exchange(frame, exchange_e_yee_shmap, ('ex', 'ey', 'ez'))

        def tfsf_hx(frame):
            """NTFF sampling requires the right Hx ghost in addition to the owned transverse TF/SF correction."""
            hx = frame.st.hx
            received = jax.lax.ppermute(hx[1], 'x',
                [(r, r - 1) for r in range(1, layout.n_devices)])
            frame.st = frame.st._replace(
                hx=write_plane(hx, 0, -1, received, rank < layout.n_devices - 1))

        inputs = dict(invariants)
        if preserve_division:
            inputs['curl_dx'] = jax.lax.optimization_barrier(
                jnp.full_like(carry['fdtd'].ex, context.dx))
        inputs['owns_x'] = jax.tree.map(lambda a: a[0], inputs['owns_x'])
        inputs['probe_table'] = local_table(table, inputs['probe_table'])
        if port_table is not None:
            inputs['port_table'] = local_table(port_table, inputs['port_table'])
        if inputs.get('e_loss') is not None:
            inputs['e_loss'] = (*inputs['e_loss'], False)
        drives = jax.tree.map(lambda a: a[0], inputs['drives'])
        ctx = replace(context, materials=inputs['materials'],
            pec_edge_masks=inputs['pec_edge_masks'],
            sheet_impedance=inputs.get('sheet_impedance'),
            debye_coeffs=inputs.get('debye_coeffs'),
            lorentz_coeffs=inputs.get('lorentz_coeffs'),
            drives=StepDrives(drives, None))
        if ctx.use_lumped_rlc:
            from rfx.stepping import slab_lumped

            def update_rlc(state, states, metas, previous):
                return slab_lumped.update(
                    state, states, context.rlc_meta, previous, layout, rank)

            ctx = replace(ctx, rlc_meta=tuple(
                slab_lumped.local_meta(meta, layout, rank)[0]
                for meta in context.rlc_meta), update_rlc_elements=update_rlc)
        if ctx.use_tfsf:
            tables = tuple(tuple(table._replace(
                target_index=cut[0][0], source_index=cut[1][0], coefficient=cut[2][0])
                for table, cut in zip(tables, cuts))
                for tables, cuts in zip((ctx.tfsf_cfg.tables_h, ctx.tfsf_cfg.tables_e),
                                        inputs['tfsf_tables']))
            ctx = replace(ctx, tfsf_cfg=replace(ctx.tfsf_cfg,
                shape=(layout.nx_local, *ctx.grid.shape[1:]),
                tables_h=tables[0], tables_e=tables[1]))
        carry = dict(carry)
        for key in _RANK_CARRY:
            if key in carry:
                carry[key] = jax.tree.map(lambda a: a[0], carry[key])
        advance = make_uniform_step(ctx, inputs,
            hooks={HookPoint.AFTER_H: (h, tfsf_hx) if ctx.use_tfsf else (h,),
                   HookPoint.STEP_END: (e,)})
        from rfx._internal import _realized
        if _realized.ACTIVE is None:
            carry, samples, _ = advance(carry, xs[0], xs[1][0], None)
        else:
            start = rank * layout.nx_per_rank
            with _realized.owned(start, jnp.minimum(layout.nx_per_rank, layout.nx - start)):
                carry, samples, _ = advance(carry, xs[0], xs[1][0], None)
        for key in _RANK_CARRY:
            if key in carry:
                carry[key] = jax.tree.map(lambda a: a[None], carry[key])
        return carry, samples[None]

    def mapped(carry, xs, invariants, *, ranks):
        specs = jax.tree.map(lambda a: P() if np.ndim(a) == 0 else P('x'), invariants)
        specs['magnetic_factors'] = tuple(
            None if a is None else P('x') if axis == 0 else P()
            for axis, a in enumerate(invariants['magnetic_factors']))
        specs['h_row_factors'] = tuple(
            None if a is None else P('x') if axis == 0 else P()
            for axis, a in enumerate(invariants['h_row_factors']))
        carry_spec = jax.tree.map(lambda a: P() if np.ndim(a) == 0 else P('x'), carry)
        if context.use_tfsf:
            carry_spec['tfsf'] = jax.tree.map(lambda _: P(), carry['tfsf'])
        return rank_shard_map(local, mesh=mesh,
            in_specs=(carry_spec, (P(), P('x')), specs),
            out_specs=(carry_spec, P('x')), check_rep=False)(ranks, carry, xs, invariants)

    return mapped


def prepare_uniform(grid, materials, pec_edges, sources, probes, layout, mesh,
                    *, n_steps, boundary, debye_spec, lorentz_spec, port_plan,
                    record_vref=True, tfsf=None, exchange_interval=1, rlc_metas=(),
                    sheet_impedance=None, measurement=None, occupancy=None):
    """Form every spatial step operand from its owning slab's material rows."""
    from types import SimpleNamespace
    from jax.sharding import NamedSharding
    from rfx._internal._uniform_specs import _StepContext
    from rfx.boundaries.pec import resolve_wall_faces
    from rfx.core.drives import drive_layout
    from rfx.core.yee import FDTDState, CurlBoundary
    from rfx.model.materials import kernel_materials
    from rfx.measurement.projector import plan_tables
    from rfx.stepping.slab_setup import realize_materials, stage_dispersion, input_materials
    from rfx.stepping.slab_wrap import cut, split
    from rfx.stepping.slab import place
    from rfx.stepping.slab_sheets import cut_sheets
    from rfx.boundaries.axes import resolve_cpml_axes
    from rfx.materials.thin_conductor import sheet_edge_coeffs, sheet_meets_absorber
    from rfx.stepping.conductors import sheet_step_masks

    if isinstance(materials, list):
        if pec_edges is not None:
            raise ValueError('materials list conflicts with separate pec_edges')
        owned = materials
        _, materials, pec_edges = owned
        owned.clear()
        del owned
    use_cpml = boundary == 'cpml' and grid.cpml_layers > 0
    sheet_absorbed = sheet_impedance is not None and use_cpml and sheet_meets_absorber(
        sheet_impedance, grid, resolve_cpml_axes(grid))
    sheet_impedance = cut_sheets(sheet_impedance, layout, mesh, uniform=True)

    sharding = NamedSharding(mesh, P('x'))
    replicated = NamedSharding(mesh, P())
    cells = materials._replace(components=None, edge_keep=None)
    cells = type(cells)(**{name: jax.tree.map(
        lambda a: a if np.ndim(a) == 0 else cut(a, layout,
            name if name in ('eps_r', 'sigma', 'mu_r') else 'lumped', mesh=mesh),
        value) for name, value in zip(cells._fields, cells)})
    local_pec_edges = cut(pec_edges, layout, 'pec_edge', mesh=mesh)
    use_pec_edges = pec_edges is not None
    del materials, pec_edges
    pole_materials = input_materials(cells, layout, mesh)
    del cells
    debye = stage_dispersion(pole_materials, grid.dt, debye_spec, grid, layout, mesh,
                            'debye', uniform=True)
    lorentz = stage_dispersion(pole_materials, grid.dt, lorentz_spec, grid, layout, mesh,
                              'lorentz', debye_spec=debye_spec, uniform=True)
    owned_materials = [pole_materials]
    del pole_materials
    local_materials, inverse, loss = realize_materials(
        owned_materials, grid, layout, mesh,
        cut(occupancy, layout, 'pec_occupancy', mesh=mesh, uniform=True), cpml=use_cpml,
        debye=debye is not None, lorentz=lorentz is not None, uniform=True)
    _terminal_preparation = active_terminal_preparation()
    if _terminal_preparation is not None:
        faces, _ = resolve_wall_faces(grid, (False,) * 3, None)
        _terminal_preparation.device_count = layout.n_devices
        _terminal_preparation.complete(grid, local_materials, local_pec_edges, faces,
            layout=layout, inverse=inverse, loss=loss)
    sheet_coeffs = (None if sheet_impedance is None else
                    sheet_edge_coeffs(sheet_impedance, local_materials.components, grid.dt,
                                      added=sheet_absorbed))
    sheet_impedance = None if sheet_impedance is None else sheet_step_masks(sheet_impedance)
    local_materials = kernel_materials(local_materials,
        electric=debye is None and lorentz is None)
    pec_faces, pmc_faces = resolve_wall_faces(grid, (False,) * 3, None)
    if rlc_metas:
        from rfx.stepping.slab_lumped import _replicate_denominators
        rlc_metas = _replicate_denominators(rlc_metas, mesh)
    metadata = tuple(m._replace(freqs=place(m.freqs, replicated)) for m in port_plan.metadata)
    wires = tuple(m for m, s in zip(metadata, port_plan.specs) if s[2] == 'wire')
    lumped = tuple(m for m, s in zip(metadata, port_plan.specs) if s[2] == 'lumped')
    ctx = _StepContext(grid=grid, materials=None, dt=grid.dt, dx=grid.dx,
        periodic=(False,) * 3, pec_axes=''.join(a for a in 'xyz'
            if {a + '_lo', a + '_hi'} <= pec_faces), stencil_order=2,
        use_cpml=use_cpml, use_tfsf=False,
        use_debye=debye is not None, use_lorentz=lorentz is not None,
        use_ntff=False, use_dft_planes=False, use_flux_monitors=False,
        use_waveguide_ports=False, use_pec_faces=bool(pec_faces),
        use_pmc_faces=bool(pmc_faces), use_aniso_inv=False, aniso_inv_eps_smooth=False,
        use_pec_edges=use_pec_edges, use_pec_occupancy=occupancy is not None,
        use_sheet_impedance=sheet_impedance is not None,
        use_conformal=False, use_wire_sparams=bool(wires), use_lumped_sparams=bool(lumped),
        use_lumped_rlc=bool(rlc_metas), use_kerr=False, use_snapshot=False, use_monitor=False,
        use_flux_window=False, cpml_grid=grid, cpml_axes='xyz',
        pec_faces_frozen=pec_faces, pmc_faces_frozen=pmc_faces,
        curl_boundary=CurlBoundary(pec_faces, pmc_faces, (False,) * 3),
        port_record_specs=port_plan.specs, port_record_vref=record_vref,
        wire_sparam_meta=wires, lumped_sparam_meta=lumped, rlc_meta=rlc_metas)
    field_shape = (layout.n_devices * layout.nx_local, *grid.shape[1:])
    carry = {'fdtd': FDTDState(**{name: jnp.zeros(field_shape, jnp.float32, device=sharding)
        for name in ('ex', 'ey', 'ez', 'hx', 'hy', 'hz')},
        step=jax.device_put(jnp.int32(0), replicated))}
    profiles = {}
    if use_cpml:
        from rfx.boundaries.cpml import init_cpml, apply_cpml_e, apply_cpml_h
        from rfx.stepping.slab_cpml import publish

        def allocate_psi(name, shape, dtype):
            local_x = shape[0] if name.split('_')[-1][0] == 'x' else layout.nx_local
            return jnp.zeros((layout.n_devices * local_x, *shape[1:]), dtype, device=sharding)

        params, carry['cpml'] = init_cpml(grid, state_allocator=allocate_psi)
        ctx = replace(ctx, cpml_params=params, apply_cpml_e=apply_cpml_e, apply_cpml_h=apply_cpml_h)
        shell = SimpleNamespace(step_fn_inv=SimpleNamespace(context=ctx),
                                invariants={}, carry_init=carry)
        ctx, profiles, carry = publish(shell, layout, mesh, staged_state=True)
    for family, bundle in (('debye', debye), ('lorentz', lorentz)):
        if bundle is not None:
            carry[family] = bundle[1]
    if port_plan.specs:
        carry['sparam_time_records'] = tuple(jnp.zeros(
            (layout.n_devices, n_steps, 4 if s[2] == 'wire' else 3),
            jnp.float32, device=sharding) for s in port_plan.specs)
    for kind, metas, count in (('wire', wires, 5), ('lumped', lumped, 3)):
        if metas:
            carry[kind + '_sparam_accs'] = tuple(tuple(jnp.zeros(
                (layout.n_devices, len(m.freqs)),
                jnp.result_type(jnp.complex64, jnp.float64), device=sharding)
                for _ in range(count)) for m in metas)
            carry['_' + kind + '_sparam_comp'] = jax.tree.map(
                lambda a: jnp.zeros(a.shape, a.dtype, device=sharding),
                carry[kind + '_sparam_accs'])
    if measurement is None:
        raise ValueError('the wrapped uniform step reads its probe and port tables '
                         'from the attached measurement plan; none was given')
    tables = plan_tables(measurement, n_probes=len(probes), port_specs=port_plan.specs,
                         dtype=jnp.float32)
    port_plan.use_plan_tables(tables['port_owners'], tables['port_table'])
    table = tables['probe_table']
    source_meta = [(s.i, s.j, s.k, s.component) for s in sources]
    inputs = dict(materials=local_materials,
        pec_edge_masks=local_pec_edges,
        cpml_inv_eps_r=inverse, e_loss=loss, sheet_coeffs=sheet_coeffs,
        sheet_impedance=sheet_impedance, conformal_zero_masks=None,
        drives=drive_layout(source_meta, jnp.float32),
        probe_table=table)
    port_table = port_plan.table if port_plan.specs else None
    if port_table is not None:
        inputs['port_table'] = port_table
    waves = (jnp.stack([stored_samples(s.waveform) for s in sources], axis=-1) if sources
             else jnp.zeros((n_steps, 0), jnp.float32))
    if occupancy is not None and sources:
        from rfx.model.source_coefficients import weight_drive_columns
        from rfx.stepping.rank import mesh_ranks
        from rfx.stepping.slab import owned_values
        nodes = [(layout.owner(s.i), layout.local_index(s.i), s.j, s.k, s.component) for s in sources]
        weights = owned_values(local_materials.edge_keep, mesh, nodes, ranks=mesh_ranks(mesh))
        waves = weight_drive_columns(place(waves, replicated), jnp.sum(weights, axis=0), source_meta)
    inputs, carry = split(inputs, carry, layout, mesh, waveforms=waves, dt=grid.dt, staged=True)
    if use_cpml and lorentz is not None and debye is None:
        from rfx.boundaries.cpml import face_curl
        from rfx.stepping.slab_update import cpml_slab_frame

        def local_faces(inv, loss):
            frame = cpml_slab_frame(inv[0].shape, layout.ghost_width, layout.pad_x)
            return face_curl(grid, inv[0], inv, (*loss, False), ctx.curl_boundary, frame)

        inputs['cpml_face_curl'] = jax.shard_map(
            local_faces, mesh=mesh, in_specs=(P('x'), P('x')), out_specs=P('x'),
            check_vma=False)(inputs['cpml_inv_eps_r'], inputs['e_loss'])
        inputs['cpml_inv_eps_r'] = inputs['e_loss'] = None
    if rlc_metas:
        from rfx.stepping.slab_lumped import initial
        carry['rlc_states'] = initial(rlc_metas, layout, mesh, jnp.float32)
    if ctx.use_pec_edges:
        row = jnp.arange(layout.n_devices * layout.nx_local) % layout.nx_local
        real = (row >= layout.ghost_width) & (row < layout.nx_local - layout.ghost_width)
        inputs['pec_edge_masks'] = jax.tree.map(
            lambda mask: mask & real[:, None, None], inputs['pec_edge_masks'])
    inputs.update(profiles)
    from rfx.boundaries.pmc import high_face_row_factors, magnetic_update_factors
    factors = magnetic_update_factors(pmc_faces, grid.shape, ctx.periodic)
    inputs['magnetic_factors'] = tuple(
        cut(a, layout, 'pmc_h_factor', mesh=mesh) if axis == 0 and a is not None else a
        for axis, a in enumerate(factors))
    inputs['h_row_factors'] = tuple(
        cut(a, layout, 'pmc_h_factor', mesh=mesh) if axis == 0 and a is not None else None if a is None else jnp.asarray(a)
        for axis, a in enumerate(high_face_row_factors(grid.shape, ctx.periodic)))
    for family, bundle in (('debye', debye), ('lorentz', lorentz)):
        if bundle is not None:
            inputs[family + '_coeffs'] = bundle[0]
    if tfsf is not None:
        from rfx.stepping.tfsf import apply_tfsf_h, apply_tfsf_e
        from rfx.sources.tfsf import update_tfsf_1d_h, update_tfsf_1d_e
        cfg, carry['tfsf'], inputs['tfsf_tables'] = tfsf
        ctx = replace(ctx, use_tfsf=True, tfsf_cfg=cfg,
            apply_tfsf_h=apply_tfsf_h, apply_tfsf_e=apply_tfsf_e,
            update_tfsf_1d_h=update_tfsf_1d_h, update_tfsf_1d_e=update_tfsf_1d_e)
    waves = inputs['drives'].waves
    inputs['drives'] = inputs['drives']._replace(waves=None)
    preserve_division = (debye is None and lorentz is None
                         and _eager_cpu_linearization(local_materials, mesh))
    return carry, inputs, waves, wrap_uniform(
        ctx, layout, mesh, table=table, port_table=port_table,
        exchange_interval=exchange_interval, preserve_division=preserve_division)


def run_wrapped_uniform(operands, sources, probes, layout, mesh, records, *, n_steps,
                boundary, dispersion, port_plan, record_vref=True, tfsf=None,
                exchange_interval=1, rlc_metas=(), sheet_impedance=None, measurement=None, occupancy=None,
                checkpoint_every=None):
    """Transfer dense setup operands to slabs before entering the time loop."""
    grid = operands[0]
    debye_spec, lorentz_spec = dispersion
    dispersion.clear()
    prepared = prepare_uniform(grid, operands, None, sources, probes, layout, mesh,
        n_steps=n_steps, boundary=boundary, debye_spec=debye_spec,
        lorentz_spec=lorentz_spec, port_plan=port_plan, record_vref=record_vref,
        tfsf=tfsf, exchange_interval=exchange_interval, rlc_metas=rlc_metas,
        sheet_impedance=sheet_impedance, occupancy=occupancy,
        measurement=measurement)
    del debye_spec, lorentz_spec
    return run_prepared(prepared, records, mesh, n_steps=n_steps, checkpoint_every=checkpoint_every)


def run_prepared(prepared, records, mesh, *, n_steps, checkpoint_every=None):
    """Keep monitor records outside the single-map canonical field step."""
    from rfx.stepping.rank import mesh_ranks
    from rfx.stepping.slab_measurements import sum_partials
    from rfx.stepping.slab_wrap import run_steps
    from rfx.model.device_checks import checked_carry
    carry, invariants, waves, field_advance = prepared
    carry = checked_carry(carry, mesh)
    carry = dict(carry, records=records.initial())
    invariants = dict(invariants, record_operands=records.operands())

    def advance(carry, xs, invariants, *, ranks):
        fields = {key: value for key, value in carry.items() if key != 'records'}
        previous = records.prepare(fields['fdtd'], ranks=ranks)
        field_inputs = {k: v for k, v in invariants.items() if k != "record_operands"}
        final, samples = field_advance(fields, xs, field_inputs, ranks=ranks)
        final['records'] = records.update(carry['records'], final['fdtd'],
            records.grid.dt, xs[0], ranks=ranks, previous=previous,
            operands=invariants["record_operands"], materials=field_inputs["materials"])
        return final, samples

    ranks = mesh_ranks(mesh)
    from rfx.model.host_assembly import stepping_scope
    with stepping_scope():
        final, samples = run_steps(carry, invariants, waves, ranks, advance,
            n_steps=n_steps, n_warmup=0, checkpoint_every=checkpoint_every, owned_start=True)
    final = sum_partials(final, mesh, ranks)
    for key in _COMP_CARRY:
        final.pop(key, None)
    ports = {key: final[key] for key in _PORT_CARRY if key in final}
    return dict(final, ports=ports), jnp.sum(samples, axis=1), final['fdtd'], records
