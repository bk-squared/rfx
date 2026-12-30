"""Shared graded distributed assembly, staging and forward packaging."""
from __future__ import annotations
from rfx.model.host_assembly import entry_scope as host_assembly_scope, admit as admit_host_assembly
from rfx._warning_origin import user_stacklevel
from rfx.errors import ConfigurationWarning
import math
import jax
import jax.numpy as jnp
import numpy as np
from rfx._internal import _realized, _grid_metric
from rfx.model import conductors as _conductors
from rfx._diagnostic_transport import merge_diagnostics
from rfx.api._spec import ForwardResult, _warn_if_nonfinite_result
from rfx.sparams._record_selection import SReadPorts


def _require_wrapped_records(records, step_kind):
    if step_kind == "wrapped":
        return
    unsupported = [kind for kind in records.layouts if kind != "ntff"]
    if unsupported:
        labels = {"planes": "DFT planes", "flux": "flux monitors",
                  "moments": "current moments", "snapshots": "field snapshots",
                  "time_planes": "dft_time_records"}
        names = ", ".join(labels[kind] for kind in unsupported)
        raise NotImplementedError(
            f"Graded multi-device {names} require the wrapped step; PMC is not supported")


@host_assembly_scope
def execute_from_materials(
    self,
    *, lane: str = "fwd_distributed_nu", subpixel_smoothing=False,
    diagnostics=(),
    assembly=None,
    eps_override: jnp.ndarray | None = None,
    sigma_override: jnp.ndarray | None = None,
    pec_mask_override: jnp.ndarray | None = None,
    pec_occupancy_override: jnp.ndarray | None = None,
    n_steps: int,
    checkpoint: bool = True,
    emit_time_series: bool = True,
    checkpoint_every: int | None = None,
    n_warmup: int = 0,
    devices: list | None = None,
    exchange_interval: int = 1,
    skip_preflight: bool = False,
    gather_final_state: bool = False,
    s_param_freqs=None,
    compute_s_params=False,
    _drive_scan: bool = False,
    _matrix_main: bool = False,
    snapshot=None,
):
    """Stage and execute the graded distributed solve shared by run/forward.

    Run requests gathered fields and an assembly record; forward keeps the
    fields sharded. Sources, materials, ADE, CPML and PEC staging are shared.
    """
    from rfx.model.occupancy import refuse_graded_occupancy_model
    refuse_graded_occupancy_model(self, pec_occupancy_override)
    is_run = lane == "run_distributed_nu"
    if n_steps < 1:
        entry = "run(devices=...)" if is_run else "forward(distributed=True)"
        raise ValueError(f"{entry} on a non-uniform mesh requires n_steps >= 1; got {n_steps}")
    from rfx.runners._distributed_entry import refuse_distributed_options
    refuse_distributed_options(self,
        entry="run" if is_run else "forward",
        subpixel_smoothing=subpixel_smoothing)
    from rfx.runners.distributed_v2 import refuse_distributed_periodic
    refuse_distributed_periodic(self, lane="distributed non-uniform forward()")
    if self._interface_eps == "dual_average":
        raise ValueError("interface_eps='dual_average' is not supported on the distributed NU lane")
    self._check_stencil_order_supported(distributed=True)
    from rfx.runners._distributed_records import refuse_record_options
    refuse_record_options(self, {}, run=is_run)
    import warnings as _w
    from rfx.runners.distributed_nu import (
        build_sharded_nu_grid,
        init_cpml_for_sharded_nu,
        run_nonuniform_distributed_pec,
        stage_forward_dispersion_x_slab,
    )
    from rfx.stepping.slab import is_forward_sharded_override
    from rfx.simulation import ProbeSpec

    if devices is None:
        devices = list(jax.devices())
    else:
        call = "run(devices=...)" if is_run else "forward(distributed=True, devices=...)"
        available = list(jax.devices())
        if len(devices) > len(available):
            raise ValueError(
                f"{call}: requested "
                f"{len(devices)} devices but only {len(available)} are "
                "available in jax.devices()."
            )
        if len(set(map(id, devices))) != len(devices):
            raise ValueError(
                f"{call}: duplicate "
                "device entries are not allowed; each device must "
                "appear at most once."
            )
        for d in devices:
            if d not in available:
                raise ValueError(
                    f"{call}: device "
                    f"{d!r} is not in jax.devices() "
                    f"(available={len(available)} devices)."
                )
    self, (eps_override, sigma_override, pec_mask_override, pec_occupancy_override) = admit_host_assembly(self, devices, overrides=(eps_override, sigma_override, pec_mask_override, pec_occupancy_override))
    n_devices = len(devices)

    grid = self._build_nonuniform_grid()
    if self._current_moments is not None and any(value is not None for value in
            (eps_override, sigma_override, pec_mask_override, pec_occupancy_override)):
        from rfx.current_moments import monitor_for_simulation
        monitor_for_simulation(self, grid, self._periodic_flags(), overrides={
            "eps_r": eps_override, "sigma": sigma_override, "pec_mask": pec_mask_override,
            "pec_occupancy": pec_occupancy_override})

    if not skip_preflight:
        if n_devices < 2:
            raise ValueError(
                f"forward(distributed=True) requires at least 2 "
                f"devices; found {n_devices} (devices={devices!r}). "
                "Use distributed=False on a single device, or pass an "
                "explicit devices list with len>=2."
            )

        nx = grid.nx
        pad_x = 0
        if nx % n_devices != 0:
            pad_x = n_devices - (nx % n_devices)
        nx_padded = nx + pad_x
        nx_per_rank = nx_padded // n_devices
        ghost_width = math.floor(exchange_interval / 2) + 1
        for rank in range(n_devices):
            if ghost_width > nx_per_rank:
                raise ValueError(
                    f"ghost_width={ghost_width} exceeds "
                    f"nx_per_rank={nx_per_rank} for rank {rank}; "
                    "reduce exchange_interval or increase nx."
                )


        if (
            n_warmup == 0
            and checkpoint_every is not None
            and n_steps < 1000
        ):
            _w.warn(
                f"checkpoint_every={checkpoint_every} with "
                f"n_warmup=0 and n_steps={n_steps} < 1000 may spend "
                "more time on recomputation overhead than it saves "
                "in memory; consider checkpoint_every=None for small "
                "runs.",
                ConfigurationWarning,
                stacklevel=user_stacklevel(),
            )

    sharded_grid = build_sharded_nu_grid(
        grid, n_devices, exchange_interval=exchange_interval,
    )
    from jax.sharding import Mesh
    mesh = Mesh(np.array(devices), axis_names=("x",))
    multiprocess = any(d.process_index != jax.process_index() for d in devices)
    for name, override in (("eps_override", eps_override),
                           ("sigma_override", sigma_override),
                           ("pec_occupancy_override", pec_occupancy_override)):
        if override is not None:
            sharded = is_forward_sharded_override(override, sharded_grid, mesh)
            if not sharded and tuple(override.shape) != tuple(grid.shape):
                raise ValueError(
                    f"{name} has shape {tuple(override.shape)}: a local override "
                    f"must have the grid shape {tuple(grid.shape)}; the padded "
                    f"shape {(sharded_grid.nx_padded, sharded_grid.ny, sharded_grid.nz)} "
                    "is accepted only as an x-sharded global array with the "
                    "sharding from Simulation.distributed_override_layout(devices).")
            if multiprocess and not sharded:
                raise ValueError(
                    f"{name} across processes requires an x-sharded global array "
                    "with NamedSharding(mesh, P('x')) and the shape returned by "
                    "Simulation.distributed_override_layout(devices). "
                    "Local whole-domain overrides are supported only in one process.")

    (
        conductors,
        (materials, debye_spec, lorentz_spec, pec_mask),
        _dnu_pec_sheets,
        _dnu_pec_wires,
        solve_diagnostics,
    ) = _conductors.distributed_solve_inputs(self, grid, assembly, skip_preflight, gather_final_state,
                                            n_devices=mesh.devices.size)
    diagnostics = merge_diagnostics(diagnostics, solve_diagnostics)
    from rfx.model.distributed_ports import assemble
    stepping_product, materials, pec_mask, pec_edges, sheet_impedance, geometry_record, sources, material_drive, port_specs, pec_occupancy_override = assemble(
        self, grid, materials, conductors, pec_mask, _dnu_pec_sheets, _dnu_pec_wires,
        eps_override=eps_override, sigma_override=sigma_override, pec_mask_override=pec_mask_override,
        pec_occupancy_override=pec_occupancy_override, debye_spec=debye_spec, lorentz_spec=lorentz_spec, n_steps=n_steps, lane=lane,
        gather=gather_final_state, diagnostics=diagnostics, s_param_freqs=s_param_freqs, mesh=mesh,
        compute_s_params=compute_s_params, n_warmup=n_warmup)
    if _matrix_main and not _drive_scan:
        for spec in port_specs:
            spec["record_s"] = False
    from rfx.stepping import prepared as prepared_step
    prepared_step.release_dense(stepping_product)
    del conductors
    from rfx.stepping.slab_lumped import metadata
    from rfx.model.materials import with_sheet_law
    rlc_metas = metadata(self, grid, with_sheet_law(materials, sheet_impedance, grid), debye_spec=debye_spec)
    from rfx.stepping.slab_ports import global_plan
    from rfx.stepping.slab_setup import replicate_live_metrics
    mesh_grid = replicate_live_metrics(grid, mesh)
    port_plan = global_plan(self, mesh_grid, port_specs, lane, s_param_freqs, compute_s_params)

    if _realized.ACTIVE is not None:
        _realized.sources(grid, materials, sources, "distributed_nu.sources")
    from rfx.model.electric_metrics import stage_forward_materials
    sharded_grid = sharded_grid.select_step(debye_spec, lorentz_spec, self._boundary_spec, ports=bool(port_specs or self._msl_ports))
    sharded_materials = stage_forward_materials(materials, sharded_grid.layout, mesh, uniform=sharded_grid.step_kind == 'wrapped')
    from rfx.measurement.echo_bound import sharded_echo_bound
    from rfx.measurement.read_bins import declared_read_bins
    echo_bound = sharded_echo_bound(self, grid, sharded_materials, sharded_grid, mesh,
        freqs=declared_read_bins(self, None if port_plan is None else port_plan.sp_freqs),
        debye=debye_spec, lorentz=lorentz_spec)
    tail_inputs = None if getattr(self, "_ntff_witness", None) is None else dict(
        materials=materials, debye=debye_spec, lorentz=lorentz_spec)
    del materials

    sharded_pec_mask = _conductors.stage_distributed_edges(
        pec_edges, sharded_grid, mesh, multiprocess,
        inputs=None if port_specs or self._msl_ports else (pec_mask, _dnu_pec_sheets, _dnu_pec_wires))
    del pec_mask, pec_edges
    sharded_pec_occupancy = _conductors.stage_distributed_occupancy(pec_occupancy_override, sharded_grid, mesh)
    del pec_occupancy_override

    sharded_debye = stage_forward_dispersion_x_slab(
        sharded_materials, grid.dt, debye_spec, sharded_grid, mesh, "debye",
    )
    sharded_lorentz = stage_forward_dispersion_x_slab(
        sharded_materials, grid.dt, lorentz_spec, sharded_grid, mesh, "lorentz", debye_spec=debye_spec,
    )
    del lorentz_spec, debye_spec

    cpml_params = None
    cpml_state_sharded = None
    cpml_layers = int(getattr(self, "_cpml_layers", 0) or 0)
    if self._boundary == "cpml" and cpml_layers > 0:
        cpml_params, cpml_state_sharded = init_cpml_for_sharded_nu(
            sharded_grid, n_devices, mesh=mesh,
            pec_faces=getattr(self, "_pec_faces", None),
            pmc_faces=self._boundary_spec.pmc_faces(),
        )

    probes: list[ProbeSpec] = []
    from rfx.measurement.identification import read_ringdown_probes
    for pe in (*self._probes, *read_ringdown_probes(self._probes, "runners/_distributed_nu_execute.py")):
        idx = _grid_metric.field_index(grid, pe.position, pe.component)
        probes.append(ProbeSpec(
            i=int(idx[0]), j=int(idx[1]), k=int(idx[2]),
            component=pe.component,
        ))

    from rfx.runners._distributed_records import SlabRecords
    records = SlabRecords(self, grid, sharded_grid.nx_per_rank, mesh,
                          sharded_materials.eps_r.dtype, n_steps, snapshot,
                          product=stepping_product, tail_inputs=tail_inputs)
    del tail_inputs
    _require_wrapped_records(records, sharded_grid.step_kind)

    prepared_step.stage(stepping_product, grid=sharded_grid, materials=sharded_materials, pec_edges=sharded_pec_mask)
    result = prepared_step.advance(stepping_product, run_nonuniform_distributed_pec,
        sharded_grid,
        sharded_materials,
        sharded_pec_mask,
        n_steps,
        sources=sources,
        probes=probes,
        _operand_layout="graded_slab",
        n_devices=n_devices,
        exchange_interval=exchange_interval,
        debye=sharded_debye,
        lorentz=sharded_lorentz,
        devices=devices,
        cpml_params=cpml_params,
        cpml_state=cpml_state_sharded,
        sharded_pec_occupancy=sharded_pec_occupancy,
        checkpoint_every=checkpoint_every,
        n_warmup=n_warmup,
        emit_time_series=emit_time_series,
        gather_final_state=gather_final_state,
        pmc_faces=frozenset(self._boundary_spec.pmc_faces()),
        material_drive=tuple(material_drive),
        port_plan=port_plan, msl_ports=bool(self._msl_ports), rlc_metas=rlc_metas,
        slab_records=records,
        sheet_impedance=sheet_impedance,
        prepare_only=port_plan is not None,
    )
    if port_plan is not None:
        del sharded_materials
        prepared_step.release_dense(stepping_product)
        result = result()

    return (
        mesh_grid,
        dict(
            result,
            settling_echo_bound=echo_bound,
            diagnostics=diagnostics,
        ),
        geometry_record,
    )

def forward_from_materials(
    self, *, diagnostics=(), **kwargs
) -> ForwardResult:
    """Pack the shared distributed graded solve for differentiable callers."""
    grid, result, geometry_record = self._execute_distributed_nonuniform_from_materials(
        diagnostics=diagnostics,
        **kwargs,
    )
    from rfx.api._forward_result import pack_nu_forward_result
    from rfx.sparams.passivity_warning import warn_if_singular_value_exceeds_one
    if not (kwargs.get("_drive_scan") or kwargs.get("_matrix_main")):
        warn_if_singular_value_exceeds_one(
            result.get('s_params'), result.get('s_param_freqs'), extractor="forward(distributed graded)")
    return pack_nu_forward_result(
        settling_echo_bound=result['settling_echo_bound'],
        realized_geometry=geometry_record,
        diagnostics=result.get('diagnostics', diagnostics),
        time_series=result.get('time_series'), grid=grid, dt=grid.dt,
        s_params=result.get('s_params'), freqs=result.get('s_param_freqs'),
        wire_port_sparams=result.get('wire_port_sparams'),
        lumped_port_sparams=result.get('lumped_port_sparams'),
        sparam_time_records=() if result.get('sparam_time_records') is None else result['sparam_time_records'],
        sparam_read_ids=SReadPorts() if result.get('s_params') is None and result.get('sparam_read_ids') is None
            else result.get('sparam_read_ids'),
        dft_planes=result.get('dft_planes'),
        **{key: result.get(key) for key in ('flux_monitors', 'ntff_data', 'ntff_box',
            'current_moment_data', 'current_moment_monitor', 'snapshots', 'snapshot_axes')})


def dispatch_forward(self, *, plan, _solve_assembly, _call_args):
    """Apply shared multi-device admission before the graded execution fences."""
    if _call_args.get("ringdown") is not None:
        from rfx.ringdown._distributed import complete_forward
        return complete_forward(self, _call_args["ringdown"], plan=plan, assembly=_solve_assembly,
            bins=_call_args["port_s11_freqs"], devices=_call_args["devices"],
            call=lambda: dispatch_forward(self, plan=plan, _solve_assembly=_solve_assembly,
                _call_args=dict(_call_args, ringdown=None)))
    from rfx.model.distributed_ports import refuse_unsupported_distributed_features
    refuse_unsupported_distributed_features(
        self, lane="distributed multi-device forward()",
        diagnostics=_solve_assembly.diagnostics,
    )
    from rfx.api._gradient_witness import with_conductivity_record
    from rfx.model.wall_loss import refuse_wall_loss
    refuse_wall_loss(self, "distributed non-uniform forward()")
    from functools import partial
    from rfx.runners._forward_matrix import solve_forward
    call = partial(self._forward_distributed_nonuniform_from_materials,
        **{name: _call_args[name] for name in (
            "subpixel_smoothing", "eps_override", "sigma_override", "pec_mask_override",
            "pec_occupancy_override", "emit_time_series", "checkpoint_every", "n_warmup",
            "devices", "exchange_interval", "skip_preflight", "snapshot")},
        diagnostics=_solve_assembly.diagnostics,
        assembly=_solve_assembly,
        n_steps=plan.n_steps,
        checkpoint=True if _call_args["checkpoint"] is None else _call_args["checkpoint"],
        s_param_freqs=_call_args["port_s11_freqs"],
    )
    result = solve_forward(self, call, lane=plan.lane)
    _warn_if_nonfinite_result(result, context="forward")
    return with_conductivity_record(self._attach_run_settling_witness(
        result, n_steps=plan.n_steps, num_periods=_call_args["num_periods"], context="forward"),
        design_sigma=_call_args["design_sigma_override"], sigma_override=_call_args["sigma_override"],
        design_eps=_call_args["design_eps_override"], n_steps=plan.n_steps, dt=getattr(result.grid, "dt", None))
