"""Shared public entry seam for the distributed runners; no stepping here."""

from rfx.errors import RfxUnsupported

import numpy as np

from rfx.api._spec import Result, _warn_if_nonfinite_result
from rfx.sparams.passivity_warning import warn_if_singular_value_exceeds_one
from rfx.sparams._record_selection import SReadPorts


def refuse_distributed_options(self, *, entry="run", subpixel_smoothing=False, **options):
    """Use the same option refusal on imperative and differentiable entries."""
    from rfx.model.smoothing_admission import admit_full_tensor
    admit_full_tensor(self, subpixel_smoothing, distributed=True)
    omit = "distributed=True" if entry == "forward" else "devices="
    _one_device = f"omit {omit} to run on one device"
    _dist_instead = _one_device
    if self._uses_nonuniform_mesh:
        _one_uniform = (f"omit {omit} and run on a uniform mesh "
                        "(no dx/dy/dz profile)")
        _dist_instead = {"*": _one_device,
                         "conformal_pec": _one_uniform}
        if self._boundary != "cpml":
            _dist_instead["until_decay"] = _one_uniform
    self._refuse_unsupported_run_kwargs("distributed multi-device", {
        "subpixel_smoothing": subpixel_smoothing, **options,
    }, instead=_dist_instead, entry=f"Simulation.{entry}()")


def execute_distributed(self, *, plan, _solve_assembly, _diagnostics,
                        n_steps, num_periods, devices, exchange_interval=1,
                        skip_preflight=False, compute_s_params=False,
                        s_param_freqs=None, s_param_n_steps=None,
                        conformal_pec=False, subpixel_smoothing=False,
                        checkpoint=False, snapshot=None, until_decay=None,
                        report_every=None, _forward_port_s11=False, ringdown=None,
                        eps_override=None, sigma_override=None,
                        pec_mask_override=None, pec_occupancy_override=None, checkpoint_every=None):
    """Use the run entry's admission, execution and S-matrix path."""
    if ringdown is not None:
        options = dict(locals())
        from rfx.ringdown._distributed import complete_run
        options.pop("self")
        options["ringdown"] = None
        return complete_run(self, ringdown, plan=plan, assembly=_solve_assembly,
            bins=s_param_freqs, devices=devices,
            call=lambda keep_wire_port_sparams=False: execute_distributed(self, **options))
    from rfx.stepping.vector_pad import refuse_if_forced
    refuse_if_forced("distributed non-uniform" if plan.lane.endswith("_nu") else "distributed uniform")
    entry = "forward" if _forward_port_s11 else "run"
    lane = f"distributed multi-device {entry}()"
    if self._interface_eps == "dual_average":
        raise ValueError("interface_eps='dual_average' is not supported on the distributed lane")
    from rfx.model.distributed_ports import (
        refuse_unsupported_distributed_features,
    )
    refuse_unsupported_distributed_features(
        self,
        lane=lane,
        diagnostics=_diagnostics,
    )
    from rfx.runners._admission import admit_conformal_floor
    admit_conformal_floor(self, "run_distributed", conformal_pec)
    _dist_conformal = bool(conformal_pec and self._has_pec_to_conform())
    if compute_s_params is not False and s_param_freqs is not None:
        compute_s_params = True
    if self._uses_nonuniform_mesh and compute_s_params is True and s_param_freqs is None:
        from rfx.measurement.monitors import default_frequency_grid
        s_param_freqs = default_frequency_grid(self._freq_max, 50, host=True)
    if compute_s_params is None:
        if self._uses_nonuniform_mesh:
            from rfx.runners._admission import graded_lumped_default_s
            compute_s_params = any(pe.is_port and pe.extent is not None
                                   for pe in self._ports)
            if not compute_s_params:
                compute_s_params = graded_lumped_default_s(self, devices=devices)
            if compute_s_params and s_param_freqs is None:
                from rfx.measurement.monitors import default_frequency_grid
                s_param_freqs = default_frequency_grid(self._freq_max, 50, host=True)
        else:
            compute_s_params = any(pe.is_port for pe in self._ports)
        compute_s_params = self._validate_run_sparameter_request(
            compute_s_params=compute_s_params,
            s_param_freqs=s_param_freqs,
            s_param_n_steps=s_param_n_steps,
            devices=devices,
        )
    from rfx.api._dispatch import _staged_by_an_outer_trace
    from rfx.core.jax_utils import _REGION
    _graded = plan.lane == "run_distributed_nu"
    if (not _graded and compute_s_params
            and (_REGION.get() is not None or _staged_by_an_outer_trace())):
        if _forward_port_s11:
            raise NotImplementedError(
                "forward(distributed=True) on a uniform mesh cannot compute port S-parameters inside jax.jit "
                "(or another JAX trace that stages it): on this path the port S-parameters are assembled "
                "on the host from the main run's port records. Omit port_s11_freqs for the fields and probe records, "
                "call forward() directly, or run on one device (omit distributed=True).")
        raise NotImplementedError(
            "run(devices=...) on a uniform mesh cannot compute port S-parameters inside jax.jit "
            "(or another JAX trace that stages it): the S-parameters are measured from a second "
            "multi-device run outside the trace. Pass compute_s_params=False for the fields and "
            "probe records, call run() directly, or run on one device (omit devices=).")
    _dist_ports = [pe for pe in self._ports if pe.is_port]
    _single_wire = len(_dist_ports) == 1 and _dist_ports[0].extent is not None
    from rfx.runners._admission import graded_run_scan
    graded_matrix = _graded and compute_s_params and graded_run_scan(self)
    if _graded or (compute_s_params and _single_wire):
        if _single_wire:
            path = f"{'graded' if _graded else 'uniform'} single-wire-port S-parameter"
            reason = "this lane reads S11 from the main run's wire-port record"
        else:
            path = "graded multi-device S-parameter"
            reason = ("each isolated port drive uses n_steps" if graded_matrix else
                      "this lane reads S-parameters from the main run's port record of length n_steps")
        self._refuse_unsupported_run_kwargs(
            path, {"s_param_n_steps": self._s_param_n_steps_off_record(
                s_param_n_steps, n_steps, until_decay)},
            instead=None, reason_overrides={"s_param_n_steps": reason})
    if compute_s_params:
        from rfx.probes.sparam_driver import refuse_distributed_lumped_s_pmc
        refuse_distributed_lumped_s_pmc(self, entry=entry)

    refuse_distributed_options(self, entry=entry, subpixel_smoothing=subpixel_smoothing,
        checkpoint=checkpoint,
        snapshot=None,
        until_decay=until_decay,
        conformal_pec=_dist_conformal,
        **({} if report_every is None else {"report_every": report_every}))
    if _forward_port_s11:
        from rfx.model.wall_loss import refuse_wall_loss
        refuse_wall_loss(self, "distributed multi-device forward()")
    else:
        from rfx.model.wall_loss import refuse_wall_loss
        refuse_wall_loss(self, "distributed multi-device run()")
    from rfx.runners._admission import admit_run_s_matrix
    admit_run_s_matrix(self, compute_s_params=compute_s_params,
                       conformal_pec=conformal_pec, distributed=True)
    fields: list | None = [] if self._ntff is not None and not _forward_port_s11 else None
    if _graded:
        if (not graded_matrix and compute_s_params is not False
                and any(p.impedance > 0 for p in self._ports)):
            from rfx.runners._admission import require_isolated_s_drive
            require_isolated_s_drive(self, fields_only=True)
        from rfx.runners.distributed_v2 import _spans_other_processes
        if devices is not None and _spans_other_processes(devices):
            raise NotImplementedError(
                "run(devices=...) on a non-uniform mesh does not support "
                "devices from more than one JAX process: the final fields "
                "are not gathered across processes. Use devices from one "
                "process, or forward(distributed=True) for the probe traces.")
        grid, result, geometry_record = self._execute_distributed_nonuniform_from_materials(
            assembly=_solve_assembly,
            n_steps=n_steps,
            devices=devices,
            exchange_interval=exchange_interval,
            skip_preflight=skip_preflight,
            gather_final_state=True,
            lane="run_distributed_nu",
            snapshot=snapshot,
            diagnostics=_diagnostics,
            s_param_freqs=s_param_freqs,
            compute_s_params=compute_s_params,
            _matrix_main=graded_matrix,
        )
        _res = Result(
            settling_echo_bound=result['settling_echo_bound'],
            diagnostics=result.get("diagnostics", _diagnostics),
            state=result["final_state"],
            time_series=result["time_series"],
            s_params=result.get('s_params'),
            freqs=result.get('s_param_freqs'),
            wire_port_sparams=result.get('wire_port_sparams'),
            lumped_port_sparams=result.get('lumped_port_sparams'),
            sparam_time_records=() if result.get('sparam_time_records') is None
            and plan.lane == "run_distributed_nu" else result.get('sparam_time_records'),
            sparam_read_ids=SReadPorts() if result.get('s_params') is None and result.get('sparam_read_ids') is None
            else result.get('sparam_read_ids'),
            grid=grid,
            dt=grid.dt,
            freq_range=(self._freq_max / 10, self._freq_max, self._boundary),
            realized_geometry=geometry_record,
            **{key: result.get(key) for key in ("dft_planes", "dft_time_records", "flux_monitors",
                "ntff_data", "ntff_box", "current_moment_data", "current_moment_monitor",
                "snapshots", "snapshot_axes")},
        )
        if graded_matrix:
            from rfx.probes.sparam_driver import compute_lumped_wire_s_matrix_via_scan
            matrix, _, settling = compute_lumped_wire_s_matrix_via_scan(
                self, _res.freqs, n_steps=n_steps, devices=devices, conformal_pec=conformal_pec,
                skip_preflight=True, return_settling=True, _exchange_interval=exchange_interval,
                _drive_fields=fields)
            _res = _res._replace(s_params=matrix, settling_db=settling["db"],
                                settling_witness=settling)
    else:
        from rfx.runners.distributed_v2 import run_distributed
        _res = run_distributed(
            self,
            lane="fwd_distributed" if _forward_port_s11 else plan.lane,
            n_steps=n_steps,
            devices=devices,
            diagnostics=_diagnostics,
            exchange_interval=exchange_interval,
            assembly=_solve_assembly,
            eps_override=eps_override, sigma_override=sigma_override,
            pec_mask_override=pec_mask_override, pec_occupancy_override=pec_occupancy_override,
            conformal_pec=conformal_pec,
            snapshot=snapshot, checkpoint_every=checkpoint_every,
            s_param_freqs=s_param_freqs, compute_s_params=compute_s_params,
        )
    if compute_s_params and not _forward_port_s11 and not _graded:
        from rfx.measurement.port_s import main_record_port_s
        main_s = main_record_port_s(
            self, _res, compute_s_params=compute_s_params,
            s_param_freqs=s_param_freqs,
            off_record=self._s_param_n_steps_off_record(s_param_n_steps, n_steps, until_decay))
        if main_s is not None:
            _s_params, _freqs, _read_ids = main_s
            _res = _res._replace(s_params=_s_params, freqs=_freqs, sparam_read_ids=_read_ids)
        else:
            from rfx.measurement import default_frequency_grid
            from rfx.probes.sparam_driver import compute_lumped_wire_s_matrix_via_scan
            if s_param_freqs is None:
                s_param_freqs = default_frequency_grid(self._freq_max, 50)
            scan = compute_lumped_wire_s_matrix_via_scan(
                self, s_param_freqs, skip_preflight=True,
                n_steps=s_param_n_steps if s_param_n_steps is not None else n_steps,
                devices=devices, _drive_fields=fields, conformal_pec=conformal_pec,
                **({"_main_wire_record": True} if _single_wire else {}),
                return_settling=True,
            )
            _res = _res._replace(s_params=scan[0], freqs=np.asarray(s_param_freqs),
                                 sparam_read_ids=SReadPorts(), settling_db=scan[2]["db"],
                                 settling_witness=scan[2])
    if fields is not None and _res.s_params is not None:
        if not fields:
            from rfx.measurement.drive_fields import main_drive_field
            fields.append(main_drive_field(
                self, _res, _res.ntff_data, _res.ntff_box, _res.dt, n_steps, _res.freqs))
        _res = _res._replace(drive_fields=tuple(fields))
    _res = self._attach_run_settling_witness(
        _res, n_steps=n_steps, num_periods=num_periods, context=entry)
    from rfx.runners._distributed_advisory import with_split_axis_advisory
    _res = with_split_axis_advisory(_res, devices, plan.lane)
    _warn_if_nonfinite_result(_res, context=entry)
    from rfx.current_moments import require_accumulated_current_moments
    require_accumulated_current_moments(self, _res, entry)
    if not _forward_port_s11:
        warn_if_singular_value_exceeds_one(_res.s_params, _res.freqs, extractor="run(distributed)")
    return _res



_ONE_DEVICE = "run on one device (omit distributed=True)"
_ONE_DEVICE_ONLY = ("mu_r_override", "design_box", "design_eps_override", "design_sigma_override",
                    "design_occupancy_override", "design_box_holds_ports", "rlc_values_override")
_CHECKPOINTS = ("checkpoint", "checkpoint_segments")
FORWARD_REFUSALS = {
    **{name: "multi-device forward() supports only whole-grid permittivity, conductivity "
             "and PEC overrides" for name in _ONE_DEVICE_ONLY},
    **{name: "the multi-device time loop on a uniform mesh recomputes only the segments of checkpoint_every"
       for name in _CHECKPOINTS},
    "n_warmup": "every step of a multi-device forward() on a uniform mesh is recorded",
    "emit_time_series": "a multi-device forward() on a uniform mesh always returns the probe records",
}
FORWARD_REMEDIES = {
    **{name: "pass checkpoint_every=n, a number of steps" for name in _CHECKPOINTS},
    "n_warmup": "omit n_warmup",
    "emit_time_series": "omit emit_time_series",
}


def forward_distributed(sim, *, plan, assembly, devices, exchange_interval,
                        num_periods, port_s11_freqs, skip_preflight,
                        checkpoint, emit_time_series, n_warmup,
                        design_box_holds_ports, subpixel_smoothing=False, snapshot=None,
                        ringdown=None, eps_override=None, sigma_override=None,
                        pec_mask_override=None, pec_occupancy_override=None, checkpoint_every=None,
                        **overrides):
    """Admit the uniform forward request, execute once, and pack observables."""
    if ringdown is not None:
        from rfx.ringdown._distributed import complete_forward
        return complete_forward(sim, ringdown, plan=plan, assembly=assembly,
            bins=port_s11_freqs, devices=devices,
            call=lambda: forward_distributed(sim, plan=plan, assembly=assembly,
                devices=devices, exchange_interval=exchange_interval, num_periods=num_periods,
                port_s11_freqs=port_s11_freqs, skip_preflight=skip_preflight,
                checkpoint=checkpoint, emit_time_series=emit_time_series, n_warmup=n_warmup,
                design_box_holds_ports=design_box_holds_ports,
                subpixel_smoothing=subpixel_smoothing, snapshot=snapshot,
                eps_override=eps_override, sigma_override=sigma_override,
                pec_mask_override=pec_mask_override,
                pec_occupancy_override=pec_occupancy_override, checkpoint_every=checkpoint_every,
                **overrides))
    from rfx.stepping.vector_pad import refuse_if_forced
    refuse_if_forced("distributed non-uniform" if plan.lane.endswith("_nu") else "distributed uniform")
    import jax
    from rfx.api._forward_result import pack_nu_forward_result
    from rfx.model.realization_reference import forget_kernel
    sim._refuse_unsupported_run_kwargs(
        "uniform distributed forward", {
            **overrides,
            "checkpoint": False if checkpoint is None else checkpoint,
            "emit_time_series": None if emit_time_series else False,
            "n_warmup": n_warmup if n_warmup else None,
            "design_box_holds_ports": True if design_box_holds_ports else None,
        }, instead=_ONE_DEVICE, reason_overrides=FORWARD_REFUSALS,
        remedy_overrides=FORWARD_REMEDIES, entry="Simulation.forward()")
    if checkpoint_every is not None:
        from rfx.stepping.slab_wrap import validate_scan_controls
        validate_scan_controls(max(plan.n_steps, 1), 0, checkpoint_every, path="uniform multi-device forward()")
    devices = jax.devices() if devices is None else devices
    call_args = dict(n_steps=plan.n_steps, snapshot=snapshot, checkpoint_every=checkpoint_every, num_periods=num_periods,
                     subpixel_smoothing=subpixel_smoothing,
                     eps_override=eps_override, sigma_override=sigma_override,
                     pec_mask_override=pec_mask_override, pec_occupancy_override=pec_occupancy_override,
                     compute_s_params=port_s11_freqs is not None,
                     s_param_freqs=port_s11_freqs, skip_preflight=skip_preflight)
    try:
        result = execute_distributed(
            sim, plan=plan, _solve_assembly=assembly,
            _diagnostics=assembly.diagnostics,
            devices=devices, exchange_interval=exchange_interval, _forward_port_s11=True,
            conformal_pec=bool(sim._boundary_spec.conformal_faces()), **call_args)
        if port_s11_freqs is not None:
            from rfx.runners._uniform_forward_result import require_concrete_port_records
            require_concrete_port_records(result)
    except (jax.errors.TracerArrayConversionError, jax.errors.ConcretizationTypeError) as error:
        if port_s11_freqs is not None:
            raise NotImplementedError(
                "forward(distributed=True) on a uniform mesh cannot trace this request "
                "(jax.grad or jax.vmap over a traced declaration): its port S-parameters from "
                "port_s11_freqs are measured outside the trace. Take it on one device "
                "(omit distributed=True).") from error
        raise NotImplementedError(
            "forward(distributed=True) on a uniform mesh read a traced value on the host inside a JAX "
            "transform (jax.jit, jax.grad or jax.vmap), so this request cannot be traced on this path: "
            "call forward() directly, or run on one device (omit distributed=True).") from error
    finally:
        forget_kernel(sim)
    packed = pack_nu_forward_result(
        settling_echo_bound=result.settling_echo_bound,
        realized_geometry=result.realized_geometry,
        diagnostics=result.diagnostics, time_series=result.time_series,
        grid=result.grid, dt=result.dt, dft_planes=result.dft_planes,
        snapshots=result.snapshots, snapshot_axes=result.snapshot_axes,
        flux_monitors=result.flux_monitors, waveguide_ports=result.waveguide_ports,
        waveguide_sparams=result.waveguide_sparams,
        ntff_data=result.ntff_data, ntff_box=result.ntff_box,
        s_params=result.s_params, freqs=result.freqs,
        wire_port_sparams=result.wire_port_sparams,
        lumped_port_sparams=result.lumped_port_sparams,
        sparam_time_records=result.sparam_time_records,
        dft_time_records=result.dft_time_records,
        current_moment_data=result.current_moment_data,
        current_moment_monitor=result.current_moment_monitor)
    ports = [pe for pe in sim._ports if pe.is_port]
    if port_s11_freqs is not None and ports:
        from rfx.runners._uniform_forward_result import pack_port_result
        packed = pack_port_result(packed)
    packed = sim._attach_run_settling_witness(
        packed, n_steps=plan.n_steps, num_periods=num_periods, context="forward")
    warn_if_singular_value_exceeds_one(packed.s_params, packed.freqs, extractor="forward(distributed)")
    from rfx.api._gradient_witness import with_conductivity_record
    return with_conductivity_record(packed, design_sigma=None, sigma_override=sigma_override,
                                    design_eps=None, n_steps=plan.n_steps, dt=result.dt)


def refuse_sheet_layout():
    raise RfxUnsupported(
        "pinned_sheet_layout requires the single-device graded lane; "
        "distributed_nu and distributed_v2 do not carry this layout switch")
