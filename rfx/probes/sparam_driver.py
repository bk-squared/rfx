"""Production-scan lumped/wire S-matrix driver (item-5 Stage 1).

This module rebuilds the full N-port lumped/wire S-parameter extraction on
the **production JIT scan** (``Simulation._forward_from_materials`` →
``rfx.simulation.run``) instead of the hand-maintained eager Python FDTD
loops in ``rfx.probes.probes`` (``extract_s_matrix`` /
``extract_s_matrix_wire``).

It drives one sparam-eligible port at a time via the
``_sparam_drive_idx`` / ``_return_raw_port_sparams`` hook on
``_forward_from_materials``, collects the all-port gap-voltage accumulators
and the drive's own source voltage, and forms S with the power waves every
entry shares (``rfx.measurement.port_waves``).

Stage 1 is a PURE ADD: nothing here reroutes ``forward()`` / ``run()``; the
eager loops are untouched (their removal is Stage 3).
"""

from __future__ import annotations

from rfx.measurement.calculator_drive import calculator_drive
from rfx.stepping.step_count import uniform_steps_for_periods

from rfx.errors import RfxUnsupported

from rfx._internal._precision import resolve_field_dtype

import numpy as np

import jax.numpy as jnp

from rfx.probes.probes import (
    PortVIReplayBundle,
    WirePortVIReplayBundle,
)


def refuse_distributed_lumped_s_pmc(sim, *, entry="run"):
    """Refuse lumped S and wire loads/drives under the distributed PMC rule.

    ``entry`` is the call the user made: ``"run"`` (``devices=...``) or
    ``"forward"`` (``distributed=True``).
    """
    option = "distributed=True" if entry == "forward" else "devices=..."
    faces = sorted(sim._boundary_spec.pmc_faces())
    if faces and any(pe.is_port and pe.extent is not None for pe in sim._ports):
        raise RfxUnsupported(
            f"Wire ports with magnetic (PMC) face(s) {', '.join(faces)} "
            f"are not supported with {option}; compute_s_params=False does not change that"
            f". Use one device (omit {option})."
        )
    if faces and any(pe.is_port for pe in sim._ports):
        raise RfxUnsupported(
            f"Lumped-port S-parameters with magnetic (PMC) face(s) {', '.join(faces)} "
            f"are not supported with {option}; use one device (omit {option})."
        )


def compute_lumped_wire_s_matrix_via_scan(
    sim, freqs, *, n_steps=None, return_vi_dump=False,
    return_refplane_diagnostics=False, conformal_pec=None, conformal_min_weight=0.1, devices=None,
    _main_wire_record=False,
    _exchange_interval=1, _drive_fields=None,
    return_settling=False,
    _forward_port_s11=False,
    skip_preflight: bool = False,
    subpixel_smoothing=False,
):
    """Full lumped/wire N-port S-matrix via the production scan.

    Drives each sparam-eligible lumped/wire port in turn through the
    production JIT scan, then forms the shared power waves. The
    record-end reader classifies each port record as wire or lumped from its
    metadata, because the uniform mixed scan can hold lumped specs in the wire
    list.

    Parameters
    ----------
    sim : Simulation
        A built ``Simulation`` carrying lumped and/or wire ports (added via
        ``add_port``).  Ports are addressed in registration order over the
        impedance!=0 lumped/wire ports.
    freqs : array-like
        Frequencies (Hz) at which to extract the S-matrix.
    skip_preflight : bool
        Skip advisories only when True; realization refusals still apply. Default False.
    n_steps : int or None
        Number of FDTD steps per drive. Defaults to 30 periods at freq_max.
    return_vi_dump : bool
        When True, return the SAME replay bundle type the eager extractor
        produces (:class:`~rfx.probes.probes.PortVIReplayBundle` for an
        all-lumped set, :class:`~rfx.probes.probes.WirePortVIReplayBundle`
        for an all-wire set), populated from the driver's per-drive V/I
        accumulators with the identical sign conventions, shapes
        ``(n_driven, n_ports, n_freqs)``, and field names/order as the eager
        bundle.  This lets the production-scan driver feed the existing replay
        path byte-for-byte (item-5 Stage 2, PURE ADD).  Not supported
        together with reference-plane ports (raises NotImplementedError —
        the dump schema has no plane-phasor fields).
    return_refplane_diagnostics : bool
        When True and any port opted into ``reference_plane_cells``, return ``(S, freqs, diagnostics)`` where
        ``diagnostics`` carries the per-port measured Zc(f) and beta(f)
        (R5 inspection surface).  ``(S, freqs, None)`` when no port
        opted in.
    devices : list or None
        Uniform distributed scan devices. Excited lumped/wire ports without planes.
        Records the live E line and four midpoint H samples per receive port;
        host DFTs feed the same decomposer. return_vi_dump=True is refused
        because pre-injection drive reference voltages are not recorded.
    conformal_pec : bool or None
        As in ``run()``: ``None`` reads ``Boundary(conformal=True)``. The
        production scan forms the same default conformal operands as run().
        An explicit ``False`` asks for staircase PEC.

    Returns
    -------
    (S, freqs) : (np.ndarray, np.ndarray)
        Default.  ``S`` has shape ``(n_ports, n_ports, n_freqs)`` where
        ``S[i, j]`` is the response at receive port *i* when driving port *j*.
    PortVIReplayBundle or WirePortVIReplayBundle
        When ``return_vi_dump=True`` — the same bundle the eager
        ``extract_s_matrix`` / ``extract_s_matrix_wire`` return.

    Notes
    -----
    Mixed lumped + wire port sets are not supported on the uniform mesh. On a
    graded mesh each drive is the graded record with only that port excited and
    its column is formed as forward() forms it; mixed sets are supported, and S
    lists wire ports before lumped ones, the graded record's (and forward()'s) order.

    Lumped replay-bundle voltages and currents are positive into the DUT.
    """
    resolve_field_dtype(sim._precision)
    if devices is not None:
        from rfx.model.wall_loss import refuse_wall_loss
        refuse_wall_loss(sim, "distributed lumped/wire S-matrix scan (devices=)")
    from rfx.runners._admission import refuse_plain_sources_s_matrix
    refuse_plain_sources_s_matrix(sim, main_record=_main_wire_record)
    from rfx.runners._admission import refuse_foreign_s_drives, require_isolated_s_drive
    if _main_wire_record:
        require_isolated_s_drive(sim)
    else:
        refuse_foreign_s_drives(sim)
    from rfx.model.smoothing_admission import admit_option_word
    conformal_pec = admit_option_word("conformal_pec", conformal_pec)
    if conformal_pec is None:
        conformal_pec = bool(sim._boundary_spec.conformal_faces())
    if devices is not None and conformal_pec and sim._has_pec_to_conform():
        raise RfxUnsupported(
            "compute_lumped_wire_s_matrix_via_scan(devices=...) refuses conformal PEC; "
            "use a single device (omit devices=) or set conformal_pec=False.")
    if subpixel_smoothing and devices is not None:
        raise NotImplementedError(
            "subpixel_smoothing is not applied by the multi-device S drives; "
            "use one device (omit devices=) or subpixel_smoothing=False.")
    graded = sim._uses_nonuniform_mesh
    if graded and (return_vi_dump or return_refplane_diagnostics
                   or _main_wire_record or n_steps is None
                   or any(getattr(pe, "reference_plane_cells", None) for pe in sim._ports)):
        raise NotImplementedError(
            "compute_lumped_wire_s_matrix_via_scan on a graded mesh drives each port on one "
            "or more devices with explicit n_steps. Replay dumps, reference planes and "
            "refplane diagnostics are uniform-mesh only.")
    if devices is not None:
        if return_vi_dump and any(pe.impedance > 0 and pe.extent is not None
                                  for pe in sim._ports):
            raise NotImplementedError(
                "return_vi_dump=True is not supported with devices=... for wire "
                "ports; their pre-injection drive reference voltages are not recorded. "
                "Use one device (omit devices=...).")
        from rfx.model.distributed_ports import refuse_unsupported_distributed_features
        if sim._msl_ports:
            raise NotImplementedError(
                "The distributed lumped/wire S-matrix scan does not measure microstrip ports; "
                "use compute_msl_s_matrix for microstrip S.")
        refuse_unsupported_distributed_features(sim, lane="distributed S-matrix scan")
        refuse_distributed_lumped_s_pmc(sim)
    elif not graded:
        from rfx.api._refplane_checks import refuse_partial_wire_reference_planes
        refuse_partial_wire_reference_planes(sim._port_sparameter_entries())
    freqs = np.asarray(freqs, dtype=np.float64)
    n_freqs = len(freqs)

    if not graded:
        sim._require_uniform_mesh("compute_lumped_wire_s_matrix_via_scan")
        from rfx.runners._admission import admit
        admit(sim, "s_matrix_scan", run_args={"conformal_pec": conformal_pec,
                                               "subpixel_smoothing": subpixel_smoothing})
    if not skip_preflight:
        from rfx._diagnostic_transport import report_diagnostics
        report_diagnostics(sim._auto_preflight(
            context="compute_lumped_wire_s_matrix_via_scan", check_ntff="advisory",
            prepare=True, distributed=devices is not None, conformal=bool(conformal_pec),
            realization_options=(subpixel_smoothing, bool(conformal_pec))))
    from rfx.boundaries.features import solve_wall_grid
    grid = sim._build_nonuniform_grid() if graded else solve_wall_grid(sim, sim._build_grid(), conformal_pec)
    if devices is None and not graded:
        _sheet_specs: list = []
        _pec_sheets: list = []
        _pec_wires: list = []
        from rfx.model.conductors import realized_conductors, assembled_materials
        conductors = realized_conductors(sim, grid)
        materials, debye_spec, lorentz_spec, pec_mask, pec_shapes, _, _ = assembled_materials(
            conductors, sheet_specs=_sheet_specs, pec_sheets=_pec_sheets,
            pec_wires=_pec_wires)
        _pec_sheets = tuple(_pec_sheets)
        _pec_wires = tuple(_pec_wires)
        _pec_edge_masks = conductors.pec_edges
        _sheet_ctx = conductors.sheet_context(_pec_edge_masks)

    if n_steps is None:
        n_steps = uniform_steps_for_periods(grid, sim._stencil_order, 30)

    eligible_ids = [i for i, pe in enumerate(sim._ports) if pe.is_port]
    eligible = [sim._ports[i] for i in eligible_ids]
    if not eligible:
        raise ValueError(
            "compute_lumped_wire_s_matrix_via_scan: no sparam-eligible "
            "lumped/wire ports (all ports have impedance 0)."
        )

    if graded:
        return _graded_scan(
            sim, freqs, n_steps, devices, _exchange_interval, conformal_pec,
            subpixel_smoothing, return_settling, _drive_fields)

    is_wire = [pe.extent is not None for pe in eligible]
    if any(is_wire) and not all(is_wire):
        raise NotImplementedError(
            "compute_lumped_wire_s_matrix_via_scan: mixed lumped + wire port "
            "sets are not supported in Stage 1 (the off-diagonal wave-"
            "decomposition conventions differ).  Use a homogeneous all-lumped "
            "or all-wire port set."
        )
    wire_mode = any(is_wire)
    if wire_mode and devices is not None:
        from rfx.model.conductors import realized_conductors
        conductors = realized_conductors(sim, grid)
        _pec_edge_masks = conductors.pec_edges
        del conductors

    n_ports = len(eligible)
    z0 = np.asarray([pe.impedance for pe in eligible], dtype=np.float64)

    if wire_mode:
        from rfx.sources.sources import WirePort, _wire_port_live_cells
        axis_map = {"ex": 0, "ey": 1, "ez": 2}
        port_cell_counts = np.zeros(n_ports, dtype=np.int64)
        for idx, pe in enumerate(eligible):
            if pe.extent is None:
                port_cell_counts[idx] = 1
                continue
            end = list(pe.position)
            end[axis_map[pe.component]] += pe.extent
            wp = WirePort(
                start=pe.position,
                end=tuple(end),
                component=pe.component,
                impedance=pe.impedance,
                excitation=pe.waveform, allow_in_absorber=pe.allow_in_absorber,
            )
            port_cell_counts[idx] = _wire_port_live_cells(
                grid, wp, _pec_edge_masks)[2]

    if devices is not None and wire_mode:
        del _pec_edge_masks

    source_all = np.zeros((n_ports, n_freqs), dtype=np.complex128)
    average = None
    v_all = np.zeros((n_ports, n_ports, n_freqs), dtype=np.complex128)
    i_all = np.zeros((n_ports, n_ports, n_freqs), dtype=np.complex128)
    vp_all = (np.zeros((n_ports, n_ports, n_freqs), dtype=np.complex128)
              if wire_mode else None)
    vref_all = np.zeros((n_ports, n_ports, n_freqs), dtype=np.complex128)

    plane_v = plane_im = plane_ip = None
    plane_enabled = np.zeros(n_ports, dtype=bool)
    plane_offsets = np.zeros(n_ports, dtype=np.int64)
    plane_outboard = np.zeros(n_ports, dtype=np.int64)

    settling_runs = []
    for j in range(n_ports):
        if devices is not None:
            raw = _distributed_lumped_accumulators(sim, eligible, freqs,
                                                  n_steps, devices, conformal_pec,
                                                  None if _main_wire_record else j)
        else:
            from dataclasses import replace
            raw = sim._forward_from_materials(
                grid,
                materials,
                debye_spec,
                lorentz_spec,
                n_steps=n_steps,
                checkpoint=False,
                pec_mask=pec_mask, pec_shapes=pec_shapes,
                conformal_min_weight=conformal_min_weight,
                pec_sheets=_pec_sheets,
                pec_wires=_pec_wires,
                port_s11_freqs=freqs,
                _sparam_drive_idx=j,
                _return_raw_port_sparams=True,
                sheet_impedance=_sheet_ctx,
                conductors=replace(conductors, _prepared_owner=None),
                conformal_pec=conformal_pec, subpixel_smoothing=subpixel_smoothing,
            )

        if return_settling:
            from rfx.measurement.record_end import injection_end
            from rfx.sparams._tail_witness import port_record_witness
            from copy import copy
            from dataclasses import replace
            driven_sim = copy(sim)
            driven_sim._ports = [replace(pe, excite=calculator_drive(pe is eligible[j], excite=pe.excite))
                                 if pe.is_port else pe for pe in sim._ports]
            receivers_by_id = {f"port:{i}:mode:0": pe for i, pe in zip(eligible_ids, eligible)}
            plane_counts = {}
            for rp, _ in raw.get("wire_refplane") or ():
                pe = eligible[rp.port_index]
                position = list(pe.position)
                if hasattr(grid, "position_to_index"):
                    i0 = grid.position_to_index(pe.position)[rp.line_axis]
                else:
                    from rfx.nonuniform import position_to_index
                    i0 = position_to_index(grid, pe.position)[rp.line_axis]
                widths = np.asarray(grid.cells(rp.line_axis), dtype=np.float64)
                n_out = int(rp.n_cells_outboard)
                span = (widths[i0:i0 + n_out] if rp.outboard_sign > 0
                        else widths[max(i0 - n_out, 0):i0])
                position[rp.line_axis] += rp.outboard_sign * float(np.sum(span))
                port_id = f"port:{eligible_ids[rp.port_index]}:mode:0"
                plane = plane_counts.get(port_id, 0)
                plane_counts[port_id] = plane + 1
                receivers_by_id[f"{port_id}/plane{plane}"] = replace(pe, position=tuple(position))
            receivers = [receivers_by_id[record.id] for record in raw.get("sparam_time_records", ())]
            end = injection_end(n_steps, raw["dt"], records=receivers, grid=grid, sim=driven_sim)
            from rfx.measurement.record_readers import port_s_reader, realized_port_metadata
            time_records = raw.get("sparam_time_records", ())
            pairs = []
            for family in ('wire', 'lumped'):
                for meta, _ in raw.get(family) or ():
                    kind = ('wire' if not hasattr(meta, 'impedance') or hasattr(meta, 'live_cells')
                            else 'lumped')
                    pairs.append((kind, meta))
            reader = (None if raw.get('wire_refplane') else port_s_reader(
                time_records, realized_port_metadata(time_records, pairs),
                drive_id=f'port:{eligible_ids[j]}:mode:0',
                whole_port=None))
            settling_runs.append(port_record_witness(
                time_records, raw["dt"],
                end, freqs, freq_max=sim._freq_max, reader=reader,
                echo_bound=raw['settling_echo_bound']))
        accs = raw["wire"] if wire_mode else raw["lumped"]
        if accs is None or len(accs) != n_ports:
            raise RuntimeError(
                "compute_lumped_wire_s_matrix_via_scan: production scan "
                f"returned {0 if accs is None else len(accs)} "
                f"{'wire' if wire_mode else 'lumped'} accumulators for drive "
                f"{j}, expected {n_ports}.  The port-spec registration is "
                "out of sync with the eligible-port list."
            )

        if _drive_fields is not None:
            from rfx.measurement.drive_fields import drive_field
            _drive_fields.append(drive_field(
                port_id=f"port:{eligible_ids[j]}:mode:0", column=j,
                ntff_data=raw["ntff_data"], ntff_box=raw["ntff_box"], dt=raw["dt"],
                n_steps=n_steps, freqs=accs[j][0].freqs, pair=accs[j], wire=wire_mode))

        from rfx.measurement.port_waves import mid_step_average, source_spectrum
        drive_spec, drive_channels = accs[j]
        source_all[j] = np.asarray(source_spectrum(
            drive_spec.source, drive_spec.freqs, raw["dt"], jnp.asarray(drive_channels[0]).dtype))
        average = mid_step_average(drive_spec.freqs, raw["dt"])
        result_dtype = np.result_type(
            accs[0][1][0].dtype if sim._precision == "float64" else np.complex64,
            np.complex64)
        for i in range(n_ports):
            spec, vi = accs[i]
            v_dft, i_dft = vi[0], vi[1]
            v_all[j, i, :] = np.asarray(v_dft, dtype=np.complex128)
            i_all[j, i, :] = np.asarray(i_dft, dtype=np.complex128)
            if wire_mode and is_wire[i]:
                vp_all[j, i, :] = np.asarray(vi[3], dtype=np.complex128)
                vref_all[j, i, :] = np.asarray(vi[4], dtype=np.complex128)
            else:
                if wire_mode:
                    vp_all[j, i, :] = v_all[j, i, :]
                vref_all[j, i, :] = np.asarray(vi[2], dtype=np.complex128)

        rp_accs = raw.get("wire_refplane")
        if rp_accs:
            if plane_v is None:
                plane_v = np.zeros((n_ports, n_ports, 2, n_freqs),
                                   dtype=np.complex128)
                plane_im = np.zeros_like(plane_v)
                plane_ip = np.zeros_like(plane_v)
            for rp_spec, rp_vi in rp_accs:
                p = int(rp_spec.port_index)
                s = int(rp_spec.plane_slot)
                plane_v[j, p, s, :] = np.asarray(rp_vi[0],
                                                 dtype=np.complex128)
                plane_im[j, p, s, :] = np.asarray(rp_vi[1],
                                                  dtype=np.complex128)
                plane_ip[j, p, s, :] = np.asarray(rp_vi[2],
                                                  dtype=np.complex128)
                plane_enabled[p] = True
                plane_outboard[p] = int(rp_spec.outboard_sign)
                if s == 0:
                    plane_offsets[p] = int(rp_spec.n_cells_outboard)

    def _forward_columns(S):
        if not _forward_port_s11:
            return S
        driven = np.asarray([bool(pe.excite) for pe in eligible])
        return np.where(driven[None, :, None], S, np.asarray(np.nan + 1j * np.nan, dtype=S.dtype))

    if wire_mode and plane_v is not None:
        if return_vi_dump:
            raise NotImplementedError(
                "return_vi_dump=True is not supported together with "
                "add_port(reference_plane_cells=...): the midpoint V/I "
                "replay bundle cannot reproduce the plane-wave "
                "off-diagonals."
            )
        from rfx.probes.refplane import (
            decompose_wire_s_matrix_with_reference_planes,
        )
        out = decompose_wire_s_matrix_with_reference_planes(
            v_all, i_all, z0, port_cell_counts,
            v_ref=vref_all,
            plane_v=plane_v, plane_im=plane_im, plane_ip=plane_ip,
            plane_enabled=plane_enabled,
            plane_offsets=plane_offsets,
            outboard_signs=plane_outboard,
            freqs=freqs,
            dt=float(raw["dt"]),
            dx=float(grid.cells('x')[0]),
            return_line_diagnostics=return_refplane_diagnostics, _drive_fields=_drive_fields,
        )
        if return_refplane_diagnostics:
            S, diag = out
            return np.asarray(S, dtype=result_dtype), freqs, diag
        if return_settling:
            missing = [item for item in settling_runs if not np.isfinite(item[0])]
            worst = missing[0] if missing else max(settling_runs, key=lambda item: item[0])
            return np.asarray(out, dtype=result_dtype), freqs, {
                **worst[1], "db": worst[0], "per_drive": [d for _, d in settling_runs]}
        return _forward_columns(np.asarray(out, dtype=result_dtype)), freqs

    from rfx.measurement.port_waves import power_wave_matrix
    S = np.asarray(power_wave_matrix(vp_all if wire_mode else v_all, source_all, z0, average),
                   dtype=result_dtype)
    if wire_mode:
        if return_vi_dump:
            return WirePortVIReplayBundle(
                s_params=S,
                freqs=jnp.asarray(freqs),
                raw_voltages_fdt=v_all,
                raw_currents=i_all,
                port_impedances=z0,
                port_cell_counts=port_cell_counts,
                port_names=tuple(f"wire_{idx}" for idx in range(n_ports)),
                driven_port_indices=tuple(range(n_ports)),
                raw_port_voltages_fdt=vp_all,
                raw_drive_ref_voltages_fdt=vref_all,
                drive_source_voltages=source_all,
                dt=float(raw["dt"]),
            )
    else:
        if return_vi_dump:
            return PortVIReplayBundle(
                s_params=S,
                freqs=jnp.asarray(freqs),
                voltages=-v_all,
                currents=i_all,
                port_impedances=z0,
                port_names=tuple(f"port_{idx}" for idx in range(n_ports)),
                driven_port_indices=tuple(range(n_ports)),
                drive_source_voltages=-source_all,
                dt=float(raw["dt"]),
            )

    if return_refplane_diagnostics:
        return S, freqs, None
    if return_settling:
        missing = [item for item in settling_runs if not np.isfinite(item[0])]
        worst = missing[0] if missing else max(settling_runs, key=lambda item: item[0])
        return S, freqs, {**worst[1], "db": worst[0], "per_drive": [d for _, d in settling_runs]}
    return _forward_columns(S), freqs


def _graded_scan(sim, freqs, n_steps, devices, exchange_interval, conformal_pec,
                 subpixel_smoothing, return_settling, drive_fields):
    from types import SimpleNamespace
    from rfx.measurement.port_records import port_record_pairs
    from rfx.measurement.record_readers import port_s_reader
    from rfx.runners._forward_matrix import drive_evidence, graded_drives
    from rfx.runners.nonuniform import run_nonuniform_path
    from rfx.sparams._record_selection import drive_summary
    from rfx.sparams._tail_witness import port_record_witness

    columns, scores = [], []
    for axis, selected, drive in graded_drives(sim):
        if devices is None:
            record = run_nonuniform_path(
                drive, n_steps=n_steps, compute_s_params=True, s_param_freqs=freqs,
                conformal_pec=conformal_pec, subpixel_smoothing=subpixel_smoothing,
                _drive_scan=True, waveguide_reference_only=True)
        else:
            from rfx.model.conductors import prepare_solve
            assembly = prepare_solve(drive, distributed=True, realization_options=(subpixel_smoothing, conformal_pec))
            grid, raw, _ = drive._execute_distributed_nonuniform_from_materials(
                n_steps=n_steps, devices=devices, exchange_interval=exchange_interval, assembly=assembly,
                skip_preflight=True, gather_final_state=False, compute_s_params=True,
                s_param_freqs=freqs, lane="run_distributed_nu", _drive_scan=True)
            record = SimpleNamespace(**dict(raw, grid=grid, dt=grid.dt, freqs=raw["s_param_freqs"]))
        columns.append(np.asarray(record.s_params)[:, axis])
        if drive_fields is not None:
            from rfx.measurement.drive_fields import drive_field
            drive_fields.append(drive_field(
                port_id=f"port:{selected}:mode:0", column=axis,
                ntff_data=record.ntff_data, ntff_box=record.ntff_box,
                dt=record.dt, n_steps=n_steps, freqs=record.freqs,
                pair=port_record_pairs(record)[axis], wire=sim._ports[selected].extent is not None))
        if return_settling:
            records, metadata, end, echo = drive_evidence(drive, record)
            scores.append(port_record_witness(
                records, record.dt, end, freqs, freq_max=sim._freq_max,
                reader=port_s_reader(records, metadata, whole_port=True), echo_bound=echo))
    matrix = np.stack(columns, axis=1)
    if return_settling:
        return matrix, freqs, drive_summary(scores)
    return matrix, freqs


def _lumped_recording_dfts(samples, freqs, dt, dx):
    """Host DFT of post-injection V and Yee-staggered I using scan helpers."""
    from rfx.measurement.dft import transform
    from rfx.probes.probes import _ampere_loop_values, _port_voltage_value

    fields = np.asarray(samples).reshape(len(samples), -1, 5)
    v = _port_voltage_value(fields[:, :, 0], dx)
    i = _ampere_loop_values(*(fields[:, :, k] for k in range(1, 5)), dx)
    f = np.asarray(freqs, dtype=np.float32)
    return (np.asarray(transform(v, f, dt, 'E')).T,
            np.asarray(transform(i, f, dt, 'H')).T)


def _distributed_lumped_accumulators(sim, ports, freqs, n_steps, devices, conformal_pec, drive):
    """S-driver adapter over the same in-loop main-record sampler as run()."""
    from rfx.runners.distributed_v2 import run_distributed
    result = run_distributed(sim, n_steps=n_steps, devices=devices, conformal_pec=conformal_pec,
                             _source_port_indices=None if drive is None else tuple(
                                 i for i in range(len(ports)) if calculator_drive(i == drive)),
                             s_param_freqs=freqs, compute_s_params=True)
    return {"lumped": result.lumped_port_sparams, "wire": result.wire_port_sparams,
            "sparam_time_records": result.sparam_time_records, "dt": result.dt,
            "ntff_data": result.ntff_data, "ntff_box": result.ntff_box,
            "settling_echo_bound": result.settling_echo_bound}
