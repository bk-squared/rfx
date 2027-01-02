from __future__ import annotations

from rfx.measurement.calculator_drive import calculator_drive

import numpy as np

from rfx.errors import AccuracyWarning
from rfx.sources.msl_port import MSLPort


def _validate_mixed_family(
    RfxRefusal, RfxUnsupported, _diagnostics, diagnostic_refusal, self,
):
    if not self._msl_ports:
        raise diagnostic_refusal(RfxRefusal(
            "compute_mixed_s_matrix() needs at least one add_msl_port() "
            "registration (for a pure lumped/wire multiport use the "
            "production scan driver / extract_s_matrix)."
        ), _diagnostics)
    if any(pe.mode == "eigenmode" for pe in self._msl_ports):
        raise diagnostic_refusal(RfxUnsupported(
            "compute_mixed_s_matrix() does not support mode='eigenmode'. Use mode='laplace' "
            "or compute_msl_s_matrix() with microstrip ports only."), _diagnostics)
    lw_entries = [pe for pe in self._ports if pe.is_port]
    if not lw_entries:
        raise diagnostic_refusal(RfxRefusal(
            "compute_mixed_s_matrix() needs at least one sparam-eligible "
            "add_port() lumped/wire port (impedance != 0). For a pure "
            "MSL multiport use compute_msl_s_matrix()."
        ), _diagnostics)
    if any(pe.is_soft_source for pe in self._ports):
        raise diagnostic_refusal(RfxUnsupported(
            "compute_mixed_s_matrix() does not support bare sources / "
            "0-ohm ports (add_source or add_port(impedance=0)): they "
            "are not excite-gated and would fire in EVERY drive run, "
            "contaminating the single-drive S-parameter contract."
        ), _diagnostics)
    if self._waveguide_ports or self._floquet_ports:
        raise diagnostic_refusal(RfxUnsupported(
            "compute_mixed_s_matrix() v1 covers lumped/wire + MSL only; "
            "waveguide/Floquet ports are not part of the validated "
            "mixed method."
        ), _diagnostics)
    _mixed_non_x = [
        pe.name for pe in self._msl_ports
        if pe.direction not in ("+x", "-x")
    ]
    if _mixed_non_x:
        raise diagnostic_refusal(RfxUnsupported(
            "compute_mixed_s_matrix() v1 covers '+x'/'-x' MSL ports "
            f"only; {_mixed_non_x} are not x-directed. The y-directed "
            "MSL support is available for compute_msl_s_matrix(); "
            "this mixed method is itself EXPERIMENTAL with "
            "both diagonals unverified, so it is fenced rather than "
            "extended untested. Use compute_msl_s_matrix() for a pure "
            "MSL multiport."
        ), _diagnostics)
    if self._coaxial_ports:
        raise diagnostic_refusal(RfxUnsupported(
            "compute_mixed_s_matrix() v1 covers lumped/wire + MSL only; "
            "coaxial ports need a separate calibration contract."
        ), _diagnostics)
    if self._tfsf is not None:
        raise diagnostic_refusal(RfxUnsupported(
            "compute_mixed_s_matrix() is not supported together with "
            "TFSF; TFSF is a plane-wave source, not a port."
        ), _diagnostics)
    is_wire = [pe.extent is not None for pe in lw_entries]
    if any(is_wire) and not all(is_wire):
        raise diagnostic_refusal(RfxUnsupported(
            "compute_mixed_s_matrix(): mixed lumped + wire port sets "
            "are not supported (the off-diagonal wave-decomposition "
            "conventions differ — same fence as "
            "compute_lumped_wire_s_matrix_via_scan)."
        ), _diagnostics)
    wire_mode = all(is_wire)
    if any(getattr(pe, "reference_plane_cells", None) for pe in lw_entries):
        raise diagnostic_refusal(RfxUnsupported(
            "compute_mixed_s_matrix() v1 does not support "
            "add_port(reference_plane_cells=...); the mixed method uses "
            "the delivered-power witness for magnitude honesty instead."
        ), _diagnostics)
    if (
        self._dz_profile is not None
        or self._dx_profile is not None
        or self._dy_profile is not None
    ):
        raise diagnostic_refusal(RfxUnsupported(
            "compute_mixed_s_matrix() v1 supports the uniform mesh "
            "only (non-uniform meshes are outside the validated scope"
            ")."
        ), _diagnostics)
    if self._refinement is not None:
        raise diagnostic_refusal(RfxUnsupported(
            "compute_mixed_s_matrix() is not supported with SBP-SAT "
            "subgridding."
        ), _diagnostics)
    from rfx.boundaries.wall_ports import drive_beside_a_port_wall
    beside = drive_beside_a_port_wall(self)
    if beside:
        raise diagnostic_refusal(RfxUnsupported("compute_mixed_s_matrix(): " + beside), _diagnostics)
    return lw_entries, wire_mode


def _prepare_mixed_probes(
    grid, msl_h_plane_stencil, msl_probe_x_coords_n, self,
):
    entries = self._resolve_msl_probe_entries(grid)
    n_msl = len(entries)
    msl_ports: list[MSLPort] = []
    for pe in entries:
        x_feed, y_centre, z_lo = pe.position
        msl_ports.append(MSLPort(
            feed_x=float(x_feed),
            y_lo=float(y_centre - pe.width / 2),
            y_hi=float(y_centre + pe.width / 2),
            z_lo=float(z_lo),
            z_hi=float(z_lo + pe.height),
            direction=pe.direction,
            impedance=pe.impedance,
            excitation=pe.waveform,
        ))
    probe_xs = [
        msl_probe_x_coords_n(
            grid, mp,
            n_probes=int(pe.n_probes),
            n_offset_cells=pe.n_probe_offset,
            n_spacing_cells=pe.n_probe_spacing,
        )
        for mp, pe in zip(msl_ports, entries)
    ]
    h_stencils = [msl_h_plane_stencil(grid, mp, xs[0])
                  for mp, xs in zip(msl_ports, probe_xs)]
    from rfx.preflight.msl import msl_probe_clearance_for_port
    probe_clearance = tuple(msl_probe_clearance_for_port(
        self, pe, grid, probe_coordinates=xs,
    ) for pe, xs in zip(entries, probe_xs))
    return entries, n_msl, msl_ports, probe_xs, h_stencils, probe_clearance


def _check_mixed_ladder(
    RfxRefusal, _diagnostics, diagnostic_refusal, entries, grid, probe_xs,
    self,
):
    from rfx.preflight._msl_probe_rules import msl_min_probe_clearance
    _lx_dom = float(self._domain[0])
    _clear = msl_min_probe_clearance(float(self._freq_max))
    for pe, pxs in zip(entries, probe_xs):
        xs = [float(x) for x in pxs]
        mono = all(
            (xs[q + 1] - xs[q]) * (1 if pe.direction == "+x" else -1)
            > 0.5 * float(grid.dx)
            for q in range(len(xs) - 1)
        )
        if (not mono) or min(xs) <= 0.0 or max(xs) >= _lx_dom:
            raise diagnostic_refusal(RfxRefusal(
                f"compute_mixed_s_matrix: MSL port {pe.name!r} probe "
                f"ladder ({', '.join(f'{x * 1e3:.2f}' for x in xs)} mm) "
                f"leaves the declared x-domain (0, {_lx_dom * 1e3:.2f}) "
                "mm or was clamped at its edge — the equivalent "
                "registration is rejected by compute_msl_s_matrix, and "
                "a plane near the trace's open end at the domain edge "
                "measures the stub standing wave, not the line. Face "
                "the port toward the DUT (direction), reduce "
                "n_probe_offset/n_probe_spacing, or enlarge the domain."
            ), _diagnostics)
        _edge_d = min(xs[0], _lx_dom - xs[0])
        if _edge_d < _clear:
            import warnings as _w488
            _w488.warn(
                f"compute_mixed_s_matrix: MSL port {pe.name!r} probe-0 "
                f"plane is {_edge_d * 1e3:.2f} mm from a domain x-edge "
                f"(< lambda_g/4 = {_clear * 1e3:.2f} mm at freq_max). "
                "This is a layout recommendation near a possible "
                "trace discontinuity, not an accuracy bound. Check "
                "the realized termination and observation-plane "
                "sensitivity; reliable only screens relative low signal.", AccuracyWarning,
                stacklevel=3,
            )
    return


def _prepare_mixed_indices(
    _msl_cell_profile, grid, msl_cross_section_span, msl_ports,
):
    dy_arr = _msl_cell_profile(grid, "y", grid.ny)
    dz_arr = _msl_cell_profile(grid, "z", grid.nz)
    port_idx_meta = []
    for mp in msl_ports:
        span = msl_cross_section_span(grid, mp, require_contiguous_width=True)
        port_idx_meta.append(dict(
            span=span, i_feed=span["i_feed"], i_board=span["i_board"], j_lo=span["w_lo"], j_hi=span["w_hi"],
            k_lo=span["n_lo"], k_hi=span["n_hi"],
            j_centre=span["w_centre"], j_substrate=span["w_substrate"], k_top=span["n_hi"], half=span["half"],
        ))
    return dy_arr, dz_arr, port_idx_meta


def _prepare_mixed_anchors(
    RfxRefusal, _msl_yz_cells, _mx_pec_edge_masks, _mx_pec_edges_traced, _trace_planes_mx, entries, freqs_arr,
    grid, hammerstad_jensen_z0_eps_eff, lw_entries, materials, msl_ports, n_lw, n_msl,
    port_idx_meta, self, wire_mode,
):
    z0_hj_per_port: list[float] = []
    beta0_per_port: list[np.ndarray] = []
    eps_r_ref_per_port: list[float] = []
    from rfx.core.yee import EPS_0 as _EPS_0, MU_0 as _MU_0
    _c0_mixed = 1.0 / float(np.sqrt(_MU_0 * _EPS_0))
    for p_idx, pe in enumerate(entries):
        meta = port_idx_meta[p_idx]
        if pe.eps_r_sub is not None:
            eps_r_ref = float(pe.eps_r_sub)
        else:
            k_mid = (meta["k_lo"] + meta["k_hi"]) // 2
            eps_r_ref = float(np.asarray(
                materials.eps_r[meta["i_board"], meta["j_substrate"], k_mid]
            ))
        eps_r_ref_per_port.append(eps_r_ref)
        z0_hj, eps_eff_hj = hammerstad_jensen_z0_eps_eff(
            pe.width, pe.height, eps_r_ref
        )
        z0_hj_per_port.append(float(z0_hj))
        beta0_per_port.append(
            2.0 * np.pi * freqs_arr * float(np.sqrt(eps_eff_hj))
            / _c0_mixed
        )

    trace_k_per_port: list[tuple[int, int]] = []
    for p_idx in range(n_msl):
        meta = port_idx_meta[p_idx]
        i_feed_p = _msl_yz_cells(grid, msl_ports[p_idx])[0][0]
        _k_lo_tr, _k_hi_tr = _trace_planes_mx(
            _mx_pec_edge_masks, 2, (i_feed_p, meta["j_centre"]),
            meta["k_top"], periodic=self._periodic_flags(), magnetic=self._boundary_spec.pmc_faces())
        if _k_lo_tr is None:
            raise RuntimeError(
                "compute_mixed_s_matrix: no realized PEC trace "
                "conductor found above the substrate top for MSL port "
                f"{entries[p_idx].name!r}; the closed Ampere-loop "
                "current needs the trace. Declare the microstrip trace "
                "as a Box(material='pec') (a volume) or as a "
                "zero-thickness Box / add_thin_conductor (a sheet"
                ")."
            )
        trace_k_per_port.append((_k_lo_tr, _k_hi_tr))

    if wire_mode and _mx_pec_edges_traced:
        raise RfxRefusal(
            'compute_mixed_s_matrix: wire port 0 live cells depend on PEC '
            'geometry that is traced, so they cannot be counted. '
            'Make that geometry concrete or remove the port.'
        )
    return z0_hj_per_port, beta0_per_port, eps_r_ref_per_port, trace_k_per_port


def _check_mixed_flux(
    RfxRefusal, RfxUnsupported, _diagnostics, diagnostic_refusal, lw_entries, magnitude_channel, refuse_port_on_magnetic_face,
    self,
):
    if magnitude_channel not in ("flux", "wave"):
        raise diagnostic_refusal(RfxRefusal(
            "compute_mixed_s_matrix: magnitude_channel must be 'flux' "
            f"(default) or 'wave', got {magnitude_channel!r}."
        ), _diagnostics)
    if magnitude_channel == "flux":
        try:
            refuse_port_on_magnetic_face(self, "compute_mixed_s_matrix",
                                         reason="Flux magnitudes cannot compare these powers.")
        except ValueError as error:
            raise diagnostic_refusal(error, _diagnostics) from None
        _pec_faces = (
            self._boundary_spec.pec_faces()
            if self._boundary_spec is not None else set()
        )
        if "z_lo" not in _pec_faces:
            raise diagnostic_refusal(RfxUnsupported(
                "compute_mixed_s_matrix(magnitude_channel='flux') "
                "requires a PEC z_lo boundary: the per-port flux box "
                "omits its bottom face because flux through a PEC "
                "ground is identically zero. Your z_lo face is "
                f"{sorted(_pec_faces) or 'not PEC'}, so the box would "
                "not be closed and P_net would be wrong. Use "
                "BoundarySpec(z=Boundary(lo='pec', ...)), or pass "
                "magnitude_channel='wave' (diagnostic)."
            ), _diagnostics)
        _bad = [pe for pe in lw_entries if pe.component != "ez"]
        if _bad:
            raise diagnostic_refusal(RfxUnsupported(
                "compute_mixed_s_matrix(magnitude_channel='flux') "
                "supports vertical (component='ez') lumped/wire ports "
                "only: the flux box is built assuming the port extent "
                "is a z height above the ground plane. Offending "
                f"component(s): {sorted({pe.component for pe in _bad})}."
            ), _diagnostics)
    return


def _prepare_mixed_observers(
    declaration_variant, entries, freqs_arr, grid, jnp, lw_entries, magnitude_channel,
    probe_xs, self, line_windows,
):
    """Lumped/wire flux-face signs denote outward normals of the five-face box closed by the PEC z-low ground."""
    observers = declaration_variant(
        self, _internal_probe_indices=set(self._internal_probe_indices))
    _witness_base = len(observers._probes)
    _witness_total = 0
    for pe_w, pxs_w in zip(entries, probe_xs):
        witness_z = float(pe_w.position[2]) + 0.5 * float(pe_w.height)
        dz = float(grid.cells(2)[0])
        witness_z = int(round(witness_z / dz)) * dz
        for _x_w in pxs_w:
            observers.add_probe(
                position=(
                    float(_x_w),
                    float(pe_w.position[1]),
                    witness_z,
                ),
                component="ez",
            )
            _witness_total += 1
    observers._internal_probe_indices.update(
        range(_witness_base, _witness_base + _witness_total)
    )

    flux_faces_lw: list[list[tuple[str, float]]] = []
    flux_names_msl: list[tuple[str, ...]] = []
    lw_edges: list[tuple[slice, tuple[float, ...]]] = []
    if magnitude_channel == "flux":
        from rfx.measurement.plan import build_measurement_plan
        from rfx.measurement.port_power import _add_edge_probes, _probe_sites
        plan = build_measurement_plan(self, grid, n_steps=0)
        for index, pe in enumerate(self._ports):
            positions, weights = zip(*_probe_sites(self, grid, index, pe, plan))
            start = len(observers._probes)
            _add_edge_probes(observers, positions, pe)
            lw_edges.append((slice(start, start + len(weights)), weights))
        observers._internal_probe_indices.update(range(_witness_base + _witness_total, len(observers._probes)))
        _m = 3.0 * float(grid.dx)
        for p, pe in enumerate(lw_entries):
            x0_p, y0_p, _z0p = (float(c) for c in pe.position)
            z_top = float(pe.extent or grid.dx) + _m
            faces = []
            for ax, coord, size, center, sgn in (
                ("x", x0_p - _m, (2 * _m, z_top), (y0_p, z_top / 2), -1.0),
                ("x", x0_p + _m, (2 * _m, z_top), (y0_p, z_top / 2), +1.0),
                ("y", y0_p - _m, (2 * _m, z_top), (x0_p, z_top / 2), -1.0),
                ("y", y0_p + _m, (2 * _m, z_top), (x0_p, z_top / 2), +1.0),
                ("z", z_top, (2 * _m, 2 * _m), (x0_p, y0_p), +1.0),
            ):
                nm = f"_mixed_flux_lw{p}_{ax}{'+' if sgn > 0 else '-'}{coord:.6g}"
                observers.add_flux_monitor(
                    axis=ax, coordinate=float(coord),
                    freqs=jnp.asarray(freqs_arr),
                    size=(float(size[0]), float(size[1])),
                    center=(float(center[0]), float(center[1])),
                    name=nm,
                )
                faces.append((nm, sgn))
            flux_faces_lw.append(faces)
        for p, (pxs, windows) in enumerate(zip(probe_xs, line_windows, strict=True)):
            pieces = {f"_mixed_flux_msl{p}" + (f"_{n}" if n else ""): window
                      for n, window in enumerate(windows or [{}])}
            for nm, window in pieces.items():
                observers.add_flux_monitor(
                    axis="x", coordinate=float(pxs[0]),
                    freqs=jnp.asarray(freqs_arr), name=nm, **window,
                )
            flux_names_msl.append(tuple(pieces))
    return observers, _witness_base, _witness_total, flux_faces_lw, flux_names_msl, lw_edges


def _prepare_mixed_drive(
    GaussianPulse, _dc, _register_msl_h_planes, declaration_variant, entries, fam, freqs_arr,
    h_stencils, jnp, loc, observers, probe_xs, run_idx, self,
):
    from rfx.sources.port_drive import isolated_port
    run_ports = [
        isolated_port(pe, fam == "lw" and k == loc, self._freq_max)
        for k, pe in enumerate(self._ports)
    ]
    run_msl = []
    for k, pe in enumerate(entries):
        driven = calculator_drive(fam == "msl" and k == loc, excite=pe.excite)
        wf = (
            (pe.waveform if pe.waveform is not None else
             GaussianPulse(f0=self._freq_max / 2, bandwidth=0.8))
            if driven else None
        )
        run_msl.append(_dc.replace(pe, excite=driven, waveform=wf))
    variant = declaration_variant(
        observers, _ports=run_ports, _msl_ports=run_msl,
        _internal_probe_indices=set(observers._internal_probe_indices),
        _dft_plane_regions=dict(getattr(self, "_dft_plane_regions", {})))

    names = []
    h_names = []
    for p_idx, pxs in enumerate(probe_xs):
        nm = f"_mixed_run{run_idx}_p{p_idx}"
        for q_idx, x_c in enumerate(pxs):
            variant.add_dft_plane_probe(
                axis="x", coordinate=float(x_c), component="ez",
                freqs=jnp.asarray(freqs_arr),
                name=nm + f"_ez{q_idx}",
            )
        h_names.append(_register_msl_h_planes(
            variant, nm, h_stencils[p_idx], ("hy", "hz"),
            jnp.asarray(freqs_arr),
        ))
        names.append(nm)

    return variant, names, h_names


def _mixed_line_owners(entries, freqs_arr, grid, h_stencils, port_idx_meta, probe_xs, trace_k_per_port):
    """The voltage ladder and the loop current of each microstrip port, on the planes the drive registers."""
    from rfx._internal._grid_metric import plane_index
    from rfx.measurement.ports import msl_owner
    return tuple(msl_owner(
        grid, port_id=p, direction=pe.direction, span=port_idx_meta[p]["span"],
        voltage_indices=[plane_index(grid, 0, float(x), "ez") for x in probe_xs[p]],
        trace_planes=trace_k_per_port[p], h_stencil=h_stencils[p], frequencies=freqs_arr,
    ) for p, pe in enumerate(entries))


def _run_mixed_drive(
    _diagnostics, _mx_pec_sheets, _mx_pec_wires, box_lw, debye_spec, flux_faces_lw, flux_names_msl,
    freqs_arr, grid, i_lw, lorentz_spec, magnitude_channel, materials, merge_diagnostics,
    n_freqs_used, n_lw, n_steps, pec_mask, plane_msl, run_idx,
    v_lw, variant, wire_mode, reader, line_owners,
):
    """``v_lw`` is the voltage over the port's whole gap: wire accumulator slot 3, lumped slot 0."""
    from functools import partial
    raw = reader.drive(
        variant, partial(variant._forward_from_materials, grid, materials, debye_spec, lorentz_spec), freqs_arr,
        n_steps=n_steps, checkpoint=False, pec_mask=pec_mask,
        pec_sheets=tuple(_mx_pec_sheets),
        pec_wires=tuple(_mx_pec_wires),
        port_s11_freqs=freqs_arr,
        _return_raw_port_sparams=True,
        _calculator_owners=line_owners,
    )
    _diagnostics = merge_diagnostics(_diagnostics, raw.get("diagnostics", ()))
    accs = raw["wire"] if wire_mode else raw["lumped"]
    if accs is None or len(accs) != n_lw:
        raise RuntimeError(
            "compute_mixed_s_matrix: production scan returned "
            f"{0 if accs is None else len(accs)} "
            f"{'wire' if wire_mode else 'lumped'} accumulators "
            f"for run {run_idx}, expected {n_lw}."
        )
    for i_port in range(n_lw):
        _spec_i, vi = accs[i_port]
        v_lw[run_idx, i_port, :] = np.asarray(vi[3] if wire_mode else vi[0])
        i_lw[run_idx, i_port, :] = np.asarray(vi[1])

    planes = raw.get("dft_planes")
    if not planes:
        raise RuntimeError(
            "compute_mixed_s_matrix: the production scan "
            "returned no DFT planes — the raw hook "
            "is out of sync with _forward_from_materials."
        )

    if magnitude_channel == "flux":
        from rfx.probes.probes import flux_spectrum
        fmon = raw.get("flux_monitors")
        if not fmon:
            raise RuntimeError(
                "compute_mixed_s_matrix: the production scan "
                "returned no flux monitors — the "
                "flux hook is out of sync with "
                "_forward_from_materials."
            )
        for p, faces in enumerate(flux_faces_lw):
            acc = np.zeros(n_freqs_used)
            for nm, sgn in faces:
                acc = acc + sgn * flux_spectrum(fmon[nm], exact_f64=True)
            box_lw[run_idx, p, :] = acc
        for p, pieces in enumerate(flux_names_msl):
            plane_msl[run_idx, p, :] = sum(flux_spectrum(fmon[nm], exact_f64=True) for nm in pieces)
    return _diagnostics, raw, planes, v_lw, i_lw, box_lw, plane_msl


def _mode_voltage_current(mode, entries):
    """The line modes at the declared feed planes as the voltage and current that the S assembly takes."""
    references = [float(pe.impedance) for pe in entries]
    root = np.sqrt(references)[None, :, None]
    into, out = (np.asarray(wave, dtype=np.complex128) for wave in (mode.incident, mode.reflected))
    return (into + out) * root, (into - out) / root, references


def _loss_before_probe(mode, by_mode, weights, drive_plan):
    """Net power into the structure at each feed plane less that at its first probe, ``[drive, line, freq]``.

    A lossy line takes this power between the two planes. The flux is measured
    at the probe and S is given at the feed. ``weights`` sum the microstrip
    drives as in :func:`_single_line_powers`.
    """
    from rfx.measurement.sparam_assembly import _msl_drive_runs
    waves = [np.array(wave, dtype=np.complex128) for wave in (
        mode.incident, mode.reflected, mode.probe_incident, mode.probe_reflected)]
    if weights is not None:
        runs = _msl_drive_runs(drive_plan)
        for wave in waves:
            wave[runs] = np.einsum('dlf,dpf->lpf', weights, wave[runs])
    into, back, probe_into, probe_back = (np.abs(wave)**2 for wave in waves)
    return np.where(by_mode, into - back - probe_into + probe_back, 0.)


def _lumped_edge_voltages(raw, lw_edges, freqs_arr):
    """Voltage phasors of each lumped or wire port's live edges in one drive, per port ``(freq, edge)``."""
    from rfx.measurement.port_power import edge_voltages
    series = np.asarray(raw["time_series"])
    return [edge_voltages(series[:, columns], np.asarray(freqs_arr, dtype=np.float64), float(raw["dt"]), weights)
            for columns, weights in lw_edges]


def _lumped_losses(voltages, lw_entries, freqs_arr, dt):
    """Loss ``(port, freq)`` in each undriven lumped or wire port's own resistor."""
    from rfx.measurement.port_power import resistor_loss
    freqs = np.asarray(freqs_arr, dtype=np.float64)
    return np.stack([resistor_loss(v, freqs, float(dt), float(pe.impedance))
                     for v, pe in zip(voltages, lw_entries, strict=True)])


def _single_line_powers(flux_runs, edge_runs, weights, plane_msl, flux_names_msl, drive_plan, losses):
    """Line powers and port losses of a wave on one microstrip line alone, for each microstrip drive.

    ``flux_runs`` and ``edge_runs`` hold the surface fields and the port edge
    voltages of every microstrip drive in port order. A power is quadratic in
    the field, so the fields are summed first. ``losses(voltages)`` gives the
    loss of each lumped or wire port.
    """
    from rfx.measurement.sparam_assembly import _combined_flux, _msl_drive_runs
    plane, loss = plane_msl.copy(), {}
    for line, run in enumerate(_msl_drive_runs(drive_plan)):
        for p, pieces in enumerate(flux_names_msl):
            plane[run, p] = sum(_combined_flux([fields[name] for fields in flux_runs], weights[:, line])
                                for name in pieces)
        loss[run] = losses([sum(w[:, None] * v for w, v in zip(weights[:, line], port, strict=True))
                            for port in zip(*edge_runs, strict=True)])
    return plane, loss


def _score_mixed_record(
    _witness_base, _witness_total, freqs_arr, grid, is_tracer,
    raw, run_idx, self, settling_db_runs, settling_details, variant,
):
    _ts = raw.get("time_series")
    if _ts is not None and not is_tracer(_ts):
        _ts_np = np.asarray(
            _ts[:, _witness_base:_witness_base + _witness_total],
        )
        if (_ts_np.shape[0] >= 10
                and _ts_np.shape[1] == _witness_total):
            from rfx.measurement.record_end import injection_end
            from rfx.sources.waveguide_port import settling_db_from_named_records
            _source_end = injection_end(
                _ts_np.shape[0], raw["dt"],
                records=variant._probes[_witness_base:_witness_base + _witness_total],
                grid=grid, sim=variant)
            from rfx.measurement.port_time import recorded_values
            _records = raw.get("sparam_time_records") or ()
            _lines = [record for record in _records if record.kind == "msl"]
            _ports = [record for record in _records if record.kind != "msl"]
            _channels = [(f"msl{p}/V_I", np.asarray(recorded_values(record.samples), dtype=np.complex128))
                         for p, record in enumerate(_lines)]
            _channels.extend((f"{record.id}/{channel}", recorded_values(record[channel]))
                             for record in _ports for channel in record.channels)
            _channels.extend((f"probe{i}", _ts_np[:, i])
                             for i in range(_ts_np.shape[1]))
            from rfx.sparams._settling_groups import msl_column_groups, port_column_groups
            _groups, _labels = msl_column_groups(_channels)
            _port_groups, _ = port_column_groups(_ports)
            for record in _ports:
                _groups.update((f"{record.id}/{channel}", key)
                               for channel, key in zip(record.channels, _port_groups[record.id]))
            _groups.update((f"probe{i}", "ez") for i in range(_ts_np.shape[1]))
            settling_db_runs[run_idx], settling_details[run_idx] = settling_db_from_named_records(
                _channels, source_end_index=_source_end, dt=raw["dt"],
                freqs=freqs_arr, freq_max=self._freq_max, return_detail=True,
                scale_groups=_groups, _channel_labels=_labels,
                echo_bound=raw['settling_echo_bound'])

    return settling_db_runs, settling_details


def _fit_mixed_impedance(
    beta0_per_port, entries, i_msl, jax, jnp, n_freqs_used,
    n_lw, n_msl, probe_xs, v_lad, z0_hj_per_port,
):
    from rfx.probes.msl_wave_decomp import extract_msl_nprobe
    z0_msl_fit = np.full((n_msl, n_freqs_used), np.nan)
    beta_railed_msl = np.zeros((n_msl, n_freqs_used), dtype=bool)
    fit_span_phase = np.full((n_msl, n_freqs_used), np.nan)
    fit_amplification = np.full_like(fit_span_phase, np.nan)
    for d in range(n_msl):
        run_d = n_lw + d
        n_p = len(probe_xs[d])
        res_fit = extract_msl_nprobe(
            jnp.asarray(v_lad[run_d, d, :n_p, :].T),
            jnp.asarray(np.asarray(probe_xs[d], dtype=float)),
            jnp.asarray(i_msl[run_d, d, :]),
            jnp.asarray(beta0_per_port[d]),
            z0_hj=z0_hj_per_port[d],
        )
        z0_msl_fit[d, :] = np.abs(np.asarray(
            jax.lax.stop_gradient(res_fit["z0"])
        ).astype(np.complex128))
        beta_railed_msl[d, :] = np.asarray(
            jax.lax.stop_gradient(res_fit["beta_railed"])
        ).astype(bool)
        fit_span_phase[d, :] = np.asarray(
            jax.lax.stop_gradient(res_fit["fit_span_phase"]))
        fit_amplification[d, :] = np.asarray(
            jax.lax.stop_gradient(res_fit["fit_amplification"]))

        _dev = float(np.max(
            np.abs(z0_msl_fit[d, :] - z0_hj_per_port[d])
            / z0_hj_per_port[d]
        ))
        if _dev > 0.10:
            import warnings as _wz
            _wz.warn(
                f"compute_mixed_s_matrix: the N-probe |Zc| fit for "
                f"MSL port {entries[d].name!r} deviates up to "
                f"{_dev * 100:.1f}% from analytic Hammerstad-Jensen "
                f"{z0_hj_per_port[d]:.2f} ohm. The MSL diagonal "
                "uses the analytic anchor; this fitted value is "
                "not used in S. That does not certify the shared "
                "V/I inputs. Check settling_db, the relative "
                "low-signal mask, probe_clearance and observation-"
                "plane sensitivity before interpreting S.", AccuracyWarning,
                stacklevel=3,
            )
    return z0_msl_fit, beta_railed_msl, fit_span_phase, fit_amplification


def _shift_mixed_planes(
    S, _complex_dtype, entries, eps_r_ref_per_port, freqs_arr, grid, msl_ports,
    n_lw, n_msl, probe_xs, s_wave_full,
):
    """MSL entries of the input S-matrices are referenced to probe 0."""
    from rfx.measurement.msl_planes import (
        resolve_msl_planes as _resolve_msl_planes,
        apply_feed_plane_shift as _apply_feed_plane_shift,
        full_port_shift as _full_port_shift,
    )
    _msl_plane = _resolve_msl_planes(
        grid, msl_ports,
        [int(pe.n_probe_offset) for pe in entries],
        [xs[0] for xs in probe_xs],
        [float(pe.width) for pe in entries],
        [float(pe.height) for pe in entries],
        eps_r_ref_per_port, freqs_arr,
    )
    plane_offsets_all, shift_beta_all = _full_port_shift(
        n_lw + n_msl, range(n_lw, n_lw + n_msl), _msl_plane,
    )
    S = _apply_feed_plane_shift(
        S, plane_offsets_all, shift_beta_all,
    ).astype(_complex_dtype)
    if s_wave_full is not None:
        s_wave_full = np.asarray(_apply_feed_plane_shift(
            s_wave_full, plane_offsets_all, shift_beta_all,
        ))
    return S, s_wave_full, plane_offsets_all, shift_beta_all
