"""Non-uniform grid run path extracted from Simulation."""

from __future__ import annotations

from rfx.model.terminal_readback import refuse_terminal_source_preparation

from rfx._internal._precision import resolve_coefficient_dtype
from rfx._warning_origin import user_stacklevel

from rfx.errors import ConfigurationWarning, RfxRefusal
from rfx.model.graded_admission import host_cells

from rfx._internal._grid_metric import DECLARED_SPAN_TOL_M, field_index
from rfx.measurement.plane_records import time_recorded_dft_selection, named_plane_records

import warnings

import jax
import numpy as np
import jax.numpy as jnp

from rfx.grid import C0
from rfx.core.jax_utils import is_tracer
from rfx.core.yee import MaterialArrays, electric_cells
from rfx.stepping.graded_precision import field_grid, field_poles, init_graded_dispersion
from rfx.model.overrides import apply_material_overrides
from rfx.model.waveguide_modes import _node_span_to_cell_span
from rfx.sources.port_drive import port_drive_waveform
from rfx.nonuniform import (
    NonUniformGrid,
    make_nonuniform_grid,
    run_nonuniform,
    run_nonuniform_until_decay,
    make_current_source,
)
from rfx.model.graded_grid import interior_cells


INTERFACE_EPS_RULES = ("sampled", "dual_average")


def _validate_interface_eps_nu(sim, *, subpixel_smoothing=False, eps_override=None):
    """Refuse combinations that cannot consume the component eps rule."""
    if getattr(sim, "_interface_eps", "sampled") == "sampled":
        return
    from rfx.core.jax_utils import is_tracer

    if subpixel_smoothing or eps_override is not None:
        raise ValueError("interface_eps='dual_average' cannot combine with subpixel_smoothing or eps_override")
    if sim._thin_conductors or sim._lumped_rlc:
        raise ValueError("interface_eps='dual_average' cannot combine with thin conductors or lumped RLC")
    if any(is_tracer(getattr(sim, name, None))
           for name in ("_dx_profile", "_dy_profile", "_dz_profile")):
        raise RfxRefusal("interface_eps='dual_average' requires concrete profiles, not traced profiles")


def assemble_interface_eps_nu(sim, grid, materials, *, pec_mask, high_wall: tuple[bool, bool, bool]):
    """Production cell eps averaged over the four cells sharing each E edge.

    ``pec_mask`` is the production cell set used to realize PEC edge masks.

    Tangential weights are dual-face areas, with PEC cells excluded. Along
    its own axis the edge stays in its own cell (no node-aligned interface
    cuts that edge). End nodes are one-sided. All-PEC edges retain sampled
    eps as a finite fallback; the existing PEC mask enforces their fields.
    Scalar materials, conductivity and source normalization are untouched.
    """
    _validate_interface_eps_nu(sim)
    if any(d is None for d in (grid.dx_arr_f64, grid.dy_arr_f64, grid.dz_f64)):
        raise ValueError("interface_eps='dual_average' requires the exact float64 grid spine")
    widths = tuple(host_cells(grid, axis) for axis in "xyz")
    eps = np.asarray(electric_cells(materials, "eps_r"), dtype=np.float64)
    volume_eps = eps
    live = np.ones(grid.shape, dtype=np.float64) if pec_mask is None else (~np.asarray(pec_mask)).astype(np.float64)
    if any(not grid.is_constant(a) for a in range(3)):
        from rfx.model.volume_medium import geometric_interface_components
        return tuple(jnp.asarray(e, dtype=materials.eps_r.dtype) for e in
                     geometric_interface_components(eps, live, volume_eps, widths, high_wall=high_wall))
    from rfx.core.yee import _material_wall_view
    eps = _material_wall_view(eps, high_wall, array_module=np)
    live = _material_wall_view(live, high_wall, array_module=np)
    components = []
    for c in range(3):
        num, den = eps * live, live
        for a in range(3):
            if a == c:
                continue
            shape = [1, 1, 1]
            shape[a] = grid.shape[a]
            d = np.asarray(widths[a]).reshape(shape)
            d = _material_wall_view(d, high_wall, array_module=np)
            num, den = num * d, den * d
            lower = np.maximum(np.arange(grid.shape[a]) - 1, 0)
            num = num + np.take(num, lower, axis=a)
            den = den + np.take(den, lower, axis=a)
        out = volume_eps.copy()
        np.divide(num, den, out=out, where=den > 0)
        components.append(jnp.asarray(out, dtype=materials.eps_r.dtype))
    return tuple(components)


def build_nonuniform_grid(
    freq_max: float,
    domain: tuple,
    dx: float | None,
    cpml_layers: int,
    dz_profile: np.ndarray,
    *,
    dtype,
    dx_profile: np.ndarray | None = None,
    dy_profile: np.ndarray | None = None,
    pec_faces: set[str] | None = None,
    pmc_faces: set[str] | None = None,
    cpml_axes: str = "xyz",
    face_layers: dict[str, int] | None = None,
    dt: float | None = None,
    dt_min_cell: float | None = None,
    dt_caller: str | None = None,
    nominal_profiles: dict | None = None,
    periodic_axes: str = "",
    automatic: bool | None = None,
    boundary_depths: tuple | None = None,
    snap: str = "strict",
    wrapped_axes: str = "",
) -> NonUniformGrid:
    """Build a NonUniformGrid from per-axis profiles.

    ``dx_profile`` / ``dy_profile`` are optional; when omitted the
    corresponding axis is uniform with spacing ``dx`` across
    ``domain``. ``pec_faces`` / ``pmc_faces`` force per-face pad=0 on
    the listed faces.
    ``dt`` / ``dt_min_cell`` pin a concrete time step across a mesh
    deformation family — see :func:`rfx.nonuniform.make_nonuniform_grid`.
    ``nominal_profiles`` is handed to it unchanged.

    Concrete mesh declarations retain concrete coordinates inside an outer JIT transform.
    """
    automatic = dx is None if automatic is None else automatic
    if dx is None:
        dx = C0 / freq_max / 20.0
    from rfx.grid import _periodic_resolution, cells_spanning, axis_kinds, realized_cells
    from rfx.model.realization_reference import float_extents, retain_declared_domain
    from rfx.boundaries.depths import resolve_face_depths
    depths = boundary_depths if boundary_depths is not None else resolve_face_depths(
        budget=cpml_layers, absorbing_axes=cpml_axes, pec_faces=pec_faces or (),
        pmc_faces=pmc_faces or (), periodic_axes=periodic_axes, face_layers=face_layers)
    kinds = axis_kinds(depths)
    profiles = dict(zip("xyz", (dx_profile, dy_profile, dz_profile)))
    periodic_axes = "".join(a for a in periodic_axes if not is_tracer(profiles[a]))
    implicit = "".join(a for a in periodic_axes if profiles[a] is None)
    dx = _periodic_resolution(
        domain, implicit, dx, automatic=automatic,
        wall_axes="".join(a for a in "xyz" if kinds[a] == "wall" and profiles[a] is None))
    for axis in periodic_axes:
        profile = profiles[axis]
        if profile is not None:
            length, cells = domain["xyz".index(axis)], np.asarray(profile, dtype=np.float64)
            if np.all(cells == cells[0]):
                _periodic_resolution(domain, axis, float(cells[0]), automatic=False)
                realized, spans = len(cells) * float(cells[0]), len(cells) == cells_spanning(length, float(cells[0]))
            else:
                realized, precision = float(np.sum(cells)), np.finfo(np.result_type(np.asarray(profile), np.float32))
                spans = abs(realized - length) <= max(DECLARED_SPAN_TOL_M, 4 * float(precision.eps) * realized)
                if spans and abs(realized - length) > DECLARED_SPAN_TOL_M:
                    domain = retain_declared_domain(
                        tuple(realized if a == axis else x for a, x in zip("xyz", domain)),
                        getattr(domain, "declared", domain))
            if not spans:
                raise ValueError(
                    f"periodic axis {axis!r}: declared period {length:.12g} m differs "
                    f"from realized period {realized:.12g} m")
    snap = snap if dz_profile is not None else "declared"
    if dz_profile is None:
        nz_phys = realized_cells(domain[2], dx, kinds["z"])
        dz_profile = np.full(nz_phys, float(dx))
    domain_xy = (domain[0], domain[1])
    from contextlib import nullcontext
    traced = any(is_tracer(value) for value in (
        dx, dx_profile, dy_profile, dz_profile))
    with nullcontext() if traced else jax.ensure_compile_time_eval():
        return make_nonuniform_grid(
            domain_xy, dz_profile, dx, cpml_layers, dtype=dtype,
            dx_profile=dx_profile, dy_profile=dy_profile,
            pec_faces=pec_faces, pmc_faces=pmc_faces, cpml_axes=cpml_axes,
            face_layers=face_layers, boundary_depths=depths,
            dt=dt, dt_min_cell=dt_min_cell, dt_caller=dt_caller,
            nominal_profiles=nominal_profiles, periodic_axes=periodic_axes, domain=float_extents(domain),
            snap=snap, wrapped_axes=wrapped_axes,
        )._replace(freq_max=freq_max)


def assemble_materials_nu(
    sim,
    grid: NonUniformGrid,
    sheet_specs: list | None = None,
    pec_sheets: list | None = None,
    pec_wires: list | None = None,
    geometry_masks: list | None = None,
    assembly_entries: list | None = None,
    *, n_devices: int = 1,
) -> tuple[MaterialArrays, object, object, jnp.ndarray | None]:
    """Assemble cells; preserve the four-item profiled-grid return contract."""
    from rfx.model.materials import assemble_cells
    return assemble_cells(
        sim, grid, sheet_specs=sheet_specs, pec_sheets=pec_sheets,
        pec_wires=pec_wires, geometry_masks=geometry_masks,
        assembly_entries=assembly_entries, n_devices=n_devices,
    )[:4]


def pos_to_nu_index(grid: NonUniformGrid, pos) -> tuple[int, int, int]:
    """Convert physical (x, y, z) to non-uniform grid indices.

    Delegates to ``rfx.nonuniform.position_to_index`` so the cumulative
    lookup works on non-uniform xy as well.
    """
    from rfx.nonuniform import position_to_index
    return position_to_index(grid, pos)


def _nu_flux_tangential_bounds(d_arr, pad_lo: int, pad_hi: int,
                               center, size, *, periodic=False) -> tuple[int, int]:
    """Resolve a finite graded-axis CELL window inside the physical interior.

    Uses nearest cumulative edges, with the lower edge at a tie. Every
    requested endpoint outside the interior emits a clamp warning, including
    sub-cell overflow. Ordinary interior snapping remains a geometry result.
    """
    from rfx.probes.flux_region import resolve_flux_axis

    interior = interior_cells(np.asarray(d_arr, dtype=float), pad_lo, pad_hi, periodic=periodic)
    edges = np.insert(np.cumsum(interior), 0, 0.0)
    result = resolve_flux_axis(edges, pad_lo, center, size)
    if result["clamped_low"] or result["clamped_high"]:
        warnings.warn(
            f"flux monitor center={center!r} size={size!r}: CLAMPED to interior "
            f"[0, {float(edges[-1]):.12g}] m; requested bounds "
            f"{result['requested_bounds_m']} m, realized bounds "
            f"{result['realized_bounds_m']} m. The monitor integrates the realized extent.",
            ConfigurationWarning, stacklevel=2,
        )
    return result["cell_slice"]


def _range_to_slice_nu(grid, axis, value_range):
    """Runner node aperture and physical span, shared with the geometry record.

    Aperture coordinates start at the first interior face."""
    n_axis = grid.shape["xyz".index(axis)]
    pad_lo = getattr(grid, f"pad_{axis}_lo")
    pad_hi = getattr(grid, f"pad_{axis}_hi")
    d_np = host_cells(grid, axis, store=True)
    interior = interior_cells(d_np, pad_lo, pad_hi, periodic=axis in grid.periodic_axes)
    edges = np.insert(np.cumsum(interior), 0, 0.0)
    if value_range is None:
        return (pad_lo, n_axis - pad_hi), float(edges[-1])
    lo, hi = value_range
    from rfx.model.graded_grid import _axis_position_to_index
    lo_local = _axis_position_to_index(grid, axis, lo) - pad_lo
    hi_local = _axis_position_to_index(grid, axis, hi) - pad_lo
    if hi_local <= lo_local:
        raise ValueError(
            f"range {value_range!r} does not resolve to a valid aperture on the NU grid"
        )
    lo_idx = lo_local + pad_lo
    hi_idx = hi_local + pad_lo + 1
    actual_span = float(edges[hi_local] - edges[lo_local])
    if actual_span <= 0.0:
        raise ValueError(
            f"range {value_range!r} resolves to invalid aperture span {actual_span}"
        )
    return (lo_idx, hi_idx), actual_span


@jax.ensure_compile_time_eval()
def _build_waveguide_port_config_nu(sim, entry, grid: NonUniformGrid,
                                     freqs: jnp.ndarray, n_steps: int, *, field_dtype=None):
    """NU-aware waveguide port config builder.

    Mirrors the uniform-path ``Simulation._build_waveguide_port_config``
    but resolves indices and per-axis aperture spans against the
    NonUniformGrid (cumulative-sum cell edges).

    Transverse mode slices count cells between the aperture's endpoint nodes.
    """
    from rfx.sources.waveguide_port import (
        WaveguidePort,
        init_waveguide_port,
        init_multimode_waveguide_port,
    )

    if field_dtype is None:
        field_dtype = jnp.float64 if sim._precision == "float64" else jnp.float32
    if field_dtype == jnp.float64:
        freqs = jnp.asarray(freqs, dtype=jnp.float64)
    normal_axis = entry.direction[1]
    axis_idx = {"x": 0, "y": 1, "z": 2}[normal_axis]
    pos_vec = [0.0, 0.0, 0.0]
    pos_vec[axis_idx] = entry.x_position
    x_index = pos_to_nu_index(grid, tuple(pos_vec))[axis_idx]

    if normal_axis == "x":
        u_slice, a_span = _range_to_slice_nu(grid, "y", entry.y_range)
        v_slice, b_span = _range_to_slice_nu(grid, "z", entry.z_range)
    elif normal_axis == "y":
        u_slice, a_span = _range_to_slice_nu(grid, "x", entry.x_range)
        v_slice, b_span = _range_to_slice_nu(grid, "z", entry.z_range)
    else:
        u_slice, a_span = _range_to_slice_nu(grid, "x", entry.x_range)
        v_slice, b_span = _range_to_slice_nu(grid, "y", entry.y_range)

    u_slice, v_slice = _node_span_to_cell_span(u_slice), _node_span_to_cell_span(v_slice)

    if normal_axis == "x":
        d_axis_np = host_cells(grid, "x", store=True)
    elif normal_axis == "y":
        d_axis_np = host_cells(grid, "y", store=True)
    else:
        d_axis_np = host_cells(grid, "z", store=True)
    _pad_lo_axis = getattr(grid, f"pad_{normal_axis}_lo")
    _pad_hi_axis = getattr(grid, f"pad_{normal_axis}_hi")
    _interior = interior_cells(d_axis_np, _pad_lo_axis, _pad_hi_axis, periodic=normal_axis in grid.periodic_axes)
    _edges_axis = np.insert(np.cumsum(_interior), 0, 0.0)
    _local_axis = max(0, min(x_index - _pad_lo_axis, len(_edges_axis) - 1))
    snapped_source_plane = float(_edges_axis[_local_axis])

    port = WaveguidePort(
        x_index=x_index,
        y_slice=None,
        z_slice=None,
        a=a_span,
        b=b_span,
        mode=entry.mode,
        mode_type=entry.mode_type,
        direction=entry.direction,
        x_position=snapped_source_plane,
        normal_axis=normal_axis,
        u_slice=u_slice,
        v_slice=v_slice,
        incident_table_tol=entry.incident_table_tol,
    )
    from rfx.model.waveguide_planes import with_h_weights, with_segment_declaration
    if entry.n_modes > 1:
        return with_h_weights(with_segment_declaration(init_multimode_waveguide_port(
            port, grid, freqs,
            n_modes=entry.n_modes,
            f0=sim._resolve_waveguide_f0(entry, freqs),
            bandwidth=entry.bandwidth,
            amplitude=entry.amplitude,
            probe_offset=entry.probe_offset,
            ref_offset=entry.ref_offset,
            dft_total_steps=n_steps,
            dt=float(grid.dt),
            waveform=entry.waveform,
            mode_profile=entry.mode_profile, field_dtype=field_dtype,
        ), entry), d_axis_np)
    return with_h_weights(with_segment_declaration(init_waveguide_port(
        port, grid, freqs,
        f0=sim._resolve_waveguide_f0(entry, freqs),
        bandwidth=entry.bandwidth,
        amplitude=entry.amplitude,
        probe_offset=entry.probe_offset,
        ref_offset=entry.ref_offset,
        dft_total_steps=n_steps,
        dt=float(grid.dt),
        waveform=entry.waveform,
        mode_profile=entry.mode_profile, field_dtype=field_dtype,
    ), entry), d_axis_np)


def _port_drive_source(grid, cell, component, excitation, n_steps, *, materials,
                      sigma_port, unit_field, dtype):
    """NU tuple source, built from the final realized materials."""
    waveform = port_drive_waveform(
        grid, cell, component, excitation, n_steps, materials,
        sigma_port=sigma_port, unit_field=unit_field, dtype=dtype)
    return (*cell, component, waveform)


def _setup_msl_ports_nu(sim, grid, materials, materials_drive, sources,
                        n_steps, pec_edge_masks, *, geometry_edge_masks=None,
                        sheet_specs=(), drawn_eps_r=None, conductors=None, source_grid=None, occupancy=None):
    """Defer mode sheets without a load. Stamp both material views for the other feeds.

    The substrate ``eps_r`` of the launch fixture -- the static-Laplace mode
    shape, when the port does not state ``eps_r_sub`` -- is read at the
    feed's centre cell from ``drawn_eps_r``, the permittivity as drawn,
    whenever an override is in force, and from ``materials_drive`` (which is
    then the drawn one) otherwise. The fixture is a static shape: under an
    override the uniform ``forward()`` reads it from the registered
    materials too, so a finite difference through the override and
    ``jax.grad`` differentiate one function, and a traced override never
    reaches the host-side Laplace solve. Only the Cb each feed cell is
    driven through follows the override.

    The Ez point-sources are appended to ``sources`` (they ride the generic
    NU point-source scan injection). The per-probe DFT planes are registered
    separately by ``compute_msl_s_matrix`` via ``add_dft_plane_probe`` and
    flow through the existing NU ``dft_plane_probes`` accumulation. Returns
    the (possibly σ-updated) ``materials`` and the port-cleared realized PEC
    edge masks.
    """
    from rfx.sources.msl_port import (
        _msl_yz_cells,
        msl_normal_component as _msl_normal_component,
        compute_msl_mode_profile,
        make_msl_port_sources,
        msl_cell,
        msl_cross_section_span,
        msl_port_from_entry,
        setup_msl_port,
    )
    from rfx.model.conductors import kernel_conductors, clear_conductor_edges
    return_object = conductors is not None
    if conductors is None:
        from dataclasses import replace
        conductors = replace(kernel_conductors(sim, grid, materials, None,
            periodic=grid.step_periodic, sheet_specs=sheet_specs), pec_edges=pec_edge_masks)
    from rfx.model.line_port_mesh import line_port_layout_grid
    source_grid = grid if source_grid is None else source_grid
    grid = line_port_layout_grid(sim, grid, feature="MSL")
    original_edges = pec_edge_masks if geometry_edge_masks is None else geometry_edge_masks
    for _msl_port_index, pe in enumerate(sim._msl_ports):
        mp = msl_port_from_entry(pe)
        port_mode = getattr(pe, "mode", "laplace")
        if port_mode not in ("laplace", "uniform", "eigenmode"):
            raise ValueError(f"Unsupported non-uniform MSL port mode: {port_mode!r}")
        from rfx.sources.msl_port import validate_msl_port_geometry
        validate_msl_port_geometry(
            grid, mp, pec_edge_masks=original_edges, conductors=conductors,
            pec_faces=sim._boundary_spec.pec_faces(), name=pe.name,
            periodic=grid.step_periodic)
        if port_mode == "eigenmode":
            from rfx.sources.msl_mode_launch import defer_launch
            defer_launch(sources, sim, conductors, pe, n_steps, occupancy=occupancy)
            continue
        mode_profile = None
        if port_mode == "laplace":
            span = msl_cross_section_span(grid, mp)
            k_mid = (span["n_lo"] + span["n_hi"]) // 2
            eps_cell = msl_cell(
                pe.direction, span["i_board"], span["w_substrate"], k_mid
            )
            if pe.eps_r_sub is not None:
                eps_r_sub = float(pe.eps_r_sub)
            else:
                _fixture_eps = (materials_drive.eps_r if drawn_eps_r is None
                                else drawn_eps_r)
                from rfx.model.msl_mesh import msl_fixture_permittivity
                eps_r_sub = msl_fixture_permittivity(sim, _fixture_eps, eps_cell, pe)
            mode_profile = compute_msl_mode_profile(grid, mp, eps_r_sub)

        materials = setup_msl_port(grid, mp, materials, mode_profile=mode_profile)
        materials_drive = setup_msl_port(
            grid, mp, materials_drive, mode_profile=mode_profile)
        if pe.excite and pe.waveform is not None:
            sources.defer(make_msl_port_sources,
                source_grid, mp, n_steps=n_steps, mode_profile=mode_profile, dtype=resolve_coefficient_dtype(sim._precision),
            )
        conductors = clear_conductor_edges(
            conductors, list(_msl_yz_cells(grid, mp)),
            component=_msl_normal_component(mp),
            entity_id=f"msl_port[{_msl_port_index}]", port_kind="microstrip",
            released_edges=list(_msl_yz_cells(grid, mp)))
        pec_edge_masks = conductors.pec_edges
    return materials, conductors if return_object else pec_edge_masks


def run_nonuniform_path(sim, *, diagnostics=(), n_steps, compute_s_params=None, s_param_freqs=None,
                        preflight=None, conductors=None, snapshot=None,
                        eps_override=None, sigma_override=None, mu_r_override=None,
                        pec_mask_override=None, pec_occupancy_override=None,
                        rlc_values_override=None,
                        pinned_sheet_layout=None,
                        checkpoint=False,
                        emit_time_series=True, checkpoint_every=None,
                        n_warmup=0,
                        report_every=None, report_label="",
                        subpixel_smoothing: bool = False,
                        attach_waveguide_flux: bool = False,
                        waveguide_reference_only: bool = False,
                        strip_sheet_impedance: bool = False,
                        until_decay: float | None = None,
                        decay_check_interval: int = 50,
                        decay_min_steps: int = 100,
                        decay_max_steps: int = 50_000,
                        decay_energy_consecutive: int = 2,
                        radiated_flux_box: tuple | None = None,
                        flux_env_checks: int = 4,
                        design_box=None,
                        lane: str = "run_nonuniform",
                        stop_fn=None,
                        stop_interval: int = 250,
                        conformal_pec=None,
                        _drive_scan: bool = False, _matrix_main: bool = False):
    """Run simulation on non-uniform grid with graded dz.

    Parameters
    ----------
    sim : Simulation
        The Simulation instance (read-only access to its fields).
    n_steps : int
        Number of timesteps.
    until_decay : float or None
        When not None, run via :func:`run_nonuniform_until_decay`
        (NU interior-energy stop): every
        step-count-sized build (source tables, waveguide port record
        buffers, DFT planes, flux monitors) is sized with
        ``decay_max_steps`` instead of ``n_steps``, and the scan is
        replaced by the chunked host loop that stops when the
        dV-weighted interior energy has decayed to this fraction of
        peak. The routing layer only sends this on absorbing
        (cpml) boundaries. ``checkpoint`` (the jax.checkpoint grad
        tape flag) is accepted-and-ignored on the decay path — it is a
        forward-only host loop (mirrors the uniform run_until_decay);
        ``checkpoint_every`` / ``n_warmup`` raise NotImplementedError
        below. Flux monitors must use the rectangular DFT window (the
        NU default) — a streaming windowed DFT needs the true total
        step count in advance, which a decay-terminated run does not
        have, so non-rect windows raise ValueError instead of silently
        mis-windowing.
    decay_check_interval, decay_min_steps, decay_max_steps,
    decay_energy_consecutive :
        Threaded to :func:`run_nonuniform_until_decay` (same semantics
        as ``Simulation.run``'s ``decay_*`` kwargs).
    stop_fn, stop_interval :
        ``run(..., ringdown=..., until_identified=True)``: the
        ``n_steps`` record runs as :func:`run_nonuniform_until_decay`'s
        chunked loop (chunks of ``stop_interval`` steps, energy stop off,
        the progress route's settings) and ``stop_fn(steps_done,
        peek)`` decides after each chunk whether it ends there; ``peek()``
        gives the record so far (``time_series``, ``wire_port_sparams``,
        ``freqs``, ``grid``, ``dt`` as this function reports them).
        ``None`` (default) is the unchanged path.
    compute_s_params : bool or None
    s_param_freqs : array or None
    eps_override, sigma_override, mu_r_override : jnp.ndarray or None
        When provided, replace the assembled material arrays before
        source/port setup. Used by the differentiable ``forward()``
        path to inject optimisation variables.
    rlc_values_override : dict or None
        Values of declared lumped elements, ``{index: {"R": ..., "L": ...,
        "C": ...}}``. ``materials_drive`` keeps the declared values: its one
        reader is the static launch shape of a microstrip port, which reads
        the drawn permittivity and no lumped element, as on a uniform mesh.
    pec_mask_override : jnp.ndarray or None
        Extra hard-PEC mask ORed into the geometry-derived pec_mask.
    design_box : DesignBoxSpec or None
        One static box whose E update is redone from its own
        (usually traced) permittivity, so reverse-mode AD keeps box-shaped
        arrays per timestep instead of grid-shaped ones. The graded-mesh
        counterpart of the uniform lane's ``rfx.simulation.run(design_box=)``; ``rfx.model.resolve_design_box``, called
        from
        ``_build_nu_scan``, carries the fences that need the resolved step
        context, and the ones below are this lane's own.
    lane : str
        The lane admission judges this run as: ``"run_nonuniform"`` (the
        default, also a direct call) or ``"fwd_nonuniform"`` from
        ``forward()``. A declared input the lane does not carry is refused
        before the first step (``rfx.runners._admission``).

    Returns
    -------
    Result

    Notes
    -----
    Port drives use the final loaded electric update coefficient of their own edge.
    """
    from rfx._internal._precision import resolve_field_dtype
    field_dtype = resolve_field_dtype(sim._precision) or jnp.float32
    from rfx.runners._admission import refuse_mixed_waveguide_sources
    refuse_mixed_waveguide_sources(sim)
    if sim._waveguide_ports and not waveguide_reference_only:
        from rfx.runners._admission import require_isolated_s_drive
        require_isolated_s_drive(sim)
    from rfx.preflight.waveguide import resolve_shared_waveguide_port_freqs
    wg_freqs = resolve_shared_waveguide_port_freqs(
        sim, route="graded forward()" if lane == "fwd_nonuniform" else "graded run()")
    from rfx.model.host_assembly import assembly_device, commit_like
    target_overrides = (eps_override, sigma_override, mu_r_override, pec_mask_override, pec_occupancy_override, design_box)
    if wg_freqs is not None and assembly_device() is None:
        wg_freqs = commit_like(wg_freqs, wg_freqs, target_overrides)
    from rfx.model.occupancy import refuse_graded_occupancy_model
    refuse_graded_occupancy_model(sim, pec_occupancy_override)
    from rfx.measurement.decay import refuse_radiated_flux_stop
    if getattr(sim, "_energy_windows", ()) and stop_fn is not None:
        raise ValueError("energy_windows does not support stop_fn")
    refuse_radiated_flux_stop(radiated_flux_box, until_decay, sim._boundary)

    from rfx.runners._admission import graded_run_scan, graded_lumped_default_s
    from rfx.measurement.port_s_contract import passive_record_diagnostic
    passive_diagnostic = passive_record_diagnostic(sim)
    scan = (lane == "run_nonuniform" and not _drive_scan and compute_s_params is not False
            and graded_run_scan(sim)
            and (compute_s_params is True or s_param_freqs is not None
                 or any(p.is_port and p.extent is not None for p in sim._ports)
                 or graded_lumped_default_s(sim)))
    if scan:
        from rfx.runners._admission import refuse_foreign_s_drives
        refuse_foreign_s_drives(sim)
        from rfx.measurement.monitors import default_frequency_grid
        compute_s_params = True
        s_param_freqs = (s_param_freqs if s_param_freqs is not None
                         else default_frequency_grid(sim._freq_max, 50, host=True))

    if not scan and (lane == "run_nonuniform" and compute_s_params is not False
            and any(p.is_port and (p.extent is not None or compute_s_params is True or s_param_freqs is not None) for p in sim._ports)):
        from rfx.runners._admission import refuse_plain_sources_s_matrix
        if not refuse_plain_sources_s_matrix(sim, main_record=True,
                implicit=passive_diagnostic and compute_s_params is None and s_param_freqs is None):
            compute_s_params = False

    if not scan and not _matrix_main and (compute_s_params is not False
            and any(p.impedance > 0 and (p.extent is not None or compute_s_params is True or s_param_freqs is not None) for p in sim._ports)):
        from rfx.runners._admission import require_isolated_s_drive
        if not require_isolated_s_drive(
                sim, implicit=lane == "fwd_nonuniform" and s_param_freqs is None,
                fields_only=lane == "run_nonuniform"):
            compute_s_params = False

    from rfx.sources.tfsf import _refuse_extended_tfsf, is_oblique
    _refuse_extended_tfsf(sim._tfsf, "the non-uniform runner")
    sim._require_mode_the_nonuniform_lane_solves()
    sim._require_no_refinement_on_the_nonuniform_lane()
    from rfx.api import Result

    from rfx.model.wall_loss import admit_wall_loss, build_wall_operator
    admit_wall_loss(sim, lane, smoothing=subpixel_smoothing, conformal=conformal_pec)
    _validate_interface_eps_nu(sim, subpixel_smoothing=subpixel_smoothing,
                               eps_override=eps_override)
    from rfx.runners._smoothing_admission import refuse_nonuniform_smoothing
    refuse_nonuniform_smoothing(sim, subpixel_smoothing=subpixel_smoothing,
        eps_override=eps_override, sigma_override=sigma_override,
        pec_occupancy=pec_occupancy_override)
    from rfx.snapshots import admit_graded_snapshot
    admit_graded_snapshot(snapshot, n_steps, until_decay=until_decay,
                          report_every=report_every, stop_fn=stop_fn,
                          checkpoint_every=checkpoint_every, n_warmup=n_warmup)

    if design_box is not None:
        if sim._waveguide_ports:
            raise NotImplementedError(
                "a design box does not combine with a waveguide "
                "port on the non-uniform lane: the port injects and "
                "extracts a modal field over its whole plane, built from "
                "the background permittivity before the time loop. Use "
                "eps_override.")
        if getattr(sim, "_msl_ports", None):
            raise NotImplementedError(
                "a design box does not combine with an MSL port on "
                "the non-uniform lane: the port rewrites ``materials`` "
                "across its cross-section at setup, which the design "
                "permittivity would not reach. Use eps_override.")
        if until_decay is not None:
            raise NotImplementedError(
                "a design box does not combine with until_decay on "
                "the non-uniform lane: the decay stop is a forward-only "
                "host loop, so there is no gradient tape for the box to "
                "keep small. Use a fixed n_steps run.")


    if until_decay is not None:
        if checkpoint_every is not None:
            raise NotImplementedError(
                "checkpoint_every is not supported with until_decay on the "
                "non-uniform path: the decay stop drives a chunked host "
                "loop, not a single lax.scan, so segmented remat does not "
                "apply (mirrors run_until_decay's checkpoint_segments "
                "raise on the uniform lane). Use a fixed n_steps run for "
                "checkpoint_every."
            )
        if n_warmup:
            raise NotImplementedError(
                "n_warmup is not supported with until_decay on the "
                "non-uniform path: the decay stop is a forward-only host "
                "loop, so the warmup AD-tape split does not apply."
            )
        from rfx.measurement.decay import refuse_windowed_flux
        refuse_windowed_flux(sim, "non-uniform")

    sizing_n = int(decay_max_steps) if until_decay is not None else n_steps

    grid = conductors.grid if conductors is not None else sim._build_nonuniform_grid()
    if assembly_device() is None:
        grid = commit_like(grid, grid, wg_freqs, target_overrides)
    _sheet_specs: list = []
    _pec_sheets: list | tuple = []
    _pec_wires: list | tuple = []
    _geometry_masks: list | None = [] if lane == "run_nonuniform" else None
    _assembly_entries: list | None = [] if lane == "run_nonuniform" else None
    from rfx.model.conductors import assembled_materials, solve_conductors, kernel_conductors, prepare_port_occupancy, at_kernel
    if conductors is None:
        conductors = solve_conductors(sim, grid, nonuniform=True)
    if preflight is not None:
        from rfx._diagnostic_transport import merge_diagnostics, report_diagnostics
        diagnostics = merge_diagnostics(
            diagnostics, report_diagnostics(sim._auto_preflight(conductors=conductors, **preflight))
        )
    materials, debye_spec, lorentz_spec, pec_mask = assembled_materials(
        conductors, sheet_specs=_sheet_specs, pec_sheets=_pec_sheets,
        pec_wires=_pec_wires, geometry_masks=_geometry_masks, assembly_entries=_assembly_entries)
    del _geometry_masks, _assembly_entries
    if getattr(sim, "_interface_eps", "sampled") == "dual_average" and (
            debye_spec is not None or lorentz_spec is not None):
        raise ValueError("interface_eps='dual_average' cannot combine with Debye/Lorentz materials")
    if strip_sheet_impedance:
        _sheet_specs = []

    drawn_guide = materials if sim._waveguide_ports else None
    materials_drive = materials
    _drawn_eps_r = None
    if eps_override is not None or sigma_override is not None or mu_r_override is not None:
        _drawn_eps_r = materials.eps_r
        materials = apply_material_overrides(
            materials, eps_override=eps_override, sigma_override=sigma_override, mu_r_override=mu_r_override)
        materials_drive = materials
    elif design_box is not None:
        materials = apply_material_overrides(materials, design_box=design_box)

    if pec_mask_override is not None:
        pec_mask = pec_mask_override if pec_mask is None else (pec_mask | pec_mask_override)

    _pec_sheets = tuple(_pec_sheets)
    _pec_wires = tuple(_pec_wires)
    conductors = kernel_conductors(sim, grid, materials, pec_mask,
        _pec_sheets, _pec_wires, periodic=grid.step_periodic, sheet_specs=_sheet_specs, root=conductors)
    from rfx.sources.port_drive import PortSourceQueue
    preparation = getattr(sim, "_terminal_preparation", None)
    sources = PortSourceQueue(preparation=preparation)
    mag_sources: list = []
    if sim._coaxial_ports:
        from rfx.model.coax_port import assemble_coax_port
        from rfx.model.coax_admission import refuse_design_box
        materials, conductors, pec_occupancy_override = assemble_coax_port(
            sim, grid, materials, conductors, sources, mag_sources,
            n_steps=sizing_n, occupancy=pec_occupancy_override)
        refuse_design_box(design_box, conductors)
        pec_mask = conductors.pec_cells
        materials_drive = materials
        if lane == 'run_nonuniform' and compute_s_params is not False and s_param_freqs is None:
            s_param_freqs = jnp.linspace(sim._coaxial_ports[0].freq_min or sim._freq_max / 10,
                                         sim._freq_max, 50, dtype=jnp.float32)
    pec_edge_masks = conductors.pec_edges
    _msl_geometry_edges = pec_edge_masks
    if sim._msl_ports and pec_mask_override is None:
        from rfx.model.msl_mesh import msl_geometry_edges
        _msl_geometry_edges = msl_geometry_edges(
            sim, grid, pec_edge_masks, grid.step_periodic)
    from rfx.measurement.prepared import attach_measurement
    attach_measurement(sim, conductors, n_steps=sizing_n, path=lane,
                       frequencies=(s_param_freqs if lane == 'fwd_nonuniform'
                                    or compute_s_params is None or compute_s_params
                                    or passive_diagnostic else None), staggered_area=True,
                       overrides={'eps_r': eps_override, 'sigma': sigma_override, 'mu_r': mu_r_override,
                                  'pec_mask': pec_mask_override,
                                  'pec_occupancy': pec_occupancy_override,
                                  'design_box': design_box})
    from rfx.model.conductors import (
        refuse_layout_metal_consumers, refuse_layout_port_releases,
        refuse_layout_sheet_impedance,
    )
    refuse_layout_metal_consumers(pinned_sheet_layout, sim, grid)
    refuse_layout_sheet_impedance(pinned_sheet_layout, conductors)

    if subpixel_smoothing:
        from rfx.geometry.smoothing import refuse_pmc_smoothing
        refuse_pmc_smoothing(sim, grid)

    aniso_eps = None
    if subpixel_smoothing:
        if subpixel_smoothing is not True and (debye_spec is not None or lorentz_spec is not None):
            sim._refuse_unsupported_run_kwargs(
                "non-uniform mesh with Debye/Lorentz materials",
                {"subpixel_smoothing": subpixel_smoothing},
                instead="use subpixel_smoothing=True",
                reason_overrides={"subpixel_smoothing": "only diagonal smoothing builds edge poles"})
        from rfx.geometry._smoothing_refusal import refuse_unsmoothable_dielectrics
        from rfx.geometry.smoothing import (
            smoothed_shape_pairs, warn_unextendable_shapes, warn_curved_high_contrast,
        )
        shape_eps_pairs, _unextendable = smoothed_shape_pairs(sim, grid)
        refuse_unsmoothable_dielectrics(shape_eps_pairs, sim, grid)
        from rfx.model.realization_integrals import begin
        begin(sim, grid, shapes=shape_eps_pairs, smoothing=subpixel_smoothing)
        if subpixel_smoothing != "full_tensor":
            warn_curved_high_contrast(shape_eps_pairs, sim=sim)
        warn_unextendable_shapes([u for u in _unextendable if not u.conductor])
        if shape_eps_pairs:
            from rfx.model.tensor_operands import smoothed_eps
            aniso_eps = smoothed_eps(sim, grid, materials, shape_eps_pairs, subpixel_smoothing,
                                     sigma_given=sigma_override is not None, mu_r_override=mu_r_override)

    from rfx.model.smoothed_poles import edge_specs
    debye_spec, lorentz_spec = edge_specs(subpixel_smoothing, aniso_eps, debye_spec, lorentz_spec)
    if getattr(sim, "_interface_eps", "sampled") == "dual_average":
        from rfx.geometry.rasterize_grid import unpadded_high_walls
        aniso_eps = assemble_interface_eps_nu(sim, grid, materials, pec_mask=pec_mask, high_wall=unpadded_high_walls(grid))

    rlc_values = rlc_values_override or {}
    if sim._lumped_rlc:
        from rfx.lumped import setup_rlc_materials
        for _terminal_rlc_index, spec in enumerate(sim._lumped_rlc):
            values = rlc_values.get(_terminal_rlc_index, {})
            materials = setup_rlc_materials(grid, spec, materials,
                r_val=values.get("R"), c_val=values.get("C"),
                **({"_terminal_preparation": preparation, "_terminal_owner": f"lumped_rlc[{_terminal_rlc_index}]"}
                   if preparation is not None else {}))
            materials_drive = setup_rlc_materials(grid, spec, materials_drive)

    source_grid = grid._replace(dt=field_grid(grid, field_dtype).dt)
    probes = []
    from rfx.model.graded_ports import assemble_graded_ports
    from rfx.runners._admission import graded_lumped_default_s
    ports = assemble_graded_ports(
        sim, grid, materials, materials_drive, conductors,
        pec_edge_masks=pec_edge_masks, sizing_n=sizing_n, lane=lane,
        s_param_freqs=s_param_freqs, n_warmup=n_warmup,
        compute_s_params=(True if lane == "run_nonuniform" and compute_s_params is None
                          and s_param_freqs is None and graded_lumped_default_s(sim)
                          else compute_s_params))
    materials, materials_drive, conductors = (
        ports.materials, ports.materials_drive, ports.conductors)
    pec_edge_masks = conductors.pec_edges
    wire_port_specs = ports.port_specs
    if scan or _matrix_main:
        for spec in wire_port_specs:
            spec['record_s'] = False
    drives_by_port: dict[int, list] = {}
    for port_index, drive in ports.drives:
        drives_by_port.setdefault(port_index, []).append(drive)
    for port_index, pe in enumerate(sim._ports):
        if pe.is_soft_source:
            idx = (pos_to_nu_index(grid, pe.position) if getattr(pe, "extent", None) is not None
                   else field_index(grid, pe.position, pe.component))
            sources.defer(make_current_source,
                          source_grid, idx, pe.component, pe.waveform, sizing_n,
                          amplitude_kind=pe.amplitude_kind, dtype=resolve_coefficient_dtype(sim._precision))
        for cell, component, waveform, sigma_port, unit_field in drives_by_port.get(port_index, ()):
            sources.defer(_port_drive_source,
                          source_grid, cell, component, waveform, sizing_n,
                          sigma_port=sigma_port, unit_field=unit_field, dtype=resolve_coefficient_dtype(sim._precision))

    from rfx.measurement.identification import read_ringdown_probes
    for pe in (*sim._probes, *read_ringdown_probes(sim._probes, "runners/nonuniform.py")):
        idx = (pos_to_nu_index(grid, pe.position) if getattr(pe, "extent", None) is not None
               else field_index(grid, pe.position, pe.component))
        probes.append((*idx, pe.component))

    from rfx.measurement.setup import build_planes
    dft_plane_probes = build_planes(sim, grid, sizing_n, compile_time_bins=False)

    flux_monitor_objs = build_flux_monitor_cfgs_nu(sim, grid, sizing_n)
    if flux_monitor_objs and assembly_device() is None:
        flux_monitor_objs = commit_like(
            flux_monitor_objs, flux_monitor_objs, target_overrides)

    sp_freqs = s_param_freqs if sim._coaxial_ports and compute_s_params is not False else None
    if any(not p.get("record_only", False) for p in wire_port_specs) and (
        s_param_freqs is not None if lane == "fwd_nonuniform"
        else compute_s_params is None or compute_s_params or passive_diagnostic
    ):
        sp_freqs = s_param_freqs
        if sp_freqs is None:
            from rfx.measurement.monitors import default_frequency_grid
            sp_freqs = default_frequency_grid(sim._freq_max, 50, host=True)

    waveguide_port_cfgs = []
    if sim._waveguide_ports:
        for pe in sim._waveguide_ports:
            refuse_terminal_source_preparation(sim, "waveguide source preparation")
            waveguide_port_cfgs.append(
                _build_waveguide_port_config_nu(
                    sim, pe, grid, wg_freqs, sizing_n, field_dtype=field_dtype,
                )
            )
        from rfx.model.waveguide_medium import declare_port_media
        waveguide_port_cfgs = declare_port_media(sim, grid, waveguide_port_cfgs, materials, drawn_guide)
        if attach_waveguide_flux:
            from rfx.model.waveguide_planes import for_s_matrix
            waveguide_port_cfgs = for_s_matrix(waveguide_port_cfgs)

    if getattr(sim, "_msl_ports", None):
        materials, conductors = _setup_msl_ports_nu(
            sim, grid, materials, materials_drive, sources, sizing_n,
            pec_edge_masks, source_grid=source_grid,
            geometry_edge_masks=_msl_geometry_edges, sheet_specs=_sheet_specs,
            drawn_eps_r=_drawn_eps_r, conductors=conductors, occupancy=pec_occupancy_override,
        )
        pec_edge_masks = conductors.pec_edges

    from rfx.model.materials import with_components
    materials = with_components(materials, grid, periodic=grid.step_periodic,
        debye_spec=debye_spec, lorentz_spec=lorentz_spec, field_dtype=field_dtype)
    materials = field_poles(materials, source_grid, debye_spec, lorentz_spec, field_dtype)
    from rfx.model.tensor_operands import attach_run_tensor, finish_tensor_operands
    aniso_eps = finish_tensor_operands(materials, aniso_eps, None)
    materials = attach_run_tensor(materials, aniso_eps)
    sheet_ctx = conductors.sheet_context(pec_edge_masks)
    if sheet_ctx is not None:
        if aniso_eps is not None:
            raise ValueError(
                "surface-impedance (surface_impedance_f0) sheets combined "
                "with subpixel_smoothing / anisotropic permittivity are "
                "not supported: the sheet operator assumes the "
                "isotropic E update at its edges. Disable "
                "subpixel_smoothing or drop the f0 sheet.")
    sheet_ctx = build_wall_operator(sim, conductors, sheet_ctx, lane=lane)
    from rfx.model.materials import with_sheet_law
    drive_view = with_sheet_law(materials, sheet_ctx)
    sources = sources.resolve(drive_view, shared=True)

    rlc_metas: tuple = ()
    rlc_states_init: tuple = ()
    if sim._lumped_rlc:
        from rfx.lumped import (build_rlc_meta, init_rlc_state,
                                refuse_stacked_solved_elements, rlc_carry_dtype)
        rlc_metas = tuple(
            build_rlc_meta(grid, spec, drive_view, **{
                f"{key.lower()}_val": rlc_values.get(index, {}).get(key) for key in "RLC"})
            for index, spec in enumerate(sim._lumped_rlc)
        )
        refuse_stacked_solved_elements(sim._lumped_rlc, rlc_metas)
        rlc_states_init = tuple(init_rlc_state(dtype=rlc_carry_dtype(rlc_metas, field_dtype)) for _ in sim._lumped_rlc)

    debye, lorentz = init_graded_dispersion(
        materials, source_grid.dt, grid.step_periodic, debye_spec, lorentz_spec, field_dtype)

    wg_flux_monitors = []
    if attach_waveguide_flux and waveguide_port_cfgs:
        from rfx.measurement.flux_weights import grid_flux_monitor
        from rfx.boundaries.pmc import magnetic_image_faces
        from rfx.measurement.waveguide_planes import waveguide_flux_aperture
        for cfg in waveguide_port_cfgs:
            wg_flux_monitors.append(
                grid_flux_monitor(
                    grid, freqs=cfg.freqs, dft_total_steps=sizing_n,
                    **waveguide_flux_aperture(cfg),
                    pmc_faces=magnetic_image_faces(sim._boundary_spec.pmc_faces(),
                                                   (grid.nx, grid.ny, grid.nz)), staggered_area=True,
                )
            )

    tfsf_pair = None
    if sim._tfsf is not None:
        entry = sim._tfsf
        if is_oblique(entry.angle_deg):
            raise ValueError(
                "TFSF oblique incidence (angle_deg != 0) is not yet "
                "supported on nonuniform z mesh — the 2D auxiliary grid "
                "is uniform-only. Use angle_deg=0 or run on the uniform lane."
            )
        if entry.direction in ("+z", "-z"):
            raise ValueError(
                "TFSF z-directed incidence is not yet supported on "
                "nonuniform z mesh (1D auxiliary grid would need to be "
                "z-nonuniform). Use direction='+x' or '-x', or run on the "
                "uniform lane."
            )
        if entry.direction not in ("+x", "-x"):
            raise ValueError(
                "TFSF on nonuniform mesh supports only direction='+x' or "
                f"'-x'; got {entry.direction!r}."
            )
        from rfx.sources.tfsf import tfsf_from_declaration
        refuse_terminal_source_preparation(sim, "TF/SF source preparation")
        tfsf_pair = tfsf_from_declaration(
            entry, grid, sim._freq_max, n_steps=n_steps,
        dtype=resolve_coefficient_dtype(sim._precision))
        nonvacuum = []
        if design_box is not None:
            b = design_box.bounds
            window = tuple(slice(b[2 * d], min(b[2 * d + 1] + 1, grid.shape[d]))
                           for d in range(3))
            nonvacuum.append(jnp.zeros(grid.shape, dtype=bool).at[window].set(True))
        sim._validate_tfsf_vacuum_boundary(
            materials, tfsf_pair[0], nonvacuum_masks=tuple(nonvacuum))

    ntff_box = None
    ntff_data_init = None
    if sim._ntff is not None:
        from rfx.farfield import make_ntff_box, init_ntff_data
        ntff_box = make_ntff_box(grid, *sim._ntff)
        if getattr(sim, '_ntff_witness', None) is not None and (until_decay is not None or stop_fn is not None):
            from rfx.errors import RfxRefusal
            raise RfxRefusal('ntff:witness-record: fixed-length run required')
        from rfx.measurement.ntff_witness import prepare_for_run
        from rfx.runners.ntff_identification import identification_settings
        ntff_box = prepare_for_run(sim, ntff_box, grid, n_steps,
            materials=materials, debye=debye_spec, lorentz=lorentz_spec,
            smoothing=subpixel_smoothing, field_dtype=field_dtype or jnp.float32,
            **identification_settings())
        ntff_data_init = init_ntff_data(ntff_box, field_dtype=field_dtype)

    from rfx.current_moments import monitor_for_simulation as _cm_for_sim
    current_moments = _cm_for_sim(
        sim, grid, periodic=grid.step_periodic, conductors=conductors, realized=materials,
        overrides={"eps_r": eps_override, "sigma": sigma_override, "mu_r": mu_r_override,
                   "pec_mask": pec_mask_override,
                   "pec_occupancy": pec_occupancy_override,
                   "design_box": design_box})

    from rfx.runners._admission import admit
    from rfx.boundaries.graded_periodic import admit_graded_periodic
    admit_graded_periodic(sim)
    admit(
        sim,
        lane,
        run_args={"conformal_pec": conformal_pec, "compute_s_params": compute_s_params,
                  "subpixel_smoothing": subpixel_smoothing},
        diagnostics=diagnostics,
    )

    conductors, pec_occupancy_override = prepare_port_occupancy(
        conductors, waveguide_port_cfgs, pec_occupancy_override, None, sim=sim, sheet_operator=sheet_ctx)
    if pinned_sheet_layout:
        from rfx.model.conductors import waveguide_port_stage
        released = conductors
        for index, config in enumerate(waveguide_port_cfgs):
            released = waveguide_port_stage(released, config, f'waveguide_port[{index}]')
        refuse_layout_port_releases(pinned_sheet_layout, released)
    from rfx.stepping import prepared as prepared_step
    conductors = prepared_step.stage(conductors, grid=grid, materials=materials)
    stepping_product = conductors
    conductors, geometry_record = at_kernel(sim, conductors, lane=lane, pec_edges=pec_edge_masks, sheet_operator=sheet_ctx)
    pec_edge_masks = conductors.pec_edges
    sheet_ctx = conductors.sheet_operator
    _shared_run_kwargs = dict(
        field_dtype=field_dtype,
        design_box=design_box,
        sheet_impedance=sheet_ctx,
        pec_mask=pec_mask,
        pec_edge_masks=pec_edge_masks,
        pec_sheets=_pec_sheets,
        pec_wires=_pec_wires,
        pec_occupancy=pec_occupancy_override,
        pinned_sheet_layout=pinned_sheet_layout,
        sources=sources,
        mag_sources=mag_sources,
        probes=probes,
        wire_ports=wire_port_specs if wire_port_specs else None,
        s_param_freqs=sp_freqs,
        debye=debye,
        lorentz=lorentz,
        pec_faces=getattr(sim, '_pec_faces', None),
        pmc_faces=sim._boundary_spec.pmc_faces() if getattr(sim, '_boundary_spec', None) is not None else None,
        dft_planes=dft_plane_probes if dft_plane_probes else None,
        record_dft=time_recorded_dft_selection(sim),
        flux_monitors=(
            (flux_monitor_objs + wg_flux_monitors)
            if (flux_monitor_objs or wg_flux_monitors) else None
        ),
        rlc_metas=rlc_metas,
        rlc_states=rlc_states_init,
        ntff_box=ntff_box,
        ntff_data=ntff_data_init,
        current_moments=current_moments,
        waveguide_ports=waveguide_port_cfgs if waveguide_port_cfgs else None,
        tfsf=tfsf_pair, _feature_tfsf=True,
        emit_time_series=emit_time_series,
    )
    from rfx.measurement.echo_bound import runner_echo_and_decay_bounds, with_resolved_ports
    from rfx.measurement.read_bins import declared_read_bins
    echo_bound, decay_bound = runner_echo_and_decay_bounds(sim, grid, materials,
        energy_stop=until_decay is not None and until_decay > 0 and radiated_flux_box is None,
        freqs=declared_read_bins(sim, None if sp_freqs is None else jnp.asarray(sp_freqs, jnp.float32), waveguide_ports=waveguide_port_cfgs),
        debye=debye_spec, lorentz=lorentz_spec, smoothing=subpixel_smoothing,
        waveguide_ports=waveguide_port_cfgs, design_box=design_box)
    del materials, drive_view, materials_drive, _drawn_eps_r, ports, drawn_guide
    if stop_fn is not None:
        if until_decay is not None or checkpoint_every is not None or n_warmup:
            raise NotImplementedError(
                "run_nonuniform_path(stop_fn=...) does not combine with "
                "until_decay, checkpoint_every or n_warmup.")
        from types import SimpleNamespace as _NS

        from rfx.progress import validate_report_every
        _re_stop = (None if report_every is None
                    else validate_report_every(report_every, n_steps=n_steps))

        def _stop_with_result(steps_done, peek):
            def partial():
                d = peek()
                return _NS(time_series=d["time_series"],
                           wire_port_sparams=d.get("wire_port_sparams"),
                           lumped_port_sparams=d.get("lumped_port_sparams"),
                           freqs=d.get("s_param_freqs"), grid=grid, dt=grid.dt,
                           settling_echo_bound=echo_bound)
            return stop_fn(steps_done, partial)

        r = prepared_step.advance(stepping_product, run_nonuniform_until_decay,
            grid, None,
            decay_by=0.0,
            echo_bound=echo_bound,
            check_interval=int(stop_interval),
            min_steps=n_steps + 1,
            max_steps=n_steps,
            decay_energy_consecutive=1,
            report_every=_re_stop,
            report_label=report_label,
            stop_fn=_stop_with_result,
            **_shared_run_kwargs,
        )
    elif until_decay is not None:
        from functools import partial
        from rfx.measurement.decay import AUTO_END, advisory_inputs
        from rfx.measurement.record_end import drive_end
        n_end = None if until_decay <= 0 else AUTO_END if waveguide_port_cfgs else drive_end(
            source_grid, decay_max_steps, sources=sources, mag_sources=mag_sources, tfsf=tfsf_pair)
        r = prepared_step.advance(stepping_product, run_nonuniform_until_decay,
            grid, None,
            decay_by=until_decay,
            echo_bound=partial(with_resolved_ports, decay_bound, waveguide_port_cfgs),
            n_end=n_end,
            advisory=advisory_inputs(sim, dt=grid.dt, n_table=decay_max_steps),
            check_interval=decay_check_interval,
            min_steps=decay_min_steps,
            max_steps=decay_max_steps,
            decay_energy_consecutive=decay_energy_consecutive,
            radiated_flux_box=radiated_flux_box,
            flux_env_checks=flux_env_checks,
            report_every=report_every,
            report_label=report_label,
            **_shared_run_kwargs,
        )
    elif (report_every is not None and not getattr(sim, "_energy_windows", ()) and not checkpoint
          and checkpoint_every is None and not n_warmup):
        from rfx.progress import validate_report_every
        _re = validate_report_every(report_every, n_steps=n_steps)
        r = prepared_step.advance(stepping_product, run_nonuniform_until_decay,
            grid, None,
            decay_by=0.0,
            check_interval=_re,
            min_steps=n_steps + 1,
            max_steps=n_steps,
            decay_energy_consecutive=1,
            report_every=_re,
            report_label=report_label,
            **_shared_run_kwargs,
        )
    else:
        progress = (getattr(sim, "_energy_windows", ()) and report_every is not None and not checkpoint
                    and checkpoint_every is None and not n_warmup)
        if report_every is not None and not progress:
            import warnings
            warnings.warn(
                f"report_every={report_every} is ignored on this non-uniform "
                "run: chunked progress composes with neither "
                "checkpoint/segmented-remat nor n_warmup on the NU lane "
                "(the chunked loop is forward-only).",
                ConfigurationWarning, stacklevel=user_stacklevel())
        r = prepared_step.advance(stepping_product, run_nonuniform,
            grid, None, n_steps,
            checkpoint=checkpoint,
            checkpoint_every=checkpoint_every,
            n_warmup=n_warmup,
            snapshot=snapshot,
            **(dict(progress=(report_every, report_label)) if progress else {}),
            _observe_energy=not _drive_scan,
            **_shared_run_kwargs,
        )

    s_params = r.get("s_params")
    freqs_out = r.get("s_param_freqs")
    coax_metadata = None
    if sim._coaxial_ports and sp_freqs is not None:
        from rfx.measurement.coax_port import port_result
        from rfx.sparams._record_selection import SReadPorts
        s_params, freqs_out, coax_metadata = port_result(sim, stepping_product, r)
        r["sparam_read_ids"] = SReadPorts(('coax_port:0:mode:0',))
    if lane == "fwd_nonuniform" and not (_drive_scan or _matrix_main):
        from rfx.sparams.passivity_warning import warn_if_singular_value_exceeds_one
        warn_if_singular_value_exceeds_one(s_params, freqs_out, extractor="forward(graded)")
    s_settling = None
    fields: list | None = [] if ntff_box is not None and lane == "run_nonuniform" and not _drive_scan else None
    if scan:
        from rfx.probes.sparam_driver import compute_lumped_wire_s_matrix_via_scan
        from rfx.measurement.decay import drive_steps
        s_params, _, s_settling = compute_lumped_wire_s_matrix_via_scan(
            sim, freqs_out, n_steps=drive_steps(r, n_steps, until_decay=until_decay, decay_max_steps=decay_max_steps),
            conformal_pec=conformal_pec, return_settling=True, _drive_fields=fields,
            skip_preflight=True, subpixel_smoothing=subpixel_smoothing)
    elif fields is not None and s_params is not None and not sim._coaxial_ports:
        from types import SimpleNamespace
        from rfx.measurement.decay import drive_steps
        from rfx.measurement.drive_fields import main_drive_field
        steps = drive_steps(r, n_steps, until_decay=until_decay, decay_max_steps=decay_max_steps)
        fields.append(main_drive_field(
            sim, SimpleNamespace(**r), r["ntff_data"], ntff_box, grid.dt, steps, freqs_out))

    from rfx.measurement import package_declared_measurements
    declared_measurements = package_declared_measurements(
        sim, grid, entry="forward()" if lane == "fwd_nonuniform" else "run()",
        flux_monitors=r.get("flux_monitors", ()),
        waveguide_cfgs=r.get("waveguide_ports", ()),
        waveguide_reference_only=waveguide_reference_only,
    )

    dft_planes_dict = None
    if sim._dft_planes and "dft_planes" in r:
        dft_planes_dict = {
            entry.name: probe
            for entry, probe in zip(sim._dft_planes, r["dft_planes"])
        }

    waveguide_port_flux_result = None
    if attach_waveguide_flux and wg_flux_monitors and "flux_monitors" in r:
        from rfx.measurement.flux_weights import scaled_flux
        n_sim_flux = len(flux_monitor_objs)
        wg_final = r["flux_monitors"][n_sim_flux:]
        waveguide_port_flux_result = tuple(
            scaled_flux(m) for m in wg_final
        )

    _stop = r.get("decay_stop")
    from rfx.model.design_admission import with_design_diagnostics
    from rfx.model.realization_transport import publish_forward_geometry as _forward_geometry
    from rfx.model.wall_loss import band_centre_diagnostics
    return with_design_diagnostics(Result(
        settling_echo_bound=with_resolved_ports(echo_bound, waveguide_port_cfgs, r.get("waveguide_ports")),
        diagnostics=(tuple(diagnostics) + ((_stop,) if _stop is not None else ())
                     + band_centre_diagnostics(sim, freqs_out, s_params)),
        realized_geometry=(_forward_geometry(grid, geometry_record)
                           if lane == "fwd_nonuniform" else geometry_record),
        state=r["state"],
        energy_windows=r.get("energy_windows"),
        snapshots=r.get("snapshots"), snapshot_axes=r.get("snapshot_axes"),
        time_series=r["time_series"],
        s_params=s_params,
        coax_port_metadata=coax_metadata,
        freqs=freqs_out,
        **({} if s_settling is None else dict(settling_db=s_settling["db"], settling_witness=s_settling)),
        ntff_data=r.get("ntff_data"), drive_fields=tuple(fields or ()),
        ntff_box=ntff_box,
        current_moment_data=r.get("current_moment_data"),
        current_moment_monitor=current_moments,
        dft_planes=dft_planes_dict,
        wire_port_sparams=r.get("wire_port_sparams"),
        lumped_port_sparams=r.get("lumped_port_sparams"),
        sparam_time_records=r.get("sparam_time_records"),
        sparam_read_ids=r.get("sparam_read_ids"),
        dft_time_records=named_plane_records(sim, r.get("dft_time_records", ())),
        **declared_measurements,
        waveguide_port_flux=waveguide_port_flux_result,
        grid=grid,
        dt=grid.dt,
        freq_range=(sim._freq_max / 10, sim._freq_max, sim._boundary),
    ), conductors)


def build_flux_monitor_cfgs_nu(sim, grid, sizing_n):
    """Build the graded lane's flux monitors on its realized cell windows.

    The ``(0, -1)`` tangential bounds denote a full plane."""
    flux_monitor_objs = []
    if getattr(sim, "_flux_monitors", None):
        from rfx.measurement.flux_weights import grid_flux_monitor
        from rfx.measurement import default_frequency_grid
        from rfx.boundaries.pmc import magnetic_image_faces
        axis_to_index = {"x": 0, "y": 1, "z": 2}
        from rfx.probes.flux_region import resolve_flux_region
        for pe in sim._flux_monitors:
            axis_idx = axis_to_index[pe.axis]
            plane_pos = [0.0, 0.0, 0.0]
            plane_pos[axis_idx] = pe.coordinate
            grid_index = pos_to_nu_index(grid, tuple(plane_pos))[axis_idx]
            freqs_arr = (
                pe.freqs
                if pe.freqs is not None
                else default_frequency_grid(sim._freq_max, pe.n_freqs)
            )
            lo1, hi1, lo2, hi2 = 0, -1, 0, -1
            region = resolve_flux_region(grid, pe, sim._domain)
            if region is not None:
                (lo1, hi1), (lo2, hi2) = region["cell_slices"]
                grid_index = region["normal_index"]
            flux_monitor_objs.append(
                grid_flux_monitor(
                    grid, axis=axis_idx,
                    index=grid_index,
                    freqs=freqs_arr,
                    dft_total_steps=sizing_n,
                    dft_window=getattr(pe, "dft_window", "rect"),
                    dft_window_alpha=getattr(pe, "dft_window_alpha", 0.25),
                    lo1=lo1, hi1=hi1, lo2=lo2, hi2=hi2,
                    pmc_faces=magnetic_image_faces(sim._boundary_spec.pmc_faces(),
                                                   (grid.nx, grid.ny, grid.nz)), staggered_area=True,
                )
            )

    return flux_monitor_objs


def bind_solve_call(assembly, call):
    """Consume a graded solve before ring-down adds internal probes."""
    from functools import partial
    root = assembly.take()
    return partial(
        call,
        conductors=root,
        diagnostics=assembly.diagnostics,
    ), root.grid
