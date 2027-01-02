"""One PEC/DC/f0 fold on the realized grid, in declaration order."""

from rfx.errors import AccuracyWarning, ConfigurationWarning, RfxRefusal
from rfx._warning_origin import user_stacklevel
from dataclasses import dataclass, replace
from rfx.model.realization_verdict import legacy_mismatch
import warnings

import jax
import jax.numpy as jnp
import numpy as np

from rfx.core.jax_utils import is_tracer, rounded_value
from rfx.geometry.csg import Box, _grid_coords
from rfx.geometry.rasterize_grid import (
    GridCoords, cell_sizes_from_nonuniform_grid, cell_sizes_from_uniform_grid,
    footprint_sample_coords, sheet_footprint_traced, sheet_spec_from_shape,
)
from rfx.materials.thin_conductor import (
    _PEC_SIGMA_THRESHOLD, ThinConductor,
    SheetImpedanceSpec, check_sheet_occupancy, leontovich_rs, sheet_bounds,
    sheet_normal_axis,
)
from rfx.model.graded_grid import e_node_dual_spacings


def admit_thin_conductor(
    shape, *, sigma_bulk, thickness, eps_r, surface_impedance_f0,
) -> ThinConductor:
    """Admit one ``Simulation.add_thin_conductor`` declaration and build its record.

    Raises on the concrete-value checks, then warns which model the record
    selects (PEC sheet or Leontovich sheet); the warnings name the user's call.
    """
    if surface_impedance_f0 is not None:
        if (not is_tracer(surface_impedance_f0)
                and float(surface_impedance_f0) <= 0.0):
            raise ValueError(
                f"add_thin_conductor: surface_impedance_f0="
                f"{surface_impedance_f0!r} must be a positive frequency "
                f"in Hz (band centre for the Leontovich surface "
                f"resistance).")
        if not is_tracer(sigma_bulk) and float(sigma_bulk) <= 0.0:
            raise ValueError(
                f"add_thin_conductor: sigma_bulk={sigma_bulk!r} must be "
                f"> 0 when surface_impedance_f0 is set — Rs0 = "
                f"sqrt(pi*f0*mu0/sigma_bulk) is undefined otherwise.")
        if not callable(getattr(shape, "mask_on_coords", None)):
            raise ValueError(
                f"add_thin_conductor: surface_impedance_f0 requires a "
                f"shape that implements mask_on_coords(x, y, z) — the "
                f"sheet is rasterized from that mask on both lanes, and "
                f"{type(shape).__name__} does not provide it.")
        if sheet_bounds(shape) == (None, None):
            raise ValueError(
                f"add_thin_conductor: surface_impedance_f0 requires a "
                f"shape with an axis-aligned bounding box (Box "
                f"corner_lo/corner_hi, or Shape.bounding_box()) — the "
                f"sheet NORMAL is read from it, and on a graded mesh that "
                f"normal decides which dual spacing normalizes the fold. "
                f"{type(shape).__name__} provides neither.")
    tc = ThinConductor(
        shape=shape, sigma_bulk=sigma_bulk,
        thickness=thickness, eps_r=eps_r,
        surface_impedance_f0=surface_impedance_f0,
    )
    if tc.is_pec:
        import warnings
        _thin_dflt = 35e-6
        _asked = (
            f" You passed thickness={thickness:.3g} m, which is not used"
            if thickness != _thin_dflt else
            " thickness is not used"
        )
        warnings.warn(
            f"add_thin_conductor: sigma_bulk={sigma_bulk:.2e} S/m is at or "
            f"above the {_PEC_SIGMA_THRESHOLD:.0e} S/m PEC threshold, so "
            f"this is a LOSSLESS PEC sheet.{_asked} here, and neither is "
            f"eps_r. Every metal is above this threshold — a lower "
            f"sigma_bulk would be a different material, not thinner "
            f"copper. For conductor loss pass "
            f"surface_impedance_f0=<band centre Hz> (Leontovich sheet"
            f").", ConfigurationWarning,
            stacklevel=3,
        )
    if surface_impedance_f0 is not None:
        import warnings
        if not (is_tracer(surface_impedance_f0) or is_tracer(sigma_bulk)):
            with jax.ensure_compile_time_eval():
                _rs0 = float(tc.r_s_leontovich)
            _rs_txt = f"Rs0 = {_rs0:.4g} ohm/sq"
        else:
            _rs_txt = ("Rs0 = sqrt(pi*f0*mu0/sigma_bulk) (traced value "
                       "not evaluated here)")
        warnings.warn(
            f"add_thin_conductor: surface_impedance_f0="
            f"{surface_impedance_f0!r} Hz — Leontovich surface-"
            f"resistance sheet with {_rs_txt}. Rs is FREQUENCY-FLAT "
            f"within the run, frozen at f0, with relative band error "
            f"|sqrt(f/f0)-1|; the reactive part Xs = Rs (internal "
            f"inductance) is NOT modeled, so resonances read slightly "
            f"high.", AccuracyWarning,
            stacklevel=3,
        )
    return tc


class DCFilmAdmissionError(RfxRefusal):
    """A geometry-only DC film refusal, also carried by preflight."""
    code = 'dc_film_area'
    source = 'admit_dc_film'

    def __init__(self, message, *, code='dc_film_area'):
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class DCFilmGeometry:
    mask: object
    normal: int
    realized_area: float | None
    declared_area: float | None
    share: object = None


@dataclass(frozen=True)
class FilmFootprint:
    """One declaration's cell coverage and drawn join authority."""
    mask: object
    normal: int
    plane: object
    drawn: object
    order: int
    rectangular: bool = True
    share: object = None

    @property
    def footprint(self):
        return self.mask


def separate_film_footprints(films, grid):
    """Leave an empty cell across each drawn gap between DC films of one plane.

    Every line of cells along an axis is judged on the union of the drawn
    intervals of the films that hold a cell of it, so films that cover a
    stretch together are one, however they are cut. Where the cells on the two
    sides of a gap are neighbours or one cell, the side drawn over less of its
    cell loses it; a floating-point tie belongs to the earlier declaration.
    Films that meet end to end inside a cell share its load by the area each
    covers, see ``cell_shares``.
    """
    from rfx.model.film_geometry import cell_shares, cells_lost_beside_gaps, refuse_traced_film_pairs
    if any(is_tracer(v) for v in jax.tree_util.tree_leaves(
            (_grid_coords(grid), [(f.mask, f.plane, f.drawn) for f in films]))):
        refuse_traced_film_pairs(films, grid)
        return films
    masks = [np.array(f.mask, dtype=bool) for f in films]
    shares = [None] * len(films)
    planes = {}
    for i, film in enumerate(films):
        planes.setdefault((film.normal, film.plane), []).append(i)
    for (normal, _), members in planes.items():
        flat = np.stack([masks[i].any(axis=normal) for i in members])
        together = [films[i] for i in members]
        axes = [a for a in range(3) if a != normal]
        nodes = [np.asarray(_grid_coords(grid)[a], dtype=float) for a in axes]
        widths = [np.asarray(grid.cells(a), dtype=float) for a in axes]
        lengths = [float(grid.domain[a]) if 'xyz'[a] in getattr(grid, 'periodic_axes', '') else None for a in axes]
        lost = np.zeros_like(flat)
        for t, axis in enumerate(axes):
            if flat.shape[1 + t] == 1 or len(members) == 1 and lengths[t] is None:
                continue
            lines = np.moveaxis(flat, 1 + t, 1)
            patterns, which = np.unique(lines.reshape(-1, lines.shape[2]), axis=1, return_inverse=True)
            for number, pattern in enumerate(patterns.T):
                removed = cells_lost_beside_gaps(
                    pattern.reshape(lines.shape[:2]), together, axis, nodes[t], widths[t], lengths[t])
                np.moveaxis(lost, 1 + t, 1)[:, :, np.ravel(which) == number] |= removed[:, :, None]
        for i, gone, share in zip(members, lost, cell_shares(flat & ~lost, together, axes, nodes, widths, lengths)):
            masks[i] &= ~np.expand_dims(gone, normal)
            shares[i] = share
    return [replace(f, mask=jnp.asarray(m), share=share) for f, m, share in zip(films, masks, shares)]


def dc_footprint_areas(shape, grid, mask, normal, share=None):
    """Area of the actual cell footprint, independent of folded conductivity.

    A cell shared with other films counts by this film's ``share`` of it.
    """
    tangents = [a for a in range(3) if a != normal]
    widths = [np.asarray(grid.cells(a), dtype=float) for a in tangents]
    footprint = np.asarray(mask, dtype=bool).any(axis=normal) * (1. if share is None else share)
    if isinstance(shape, Box):
        coords = _grid_coords(grid)
        spans = []
        for i, a in enumerate(tangents):
            if len(coords[a]) == 1:
                widths[i] = np.ones_like(widths[i])
                spans.append(1.0)
                continue
            lo, hi = shape.corner_lo[a], shape.corner_hi[a]
            if 'xyz'[a] in getattr(grid, 'periodic_axes', ''):
                spans.append(min(max(hi - lo, 0.0), float(np.sum(grid.cells(a)))))
            else:
                widths[i] = np.minimum(widths[i], np.maximum(
                    float(coords[a][-1]) - np.asarray(coords[a]), 0.0))
                spans.append(max(0.0, min(hi, float(coords[a][-1]))
                                 - max(lo, float(coords[a][0]))))
        realized = float(np.sum(footprint * widths[0][:, None] * widths[1][None, :]))
        return realized, float(np.prod(spans))
    realized = float(np.sum(footprint * widths[0][:, None] * widths[1][None, :]))
    from rfx.geometry.coverage import declared_area
    return realized, declared_area(shape, normal)


def admit_dc_film(shape, grid, *, snap='strict', emit=True, judge_area=True, ohms=None):
    """DC area admission using cell-centred in-plane occupancy samples.

    The Box DC sampler owns layer selection. Only its normal-axis occupancy
    is borrowed; the shape still owns its in-plane cross-section and area.
    Static geometry remains host-evaluable under parameter differentiation.
    Box drawings are clipped to the sampled tangential extent (one period
    on periodic axes). A Box on traced coordinates keeps its existing fold
    without a new refusal; preflight judges the concrete realized grid.
    ``ohms`` is the film's sheet resistance, None when it is not known. Up to
    ``rfx.mesh_edges.CHECKED_FILM_OHMS`` a Box whose solved edges fit its
    drawing passes with fewer covered cells.
    """
    from rfx._internal._periodic import periodic_mask
    from rfx.preflight._not_judged import not_judged
    from rfx.geometry.rasterize_grid import _local_cell
    from rfx.preflight._common import PreflightWarning
    name = type(shape).__name__
    lo, hi = sheet_bounds(shape)
    if isinstance(shape, Box):
        normal = sheet_normal_axis(lo, hi)
        with jax.ensure_compile_time_eval():
            mask = dc_cell_mask(shape, grid)
            from rfx._traced_inputs import NotJudgedTraced, host_read, nominal_geometry_grid
            try:
                host_read((("Box", "corner_lo"), ("Box", "corner_hi")), (lo, hi))
                host_grid = nominal_geometry_grid(grid) if hasattr(grid, "_axis_store") else grid
                host_mask = dc_cell_mask(shape, host_grid) if host_grid is not grid else mask
                host_read((("Box", "corner_lo"), ("Box", "corner_hi")),
                          (_grid_coords(host_grid), host_mask))
            except NotJudgedTraced:
                not_judged(None, "warn_dc_films")
                return DCFilmGeometry(mask, normal, None, None)
            realized, declared = dc_footprint_areas(shape, host_grid, host_mask, normal)
        if judge_area:
            _check_dc_area(shape, host_grid, normal, realized, declared, snap=snap, emit=emit,
                           ohms=ohms, mask=host_mask)
        return DCFilmGeometry(mask, normal, realized, declared)
    if lo is None or hi is None:
        raise DCFilmAdmissionError(
            f'{name} DC film: cannot locate layers without a bounding_box(); '
            'provide bounds and footprint_area(normal), or draw a Box.', code='dc_film_layers')
    if any(is_tracer(v) for v in jax.tree_util.tree_leaves((lo, hi))):
        raise DCFilmAdmissionError(
            f'{name} DC film: cannot judge traced shape bounds (including radius); '
            'keep shape parameters concrete for layer/area admission.', code='dc_film_unchecked')
    extents = np.asarray(hi, dtype=float) - np.asarray(lo, dtype=float)
    normal = int(np.argmin(extents))
    if (np.any(~np.isfinite(extents)) or np.any(extents < 0)
            or np.count_nonzero(np.isclose(extents, extents[normal], rtol=1e-12, atol=0)) != 1):
        raise DCFilmAdmissionError(
            f'{name} DC film: ambiguous normal/layers for bounding extents '
            f'{extents.tolist()}; draw a single planar film or use add() for a volume.',
            code='dc_film_layers')
    coords = list(_grid_coords(grid))
    tangents = tuple(a for a in range(3) if a != normal)
    mid = .5 * (lo[normal] + hi[normal])
    traced = any(is_tracer(c) for c in coords)
    if traced:
        if snap != 'declared':
            raise DCFilmAdmissionError(
                f'{name} DC film: cannot judge layer/area on a traced mesh; '
                'use a Box, or snap="declared" to run without these checks.',
                code='dc_film_unchecked')
        if emit:
            warnings.warn(PreflightWarning(
                f'{name} DC film: area/layer check not evaluated on traced coordinates; '
                'snap="declared" runs without checking area or the one-layer rule; '
                'check the same geometry on a concrete mesh.', code='dc_film_unchecked',
                source='admit_dc_film'), stacklevel=user_stacklevel())
        plane_lo, plane_hi = list(lo), list(hi)
        plane_lo[normal] = plane_hi[normal] = mid
        sample = list(footprint_sample_coords(grid, tangents, carrier="cell"))
        layer = Box(tuple(plane_lo), tuple(plane_hi)).mask_on_coords(*sample).any(
            axis=tuple(a for a in range(3) if a != normal))
        sample[normal] = jnp.asarray([mid])
        footprint = shape.mask_on_coords(*sample)
        view = [1, 1, 1]
        view[normal] = len(layer)
        return DCFilmGeometry(footprint & layer.reshape(view), normal, None, None)
    with jax.ensure_compile_time_eval():
        local = _local_cell(coords[normal], np.asarray(grid.cells(normal)), mid, grid=grid, axis=normal)
        from rfx._internal._grid_metric import node_tie_tol
        if extents[normal] > (local + node_tie_tol(lo[normal], local)
                              + node_tie_tol(hi[normal], local)):
            raise DCFilmAdmissionError(
                f'{name} DC film: multiple layers, normal extent {extents[normal]:.12g} m '
                f'exceeds local cell {local:.12g} m; use add() for a volume.', code='dc_film_layers')
        plane_lo, plane_hi = list(lo), list(hi)
        plane_lo[normal] = plane_hi[normal] = mid
        control = dc_cell_mask(Box(tuple(plane_lo), tuple(plane_hi)), grid)
        layer = np.asarray(control).any(axis=tuple(a for a in range(3) if a != normal))
        sample = list(footprint_sample_coords(grid, tangents, carrier="cell"))
        sample[normal] = np.asarray([mid])
        footprint = np.asarray(periodic_mask(
            grid, shape, sample, axes=tuple(a for a in range(3) if a != normal)))
        view = [1, 1, 1]
        view[normal] = len(layer)
        mask = footprint & layer.reshape(view)
        layers = int(mask.any(axis=tuple(a for a in range(3) if a != normal)).sum())
        if layers != 1:
            raise DCFilmAdmissionError(
                f'{name} DC film: {layers} occupied layers (empty or nonplanar); '
                'a film requires exactly one nonempty layer.', code='dc_film_layers')
        realized, declared = dc_footprint_areas(shape, grid, mask, normal)
    if judge_area:
        _check_dc_area(shape, grid, normal, realized, declared, snap=snap, emit=emit)
    return DCFilmGeometry(jnp.asarray(mask), normal, realized, declared)


def _covered_area_error(shape, grid, normal, realized, declared):
    """The covered area against the drawn one, as a relative length."""
    coords = _grid_coords(grid)
    k = sum(len(coords[a]) > 1 for a in range(3) if a != normal) if isinstance(shape, Box) else 2
    error = (None if declared is None or declared <= 0 or k == 0 else
             np.sqrt(realized / declared) - 1 if k == 2 else (realized / declared)**(1 / k) - 1)
    return k, error


def covered_area_mismatch(shape, grid, mask, normal):
    """Whether the covered cells alone miss the drawn size by more than 1 %."""
    from rfx.preflight.pec_geometry import _SHEET_EFFECTIVE_SIZE_TOL
    realized, declared = dc_footprint_areas(shape, grid, mask, normal)
    return legacy_mismatch(_covered_area_error(shape, grid, normal, realized, declared)[1],
                           _SHEET_EFFECTIVE_SIZE_TOL)


def _check_dc_area(shape, grid, normal, realized, declared, *, snap, emit, ohms=None, mask=None):
    from rfx.mesh_edges import CHECKED_FILM_OHMS
    from rfx.preflight._common import PreflightWarning
    from rfx.preflight.pec_geometry import _SHEET_EFFECTIVE_SIZE_TOL
    name = type(shape).__name__
    lo, hi = sheet_bounds(shape)
    coords = _grid_coords(grid)
    k, error = _covered_area_error(shape, grid, normal, realized, declared)
    exponent = 'sqrt(A_r/A_d)' if k == 2 else f'(A_r/A_d)^(1/{k})'
    if legacy_mismatch(error, _SHEET_EFFECTIVE_SIZE_TOL):
        if (error is not None and mask is not None and isinstance(shape, Box)
                and (ohms is None or ohms <= CHECKED_FILM_OHMS * (1 + 1e-9))):
            from rfx.model.film_edges import solved_area_fits
            if solved_area_fits(shape, grid, mask, normal, _SHEET_EFFECTIVE_SIZE_TOL):
                return
        clipped = any(
            'xyz'[a] not in getattr(grid, 'periodic_axes', '')
            and (lo[a] < float(coords[a][0]) or hi[a] > float(coords[a][-1]))
            for a in range(3) if a != normal)
        reason = ('cannot judge: no positive footprint_area(normal)' if error is None
                  else f'e={exponent}-1={error:+.12g}, bar={_SHEET_EFFECTIVE_SIZE_TOL:.12g}')
        box = isinstance(shape, Box)
        remedy = ('The Box has no in-plane extent inside the grid; draw it inside the domain'
                  if error is None and box else
                  'Implement footprint_area(normal) to make this custom shape judgeable'
                  if error is None else
                  'The in-plane bounding box is clipped by the grid extent; enlarge the '
                  'domain/grid or move the film inside it' if clipped else
                  'Put the in-plane edges of a film that metal or a port joins on mesh nodes, or '
                  'refine the in-plane mesh. A film that nothing joins, up to '
                  f'{CHECKED_FILM_OHMS:g} ohm per square, is solved at its drawn size on the mesh of '
                  'edge_aware_profiles(..., equal_normal_cells=True)' if box else
                  'Refine the in-plane mesh or draw a Box')
        message = (f'{name} DC film: A_d={declared!r} m^2, A_r={realized:.12g} m^2; '
                   f'{reason}. {remedy}, or use '
                   'snap="declared" to accept the declared geometry.')
        if snap != 'declared':
            raise DCFilmAdmissionError(message)
        if emit:
            from rfx.model.realization_verdict import legacy_outcome, remember_legacy
            remember_legacy(grid, ("film", id(shape)), legacy_outcome(
                f"legacy:film:{id(shape)}", error, _SHEET_EFFECTIVE_SIZE_TOL,
                message, "dc_film_area", "admit_dc_film"))
            warnings.warn(PreflightWarning(message, code='dc_film_area', severity='warning',
                                          source='admit_dc_film'), stacklevel=user_stacklevel())


def dc_film_plane(shape, grid):
    """The declared midpoint's nearest E node, with the shared lower tie rule."""
    from rfx._internal._grid_metric import nearest_node_index
    from rfx._internal._periodic import plane_coordinate
    from rfx.geometry.rasterize_grid import _local_cell
    lo, hi = sheet_bounds(shape)
    normal = sheet_normal_axis(lo, hi)
    nodes = _grid_coords(grid)[normal]
    mid = .5 * (lo[normal] + hi[normal])
    periodic = 'xyz'[normal] in getattr(grid, 'periodic_axes', '')
    if periodic:
        mid = plane_coordinate(grid, normal, mid)
        xp = jnp if is_tracer(nodes) else np
        nodes = xp.concatenate((nodes, nodes[-1:] + grid.cells(normal)[-1]))
    if is_tracer(nodes):
        widths = grid.cells(normal)
        local = widths[jnp.clip(jnp.searchsorted(nodes, mid) - 1, 0, len(widths) - 1)]
        plane = nearest_node_index(nodes, mid, local, xp=jnp)
    else:
        local = _local_cell(nodes, np.asarray(grid.cells(normal)), mid, grid=grid, axis=normal)
        plane = nearest_node_index(nodes, mid, local)
    if periodic:
        plane = jnp.where(plane == len(nodes) - 1, 0, plane) if is_tracer(plane) else (
            0 if plane == len(nodes) - 1 else plane)
    return normal, plane


def admit_dc_plane(conductor, grid, *, pmc_faces=None, mode=None):
    """Admission shared by Box/non-Box folds and the diagnostic audit."""
    from rfx.preflight._not_judged import not_judged
    if conductor.is_pec or conductor.surface_impedance_f0 is not None:
        return
    if is_tracer(conductor.eps_r) or conductor.eps_r != 1:
        raise DCFilmAdmissionError(
            "a film on one node plane has no volume; its eps_r is not modelled",
            code='dc_film_permittivity')
    lo, hi = sheet_bounds(conductor.shape)
    if not isinstance(conductor.shape, Box) and (
            lo is None or hi is None or
            any(is_tracer(v) for v in jax.tree_util.tree_leaves((lo, hi)))):
        admit_dc_film(conductor.shape, grid, emit=False)
    normal, plane = dc_film_plane(conductor.shape, grid)
    if mode is None:
        mode = getattr(grid, 'mode', '3d')
    if mode != '3d' and normal == 2:
        raise DCFilmAdmissionError(
            "a film normal to a 2-D model's invariant axis is not supported",
            code='dc_film_invariant')
    faces = getattr(grid, 'pmc_faces', ()) if pmc_faces is None else pmc_faces
    if is_tracer(plane):
        not_judged(None, "warn_dc_films")
    if not is_tracer(plane):
        face = ('xyz'[normal] + '_lo' if plane == 0 else
                'xyz'[normal] + '_hi' if plane == grid.shape[normal] - 1 else None)
        if face in faces:
            raise DCFilmAdmissionError("a film on a PMC domain face is not supported",
                                       code='dc_film_pmc')


def _fold_dc_plane(grid, conductor, materials, mask, normal, share=None):
    """In-plane cell coverage, or its ``share``, carried only by tangential edges on one node.

    Many films can add up on an edge. Every product is rounded by itself at the precision of the cells' conductivity, so
    that a plain and a compiled call add the same numbers whatever the type of the film's values.
    """
    from rfx.core.yee import lumped_components
    from rfx.model.materials import edge_coverage_weights
    dtype = materials.sigma.dtype
    normal, plane = dc_film_plane(conductor.shape, grid)
    footprint = mask.any(axis=normal)
    cover = footprint if share is None else footprint * share
    field = jnp.broadcast_to(jnp.expand_dims(cover, normal), materials.sigma.shape)
    periodic = tuple(a in getattr(grid, 'periodic_axes', '') for a in 'xyz')
    weights = edge_coverage_weights(grid, field.astype(dtype), periodic)
    dual = (e_node_dual_spacings((grid.dx_arr, grid.dy_arr, grid.dz)[normal], grid.closes_seam(normal))[plane]
            if hasattr(grid, 'dx_arr') else float(grid.duals(normal)[0]))
    sigma, thickness, over = (jnp.asarray(v, dtype) for v in (conductor.sigma_bulk, conductor.thickness, 1 / dual))
    density = rounded_value(rounded_value(sigma * thickness) * over)
    view = [1, 1, 1]
    view[normal] = grid.shape[normal]
    on_plane = (jnp.arange(grid.shape[normal]) == plane).reshape(view)
    merged = []
    for component, previous in enumerate(lumped_components(materials.sigma_film)):
        if component == normal:
            merged.append(previous)
            continue
        weight = jnp.where(on_plane, weights[component], 0)
        load = rounded_value(density * weight)
        merged.append(load if previous is None else jnp.asarray(previous, dtype) + load)
    n_cells = grid.shape[normal] - (not periodic[normal])
    layer = jnp.minimum(plane, n_cells - 1)
    cell_mask = jnp.broadcast_to(jnp.expand_dims(footprint, normal), mask.shape)
    cell_mask = cell_mask & (jnp.arange(grid.shape[normal]) == layer).reshape(view)
    return materials._replace(sigma_film=tuple(merged)), cell_mask


def dc_film_refusals(sim, grid):
    """Audit the same admission without dropping a refused declaration's identity."""
    from rfx.model.film_edges import film_ohms
    from rfx.model.film_geometry import diagnostic_film_footprints, check_film_area
    conductors, films = diagnostic_film_footprints(sim, grid)
    refused = {}
    for i, tc in enumerate(conductors):
        if tc.is_pec or tc.surface_impedance_f0 is not None:
            continue
        try:
            admit_dc_plane(tc, grid, pmc_faces=sim._boundary_spec.pmc_faces(), mode=sim._mode)
            if i in films:
                check_film_area(tc.shape, grid, films[i], snap=sim._snap, emit=False, ohms=film_ohms(tc))
            else:
                admit_dc_film(tc.shape, grid, snap=sim._snap, emit=False, ohms=film_ohms(tc))
        except DCFilmAdmissionError as exc:
            refused[i] = str(exc)
    return refused


def warn_dc_films(sim, warn):
    """Expose assembly refusals through the existing structured finding carrier."""
    from rfx.preflight._not_judged import not_judged
    from rfx.preflight._common import PreflightWarning
    if not any(not tc.is_pec and tc.surface_impedance_f0 is None
               for tc in sim._thin_conductors):
        return
    grid = sim._build_realized_grid()
    from rfx.model.realization_verdict import legacy_table_ready
    prepared = legacy_table_ready(sim._campaign_ctx())
    from rfx.model.film_edges import film_ohms
    from rfx.model.film_geometry import diagnostic_film_footprints, check_film_area
    from rfx.preflight._subjects import finding_subjects
    from rfx.preflight._realization_subjects import retained_subjects
    conductors, films = diagnostic_film_footprints(sim, grid)
    for i, tc in enumerate(conductors):
        if tc.is_pec or tc.surface_impedance_f0 is not None:
            continue
        try:
            with warnings.catch_warnings(record=True) as findings:
                warnings.simplefilter('always')
                admit_dc_plane(tc, grid, pmc_faces=sim._boundary_spec.pmc_faces(), mode=sim._mode)
                if prepared:
                    table = sim._campaign_ctx()._realized.realization_table
                    for finding in table.findings:
                        if finding.code == "dc_film_area" and finding.loc == f"thin_conductors[{i}]":
                            warnings.warn(PreflightWarning(str(finding), code=finding.code,
                                **retained_subjects(finding),
                                severity=finding.severity, source=finding.source, loc=finding.loc))
                elif i in films:
                    check_film_area(tc.shape, grid, films[i], snap=sim._snap, ohms=film_ohms(tc))
                else:
                    admit_dc_film(tc.shape, grid, snap=sim._snap, ohms=film_ohms(tc))
        except DCFilmAdmissionError as exc:
            warn.warn(PreflightWarning(str(exc), code=exc.code, severity='error',
                                       **finding_subjects(sim, objects=(("_thin_conductors", i), "domain") if exc.code == "dc_film_pmc" else (("_thin_conductors", i),)),
                                       source=exc.source, loc=f'thin_conductors[{i}]'))
        else:
            normal, plane = dc_film_plane(tc.shape, grid)
            face = None
            if is_tracer(plane):
                not_judged(None, "warn_dc_films")
            if not is_tracer(plane):
                face = ('xyz'[normal] + '_lo' if plane == 0 else
                        'xyz'[normal] + '_hi' if plane == grid.shape[normal] - 1 else None)
            if face in sim._boundary_spec.pec_faces():
                warn.warn(PreflightWarning(
                    f"lossy thin conductor {i} on PEC domain face {face} has no effect",
                    code='dc_film_pec_face', severity='info',
                    **finding_subjects(sim, objects=(("_thin_conductors", i), "domain")),  source='admit_dc_film',
                    loc=f'thin_conductors[{i}]'))
            for finding in findings:
                from typing import cast
                message = cast(PreflightWarning, finding.message)
                annotations = (retained_subjects(message) if message.scope == "object" else
                               finding_subjects(sim, objects=(("_thin_conductors", i),)))
                warn.warn(PreflightWarning(str(message), code=message.code,
                    **annotations,
                    severity=message.severity, source=message.source,
                    loc=f'thin_conductors[{i}]'))


def _film_cell(grid, normal, mid):
    """The cell a film lies in along a periodic normal axis; elsewhere its images decide nothing."""
    from rfx.geometry.rasterize_grid import _local_cell
    cells = grid.cells(normal)
    if 'xyz'[normal] not in grid.periodic_axes or is_tracer(mid):
        return float(cells[0])
    return _local_cell(_grid_coords(grid)[normal], cells, mid, grid=grid, axis=normal)


def dc_cell_mask(shape, grid):
    """Sample in-plane cell centres, retaining normal plane identification."""
    lo, hi = sheet_bounds(shape)
    normal = None if lo is None or hi is None else sheet_normal_axis(lo, hi)
    tangents = tuple(a for a in range(3) if a != normal)
    sample = list(footprint_sample_coords(grid, tangents, carrier="cell"))
    if getattr(grid, 'periodic_axes', ''):
        from rfx._internal._periodic import periodic_mask, plane_coordinate
        if normal is not None:
            mid = .5 * (lo[normal] + hi[normal])
            if hi[normal] - lo[normal] <= _film_cell(grid, normal, mid):
                shift = mid - plane_coordinate(grid, normal, mid)
                if shift:
                    sample[normal] = sample[normal] + shift
                return periodic_mask(grid, shape, sample,
                                     axes=tuple(a for a in range(3) if a != normal))
        return periodic_mask(grid, shape, sample)
    return shape.mask_on_coords(*sample)


def fold_thin_conductor(grid, conductor, materials, pec_mask=None, *,
                        sheet_specs=None, sheets=None, geometry_masks=None,
                        geometry_key=None, snap='strict', film_geometry=None,
                        name='thin_conductor'):
    """Emit PEC/f0 products or place a DC film on tangential edges of one node."""
    nonuniform = hasattr(grid, 'dx_arr')
    lane = 'non-uniform' if nonuniform else 'uniform'
    coords = GridCoords(*_grid_coords(grid), shape=tuple(grid.shape))
    sizes = (cell_sizes_from_nonuniform_grid(grid) if nonuniform
             else cell_sizes_from_uniform_grid(grid))
    f0 = conductor.surface_impedance_f0
    if conductor.is_pec or f0 is not None:
        if f0 is not None:
            lo, hi = sheet_bounds(conductor.shape)
            if lo is None or hi is None:
                detail = ("to locate its normal; refusing to skip it on the non-uniform path."
                          if nonuniform else
                          "— the sheet normal is read from it; refusing to fold it blind.")
                raise ValueError(
                    "surface-impedance (surface_impedance_f0) thin conductor requires "
                    "a shape with an axis-aligned bounding box (Box corner_lo/corner_hi, "
                    "or Shape.bounding_box()) " + detail)
            normal = sheet_normal_axis(lo, hi)
        traced = any(is_tracer(c) for c in coords[:3])
        if f0 is not None and traced:
            from rfx.geometry.moved_bodies import refuse_moved_sheet

            def covered(mesh):
                x, y, z = _grid_coords(mesh)[:3]
                nodes = GridCoords(x, y, z, tuple(mesh.shape))
                held, _, *edges, _ = sheet_footprint_traced(
                    conductor.shape, nodes, normal, cell_sizes_from_nonuniform_grid(mesh), with_edges=True, grid=mesh)
                tangents = (t for t in range(3) if t != normal)
                return [(held, (False,) * 3), *((jnp.expand_dims(edge, normal), tuple(a == t for a in range(3)))
                                                for t, edge in zip(tangents, edges))]

            refuse_moved_sheet(grid, name, covered)
            mask, drawn, edge_u, edge_v, unwrapped = sheet_footprint_traced(
                conductor.shape, coords, normal, sizes, with_edges=True, grid=grid)
            plane = None
        else:
            spec = sheet_spec_from_shape(
                conductor.shape, coords, sizes, name='thin_conductor',
                lane=lane, refuse_thick=True, grid=grid)
            if conductor.is_pec:
                if sheets is None:
                    raise ValueError(
                        "PEC thin conductor (add_thin_conductor with sigma_bulk >= "
                        "1e6 and no surface_impedance_f0) is a SHEET and this "
                        "lane collects no sheets (apply_thin_conductor(sheets=None)); "
                        "refusing to drop it silently.")
                sheets.append(spec)
                return materials, pec_mask
            mask, plane = np.asarray(spec.footprint), spec.plane
            from rfx.boundaries.pec import resolve_wall_faces
            periodic = tuple(a in getattr(grid, 'periodic_axes', '') or
                             (a == 'z' and getattr(grid, 'is_2d', False)) for a in 'xyz')
            pec_faces, _ = resolve_wall_faces(grid, periodic)
            face = (f"{'xyz'[normal]}_lo" if plane == 0 else
                    f"{'xyz'[normal]}_hi" if plane == grid.shape[normal] - 1 else None)
            if face in pec_faces:
                raise RfxRefusal(
                    f"{name} ({face}): an f0 surface-impedance sheet on a PEC domain face (or an absorber face's outer node plane) "
                    "carries no current (the face's PEC owns its edges), so its loss would "
                    "be dropped; for loss on that wall use add_wall_loss(faces=...) "
                    "or add_wall_loss(shape=...).")
            unwrapped = (None if spec.unwrapped_footprint is None
                         else np.asarray(spec.unwrapped_footprint))
            drawn = spec.drawn
            edge_u, edge_v = spec.edge_u, spec.edge_v
        check_sheet_occupancy(mask, normal, lane=lane)
    else:
        if getattr(grid, 'periodic_axes', '') and any(is_tracer(c) for c in coords[:3]):
            raise NotImplementedError(
                f"a lossy thin-conductor film on a traced graded mesh with periodic axes {grid.periodic_axes!r} "
                "is not implemented (its footprint would get no seam image); use a concrete mesh profile")
        admit_dc_plane(conductor, grid)
        from rfx.geometry.moved_bodies import refuse_moved_sheet

        def held(mesh):
            sampled = admit_dc_film(conductor.shape, mesh, snap='declared', emit=False, judge_area=False)
            return [(sampled.mask, tuple(a != sampled.normal for a in range(3)))]

        refuse_moved_sheet(grid, name, held)
        film = film_geometry
        from rfx.model.film_edges import film_ohms
        if film is None:
            film = admit_dc_film(conductor.shape, grid, snap=snap, ohms=film_ohms(conductor))
        else:
            from rfx.model.film_geometry import check_film_area
            check_film_area(conductor.shape, grid, film, snap=snap, ohms=film_ohms(conductor))
        if geometry_key is not None:
            from rfx.model.realization_verdict import early_outcomes
            from copy import copy
            outcomes = early_outcomes(grid)
            outcome = outcomes.pop(("film", id(conductor.shape)), None)
            if outcome is not None:
                row, finding = (copy(value) for value in outcome)
                row.label = f"legacy:film-entry:{geometry_key}"
                outcomes[("film-entry", geometry_key)] = row, finding
        mask, normal = film.mask, film.normal
        materials, mask = _fold_dc_plane(grid, conductor, materials, mask, normal, film.share)
        if geometry_masks is not None:
            from rfx.boundaries._cell_mask import kept_mask
            geometry_masks.append((geometry_key, kept_mask(mask)))
        return materials, pec_mask
    if geometry_masks is not None:
        geometry_masks.append((geometry_key, mask))
    dual = None if nonuniform else float(grid.duals(0)[0])
    if nonuniform:
        dual = e_node_dual_spacings((grid.dx_arr, grid.dy_arr, grid.dz)[normal], grid.closes_seam(normal))
        view = [1, 1, 1]
        view[normal] = len(dual)
        dual = dual.reshape(view)
    if f0 is not None:
        conductance = 1.0 / leontovich_rs(f0, conductor.sigma_bulk)
        if sheet_specs is not None:
            density = conductance / dual
            if nonuniform:
                density = density * jnp.ones_like(materials.sigma)
            sigma_sheet = jnp.where(mask, density, 0.0)
            from rfx.geometry.sheet_width import sheet_drawn_cells, sheet_row_weights
            weights, rims = sheet_row_weights(conductor.shape, normal, coords, sizes, mask, grid)
            shares, halves = sheet_drawn_cells(conductor.shape, normal, coords, sizes, grid)
            sheet_specs.append(SheetImpedanceSpec(
                mask=mask, normal_axis=normal, g_sheet=conductance,
                sigma_sheet=sigma_sheet, plane=plane,
                unwrapped_footprint=unwrapped, row_weights=weights, rim_rows=rims, drawn=drawn,
                edge_u=edge_u, edge_v=edge_v, density=density, edge_shares=shares, half_cells=halves,
                join_by_bounds=isinstance(conductor.shape, Box)))
        return materials, pec_mask


def conductivity_envelope(materials):
    """Report/refusal view: a cell or any film component marks its index."""
    from rfx.core.yee import lumped_components
    out = materials.sigma
    for part in lumped_components(materials.sigma_film):
        if part is not None:
            out = jnp.maximum(out, part)
    return out


def splice_film(materials, junction, window):
    """Preserve each junction film component through the coax row splice."""
    from rfx.core.yee import lumped_components
    result = []
    for old, new in zip(lumped_components(materials.sigma_film),
                        lumped_components(junction.sigma_film)):
        if old is None and new is None:
            result.append(None)
            continue
        old = jnp.zeros_like(materials.sigma) if old is None else old
        result.append(old.at[window].set(0 if new is None else new[window]))
    return None if all(p is None for p in result) else tuple(result)


def refuse_design_films(sim, grid, bounds):
    """Name the declaration whose film edges intersect the design write window."""
    from dataclasses import replace
    from rfx.core.yee import init_materials, lumped_components
    from rfx.geometry.smoothing import continued_conductor_shape
    from rfx.model.design_box import design_box_window
    from rfx.model.film_geometry import prepare_film_footprints
    conductors = [replace(tc, shape=continued_conductor_shape(
        sim, grid, tc.shape, entry=tc)) for tc in sim._thin_conductors]
    films = prepare_film_footprints(conductors, grid)
    write, _, _, _ = design_box_window(bounds, grid.shape)
    sl = tuple(slice(write[a], write[a + 1]) for a in (0, 2, 4))
    f0_hits = set()
    if any(tc.surface_impedance_f0 is not None and not tc.is_pec for tc in sim._thin_conductors):
        from rfx.model.conductors import realized_conductors, publish_port_release
        from rfx.model.design_admission import cells_in_box, sheet_edges
        root = realized_conductors(sim, grid, nonuniform=hasattr(grid, 'dx_arr'))
        for index, component, edges in sheet_edges(root, sim):
            released = publish_port_release(root, edges, component=component,
                entity_id=f'thin_conductor[{index}]', kind='f0_sheet').released_cells
            if cells_in_box(released, bounds, grid.shape):
                f0_hits.add(index)
    for index, tc in enumerate(conductors):
        if index in f0_hits:
            raise RfxRefusal(
                f'thin_conductor[{index}] (surface_impedance_f0 sheet): the design box (cells {bounds}) '
                'contains cells incident to its tangential edges. Move the box or the sheet.')
        if tc.is_pec or tc.surface_impedance_f0 is not None:
            continue
        geometric = replace(tc, sigma_bulk=1.0, thickness=1.0)
        mats, _ = fold_thin_conductor(grid, geometric, init_materials(grid.shape),
                                    snap=sim._snap, film_geometry=films.get(index))
        if any(part is not None and bool(jnp.any(part[sl] != 0))
               for part in lumped_components(mats.sigma_film)):
            raise RfxRefusal(
                f"the design box (cells {bounds}) contains edges of thin conductor {index}; "
                "a design region over a declared film is not supported. Move the box or the film.")


def splice_junction_materials(materials, junction, z_index):
    """Retain the declared coax junction above its final stub row."""
    window = (slice(None), slice(None), slice(z_index, None))
    return materials._replace(
        eps_r=materials.eps_r.at[window].set(junction.eps_r[window]),
        sigma=materials.sigma.at[window].set(junction.sigma[window]),
        sigma_film=splice_film(materials, junction, window))
