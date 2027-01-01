"""Where the free edges of a resistive film (``sigma_bulk``) are solved.

A film conducts over the cells it covers. Where its current ends, at a free
edge the current runs towards, the field sees the film end past its last
node, as at a PEC sheet (:mod:`rfx.mesh_edges`). A film that the current
runs along keeps its covered width. The reports therefore judge a dimension
by its solved size only when the film is free at both ends of the other
in-plane axis, and by its covered size when metal joins it there. Metal, a
second film or a port that joins only part of an end feeds current into the
whole film, and then both dimensions are judged by their covered size.

The offset of a film was checked up to ``CHECKED_FILM_OHMS`` (35 ohm per
square) with cells across the edge of at most one part in
``CHECKED_FILM_CELLS`` (30) of the free-space wavelength. Beyond that the
covered size is reported, and it does not show that the film is right to 1 %:
the edge still lies past its last node. On strips with square cells it lies
0.33 to 0.36 cell past it while ``s = 2 pi (R / 377 ohm) (h / wavelength)
(e1 + e2)`` is at most 0.1, about 0.30 at 0.4 and 0.24 at 1.1, with ``e1`` and
``e2`` the relative permittivities on the two sides.
"""
from __future__ import annotations

from dataclasses import fields, replace
from typing import NamedTuple

import numpy as np

from rfx._internal._axis_frame import circular_run, line_coordinate
from rfx.core.jax_utils import is_tracer
from rfx.grid import C0
from rfx.geometry.csg import Box
from rfx.mesh_edges import CHECKED_FILM_CELLS, CHECKED_FILM_OHMS, EQUAL_CELLS_TOL, EdgeOffset, SolvedSheetSpan

CURRENT_ALONG = ("the film is joined at an end of its other in-plane axis, so current may run along "
                 "this edge, and there a film conducts over the width it covers")
FED_IN_PART = ("a conductor or a port joins part of an end of the film, so current runs through the "
               "film, and there a film conducts over the width it covers")


class FilmSheet(NamedTuple):
    """One Box film with its solved in-plane spans, like a PEC sheet's.

    ``along`` says for each axis whether current can run along a free edge of the film that lies across it.
    """

    entry: int
    sheet: object
    ohms: float
    along: tuple


def film_ohms(conductor):
    """The sheet resistance ``1 / (sigma_bulk * thickness)`` in ohm per
    square, or None when it is traced."""
    if is_tracer(conductor.sigma_bulk) or is_tracer(conductor.thickness):
        return None
    conductance = float(conductor.sigma_bulk) * float(conductor.thickness)
    return float("inf") if conductance <= 0.0 else 1.0 / conductance


def unchecked_film_edge(ohms, cell, freq_max):
    """Why the edge rule does not hold to 1 % for a film, "" in its checked range.

    ``cell`` is the widest cell just outside its edges, in metres. It may exceed
    the limit by 1 %, so that 1 mm cells count as 1/30 wavelength at 10 GHz.
    """
    widest = C0 / (CHECKED_FILM_CELLS * freq_max)
    if ohms <= CHECKED_FILM_OHMS * (1 + 1e-9) and cell <= widest * (1 + EQUAL_CELLS_TOL):
        return ""
    return (f"the edge offset of a film is not checked above {CHECKED_FILM_OHMS:g} ohm per square, nor "
            f"with cells above {widest * 1e3:.3g} mm at this freq_max, so the covered size is reported. "
            "Where its current ends the film is still solved longer: with square cells by about 0.35 cell "
            "at each edge, and by less where a high sheet resistance meets coarse cells")


def _is_film(conductor):
    return (not conductor.is_pec and conductor.surface_impedance_f0 is None
            and isinstance(conductor.shape, Box))


def _node_range(cells, count, periodic):
    """First and last node of one run of covered cells, or None. A run over a periodic seam ends past ``count``."""
    index = np.flatnonzero(cells)
    if periodic:
        index = circular_run(index, count)
    if not index.size or index[-1] - index[0] + 1 != index.size:
        return None
    last = int(index[-1]) + 1
    return int(index[0]), last if periodic else min(last, count - 1)


def solved_area_fits(shape, grid, mask, normal, tolerance):
    """Whether each in-plane size fits its drawing as covered or as solved.

    A mesh that puts the last node inside the drawn edge covers fewer cells
    than the film has. This is no error when the solved edge lands on the
    drawing. The materials are not assembled yet, so each edge may be solved
    by the rule or, on a dielectric face, by ``EDGE_OFFSET``.
    :func:`film_sheets` judges the assembled model afterwards.
    """
    from rfx.mesh_edges import settled_offsets
    from rfx.geometry.csg import _grid_coords
    from rfx.model.sheet_surroundings import SheetSurroundings
    from rfx.model.thin_conductors import dc_film_plane

    lines = _grid_coords(grid)[:3]
    periodic = tuple(name in getattr(grid, "periodic_axes", "") for name in "xyz")
    plane = int(dc_film_plane(shape, grid)[1])
    around = SheetSurroundings(lines, grid.shape, periodic, grid.domain, unseen=True)
    covered = np.asarray(mask, dtype=bool).any(axis=normal)
    for a in (t for t in range(3) if t != normal):
        line = np.asarray(lines[a], dtype=float)
        if len(line) == 1:
            continue
        cells = covered.any(axis=1 - (a - (a > normal)))
        ends = _node_range(cells, len(line), periodic[a])
        if ends is None:
            return False
        if periodic[a]:
            period = float(grid.domain[a])
            lo, hi = 0., min(float(shape.corner_hi[a]) - float(shape.corner_lo[a]), period)
            size = line_coordinate(line, ends[1], len(line), period) - line_coordinate(line, ends[0], len(line), period)
        else:
            lo = max(float(shape.corner_lo[a]), float(line[0]))
            hi = min(float(shape.corner_hi[a]), float(line[-1]))
            size = float(line[ends[1]] - line[ends[0]])
        rows = np.ones(grid.shape[3 - a - normal], dtype=bool)
        outside = [around.cell(a, ends[0] - 1), around.cell(a, ends[1])]
        offsets = settled_offsets(
            [None if cell is None else around.edge(a, node, side, normal, plane, rows)
             for node, side, cell in zip(ends, (-1, 1), outside)],
            outside, hi - lo - size)
        solved = size + sum(cell * o.cells for cell, o in zip(outside, offsets) if o is not None)
        if hi <= lo or min(abs(size / (hi - lo) - 1), abs(solved / (hi - lo) - 1)) > tolerance:
            return False
    return True


def _film_spec(ctx, conductor, mask, name):
    """The film's covered rectangle as a sheet on its node plane."""
    from rfx.geometry.rasterize_grid import _sheet_drawn_bounds, sheet_spec_from_shape
    from rfx.model.thin_conductors import dc_film_plane

    grid, shape = ctx.grid, conductor.shape
    normal, plane = dc_film_plane(shape, grid)
    if is_tracer(plane):
        return None
    covered = np.asarray(mask, dtype=bool).any(axis=normal)
    lo, hi = list(map(float, shape.corner_lo)), list(map(float, shape.corner_hi))
    tangents = [a for a in range(3) if a != normal]
    for position, a in enumerate(tangents):
        line = np.asarray(ctx.nodes[a], dtype=float)[:grid.shape[a]]
        if len(line) == 1:
            continue
        name_a = "xyz"[a]
        periodic = name_a in getattr(grid, "periodic_axes", "")
        cells = covered.any(axis=1 - position).copy()
        cells[:int(getattr(grid, f"pad_{name_a}_lo"))] = False
        cells[len(cells) - int(getattr(grid, f"pad_{name_a}_hi")):] = False
        ends = _node_range(cells, len(line), periodic)
        if ends is None:
            return None
        lo[a], hi[a] = (line_coordinate(line, end, len(line), float(grid.domain[a])) for end in ends)
    lo[normal] = hi[normal] = float(ctx.nodes[normal][int(plane)])
    spec = sheet_spec_from_shape(Box((lo[0], lo[1], lo[2]), (hi[0], hi[1], hi[2])), ctx.coords, ctx.cell_sizes,
                                 normal_axis=normal, name=name, lane=ctx.lane or "", grid=grid)
    return replace(spec, drawn=_sheet_drawn_bounds(
        shape.corner_lo, shape.corner_hi, normal, ctx.cell_sizes, grid=grid))


def _span(ctx, spec, conductor, axis, union, volume_edges, fed, around):
    from rfx.mesh_edges import solved_sheet_span
    return solved_sheet_span(
        spec.footprint, axis, ctx.nodes[axis], float(conductor.shape.corner_lo[axis]),
        float(conductor.shape.corner_hi[axis]), float(ctx.sim._domain[axis]),
        union=union, volume_edges=volume_edges, fed=fed, normal_axis=spec.normal_axis,
        periodic="xyz"[axis] in getattr(ctx.grid, "periodic_axes", ""), surroundings=around)


def _covered(span, nodes, domain_hi, reason):
    """The same ends without an offset: the film's covered size."""
    line, period = np.asarray(nodes, dtype=float), float(domain_hi)
    image = round((0.5 * (span.lo + span.hi) - 0.5 * sum(
        line_coordinate(line, i, len(line), period) for i in (span.i0, span.i1))) / period) * period
    none = EdgeOffset(0.0, "covered", reason)
    return SolvedSheetSpan(
        span.i0, span.i1, image + line_coordinate(line, span.i0, len(line), period),
        image + line_coordinate(line, span.i1, len(line), period), span.free_lo, span.free_hi,
        none if span.free_lo else None, none if span.free_hi else None)


def _fed_in_part(film, spans, conductors, union, volume_edges, fed):
    """Whether a conductor or a port joins an end of the film that counts as free.

    ``conductors`` are the other sheets of the model, ``union`` the edges of
    all its sheets with this film, ``volume_edges`` those of its metal
    volumes and ``fed`` the nodes that ports drive. Nodes that also belong to
    a fully joined end do not count.
    """
    normal, plane = film.normal_axis, int(film.plane)
    tangents = [a for a in range(3) if a != normal]

    def on_plane(mask, k=plane):
        index: list = [slice(None)] * 3
        index[normal] = k
        return np.asarray(mask[tuple(index)], dtype=bool)

    nodes = on_plane(film.footprint)
    free, closed = np.zeros_like(nodes), np.zeros_like(nodes)
    for position, a in enumerate(tangents):
        span = spans[a]
        for node, is_free in () if span is None else ((span.i0, span.free_lo), (span.i1, span.free_hi)):
            row = (slice(None),) * position + (node % nodes.shape[position],)
            (free if is_free else closed)[row] |= nodes[row]
    touched = np.zeros_like(nodes) if fed is None else on_plane(fed).copy()
    for sheet in conductors:
        if sheet.normal_axis == normal and sheet.plane == plane:
            touched |= on_plane(sheet.footprint)
    for masks in (union, volume_edges):
        for component, mask in enumerate(masks or ()):
            if mask is None:
                continue
            if component == normal:
                for k in (plane - 1, plane) if mask.shape[normal] > 1 else ():
                    touched |= on_plane(mask, k) if k >= 0 else False
                continue
            along = tangents.index(component)
            live = on_plane(mask)
            if masks is union:
                live = live & (nodes != np.roll(nodes, -1, axis=along))
            touched |= live | np.roll(live, 1, axis=along)
    return bool(np.any(free & ~closed & touched))


def film_sheets(ctx) -> tuple:
    """A :class:`FilmSheet` per concrete Box film of an assembled model.

    ``ctx`` is the preflight's realized view. A film whose conductivity,
    mesh or coordinates are traced, or whose covered cells are no rectangle,
    is left to the area check.
    """
    root = ctx.realized()
    conductors = getattr(ctx.sim, "_thin_conductors", ())
    if root is None or not any(_is_film(tc) for tc in conductors):
        return ()
    if any(is_tracer(v) for v in (*ctx.nodes, *(ctx.grid.cells(a) for a in range(3)))):
        return ()
    from rfx.boundaries.pec import _sheet_edge_masks
    from rfx.geometry.rasterize_grid import interior_lattice_mask
    from rfx.mesh_edges import sheet_continuation_masks
    from rfx.model.conductors import RealizedSheet, port_fed_nodes
    from rfx.model.sheet_surroundings import SheetSurroundings

    specs = []
    for i, tc in enumerate(conductors):
        mask = root.geometry_masks.get(id(tc)) if _is_film(tc) else None
        ohms = None if mask is None or is_tracer(mask) else film_ohms(tc)
        corners = (*tc.shape.corner_lo, *tc.shape.corner_hi) if mask is not None else ()
        if ohms is None or any(is_tracer(v) for v in corners):
            continue
        spec = _film_spec(ctx, tc, mask, f"thin_conductor[{i}]")
        if spec is not None:
            specs.append((i, tc, spec, ohms))
    if not specs:
        return ()
    interior = ctx.interior_pec_entries()
    _, volume_edges = sheet_continuation_masks(interior, ctx.periodic, ctx.grid.shape)
    metal = [e.sheet for e in (*interior, *ctx.impedance_sheet_entries()) if e.sheet is not None]
    pinned = len(getattr(ctx.sim, "_pinned_sheets", ()))
    if pinned:
        metal += [replace(sheet, footprint=interior_lattice_mask(sheet.footprint, ctx.grid))
                  for sheet in root.sheets[-pinned:]]
    union = _sheet_edge_masks([*metal, *(spec for _, _, spec, _ in specs)],
                              ctx.grid.shape, ctx.periodic)
    fed = port_fed_nodes(ctx.sim, root)
    around = SheetSurroundings.of(root, ctx.nodes, ctx.sim._domain)
    out = []
    for i, tc, spec, ohms in specs:
        tangents = [a for a in range(3) if a != spec.normal_axis]
        spans = {a: _span(ctx, spec, tc, a, union, volume_edges, fed, around) for a in tangents}
        others = [*metal, *(sheet for j, _, sheet, _ in specs if j != i)]
        in_part = _fed_in_part(spec, spans, others, union, volume_edges, fed)
        beside = [around.cell(a, node) for a, span in spans.items() if span is not None
                  for node, free in ((span.i0 - 1, span.free_lo), (span.i1, span.free_hi)) if free]
        unchecked = unchecked_film_edge(
            ohms, max((cell for cell in beside if cell is not None), default=0.0), ctx.sim._freq_max)
        result: list = [None, None, None]
        along = [False] * 3
        for a, other in zip(tangents, tangents[::-1]):
            span, across = spans[a], spans[other]
            if span is None:
                continue
            fed_reason = (FED_IN_PART if in_part else
                          "" if across is not None and across.free_lo and across.free_hi else CURRENT_ALONG)
            along[a] = bool(fed_reason and (span.free_lo or span.free_hi))
            reason = unchecked or fed_reason
            result[a] = (span if not reason else
                         _covered(span, ctx.nodes[a][:ctx.grid.shape[a]], ctx.sim._domain[a], reason))
        sheet = RealizedSheet(**{f.name: getattr(spec, f.name) for f in fields(spec)},
                              entity_id=f"thin_conductor[{i}]", solved_spans=tuple(result))
        out.append(FilmSheet(i, sheet, ohms, tuple(along)))
    return tuple(out)


def film_size_entries(ctx) -> list:
    """The films as entries of the sheet size check, next to PEC sheets.

    An axis judged by its covered size is dropped where the area check at
    assembly already judged that size.
    """
    from rfx.materials.thin_conductor import sheet_bounds
    from rfx.model.thin_conductors import covered_area_mismatch
    from rfx.preflight.realization import _EntryRealization

    out = []
    for film in film_sheets(ctx):
        tc = ctx.sim._thin_conductors[film.entry]
        spans = film.sheet.solved_spans
        mask = ctx.realized().geometry_masks[id(tc)]
        deferred = (film.ohms <= CHECKED_FILM_OHMS * (1 + 1e-9) and
                    covered_area_mismatch(tc.shape, ctx.grid, mask, film.sheet.normal_axis))
        spans = tuple(span if span is None or deferred or not any(
            o is not None and o.basis == "covered" for o in (span.offset_lo, span.offset_hi))
            else None for span in spans)
        lo, hi = sheet_bounds(tc.shape)
        out.append(_EntryRealization(
            label="add_thin_conductor", subject_label=f"thin_conductor[{film.entry}]",
            name=f"thin_conductor[{film.entry}]", shape=tc.shape, kind="sheet",
            sheet=replace(film.sheet, solved_spans=spans), lo=lo, hi=hi))
    return out
