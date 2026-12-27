"""Medium of a cell whose centre lies in a metal Box: the one drawn at the centre of the part the metal leaves free."""

import jax
import jax.numpy as jnp
import numpy as np

from rfx._internal._grid_metric import node_tie_tol
from rfx.core.jax_utils import is_tracer
from rfx.core.yee import lumped_total
from rfx.geometry.cell_table.nodes import _uniform_axis_nodes
from rfx.geometry.cross_section import section_entries
from rfx.geometry.csg import Box, declared_bounds


def _bounds(shape):
    """Concrete ``(lo, hi)`` of a shape, or None."""
    bounds = declared_bounds(shape)
    if bounds is None or any(is_tracer(v) for corner in bounds for v in corner):
        return None
    return tuple(tuple(float(v) for v in corner) for corner in bounds)


def _is_solid(shape, bounds):
    return isinstance(shape, Box) and bounds is not None and all(hi > lo for lo, hi in zip(*bounds))


def _images(bounds, grid):
    """The bounds of a shape in every period that meets the cell; one that goes all the way around has no end there."""
    from rfx.geometry.coverage import spans_period
    images = [bounds]
    for axis, name in enumerate("xyz"):
        if name not in getattr(grid, "periodic_axes", ""):
            continue
        length = float(grid.domain[axis])
        moved = []
        for lo, hi in images:
            if spans_period(lo[axis], hi[axis], length):
                moved.append(tuple(tuple(end if a == axis else v for a, v in enumerate(corner))
                                   for corner, end in ((lo, -np.inf), (hi, np.inf))))
                continue
            for n in range(int(np.floor(-hi[axis] / length)), int(np.ceil((length - lo[axis]) / length)) + 1):
                if hi[axis] + n * length > 0 and lo[axis] + n * length < length:
                    moved.append(tuple(tuple(v + n * length * (a == axis) for a, v in enumerate(corner))
                                       for corner in (lo, hi)))
        images = moved
    return images


def _close_slivers(filled, axis, widths, cells, tie):
    """Fill the open runs of a cell along one axis that are no wider than the coordinate band."""
    filled = np.moveaxis(filled, axis, 0)
    for k in np.flatnonzero(np.bincount(cells) > 1):
        pieces = np.flatnonzero(cells == k)
        runs = np.zeros((2,) + filled.shape[1:])
        opened = np.zeros((len(pieces),) + filled.shape[1:])
        for run, order in zip(runs, (range(len(pieces)), range(len(pieces) - 1, -1, -1))):
            for n in order:
                run[...] = np.where(filled[pieces[n]], 0., run + widths[pieces[n]])
                opened[n] += run
        opened -= widths[pieces][(...,) + (None,) * (filled.ndim - 1)]
        filled[pieces] |= opened <= tie[k]


def _filled_layers(boxes, lines, h):
    """The union of the metal Boxes ``(lo, hi)`` within one layer of cells.

    ``lines`` holds the cell starts of each axis, a single one on the first. Returns the ends of the pieces that the
    faces of the Boxes cut the layer into, and for each piece the cells across it that metal fills. An opening no
    wider than the coordinate band within a cell is none, whatever other faces lie on its plane.
    """
    cuts, cells = [], []
    for axis, line in enumerate(lines):
        ends = np.append(line, line[-1] + h)
        points = boxes[:, :, axis].ravel()
        cuts.append(np.unique(np.concatenate((ends, points[(points > ends[0]) & (points < ends[-1])]))))
        cells.append(np.searchsorted(ends, cuts[-1][:-1], side="right") - 1)
    filled = np.zeros([len(c) for c in cells], dtype=bool)
    for lo, hi in boxes:
        filled[tuple(slice(np.searchsorted(cut, lo[a]), max(np.searchsorted(cut, hi[a], side="right") - 1, 0))
                     for a, cut in enumerate(cuts))] = True
    before = -1
    while before != (before := np.count_nonzero(filled)):
        for axis, line in enumerate(lines):
            _close_slivers(filled, axis, np.diff(cuts[axis]), cells[axis], node_tie_tol(line + h / 2, h))
    starts = [np.searchsorted(cut, line) for cut, line in zip(cuts, lines)]
    return cuts[0], np.logical_and.reduceat(np.logical_and.reduceat(filled, starts[1], axis=1), starts[2], axis=2)


def _cut_planes(grid, pec_shapes):
    """``(axis, cell, position, mask)`` of the cells whose centre lies in or on metal that leaves a part of them free.

    ``position`` is the centre of the free part along ``axis``, and ``mask`` holds the cells across it. The metal
    Boxes together take the part of a cell between its end and a face where they fill the whole of it across the axis.
    """
    h = float(grid.dx)
    periodic = [a in getattr(grid, "periodic_axes", "") for a in "xyz"]
    pads = tuple((getattr(grid, f"pad_{a}_lo"), getattr(grid, f"pad_{a}_hi")) for a in "xyz")
    nodes = tuple(_uniform_axis_nodes(n, p[0], h) for n, p in zip(grid.shape, pads))
    metal = np.array([image for shape in pec_shapes for box in (_bounds(shape),) if _is_solid(shape, box)
                      for image in _images(box, grid)]).reshape(-1, 2, 3)
    planes = []
    for axis, line in enumerate(nodes):
        across = [b for b in range(3) if b != axis]
        cells = len(line) if periodic[axis] else len(line) - 1
        faces = np.unique(metal[:, :, axis])
        at = np.searchsorted(line, faces) - 1
        inside = (at >= 0) & (at < cells)
        faces, at = faces[inside], at[inside]
        for k in np.unique(at[np.minimum(faces - line[at], line[at] + h - faces) > node_tie_tol(faces, h)]):
            boxes = metal[(metal[:, 0, axis] < line[k] + h) & (metal[:, 1, axis] > line[k])][:, :, [axis, *across]]
            ends, filled = _filled_layers(boxes, [line[k:k + 1], *(nodes[b] for b in across)], h)
            whole = filled.all(axis=0)
            low = np.where(whole, line[k] + h, ends[np.argmin(filled, axis=0)])
            high = np.where(whole, line[k], ends[len(filled) - np.argmin(filled[::-1], axis=0)])
            centre, middle = line[k] + h / 2, (low + high) / 2
            cut = ((high - low > node_tie_tol(centre, h))
                   & ((centre <= low + node_tie_tol(low, h)) | (centre >= high - node_tie_tol(high, h))))
            planes += [(axis, int(k), position, cut & (middle == position)) for position in np.unique(middle[cut])]
    return planes


def _free_centres(grid, planes, plane):
    """Sample lines for one plane, and for each of its cells the index on them of the centre of its free part."""
    from rfx.geometry.rasterize_grid import cell_sizes_from_uniform_grid, centres_from_uniform_grid

    axis, k, position, _ = plane
    lines = [np.asarray(c) for c in centres_from_uniform_grid(grid)[:3]]
    widths = [np.asarray(w) for w in cell_sizes_from_uniform_grid(grid)]
    across = [b for b in range(3) if b != axis]
    index = list(np.indices([len(lines[b]) for b in across]))
    for n, b in enumerate(across):
        for other, cell, at, mask in planes:
            if other != b:
                continue
            here = np.take(mask, k, axis=[a for a in range(3) if a != b].index(axis))
            row = (cell, here) if n == 0 else (here, cell)
            index[n][row] = len(lines[b])
            lines[b], widths[b] = np.append(lines[b], at), np.append(widths[b], float(grid.dx))
    lines[axis], widths[axis] = np.array([position]), np.array([float(grid.dx)])
    return lines, tuple(widths), tuple(index)


def _drawn_there(grid, sim, planes, plane, values):
    """The ``values`` (background per name) of the cells of ``plane`` at the centres of their free parts, and which are known."""
    from rfx.geometry.rasterize_grid import (
        GridCoords, _sample_material_cells, coords_from_uniform_grid, volume_domain_faces)
    from rfx.model.materials import assembled_as_pec

    axis, k = plane[:2]
    lines, widths, index = _free_centres(grid, planes, plane)
    at = GridCoords(lines[0], lines[1], lines[2], shape=(len(lines[0]), len(lines[1]), len(lines[2])))
    nodes = coords_from_uniform_grid(grid)
    known = np.ones(index[0].shape, dtype=bool)
    for entry in section_entries(sim, grid):
        if assembled_as_pec(sim, entry):
            continue
        with jax.ensure_compile_time_eval():
            held = _sample_material_cells(entry.shape, nodes, at, grid=grid, cell_sizes=widths,
                                          domain_faces=volume_domain_faces(grid))
        xp = jnp if is_tracer(held) else np
        held = xp.moveaxis(xp.asarray(held), axis, 0)
        if held.shape != tuple(np.moveaxis(np.empty(at.shape, dtype=bool), axis, 0).shape):
            known = known & ~xp.any(held[[max(k - 1, 0), k, min(k + 1, len(held) - 1)]], axis=0)
            continue
        held = held[0][index]
        spec = sim._resolve_material(entry.material_name)
        known = known | held
        values = {n: jnp.where(held, getattr(spec, n), value) for n, value in values.items()}
    return values, known


def extend_to_contact(materials, grid, sim, pec_shapes):
    """Read each cell whose centre lies in metal at the centre of the part that the metal leaves free.

    Such a cell otherwise holds what is drawn inside the metal, the background as a rule, and not the dielectric
    drawn up to it. This completes the declared materials: it runs before an override and before a port or lumped
    part writes a cell. A shape that can only be sampled on the whole grid leaves its cells as they are. In an
    absorber these cells continue the medium at its face, as all others do.
    """
    from rfx.geometry.rasterize_grid import extend_cpml_pad_materials

    names = ("eps_r", "sigma", "mu_r")
    if not pec_shapes or grid.is_2d:
        return materials
    planes = _cut_planes(grid, pec_shapes)
    if not planes:
        return materials
    stamps = {n: lumped_total(getattr(materials, n + "_lumped", None)) for n in names}
    result = {n: getattr(materials, n) if stamps[n] is None else getattr(materials, n) - stamps[n] for n in names}
    cut = np.zeros(grid.shape, dtype=bool)
    for plane in planes:
        axis, k, _, mask = plane
        background = {n: jnp.full(mask.shape, 0. if n == "sigma" else 1., result[n].dtype) for n in names}
        values, known = _drawn_there(grid, sim, planes, plane, background)
        at = tuple(k if a == axis else slice(None) for a in range(3))
        cut[at] |= mask
        for n in names:
            result[n] = jnp.asarray(result[n]).at[at].set(
                jnp.where(mask & known, values[n].astype(result[n].dtype), result[n][at]))
    pads = [getattr(grid, f"pad_{a}_{side}") for a in "xyz" for side in ("lo", "hi")]
    if any(pads):
        for n, value in zip(names, extend_cpml_pad_materials(*(result[n] for n in names), *pads)):
            result[n] = jnp.where(cut, value, result[n])
    return materials._replace(**{n: value if stamps[n] is None else value + stamps[n] for n, value in result.items()})
