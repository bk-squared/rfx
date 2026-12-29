"""What the averaged cells of a run hold of each drawn dielectric, for its size reports.

With subpixel smoothing a cell carries the share of it that bodies of one medium cover together. The solved share over
the drawn one is the factor by which the run solves that cell, and it is the same for every Box in it. A Box therefore
has its own volume and its own size on each axis, also where it shares a cell with another one. A curved body has no
such closed content: it takes the cells nearest to it, and bodies that share a cell with it are judged by their union.
"""
from __future__ import annotations

from typing import Any, NamedTuple

import numpy as np

from rfx.geometry.csg import Box, declared_bounds

_ENDLESS = (-np.inf, np.inf)
EXACT_BOX_REACH = 3.6
"""The full tensor holds the exact content of a Box this many cells or more from every curved body.

A node reads the exact content where a curved body is farther than 1.25 times the reach of its supports,
sqrt(1.5) cells, and one cell more. The nodes that a Box changes lie within one cell of it. Nearer to a curved body
the corners of a Box are solved another way, and neither of the two has a size to compare.
"""
_SOLVED_IN_2D = {"2d_tmz": (2, 3), "2d_tez": (0, 1, 3)}


class Supports(NamedTuple):
    """The averaging cells of one component on each axis: sample, ends, ends cut to the domain, and widths there."""
    points: list[Any]
    whole: list[Any]
    inside: list[Any]
    plane: tuple[int, ...]

    @property
    def widths(self):
        return [right - left for left, right in self.inside]

    @property
    def shape(self):
        return tuple(len(line) for line in self.points)


def solved_ends(grid, a):
    """The two ends of the domain that is solved on an axis, or one period of it."""
    from rfx.geometry.cell_table.nodes import _axis_node_positions
    axis = "xyz"[a]
    if axis in getattr(grid, "periodic_axes", ""):
        return 0., float(grid.domain[a])
    low, high = getattr(grid, f"pad_{axis}_lo"), getattr(grid, f"pad_{axis}_hi")
    nodes = np.asarray(_axis_node_positions(np.asarray(grid.cells(a), dtype=float), low), dtype=float)
    return float(nodes[low]), float(nodes[len(nodes) - 1 - high])


def supports(grid, component):
    """The cells of an electric field component, or those of the nodes for ``component`` 3."""
    from rfx.geometry.cell_table.nodes import _axis_node_positions
    points, whole, inside, plane = [], [], [], []
    for a, axis in enumerate("xyz"):
        width = np.asarray(grid.cells(a), dtype=float)
        nodes = np.asarray(_axis_node_positions(width, getattr(grid, f"pad_{axis}_lo")), dtype=float)
        periodic = axis in getattr(grid, "periodic_axes", "")
        if len(width) == 1:
            points.append(nodes)
            whole.append((nodes - width / 2, nodes + width / 2))
            inside.append(whole[-1])
            plane.append(a)
            continue
        before = np.r_[width[-1] if periodic else width[0], width[:-1]]
        ends = (nodes, nodes + width) if a == component else (nodes - before / 2, nodes + width / 2)
        points.append(nodes + width / 2 if a == component else nodes)
        whole.append(ends)
        if periodic:
            inside.append(ends)
            continue
        low, high = solved_ends(grid, a)
        inside.append(tuple(np.clip(line, low, high) for line in ends))
    return Supports(points, whole, inside, tuple(plane))


def _images(grid, shape, plane):
    """The faces of a Box on each axis, once for each period that brings it into the grid."""
    from itertools import product
    from rfx._internal._periodic import _largest_cell
    from rfx.geometry._smoothing_stack import whole_periods
    spans = []
    for a, axis in enumerate("xyz"):
        low, high = float(shape.corner_lo[a]), float(shape.corner_hi[a])
        if a in plane or (axis in getattr(grid, "periodic_axes", "")
                          and high - low >= float(grid.domain[a]) * (1 - 1e-9)):
            spans.append([_ENDLESS])
        else:
            spans.append([(low - k, high - k) for k in whole_periods(grid, a, low, high, _largest_cell(grid))])
    return list(product(*spans))


def _contents(grid, boxes, ends, shape, plane):
    """For each Box, the cells that it reaches with its volume in them, one pair for each image."""
    from rfx.geometry._smoothing_cells import box_content
    images = [(n, image) for n, box in enumerate(boxes) for image in _images(grid, box, plane)]
    found: list[list[Any]] = [[] for _ in boxes]
    for (n, _), part in zip(images, box_content(shape, [image for _, image in images], ends)):
        found[n].append(part)
    return found


def _lengths(grid, box, ends, plane):
    """The length of a Box inside each cell, on each axis alone."""
    per_axis: list[Any] = [0., 0., 0.]
    images = _images(grid, box, plane)
    for a, (left, right) in enumerate(ends):
        for low, high in dict.fromkeys(image[a] for image in images):
            per_axis[a] = per_axis[a] + np.maximum(np.minimum(high, right) - np.maximum(low, left), 0.)
        per_axis[a] = np.minimum(per_axis[a], right - left)
    return per_axis


def _extents(factor, lengths):
    """The size of a Box on each axis, each line of cells along it weighted by the part of its section in the Box.

    ``factor`` None stands for one everywhere.
    """
    if factor is None:
        return tuple(float(np.sum(line)) for line in lengths)
    index = [np.flatnonzero(line) for line in lengths]
    part = factor[np.ix_(*index)]
    lines = [line[i] for line, i in zip(lengths, index)]
    found: list[float | None] = []
    for a, axes in enumerate(("ijk,i,j,k->", "ijk,j,i,k->", "ijk,k,i,j->")):
        b, c = (k for k in range(3) if k != a)
        area = float(np.sum(lines[b])) * float(np.sum(lines[c]))
        found.append(float(np.einsum(axes, part, *(lines[k] for k in (a, b, c)))) / area if area > 0 else None)
    return tuple(found)


def _nearest(grid, shapes, points):
    """Which body each sample belongs to."""
    from rfx._internal._periodic import periodic_sdf
    from rfx.geometry.smoothing import _get_sdf_fn
    x, y, z = points
    coords = x[:, None, None], y[None, :, None], z[None, None, :]
    owner = np.zeros(tuple(len(line) for line in points), dtype=np.int32)
    union = None
    for n, shape in enumerate(shapes):
        distance = np.asarray(periodic_sdf(grid, shape, coords, _get_sdf_fn(shape), xp=np))
        if union is not None:
            np.copyto(owner, n, where=distance < union)
        union = distance if union is None else np.minimum(union, distance)
    return owner


def _within(grid, first, second, cells):
    """For every pair of two lists of bodies, whether their bounds lie within this many of the largest cells."""
    from rfx._internal._periodic import _largest_cell

    def bounds(shapes):
        known = [declared_bounds(shape) for shape in shapes]
        return (np.array([(-np.inf,) * 3 if b is None else b[0] for b in known], dtype=float).reshape(-1, 3),
                np.array([(np.inf,) * 3 if b is None else b[1] for b in known], dtype=float).reshape(-1, 3))
    (low, high), (other_low, other_high) = bounds(first), bounds(second)
    margin = cells * float(_largest_cell(grid)) * (1 + 1e-6)
    near = np.ones((len(first), len(second)), dtype=bool)
    for a, axis in enumerate("xyz"):
        above, below = other_low[None, :, a] - high[:, None, a], low[:, None, a] - other_high[None, :, a]
        if axis in getattr(grid, "periodic_axes", ""):
            period = float(grid.domain[a])
            with np.errstate(invalid="ignore"):
                above = np.mod(other_low[None, :, a] - low[:, None, a], period) - (high - low)[:, None, a]
                below = np.mod(low[:, None, a] - other_low[None, :, a], period) - (other_high - other_low)[None, :, a]
            near &= ~((above > margin) & (below > margin))
        else:
            near &= ~((above > margin) | (below > margin))
    return near


def clusters(grid, shapes):
    """A number for each body, the same for bodies that can share a cell."""
    label = np.arange(len(shapes))
    near = _within(grid, shapes, shapes, 1.) if len(shapes) > 1 else np.ones((len(shapes),) * 2, dtype=bool)
    while True:
        joined = np.min(np.where(near, label[None, :], len(shapes)), axis=1, initial=len(shapes))
        if np.array_equal(joined, label):
            return label
        label = joined


def only_boxes(grid, shapes):
    """For each body its cluster, and whether that cluster holds Boxes alone."""
    label = clusters(grid, shapes)
    other = np.array([type(shape) is not Box for shape in shapes], dtype=bool)
    return label, ~np.isin(label, label[other])


def _continued(store, key, held, grid):
    """Note the faces of the domain beyond which a body goes on into the absorber."""
    faces = store.setdefault("smoothed_continued", {}).setdefault(key, {})
    for a, axis in enumerate("xyz"):
        for side, word in enumerate(("lo", "hi")):
            depth = getattr(grid, f"pad_{axis}_{word}")
            if depth and held(a, slice(-depth, None) if side else slice(0, depth)):
                faces[2 * a + side] = True


def record_fill(store, grid, solids, fraction, owner, component, drawn=None):
    """Divide the solved fill of one medium among the ``drawn`` bodies that the ``solids`` were joined from."""
    if getattr(grid, "is_2d", False) and component not in _SOLVED_IN_2D.get(grid.mode, range(4)):
        return
    ids = store["owners"]
    bodies = list(solids if drawn is None else drawn)
    cells = supports(grid, component)
    label, boxed = only_boxes(grid, [*bodies, *(solids if drawn is not None else ())])
    for own in np.unique(label[:len(bodies)]):
        together = tuple(ids[id(s)] for s, k in zip(bodies, label) if k == own and id(s) in ids)
        for key in together:
            store.setdefault("groups", {})[key] = together
    fraction = np.asarray(fraction, dtype=float)
    joined = [s for s, alone in zip(solids, boxed[-len(solids):]) if alone]
    x, y, z = (right - left for left, right in cells.whole)
    whole = np.zeros(cells.shape)
    for parts in _contents(grid, joined, cells.whole, cells.shape, cells.plane):
        for index, volume in parts:
            whole.flat[index] += volume
    rest = np.where(whole > 0, 0., fraction)
    factor = np.divide(fraction * (x[:, None, None] * y[:, None] * z), whole, out=np.zeros(cells.shape), where=whole > 0)

    total, reference = np.zeros(len(bodies)), np.full(len(bodies), np.nan)
    mine = np.flatnonzero(boxed[:len(bodies)])
    boxes = [bodies[n] for n in mine]
    exact = np.zeros(len(mine), dtype=bool)
    if component == 3:
        exact = ~_within(grid, boxes, store.get("curved", ()), EXACT_BOX_REACH).any(axis=1)
    for n, parts, sure in zip(mine, _contents(grid, boxes, cells.inside, cells.shape, cells.plane), exact):
        reference[n] = sum(float(np.sum(volume)) for _, volume in parts)
        total[n] = reference[n] if sure else sum(float(np.sum(factor.flat[index] * volume)) for index, volume in parts)
        key = ids.get(id(bodies[n]))
        if key is None:
            continue
        lengths = _lengths(grid, bodies[n], cells.whole, cells.plane)
        store.setdefault("extents", {}).setdefault(key, {})[component] = _extents(
            None if sure else factor, _lengths(grid, bodies[n], cells.inside, cells.plane))
        reach = [np.flatnonzero(line) for line in lengths]

        def held(a, there):
            lines = [np.intersect1d(line, np.arange(size)[there]) if b == a else line
                     for b, (line, size) in enumerate(zip(reach, cells.shape))]
            return bool(np.any(fraction[np.ix_(*lines)] > 0))
        _continued(store, key, held, grid)

    x, y, z = cells.widths
    rest *= x[:, None, None] * y[:, None] * z
    curved = ~boxed[:len(bodies)]
    if curved.any() or np.sum(rest) > 1e-6 * np.sum(total):
        nearest = np.asarray(owner) if drawn is None else _nearest(grid, bodies, cells.points)
        beside = np.bincount(nearest.ravel(), weights=rest.ravel(), minlength=len(bodies))
        beside[mine[exact]] = 0.
        total += beside
        for n in np.flatnonzero(curved):
            key = ids.get(id(bodies[n]))
            if key is not None:
                _continued(store, key, lambda a, there, n=n: bool(np.any(
                    (fraction > 0)[(slice(None),) * a + (there,)] & (nearest == n)[(slice(None),) * a + (there,)])), grid)
    for body, volume, share in zip(bodies, total, reference):
        if id(body) in ids:
            store.setdefault("filled", {}).setdefault(ids[id(body)], {})[component] = float(volume)
            if np.isfinite(share):
                store.setdefault("drawn", {}).setdefault(ids[id(body)], {})[component] = float(share)
