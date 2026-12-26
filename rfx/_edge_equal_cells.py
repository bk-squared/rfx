"""Meshes with equal cells beside every sheet edge, where the edge rule holds.

Each free edge gets a run of four equal cells around its last metal node, and
each sheet plane, when asked, one equal cell on either side. The runs become
uniform blocks of :func:`rfx.mesh_edges.edge_aware_profile`; the cells between
them come from the same construction and search as before.
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np

from rfx.errors import RfxRefusal
from rfx.mesh_edges import (
    EDGE_OFFSET, EdgeAwareProfile, _block_profile, _UniformBlock, edge_offset_rule)

_REACH = 14
_CEILINGS = (1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2)


class EqualCells(NamedTuple):
    """A place that needs ``half`` equal cells on each side of its node.

    A sheet edge has ``side`` = +1 or -1 (the side its metal lies on) and
    ``normal``, the cell normal to the sheet; ``solids`` are the faces of the
    solids that touch the sheet there. A sheet plane has ``side`` = 0 and may
    prescribe its ``cell``.
    """

    position: float
    side: int
    normal: float
    half: int
    cell: float | None = None
    solids: tuple = ()

    def node(self, cell):
        """The node this place needs when its cells are ``cell`` wide.

        A solid that ends between those cells changes the material beside
        the edge. The rule does not apply there and the size reports use
        ``EDGE_OFFSET``, so the node lies that far inside.
        """
        if not self.side:
            return self.position
        node = self.position + self.side * cell * edge_offset_rule(cell, self.normal)
        return self.position + self.side * cell * EDGE_OFFSET if self._ends_beside(node, cell) else node

    def _ends_beside(self, node, cell):
        """Whether a solid ends between two of the equal cells around ``node``."""
        return any(abs(face - node) < (self.half - 0.5) * cell for face in self.solids)

    def as_reported(self, cell):
        """Whether the size reports use at :meth:`node` the offset that placed it.

        The two offsets put the node at two places, and a solid's end can lie
        among the equal cells of one of them only.
        """
        by_rule = self.position + self.side * cell * edge_offset_rule(cell, self.normal)
        return not self.side or (self._ends_beside(self.node(cell), cell)
                                 == self._ends_beside(by_rule, cell))


def sheet_edge(edge, normal, solids=()):
    """The equal cells of one ``SheetEdge``: two on each side."""
    return EqualCells(edge.position, edge.metal_side, float(normal), 2, None, tuple(solids))


def sheet_plane(position, cell=None):
    """The equal cells of one sheet plane on its normal axis."""
    return EqualCells(float(position), 0, 0.0, 1, cell)


def _fills(span, left, right, dx, cap, tol):
    """Whether cells can fill ``span`` between two given cells (or none)."""
    if span <= tol:
        return span >= -tol and (left is None or right is None
                                 or max(left, right) <= min(left, right) * cap * (1 + 1e-9))
    most = int(np.ceil(span / dx)) + int(np.ceil(2 * np.log(50.0) / np.log(cap))) + 2
    for count in range(max(1, int(np.floor(span / dx))), most + 1):
        steps = np.arange(1, count + 1)
        small, large = np.zeros(count), np.full(count, dx)
        for cell, distance in ((left, steps), (right, count + 1 - steps)):
            if cell is not None:
                small = np.maximum(small, cell / cap**distance)
                large = np.minimum(large, cell * cap**distance)
        if np.all(small <= large * (1 + 1e-12)) and small.sum() <= span + tol and large.sum() >= span - tol:
            return True
    return False


def _runs(places, cells, given, faces, lo, hi, dx, cap, pin):
    """The uniform runs for these cells, or None when they do not fit."""
    tol = 1e-9 * dx
    nodes = [place.node(cell) for place, cell in zip(places, cells)]
    for i, (place, cell, node) in enumerate(zip(places, cells, nodes)):
        if place.side and (abs(node - place.position) >= cell * (1 - 1e-6)
                           or not place.as_reported(cell)):
            return None
        if i and node - nodes[i - 1] < (
                2 if place.side and places[i - 1].side else 1) * max(cell, cells[i - 1]) - tol:
            return None
    raw = sorted([(node - place.half * cell, node + place.half * cell, cell)
                  for place, cell, node in zip(places, cells, nodes)]
                 + [tuple(block) for block in given])
    runs: list[list[float]] = []
    for start, stop, cell in raw:
        if runs and start < runs[-1][1] - tol:
            steps = (start - runs[-1][0]) / cell
            if abs(cell - runs[-1][2]) > 1e-9 * cell or abs(steps - round(steps)) > 1e-6:
                return None
            runs[-1][1] = max(runs[-1][1], stop)
        else:
            runs.append([start, stop, cell])
    if runs[0][0] < lo - tol or runs[-1][1] > hi + tol:
        return None
    outside: list[float] = []
    for face in faces:
        for run in runs:
            for end in (0, 1):
                if abs(face - run[end]) <= tol:
                    run[end] = face
        holder = next((r for r in runs if r[0] <= face <= r[1]), None)
        if holder is None:
            outside.append(face)
        elif abs(face - (holder[0] + round((face - holder[0]) / holder[2]) * holder[2])) > 1e-12:
            return None
    ends: list[tuple] = sorted(
        [(face, face, None) for face in outside] + [(a, b, cell) for a, b, cell in runs])
    for (_, start, left), (stop, _, right) in zip(ends, ends[1:]):
        span = stop - start
        if pin is not None and start == lo and left is None:
            span, left = span - pin, pin
        if pin is not None and stop == hi and right is None:
            span, right = span - pin, pin
        if not _fills(span, left, right, dx, cap, tol):
            return None
    return [_UniformBlock(a, b, (b - a) / round((b - a) / cell)) for a, b, cell in runs]


def _exact_cells(places, faces, dx, floor):
    """Cells that put whole numbers of them between two places or a face."""
    found = set()

    def solve(distance):
        for count in range(1, _REACH + 1):
            if distance(dx) >= count * dx:
                if distance(dx) == count * dx:
                    found.add(dx)
                continue
            low, high = 0.0, dx
            for _ in range(100):
                middle = 0.5 * (low + high)
                if middle in (low, high):
                    break
                low, high = (middle, high) if distance(middle) >= count * middle else (low, middle)
            if low >= floor:
                found.add(low)

    for first, second in zip(places, places[1:]):
        solve(lambda cell, a=first, b=second: b.node(cell) - a.node(cell) if cell else b.position - a.position)
    for place in places:
        for face in faces:
            if abs(face - place.position) <= _REACH * dx:
                solve(lambda cell, p=place, f=face:
                      abs(f - p.node(cell)) if cell else abs(f - p.position))
    return found


def _choose(places, given, faces, lo, hi, dx, cap, pin, ceiling):
    """The largest equal cell each group of neighbouring places can have."""
    groups: list[list[EqualCells]] = []
    for place in places:
        if groups and place.position - groups[-1][-1].position <= _REACH * dx:
            groups[-1].append(place)
        else:
            groups.append([place])
    cells: list[float] = []
    for group in groups:
        fixed = {place.cell for place in group if place.cell is not None}
        if fixed:
            candidates = sorted(fixed)
        else:
            floor = 0.1 * dx
            steps = dx * 0.97 ** np.arange(int(np.log(10.0) / -np.log(0.97)) + 1)
            candidates = sorted({*map(float, steps), *_exact_cells(group, faces, dx, floor)},
                                reverse=True)
        choice = next((cell for cell in candidates
                       if (fixed or cell <= ceiling * (1 + 1e-12)) and _runs(
                           group, [cell] * len(group), given, faces, lo, hi, dx, cap, pin) is not None), None)
        if choice is None:
            return None, group
        cells += [choice] * len(group)
    return cells, None


def equal_cell_profile(lo, hi, dx, faces, places, cap, pin, given=()):
    """An ``EdgeAwareProfile`` with equal cells beside every place.

    ``faces`` include both ends of the axis. The largest equal cells that fit
    are taken first and made smaller while the rest of the axis cannot close.
    """
    places = sorted(places, key=lambda place: place.position)
    stuck = places
    for scale in _CEILINGS:
        cells, group = _choose(places, given, faces, lo, hi, dx, cap, pin, scale * dx)
        if cells is None:
            stuck = group
            continue
        runs = _runs(places, cells, given, faces, lo, hi, dx, cap, pin)
        if runs is None:
            continue
        try:
            profile = _block_profile(lo, hi, dx, faces, [], cap, pin, 0.0, runs)
        except ValueError:
            continue
        result = _checked(profile, places, cells, faces, hi, dx, cap)
        if result is not None:
            return result
    listed = ", ".join(f"{place.position:.6g}" for place in stuck)
    raise RfxRefusal(
        f"No mesh with cells up to {dx:.6g} m has equal cells beside the sheet "
        f"{'edges' if stuck[0].side else 'planes'} at [{listed}] m, "
        + ("two on each side of each edge. " if stuck[0].side else "one on each side of each plane. ")
        + ("Use a smaller cell normal to the sheet, raise" if stuck[0].side else "Raise")
        + " max_ratio, lower dx, move the nearest face or edge, or leave the equal cells out. "
          "An edge must lie less than one cell past its last node: the cell normal to the "
          "sheet may be at most 3.8 times the cell across the edge.")


def _checked(profile, places, cells, faces, hi, dx, cap):
    """The profile with its sheet nodes, after reading back every condition."""
    nodes, sizes = profile.nodes, np.asarray(profile.cells)
    ratios = sizes[1:] / sizes[:-1]
    if (abs(nodes[-1] - hi) > 1e-12 * max(1.0, abs(hi)) + 1e-15
            or np.any(np.maximum(ratios, 1 / ratios) > cap + 1e-9)
            or any(np.min(np.abs(nodes - face)) > 1e-12 for face in faces)):
        return None
    ends, widths = [], []
    for place, cell in zip(places, cells):
        node = place.node(cell)
        i = int(np.argmin(np.abs(nodes - node)))
        beside = sizes[max(i - place.half, 0):i + place.half]
        if (abs(nodes[i] - node) > 1e-9 * dx or len(beside) != 2 * place.half
                or np.any(np.abs(beside - cell) > 1e-9 * dx)):
            return None
        if place.side:
            ends.append(float(nodes[i]))
            widths.append(float(cell))
    return EdgeAwareProfile(profile.cells, nodes, tuple(ends), tuple(widths))
