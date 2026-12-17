"""Opt-in edge placement with a hard minimum cell length."""

from numbers import Real
from typing import NamedTuple
import warnings

import numpy as np

from rfx import _edge_profile_search as search
from rfx.errors import ConfigurationWarning
from rfx.mesh_edges import EdgeAwareProfile, _chain_pairs, _today_profile


class DemotedEdge(NamedTuple):
    axis: str
    position: float
    metal_side: int
    node: float
    offset_cells: float


class _Cells(np.ndarray):
    demoted_edges: tuple[DemotedEdge, ...] = ()


def _seed_scales(edges, fixed, offset, dx, floor):
    """Try the nearest strip and gap fits to the requested lower bound."""
    scales = set()
    for i, k in _chain_pairs(edges, fixed, offset):
        span = edges[i+1].position - edges[i].position
        n = int(np.floor(span / floor - k + 1e-12))
        for count in (n-1, n):
            if count >= 0 and count+k > 0:
                size = span / (count+k)
                if floor <= size <= dx:
                    scales.add(size / dx)
    return sorted(scales, reverse=True)


def _relax(events, floor, ratio, axis):
    """A path crosses every face. Skipping an edge costs one lost constraint.

    At a fixed event the interval of possible outgoing widths is all the next
    run needs. An enclosing interval at lower or equal cost dominates. Visit
    candidate predecessors back to the previous mandatory event only.
    """
    stages = [[search._State(*search._bounds(events[0], floor))]]
    for j, right in enumerate(events[1:], 1):
        options = []
        for i in range(j-1, -1, -1):
            left = events[i]
            for state in stages[i]:
                loss = state.cost + j-i-1
                counts = search._count_window(left, right, state, floor, ratio, ramp_floor=floor)
                for count in counts:
                    path = search._project(left, right, state, count, floor, ratio)
                    if path is not None:
                        path.cost, path.event = loss, j
                        options.append(path)
            if left.edge is None:
                break
        stages.append(search._union(options, costs=True))
        if not stages[-1] and right.edge is None:
            raise ValueError(f"{axis}: no fill up to face {right.drawn!r} m satisfies "
                             "min_cell, dx, boundary_cell and max_ratio")
    final = min(stages[-1], key=lambda s: s.cost)
    kept, counts = [], []
    while final.parent is not None:
        kept.append(events[final.event])
        counts.append(final.count)
        final = final.parent
    kept.append(events[0])
    return list(reversed(kept)), list(reversed(counts))


def _fill(lo, hi, dx, fixed, edges, ratio, pin, offset, floor, axis):
    search._check_ceiling(lo, hi, dx, pin)
    tol = 1e-9 * dx
    if floor == dx and pin == dx:
        count = round((hi-lo) / dx)
        if count < 1 or any(abs((f-lo) - round((f-lo)/dx)*dx) > tol for f in fixed):
            raise ValueError(f"{axis}: faces {fixed!r} do not fit min_cell = dx = {dx!r} m")
        return np.full(count, dx)
    if abs(hi-lo-pin) <= tol and len(fixed) == 2:
        return np.array([pin])
    for scales in (None, _seed_scales(edges, fixed, offset, dx, floor)):
        if scales == []:
            continue
        try:
            inputs = lo, hi, dx, fixed, edges, ratio, pin, offset
            trial = _today_profile(*inputs) if scales is None else _today_profile(*inputs, scales=scales)
        except ValueError:
            continue
        if (trial.cells.min() >= floor and np.all(abs(trial.cells[[0, -1]]-pin) <= tol) and np.all(trial.cells[1:-1] <= dx + tol)
                and not _realized(lo, trial.cells, edges, offset, axis, tol).demoted_edges):
            return trial.cells.copy()
    interior = [face for face in fixed if abs(face-lo-pin) > tol and abs(hi-face-pin) > tol]
    events = search._events(lo, hi, dx, interior, edges, pin, offset)
    kept, counts = _relax(events, floor / dx, ratio, axis)
    minimum = sum(counts) + sum(not e.face for e in kept)
    search._check_ceiling(lo, hi, dx, pin, minimum=minimum)
    values, _ = search._whole_axis(kept, counts, floor / dx, ratio)
    return values * dx


def _realized(lo, cells, edges, offset, axis, tol):
    nodes = lo + np.r_[0., np.cumsum(cells)]
    widths, ends, losses = [], [], []
    for edge in edges:
        side = edge.metal_side
        pos = edge.position
        if side == 1:
            i = int(np.searchsorted(nodes, pos - tol))
            outside = max(0, i-1)
        else:
            i = int(np.searchsorted(nodes, pos + tol, side="right")) - 1
            outside = min(i, len(cells)-1)
        node, width = float(nodes[i]), float(cells[outside])
        actual = 0.0 if abs(node-pos) <= tol else side * (node - pos) / width
        widths.append(width)
        ends.append(node)
        if abs(actual-offset) > 1e-9:
            losses.append(DemotedEdge(axis, pos, side, node, actual))
    annotated = cells.view(_Cells)
    annotated.demoted_edges = tuple(losses)
    return EdgeAwareProfile(annotated, nodes, tuple(ends), tuple(widths))


def validate_floor(axis, fixed, dx, floor):
    if (isinstance(floor, bool) or not isinstance(floor, Real)
            or not np.isfinite(float(floor)) or not 0 < float(floor) <= dx):
        raise ValueError(f"{axis}: need 0 < min_cell={floor!r} <= dx={dx!r} m")
    floor = float(floor)
    for left, right in zip(fixed, fixed[1:]):
        if right-left < floor - 8*np.spacing(max(abs(left), abs(right), floor)):
            raise ValueError(f"{axis}: faces {left!r} and {right!r} m closer than min_cell={floor!r} m")
    return floor


def build_with_floor(lo, hi, dx, fixed, edges, ratio, boundary, offset, floor):
    axis = search._REQUEST.get()[0]
    pin = dx if boundary is None else float(boundary)
    floor = validate_floor(axis, fixed, dx, floor)
    if not np.isfinite(pin) or pin < floor:
        raise ValueError(f"{axis}: boundary_cell={pin!r} must be at least min_cell={floor!r} m")
    cells = _fill(lo, hi, dx, fixed, edges, ratio, pin, offset, floor, axis)
    tol = 1e-9 * dx
    if np.any(cells < floor-tol) or np.any(abs(cells[[0,-1]]-pin) > tol):
        raise RuntimeError(f"{axis}: floor or end pin violated by the cell construction")
    cells = np.maximum(cells, floor)
    cells[0] = cells[-1] = pin
    result = _realized(lo, cells, edges, offset, axis, tol)
    if (not np.isfinite(cells).all() or np.any(cells[1:-1] > dx+tol)
            or np.any(cells[1:] > ratio*cells[:-1] + tol)
            or np.any(cells[:-1] > ratio*cells[1:] + tol)
            or abs(result.nodes[-1] - hi) > tol
            or any(np.min(abs(result.nodes - f)) > tol for f in fixed)):
        raise RuntimeError(f"{axis}: realized profile failed the face or ratio checks")
    for loss in result.demoted_edges:
        warnings.warn(f"{axis} sheet edge drawn at {loss.position:.12g} m ends on node "
                      f"{loss.node:.12g} m, offset {loss.offset_cells:.9g} cells "
                      f"(requested {offset:g}) with min_cell={floor:.12g} m",
                      ConfigurationWarning, stacklevel=3)
    return result
