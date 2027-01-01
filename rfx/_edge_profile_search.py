"""Linear interval projections for edge-aware axes, in units of target dx."""

from __future__ import annotations

from dataclasses import dataclass
from contextlib import contextmanager
from contextvars import ContextVar
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR, localcontext
from math import ceil, log
from typing import TYPE_CHECKING

import numpy as np

from rfx.errors import EdgeAwareProfileRefusal

if TYPE_CHECKING:
    from rfx.mesh_edges import _UniformBlock


_FLOOR = 0.1
_WINDOW_FLOOR = 0.1
_CEILING = 1.0
_OPTIONS = {"primal_feasibility_tolerance": 1e-10, "dual_feasibility_tolerance": 1e-10}
_REQUEST = ContextVar("edge_profile_request", default=("unspecified", False))


@contextmanager
def _axis_call(axis):
    token = _REQUEST.set((axis, True))
    try:
        yield
    finally:
        _REQUEST.reset(token)


@dataclass(frozen=True)
class _Event:
    position: float
    left: float = 0.0
    right: float = 0.0
    pin: float | None = None
    edge: int | None = None
    drawn: float | None = None
    block: _UniformBlock | None = None

    @property
    def face(self):
        return self.pin is None and self.edge is None


@dataclass
class _State:
    low: float
    high: float
    cost: int = 0
    parent: _State | None = None
    count: int = 0
    event: int = 0


def _solve(objective, inequalities, limits, equalities, targets, bounds, *, allow_unbounded=False):
    from scipy.optimize import linprog
    try:
        result = linprog(
            np.asarray(objective, dtype=np.float64),
            A_ub=_matrix(inequalities, len(bounds)) if len(inequalities) else None,
            b_ub=np.asarray(limits, dtype=np.float64) if len(limits) else None,
            A_eq=_matrix(equalities, len(bounds)) if len(equalities) else None,
            b_eq=np.asarray(targets, dtype=np.float64) if len(targets) else None,
            bounds=bounds, method="highs-ds", options=_OPTIONS,
        )
    except ValueError as exc:
        raise RuntimeError(f"edge-aware linear solve rejected its structure: {exc}") from exc
    if result.status == 2:
        return None
    if result.status == 3 and allow_unbounded:
        return result
    if not result.success:
        raise RuntimeError(f"edge-aware linear solve failed: {result.message}")
    return result


def _matrix(rows, size):
    from scipy.sparse import csr_matrix
    values, columns, starts = [], [], [0]
    for row in rows:
        for index, value in row.items():
            if value:
                columns.append(index)
                values.append(value)
        starts.append(len(values))
    return csr_matrix((values, columns, starts), shape=(len(rows), size), dtype=np.float64)


def _check_ceiling(lo, hi, dx, boundary_cell, *, minimum=0):
    from rfx.model.graded_profile import _MAX_PROFILE_CELLS

    free = hi - lo - (2.0 * boundary_cell if boundary_cell is not None else 0.0)
    count = max(minimum, max(0, ceil(free / dx - 1e-9)) + (2 if boundary_cell is not None else 0))
    if count > _MAX_PROFILE_CELLS:
        raise ValueError(
            f"band profile would need {count} cells, more than the "
            f"{_MAX_PROFILE_CELLS} cell ceiling (a sliver segment or a "
            "ratio close to 1 is driving the count)")


def _bounds(event, floor):
    return (event.pin, event.pin) if event.pin is not None else (floor, _CEILING)


def _events(lo, hi, dx, faces, edges, boundary_cell, edge_offset, blocks=()):
    """Represent a uniform run by one pinned width at its midpoint.

    Each neighbouring length equation consumes half the run. The two
    seam ratios see its actual cell width. Repetition adds no variation
    and adds a constant to every path cost.
    """
    pin = None if boundary_cell is None else boundary_cell / dx
    first = None if blocks and blocks[0].lo == lo else pin
    last = None if blocks and blocks[-1].hi == hi else pin
    events = [_Event(0.0, right=float(first is not None), pin=first, drawn=lo)]
    events.extend(_Event((face - lo) / dx, drawn=float(face))
                  for face in sorted(set(faces)) if lo < face < hi
                  and not any(block.covers(face) for block in blocks))
    for block in blocks:
        half = block.count / 2
        mid = block.lo + half * block.cell
        events.append(_Event((mid - lo) / dx, half, half, block.cell / dx,
                             drawn=mid, block=block))
    for index, edge in enumerate(edges):
        left = edge_offset if edge.metal_side == -1 else 1.0 - edge_offset
        events.append(_Event((edge.position - lo) / dx, left, 1.0 - left,
                             edge=index, drawn=float(edge.position)))
    events.append(_Event((hi - lo) / dx, left=float(last is not None),
                         pin=last, drawn=hi))
    def order(event):
        side = -1 if event.edge is not None and event.left == 1.0 else 0
        if event.edge is not None and event.left == 0.0:
            side = 1
        return event.position, side

    return sorted(events, key=order)


def _count_window(left, right, state, floor, ratio, *, ramp_floor=_WINDOW_FLOOR):
    """Shortest/longest residual fills, plus a full floor-to-cap ramp per end."""
    gap = right.position - left.position
    right_low, right_high = _bounds(right, floor)
    longest = gap - left.right * state.low - right.left * right_low
    if not np.isfinite(_CEILING):
        return range(max(0, int(np.floor(longest / max(floor, _WINDOW_FLOOR) + 1e-9))) + 1)
    shortest = gap - left.right * state.high - right.left * right_high
    ramp = ceil(log(_CEILING / ramp_floor) / log(ratio))

    def fewest(length):
        count = max(0, ceil(length / _CEILING - 1e-12))
        while True:
            largest = sum(min(_CEILING, state.high * ratio**min(i + 1, ramp),
                              right_high * ratio**min(count - i, ramp))
                          for i in range(count))
            if largest >= length - 1e-12:
                return count
            count += 1

    first = fewest(shortest)
    last = fewest(longest) + 2 * ramp + 1
    if floor > 0.0:
        last = min(last, max(0, int(np.floor(longest / floor + 1e-9))))
    return range(first, last + 1)


def _run_problem(left, right, state, count, floor, ratio, *, external=False, length=True):
    size = count + 2
    bounds = [(state.low, state.high), *[(floor, _CEILING)] * count, _bounds(right, floor)]
    inequalities, limits = [], []
    for index in range(size - 1):
        for a, b in ((index, index + 1), (index + 1, index)):
            inequalities.append({a: 1.0, b: -ratio})
            limits.append(0.0)
    equalities, targets = [], []
    span = np.ones(size)
    span[0], span[-1] = left.right, right.left
    if length:
        equalities.append(dict(enumerate(span)))
        targets.append(right.position - left.position)
    if right.face and not external:
        equalities.append({size - 1: 1.0, size - 2: -1.0})
        targets.append(0.0)
    return inequalities, limits, equalities, targets, bounds, span


def _project(left, right, state, count, floor, ratio):
    inequalities, limits, equalities, targets, bounds, _ = _run_problem(
        left, right, state, count, floor, ratio,
    )
    objective = np.zeros(count + 2)
    objective[-1] = 1.0
    low = _solve(objective, inequalities, limits, equalities, targets, bounds)
    if low is None:
        return None
    high = _solve(-objective, inequalities, limits, equalities, targets, bounds)
    if high is None:
        raise RuntimeError("edge-aware projection lost a feasible interval")
    lower, upper = float(low.x[-1]), float(high.x[-1])
    if lower > upper + 1e-9:
        raise RuntimeError("edge-aware interval has reversed endpoints")
    return _State(min(lower, upper), max(lower, upper),
                  state.cost + count + int(not right.face), state, count)


@dataclass(frozen=True)
class _RunBounds:
    low: float
    high: float
    minimum_span: float
    slack: float


def _projection_guard(count):
    """Allow ten primal feasibility tolerances per width before bypassing HiGHS."""
    return (count + 2) * 10 * _OPTIONS["primal_feasibility_tolerance"]


def _envelope(left, right, state, count, floor, ratio):
    """Intersect the span bounds for each split between a left prefix and a right ratio ramp."""
    gap = right.position - left.position
    low, high = state.low, state.high
    if low < floor or 0 < left.right <= 1e-9 or 0 < right.left <= 1e-9:
        return _RunBounds(low, high, 0.0, 0.0)
    shortest, longest = left.right * low, left.right * high
    prefixes = [(0.0, 0.0), (shortest, longest)]
    for _ in range(count):
        low = max(floor, low / ratio)
        high = min(_CEILING, high * ratio)
        if low > high:
            return _RunBounds(low, high, 0.0, high - low)
        shortest += low
        longest += high
        prefixes.append((shortest, longest))

    step = 1.0 if right.face else ratio
    lower, upper = _bounds(right, floor)
    lower, upper = max(lower, low / step), min(upper, high * step)
    if lower > upper:
        return _RunBounds(lower, upper, 0.0, upper - lower)
    end_low, end_high = lower, upper
    minimum, maximum = 0.0, float("inf")
    down = up = right.left
    growth = step
    for i, (shortest, longest) in enumerate(reversed(prefixes)):
        minimum = max(minimum, shortest + down * end_low)
        maximum = min(maximum, longest + up * end_high)
        if down:
            upper = min(upper, (gap - shortest) / down)
            lower = max(lower, (gap - longest) / up)
        if growth * end_low >= max(_CEILING, state.high) and end_high <= growth * min(floor, state.low):
            break
        weight = left.right if i == count else 1.0
        down += weight / growth
        up += weight * growth
        growth *= ratio
    return _RunBounds(lower, upper, minimum, min(gap - minimum, maximum - gap))


def _union(states, costs):
    if costs:
        kept: list[_State] = []
        for state in sorted(states, key=lambda s: (s.cost, s.low, -s.high)):
            if not any(old.cost <= state.cost and old.low <= state.low and old.high >= state.high
                       for old in kept):
                kept.append(state)
        return kept
    merged: list[_State] = []
    for state in sorted(states, key=lambda s: s.low):
        if merged and state.low <= merged[-1].high:
            merged[-1].high = max(merged[-1].high, state.high)
        else:
            merged.append(_State(state.low, state.high))
    return merged


def _forward(events, floor, ratio, *, costs=False, exact=False):
    low, high = _bounds(events[0], floor)
    if low < floor or high < low:
        return [[] for _ in events]
    stages = [[_State(low, high, int(not events[0].face))]]
    for left, right in zip(events, events[1:]):
        projected = []
        bottom, top = _bounds(right, floor)
        full_cost = float("inf")
        for state in stages[-1]:
            for count in _count_window(left, right, state, floor, ratio):
                if state.cost + count + int(not right.face) >= full_cost:
                    break
                bounds = _envelope(left, right, state, count, floor, ratio)
                guard = _projection_guard(count)
                if bounds.slack < -guard:
                    continue
                if costs or exact or bounds.low > bounds.high or bounds.slack <= guard:
                    interval = _project(left, right, state, count, floor, ratio)
                else:
                    interval = _State(bounds.low, bounds.high)
                if interval is not None:
                    projected.append(interval)
                    if interval.low == bottom and interval.high == top:
                        full_cost = interval.cost if costs else 0
                        break
        stages.append(_union(projected, costs))
    return stages


def _backward(events, floor, ratio):
    mirrored = [_Event(-event.position, event.right, event.left, event.pin, event.edge, event.drawn)
                for event in reversed(events)]
    return list(reversed(_forward(mirrored, floor, ratio)))


def _exact_vertex(result, inequalities, limits, equalities, targets, bounds):
    """Re-solve every equality and active ratio/cell bound as one float64 system."""
    from scipy.sparse import vstack
    from scipy.sparse.csgraph import structural_rank
    from scipy.sparse.linalg import lsqr
    matrix = _matrix(inequalities, len(bounds))
    limits = np.asarray(limits, dtype=np.float64)
    scale = np.maximum(np.abs(limits), np.asarray(abs(matrix).multiply(abs(result.x)).max(axis=1).toarray()).ravel())
    active = abs(matrix @ result.x - limits) <= 1e-9 * np.maximum(scale, np.finfo(float).tiny)
    rows, rhs = [], list(targets) + list(limits[active])
    for index, (low, high) in enumerate(bounds):
        for bound in (low, high):
            if bound is not None and np.isfinite(bound) and abs(result.x[index] - bound) <= 1e-9 * max(abs(bound), np.finfo(float).tiny):
                rows.append({index: 1.0})
                rhs.append(bound)
    matrix = vstack((_matrix(equalities, len(bounds)), matrix[active], _matrix(rows, len(bounds))), format="csr")
    target = np.asarray(rhs, dtype=np.float64)
    try:
        exact = lsqr(matrix, target, atol=1e-14, btol=1e-14, iter_lim=20 * len(bounds))[0]
    except np.linalg.LinAlgError as exc:
        raise RuntimeError(f"edge-aware active vertex solve failed: {exc}") from exc
    if structural_rank(matrix) != len(bounds) or np.max(np.abs(matrix @ exact - target)) > 1e-9:
        raise RuntimeError("edge-aware active vertex system is inconsistent or singular")
    return exact


def _whole_axis(events, counts, floor, ratio):
    bounds: list[tuple[float, float | None]] = []
    spans, edge_indices = [], {}
    if not events[0].face:
        bounds.append(_bounds(events[0], floor))
    for left, right, count in zip(events, events[1:], counts):
        terms = {}
        if left.right:
            terms[len(bounds) - 1] = left.right
        for _ in range(count):
            terms[len(bounds)] = 1.0
            bounds.append((floor, _CEILING))
        if not right.face:
            terms[len(bounds)] = right.left
            if right.edge is not None:
                edge_indices[right.edge] = len(bounds)
            bounds.append(_bounds(right, floor))
        spans.append((terms, right.position - left.position))
    cell_count = len(bounds)
    bounds.append((floor, _CEILING))
    equalities, targets = [], []
    for terms, gap in spans:
        equalities.append(terms)
        targets.append(gap)
    inequalities, limits = [], []
    for index in range(cell_count - 1):
        for a, b in ((index, index + 1), (index + 1, index)):
            inequalities.append({a: 1.0, b: -ratio})
            limits.append(0.0)
    for index in range(cell_count):
        inequalities.append({cell_count: 1.0, index: -1.0})
        limits.append(0.0)
    objective = np.zeros(cell_count + 1)
    objective[-1] = -1.0
    result = _solve(objective, inequalities, limits, equalities, targets, bounds)
    if result is None:
        raise RuntimeError("edge-aware interval path has no whole-axis vertex")
    exact = _exact_vertex(result, inequalities, limits, equalities, targets, bounds)
    floor_star = max(floor, min(float(exact[-1]), *(high for _, high in bounds[:-1] if high is not None)))
    bounds = [(max(low, floor_star), high) for low, high in bounds[:-1]]
    inequalities = inequalities[:2 * (cell_count - 1)]
    limits = limits[:2 * (cell_count - 1)]
    for index in range(cell_count - 1):
        for sign in (-1.0, 1.0):
            inequalities.append({index: sign, index + 1: -sign, cell_count + index: -1.0})
            limits.append(0.0)
    bounds.extend([(0.0, None)] * (cell_count - 1))
    objective = np.concatenate((np.zeros(cell_count), np.ones(cell_count - 1)))
    result = _solve(objective, inequalities, limits, equalities, targets, bounds)
    if result is None:
        raise RuntimeError("edge-aware total-variation stage lost its optimal floor")
    exact = _exact_vertex(result, inequalities, limits, equalities, targets, bounds)
    return exact[:cell_count], edge_indices


def _expand_blocks(cells, indices, events, counts):
    """Expand each pinned variable directly in metres, preserving its bits."""
    repeats = np.ones(cells.size, dtype=int)
    index = int(not events[0].face)
    for event, count in zip(events[1:], counts):
        index += count
        if event.block is not None:
            cells[index] = event.block.cell
            repeats[index] = event.block.count
        index += int(not event.face)
    starts = np.cumsum(repeats) - repeats
    return np.repeat(cells, repeats), {k: int(starts[i]) for k, i in indices.items()}


def _search_cells(lo, hi, dx, faces, edges, ratio, boundary_cell, edge_offset, *,
                  feasible_only=False, blocks=()):
    """Return cells in metres and edge indices, or None for an empty feasible set."""
    _check_ceiling(lo, hi, dx, boundary_cell)
    events = _events(lo, hi, dx, faces, edges, boundary_cell, edge_offset, blocks)
    if blocks:
        axis = _REQUEST.get()[0]
        for block in blocks:
            if (boundary_cell is not None and block.cell != boundary_cell
                    and (block.lo == lo or block.hi == hi)):
                end = events[0] if block.lo == lo else events[-1]
                raise _block_refusal(axis, block, end, end,
                                     f"boundary_cell={boundary_cell!r}")
        for i, event in enumerate(events):
            if event.pin is not None and event.pin < _FLOOR:
                block = event.block or (blocks[0] if i == 0 else blocks[-1])
                j = max(0, i - 1)
                raise _block_refusal(axis, block, events[j], events[j + 1],
                                     f"the dx/10 search floor of {dx / 10!r} m")
    extra = sum(block.count - 1 for block in blocks)
    minimum = int(not events[0].face) + sum(
        _count_window(left, right, _State(*_bounds(left, _FLOOR)), _FLOOR, ratio).start
        + int(not right.face) for left, right in zip(events, events[1:])
    )
    _check_ceiling(lo, hi, dx, boundary_cell, minimum=minimum + extra)
    forward = _forward(events, _FLOOR, ratio)
    backward = _backward(events, _FLOOR, ratio)
    if bool(forward[-1]) != bool(backward[0]):
        raise RuntimeError("forward and mirrored backward feasibility disagree")
    if blocks and not forward[-1]:
        i = next(i for i, stage in enumerate(forward) if not stage)
        left, right = events[i - 1:i + 1]
        block = left.block or right.block or min(
            blocks, key=lambda u: min(abs(u.hi - left.drawn), abs(u.lo - right.drawn)))
        raise _block_refusal(axis, block, left, right,
                             f"max_ratio={ratio}, dx={dx}, edge_offset={edge_offset}")
    if not forward[-1]:
        return None
    if feasible_only:
        return True
    low, high = _FLOOR, min(_CEILING, (hi - lo) / dx)
    if blocks:
        high = min(high, *(e.pin for e in events if e.pin is not None))
    while high - low > 1e-6:
        middle = (low + high) / 2.0
        if _forward(events, middle, ratio)[-1]:
            low = middle
        else:
            high = middle
    final = _forward(events, low, ratio, costs=True)[-1]
    if not final:
        raise RuntimeError(f"edge-aware final interval set is empty: drawing={(lo, hi, faces, edges)!r}")
    state = min(final, key=lambda item: item.cost)
    _check_ceiling(lo, hi, dx, boundary_cell, minimum=state.cost + extra)
    counts = []
    while state.parent is not None:
        counts.append(state.count)
        state = state.parent
    counts.reverse()
    cells, edge_indices = _whole_axis(events, counts, low, ratio)
    if blocks:
        return _expand_blocks(cells * dx, edge_indices, events, counts)
    return cells * dx, edge_indices


def _search_profile(lo, hi, dx, faces, edges, ratio, boundary_cell, edge_offset, *,
                    axis="unspecified", blocks=()):
    from rfx.mesh_edges import EdgeAwareProfile

    drawing = f"[{lo!r}, {hi!r}], faces={faces!r}, sheet_edges={edges!r}, dx={dx!r}"
    try:
        found = _search_cells(lo, hi, dx, faces, edges, ratio, boundary_cell,
                              edge_offset, blocks=blocks)
        if found is None:
            return None
        cells, indices = found
        cells = np.asarray(cells, dtype=np.float64)
        if boundary_cell is not None:
            cells[0] = cells[-1] = boundary_cell
        nodes = lo + np.concatenate(([0.0], np.cumsum(cells)))
        tol = 1e-9 * dx
        face_tol = max(tol, 1e-12) if blocks else tol
        allowed = np.full(cells.size, _CEILING * dx)
        if boundary_cell is not None:
            allowed[0] = allowed[-1] = max(dx, boundary_cell)
        valid = (
            np.all(np.isfinite(cells)) and np.all(cells >= _FLOOR * dx * (1.0 - 1e-9))
            and np.all(cells <= allowed + tol)
            and np.all(cells[1:] <= ratio * cells[:-1] * (1.0 + 1e-9))
            and np.all(cells[:-1] <= ratio * cells[1:] * (1.0 + 1e-9))
            and abs(nodes[-1] - hi) <= tol
            and all(np.min(np.abs(nodes - face)) <= face_tol for face in faces)
        )
        ends, edge_cells = [], []
        for index, edge in enumerate(edges):
            cell_index = indices[index]
            inside = nodes[cell_index + int(edge.metal_side == 1)]
            size = cells[cell_index]
            valid = valid and abs(inside - edge.metal_side * edge_offset * size - edge.position) <= tol
            ends.append(float(inside))
            edge_cells.append(float(size))
        if not valid or len(set(indices.values())) != len(edges):
            raise RuntimeError("the feasible vertex failed the profile checks")
        return EdgeAwareProfile(cells, nodes, tuple(ends), tuple(edge_cells))
    except RuntimeError as exc:
        raise RuntimeError(f"edge-aware search internal error on axis {axis}: {drawing}: {exc}") from exc


def _route_builds(drawings, candidate, ratio, pin, edge_offset, *, exact=False):
    from rfx.mesh_edges import _today_profile, edge_aware_profile

    for axis, lo, hi, faces, edges in drawings:
        ordered = sorted(edges, key=lambda edge: edge.position)
        try:
            if exact:
                with _axis_call(axis):
                    edge_aware_profile(lo, hi, candidate, faces=faces, sheet_edges=ordered,
                                       max_ratio=ratio, boundary_cell=pin, edge_offset=edge_offset)
                continue
            _today_profile(lo, hi, candidate, sorted({lo, hi, *faces}), ordered,
                           ratio, pin, edge_offset)
        except ValueError:
            if exact:
                return False
            try:
                _check_ceiling(lo, hi, candidate, pin)
            except ValueError:
                return False
            try:
                feasible = _search_cells(lo, hi, candidate, faces, ordered, ratio, pin,
                                         edge_offset, feasible_only=True)
            except ValueError:
                return False
            except RuntimeError as exc:
                raise RuntimeError(f"route search failed on axis {axis}, drawing="
                                   f"{(lo, hi, faces, edges)!r}: {exc}") from exc
            if not feasible:
                return False
    return True


def _find_route(drawings, dx, ratio, boundary_cell, edge_offset, *, pins_x=False):
    """Scan one axis group, retaining its building end through 12 bisections."""
    def pin(candidate):
        return dx if pins_x else candidate if boundary_cell is None else float(boundary_cell)

    def builds(candidate):
        return _route_builds(drawings, candidate, ratio, pin(candidate), edge_offset)

    if builds(dx):
        if not _route_builds(drawings, dx, ratio, pin(dx), edge_offset, exact=True):
            raise RuntimeError(f"route feasibility lost its profile: drawing={drawings!r}")
        return dx, pin(dx)
    refused = dx
    for step in range(1, 51):
        candidate = dx * (1.0 - 0.01 * step)
        if builds(candidate):
            building = candidate
            for _ in range(12):
                middle = (building + refused) / 2.0
                if builds(middle):
                    building = middle
                else:
                    refused = middle
            if not _route_builds(drawings, building, ratio, pin(building), edge_offset, exact=True):
                raise RuntimeError(f"route feasibility lost its profile: drawing={drawings!r}")
            return building, pin(building)
        refused = candidate
    return None, None


def _gap_intervals(left, right, states, ratio):
    """Keep the exact intervals that can bracket the drawn length."""
    if (left.pin is not None and left.pin < _FLOOR) or (right.pin is not None and right.pin < _FLOOR):
        return []
    largest = max(0.0, right.position - left.position)
    cap = _CEILING if np.isfinite(_CEILING) else max(1.0, largest)
    ramp = ceil(log(cap / _WINDOW_FLOOR) / log(ratio))
    last = ceil(largest / cap) + 2 * ramp + 2
    intervals = []
    above = float("inf")
    for state in states:
        for count in range(last + 1):
            if count * _FLOOR > above + 1e-9:
                break
            if above < float("inf"):
                envelope = _envelope(left, right, state, count, _FLOOR, ratio)
                if envelope.minimum_span > above + _projection_guard(count):
                    continue
            inequalities, limits, equalities, targets, bounds, span = _run_problem(
                left, right, state, count, _FLOOR, ratio, length=False,
            )
            low = _solve(span, inequalities, limits, equalities, targets, bounds)
            if low is None:
                continue
            high = _solve(-span, inequalities, limits, equalities, targets, bounds, allow_unbounded=True)
            if high is None:
                raise RuntimeError("run length projection lost a feasible interval")
            minimum = _exact_vertex(low, inequalities, limits, equalities, targets, bounds)
            maximum = float("inf") if high.status == 3 else float(span @ _exact_vertex(
                high, inequalities, limits, equalities, targets, bounds,
            ))
            start = float(span @ minimum)
            if start > largest:
                above = min(above, start)
            intervals.append(_State(start, maximum))
    return _union(intervals, False)


def _gap_fits(left, right, state, ratio):
    if state.low < _FLOOR or _bounds(right, _FLOOR)[0] < _FLOOR:
        return False
    for count in _count_window(left, right, state, _FLOOR, ratio):
        bounds = _envelope(left, right, state, count, _FLOOR, ratio)
        if bounds.low <= bounds.high and bounds.slack > _projection_guard(count):
            return True
    return False


def _diagnose(lo, hi, dx, faces, edges, ratio, boundary_cell, edge_offset):
    events = _events(lo, hi, dx, faces, edges, boundary_cell, edge_offset)
    blocked = []
    for index, (left, right) in enumerate(zip(events, events[1:])):
        gap = right.position - left.position
        state = _State(*_bounds(left, _FLOOR))
        if _gap_fits(left, right, state, ratio):
            continue
        intervals = _gap_intervals(left, right, [state], ratio)
        if not any(interval.low - 1e-10 <= gap <= interval.high + 1e-10 for interval in intervals):
            blocked.append((index, intervals))
    kind = "local"
    if not blocked:
        kind = "forward"
        forward = _forward(events, _FLOOR, ratio, exact=True)
        index = next(i for i in range(len(events) - 1) if forward[i] and not forward[i + 1])
        blocked = [(index, _gap_intervals(events[index], events[index + 1], forward[index], ratio))]
    runs = []
    for index, intervals in blocked:
        left, right = events[index:index + 2]
        gap = right.position - left.position
        below = [interval.high for interval in intervals if interval.high < gap]
        above = [interval.low for interval in intervals if interval.low > gap]
        drawn_lo, drawn_hi = left.drawn, right.drawn
        runs.append({"lo": float(drawn_lo), "hi": float(drawn_hi),
                     "gap": float(drawn_hi - drawn_lo),
                     "nearest_below": float(max(below) * dx) if below else None,
                     "nearest_above": float(min(above) * dx) if above else None})
    return kind, runs


def _inward(value, *, upward=False):
    if value is None:
        return "none"
    with localcontext() as context:
        context.prec = 40
        number = Decimal.from_float(float(value))
        quantum = Decimal(1).scaleb(number.adjusted() - 5)
        rounded = number.quantize(quantum, rounding=ROUND_CEILING if upward else ROUND_FLOOR)
        return str(rounded)


def _refusal_text(refusal):
    dx, ratio, boundary_cell, edge_offset = refusal._rule
    lines = [f"edge-aware axis {refusal.axis} cannot close under the cell rule."]
    named_axes = set()
    for axis, kind, runs, lo, hi in refusal._axis_diagnostics:
        lines.append(f"Axis {axis}:")
        for run in runs:
            where = f"[{run['lo']!r}, {run['hi']!r}] m, gap={run['gap']!r} m ({run['gap'] / dx:.9g} dx)"
            if run["nearest_below"] is None and run["nearest_above"] is None:
                lines.append(f"{where}: no gap closes this run under the rule.")
                if boundary_cell is not None and (run["lo"] == lo or run["hi"] == hi):
                    if boundary_cell < dx / 10:
                        lines.append(f"The pinned end cell {boundary_cell!r} m is below the dx/10 floor "
                                     f"{dx / 10!r} m and prevents this run from closing.")
                    elif boundary_cell > dx:
                        lines.append(f"The pinned end cell {boundary_cell!r} m is above the dx ceiling "
                                     f"{dx!r} m and prevents this run from closing.")
                continue
            named_axes.add(axis)
            below = _inward(run["nearest_below"])
            above = _inward(run["nearest_above"], upward=True)
            limits = f"nearest_below={below} m and nearest_above={above} m"
            if kind == "local":
                lines.append(f"{where}: this gap closes for no cell sizes at its ends; it closes at {limits}.")
            else:
                lines.append(f"{where}: {limits} closes this run with everything to its left as drawn.")
    ends = "free" if boundary_cell is None else repr(boundary_cell)
    lines.append(f"Rule: max_ratio={ratio!r}, edge_offset={edge_offset!r}, end cells={ends}, "
                 f"dx ceiling={dx!r} m (pinned ends exempt), dx/10 floor={dx / 10!r} m.")
    complete = True
    for axes, route_dx, pin, printed in refusal._route_calls:
        if route_dx is None:
            complete = False
            remedy = "; move the drawing to one of the named nearest gaps" if any(axis in axes for axis in named_axes) else ""
            lines.append(f"No dx' builds group axes={axes!r} down to dx/2{remedy}.")
            continue
        boundary = printed if refusal._route_follows_dx and axes != "x" else repr(pin)
        if refusal._single_axis:
            call = f"edge_aware_profile(..., dx={printed}, boundary_cell={boundary})"
        else:
            call = f"edge_aware_profiles(..., axes={axes!r}, dx={printed}, boundary_cell={boundary})"
        preference = "keeps dx" if route_dx == dx else "the largest dx' found below dx on a 1 % grid (12 bisection steps)"
        lines.append(f"Use {call}, {preference}.")
    if complete:
        claim = "This route builds the whole axis" if refusal._single_axis else "These calls together build every requested axis"
        lines.append(f"{claim}; keep Simulation(dx={dx!r}) unchanged.")
    return "\n".join(lines)


def _complete_refusal(refusal, drawings, dx, ratio, boundary_cell, edge_offset, *, single=False):
    from rfx.mesh_edges import edge_aware_profile

    refusal._axis_diagnostics = []
    for axis, lo, hi, faces, edges in drawings:
        if axis == refusal.axis:
            diagnostic = refusal
        else:
            try:
                with _axis_call(axis):
                    edge_aware_profile(lo, hi, dx, faces=faces, sheet_edges=edges, max_ratio=ratio,
                                       boundary_cell=dx if boundary_cell is None else boundary_cell,
                                       edge_offset=edge_offset)
            except EdgeAwareProfileRefusal as exc:
                diagnostic = exc
            else:
                continue
        refusal._axis_diagnostics.append((axis, diagnostic.diagnostic_kind, diagnostic.blocked_runs, lo, hi))
    groups = [drawings] if single else [
        [drawing for drawing in drawings if drawing[0] == "x"],
        [drawing for drawing in drawings if drawing[0] in "yz"],
    ]
    refusal._single_axis = single
    refusal._route_calls = []
    refusal._route_follows_dx = boundary_cell is None
    for group in filter(None, groups):
        axes = "".join(drawing[0] for drawing in group)
        pins_x = not single and axes == "x"
        try:
            route_dx, pin = _find_route(group, dx, ratio, boundary_cell, edge_offset, pins_x=pins_x)
            printed = "none" if route_dx is None else repr(dx) if route_dx == dx else _inward(route_dx)
            if route_dx is not None:
                printed_pin = float(printed) if boundary_cell is None and not pins_x else pin
                if not _route_builds(group, float(printed), ratio, printed_pin, edge_offset, exact=True):
                    printed = repr(route_dx)
        except RuntimeError as exc:
            raise RuntimeError(f"edge-aware route internal error on axis {refusal.axis}, drawing={group!r}: {exc}") from exc
        refusal._route_calls.append((axes, route_dx, pin, printed))
        if any(drawing[0] == refusal.axis for drawing in group):
            refusal.route_dx, refusal.route_boundary_cell = route_dx, pin
    refusal.args = (_refusal_text(refusal),)
    return refusal


def _defer_refusal(refusal, drawings, dx, ratio, boundary_cell, edge_offset, *, single=False):
    refusal._route_follows_dx = boundary_cell is None
    refusal._advice = lambda exc: _complete_refusal(
        exc, drawings, dx, ratio, boundary_cell, edge_offset, single=single)
    return refusal


def _block_refusal(axis, block, left, right, reason):
    """Name the physical gap, excluding the pinned block's own length."""
    def describe(event):
        if event.block is not None:
            return str(event.block)
        if event.edge is not None:
            return f"sheet edge at {event.drawn!r} m"
        if event.pin is not None:
            return f"boundary_cell at {event.drawn!r} m"
        return f"face at {event.drawn!r} m"

    a = left.block.hi if left.block else left.drawn
    b = right.block.lo if right.block else right.drawn
    neighbours = [describe(e) for e in (left, right) if e.block != block]
    conflict = " and ".join(dict.fromkeys(neighbours))
    refusal = EdgeAwareProfileRefusal(
        f"Axis {axis} cannot keep {block} whole. "
        f"Conflict with {conflict} under {reason}.")
    refusal.axis = axis
    refusal.diagnostic_kind = "forward"
    refusal.blocked_runs = [dict(lo=a, hi=b, gap=b - a,
                                 nearest_below=None, nearest_above=None)]
    refusal.route_dx = refusal.route_boundary_cell = None
    return refusal


def _fallback(lo, hi, dx, faces, edges, ratio, boundary_cell, edge_offset, *,
              blocks=()):
    axis, defer_route = _REQUEST.get()
    profile = _search_profile(lo, hi, dx, faces, edges, ratio, boundary_cell,
                              edge_offset, axis=axis, blocks=blocks)
    if profile is not None:
        return profile

    def diagnose(error):
        try:
            error.diagnostic_kind, error.blocked_runs = _diagnose(
                lo, hi, dx, faces, edges, ratio, boundary_cell, edge_offset)
        except RuntimeError as exc:
            raise RuntimeError(f"edge-aware diagnostic internal error on axis {axis}, drawing="
                               f"{(lo, hi, faces, edges)!r}: {exc}") from exc

    refusal = EdgeAwareProfileRefusal()
    refusal.axis = axis
    refusal._diagnostic = diagnose
    refusal.route_dx = refusal.route_boundary_cell = None
    refusal._rule = (dx, ratio, boundary_cell, edge_offset)
    refusal._route_follows_dx = False
    if not defer_route:
        _defer_refusal(refusal, [(axis, lo, hi, faces, edges)], dx, ratio,
                       boundary_cell, edge_offset, single=True)
    raise refusal
