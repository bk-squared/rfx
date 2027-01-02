"""Mesh lines placed for conductor EDGES, not only for faces.

A flat PEC wall (a face) is exact on a node plane. The free in-plane EDGE of
a zero-thickness sheet is not: on the Yee grid the sheet is solved as if it
ended a fraction of a cell BEYOND its last metal node. Where the cells beside
the edge are equal, that fraction follows the shape of the cell::

    offset = 1/4 * sqrt(h_t**2 + h_n**2)

``h_t`` is the cell across the edge in the plane of the sheet and ``h_n`` the
cell normal to the sheet: 0.258, 0.280, 0.354 and 0.559 of ``h_t`` at
``h_n / h_t`` = 1/4, 1/2, 1 and 2. :func:`edge_offset_rule` is this formula
and :func:`judged_edge_offset` decides from the cells beside an edge which of
three answers holds. Each size report prints the one it used.

- The rule: the cells above and below the sheet are equal, and so are the two
  cells on each side of the edge (both within 1 %). It was checked for
  ``h_n / h_t`` from 0.05 to 4, for either polarization, in vacuum and on a
  dielectric face, on closed resonators, microstrip and fin lines. Where the
  cells beyond those two are 1.3 times larger or smaller, the solved edge lies
  within 0.0072 cell of the rule (``h_n / h_t`` from 1/4 to 4). Where they
  go on growing by that ratio it was up to 0.056.
- An estimate: the cells above and below are equal and those along the sheet
  are not. The rule is used with the cell just outside the edge as ``h_t``.
  A jump by 2 at the edge moved the solved edge by up to 0.055 cell from it.
  A strip or a gap one cell wide is an estimate too.
- ``EDGE_OFFSET`` = 0.35 cell where the rule does not apply. With unequal
  cells above and below the sheet no single offset holds, because it depends
  on the substrate, the mode and the frequency: on a microstrip line it fell
  from 0.35 to 0.29 and 0.12 cell at ratios of 1.3 and 2. Keep the cells above
  and below a trace equal. A sheet that ends on a dielectric face keeps 0.35
  as well, and its report says that this is the offset of a sheet lying in a
  face. A wall inside the dielectric that ends on its face was solved 0.33,
  0.31 and 0.30 cell past its last node at a relative permittivity of 2.2,
  3.38 and 4.3, and one in air 0.37 and 0.38 at 2.2 and 3.38 (2-D cavities
  only, square cells, no current along the edge).

Metal one or more cells THICK is read at its faces, and its edge is a face
between two corners. A free end was solved longer than drawn: by 0.20 cell in
air, 0.24 at a relative permittivity of 2.2 and 0.27 at 4.3 where it is one
cell thick, and by 0.11, 0.15 and 0.21 where it is eight (square cells, no wave
along the edge). The next conductor lay at least 4 thicknesses away, which was
seen to hold and is not a proven limit. No rule is given above 4.3.

The rule holds for a sheet that is far from other metal. A ground plane closer
than about two cells of ``h_t`` moves the edge outward: with cells 0.2 of
``h_t`` high, where the rule gives 0.255 cell, the capacitance and the
inductance of a wide microstrip line put it at 0.27 to 0.28 cell on a
substrate 2 cells of ``h_t`` thick, at 0.28 to 0.30 on 1.2, at 0.30 to 0.32 on
0.8 and at 0.34 to 0.37 on 0.4. The reports do not see this.

Under a traced permittivity the reports cannot see a dielectric face at the
edge. They then take the rule or 0.35 cell, whichever brings the solved size
closer to the drawn one, and say so. A run with that permittivity as a plain
number decides which of the two holds.

An edge drawn ON a node line is therefore solved a fraction of a cell too
long, and an edge drawn anywhere else is first moved to a node. No choice of
node removes the scatter: on a thin fin in a 2-D PEC box the uniform grid is
off by up to 2.4 % in frequency at a 1 mm cell, with a sawtooth in the drawn
length. Placing a node the offset INSIDE the metal removes it: 0.15 % worst
with E along the edge and 0.44 % worst with E across it. openEMS builds its
meshes on the same fact: its ``mesh_hint_from_box(metal_edge_res=r)`` puts
lines at ``edge - r/3`` and ``edge + 2r/3`` and none on the edge (the "thirds
rule").

:func:`edge_aware_profile` builds such an axis profile. By default it places
the node 0.35 cell inside the metal, which square cells want. Give
``normal_cell=``, the cell normal to the sheet, and every free edge gets two
equal cells on each side and the offset of the rule. It only computes where
the lines go; the cells between them come from
:func:`rfx.nonuniform.make_band_profile` (ratio cap, pinned boundary cell).
"""
from __future__ import annotations

from rfx._edge_offset import (
    CHECKED_CELL_RATIOS as CHECKED_CELL_RATIOS, CHECKED_FILM_CELLS as CHECKED_FILM_CELLS,
    CHECKED_FILM_OHMS as CHECKED_FILM_OHMS,
    EDGE_OFFSET as EDGE_OFFSET, EDGE_RULE_TEXT as EDGE_RULE_TEXT, EQUAL_CELLS_TOL as EQUAL_CELLS_TOL,
    EdgeOffset as EdgeOffset, edge_offset_rule as edge_offset_rule,
    edge_offsets_text as edge_offsets_text, judged_edge_offset as judged_edge_offset,
    settled_offsets as settled_offsets)
from rfx.errors import ConfigurationWarning
import heapq
import warnings
from typing import Any, NamedTuple, Sequence, cast

import numpy as np


class SheetEdge(NamedTuple):
    """One in-plane edge of a conductor sheet along the profiled axis.

    ``metal_side`` is ``-1`` when the metal lies on the LOWER-coordinate
    side of ``position`` (this is the sheet's upper end) and ``+1`` when it
    lies on the HIGHER side (its lower end).
    """

    position: float
    metal_side: int


class EdgeAwareProfile(NamedTuple):
    """``metal_end_nodes`` gives the terminal sheet nodes required by the edge-offset convention."""
    cells: np.ndarray
    nodes: np.ndarray
    metal_end_nodes: tuple
    edge_cells: tuple

    @property
    def demoted_edges(self) -> tuple:
        """Requested offsets that the returned cells could not retain."""
        return getattr(self.cells, "demoted_edges", ())


def _edge_lines(edge: SheetEdge, res: float, offset: float):
    s = float(edge.metal_side)
    inside = edge.position + s * offset * res
    outside = edge.position - s * (1.0 - offset) * res
    return (inside, outside) if inside < outside else (outside, inside), inside


def _chain_pairs(edges, fixed, edge_offset):
    """Strips (+1, -1) and gaps (-1, +1) between consecutive edges with no
    face strictly between them, as ``(i, k)``: k = 2a inside a strip,
    2(1 - a) across a gap."""
    pairs = []
    for i in range(len(edges) - 1):
        e1, e2 = edges[i], edges[i + 1]
        if any(e1.position < f < e2.position for f in fixed):
            continue
        if (e1.metal_side, e2.metal_side) == (1, -1):
            k = 2.0 * edge_offset
        elif (e1.metal_side, e2.metal_side) == (-1, 1):
            k = 2.0 * (1.0 - edge_offset)
        else:
            continue
        if e2.position - e1.position <= 0.0:
            raise ValueError(
                f"two sheet edges at the same position {e1.position:.6g} m: "
                "a seam between abutting sheets is interior metal, not an "
                "edge -- leave it out")
        pairs.append((i, k))
    return pairs


def _chains(pairs):
    """Consecutive pairs that share an edge, grouped into chains."""
    chains = []
    for i, k in pairs:
        if chains and chains[-1][-1][0] == i - 1:
            chains[-1].append((i, k))
        else:
            chains.append([(i, k)])
    return chains


def _inner_cell(span, k, r, cap, max_ratio):
    """The equal inner cell of one pair at edge cell ``r``: ``0.0`` when the
    two outer lines coincide (S = span - k r = 0), the cell S / n of the n
    nearest S / r with ``r / max_ratio <= S / n <= min(cap, r max_ratio)``
    otherwise (no inner cell above the cap, and none the ratio cap would have
    to split next to the edge cell), or None when no whole number fits."""
    S = span - k * r
    if abs(S) <= 1e-12 * span:
        return 0.0
    if S < 0.0:
        return None
    n_lo = max(1, int(np.ceil(S / min(cap, r * max_ratio) - 1e-9)))
    n_hi = int(np.floor(S * max_ratio / r + 1e-9))
    if n_lo > n_hi:
        return None
    n = min(max(int(round(S / r)), n_lo), n_hi)
    return S / n


def _chain_r(chain, edges, cap, max_ratio, face_pairs=()):
    """ONE edge cell for a whole chain: the largest exact fit
    ``r = D_j / (n + k_j) <= cap`` of any pair j for which every pair of the
    chain closes (``_inner_cell`` is not None). Returns ``(r, inner cells)``
    or ``(None, None)`` when no fit down to ``1e-3 cap`` closes the chain."""
    spans = [(edges[i + 1].position - edges[i].position, k) for i, k in chain]
    spans.extend((abs(face - edges[i].position), k)
                 for i, face, k in face_pairs)
    heap = []
    for j, (span, k) in enumerate(spans):
        n = max(0, int(np.ceil(span / cap - k - 1e-9)))
        if n + k > 0:
            heapq.heappush(heap, (-span / (n + k), j, n))
    while heap:
        neg_r, j, n = heapq.heappop(heap)
        r = -neg_r
        if r < 1e-3 * cap:
            break
        span, k = spans[j]
        heapq.heappush(heap, (-span / (n + 1 + k), j, n + 1))
        if r > cap * (1.0 + (1e-9 if face_pairs else 1e-12)):
            continue
        inner = [_inner_cell(d, kk, r, cap, max_ratio) for d, kk in spans]
        if all(c is not None for c in inner):
            return r, inner
    return None, None


def _face_pairs(edges, fixed, res, edge_offset, partner_edges):
    face_pairs = {}
    for i, edge in enumerate(edges):
        if i not in partner_edges:
            continue
        for side in (-1, 1):
            nearest = [f for f in fixed if (f - edge.position) * side > 0.0]
            if not nearest:
                continue
            face = min(nearest, key=lambda f: abs(f - edge.position))
            k = edge_offset if side == edge.metal_side else 1.0 - edge_offset
            if abs(face - edge.position) <= k * res[i] * (1.0 + 1e-9):
                face_pairs.setdefault(i, []).append((i, face, k))
    return face_pairs


def _build(lo, hi, dx, fixed, edges, res, edge_offset, max_ratio,
           boundary_cell, partner_edges=frozenset(), blocks=()):
    """Lines for the given edge-cell sizes, then the cells between them."""
    res = list(res)
    face_pairs = _face_pairs(edges, fixed, res, edge_offset, partner_edges)
    paired = {}
    face_inner = []
    chains = _chains(_chain_pairs(edges, fixed, edge_offset))
    groups = [([chain[0][0]] + [i + 1 for i, _ in chain], chain)
              for chain in chains]
    chained = {i for ids, _ in groups for i in ids}
    groups.extend(([i], []) for i in face_pairs if i not in chained)
    for ids, chain in groups:
        partners = [pair for i in ids for pair in face_pairs.get(i, ())]
        r, inner = _chain_r(chain, edges, min(res[i] for i in ids),
                            max_ratio, partners)
        if r is None:
            continue
        for i in ids:
            res[i] = r
        for (i, _), c in zip(chain, inner):
            if c > 0.0:
                paired[i] = c
        for (i, face, k), c in zip(partners, inner[len(chain):]):
            if c > 0.0:
                line = edges[i].position + np.sign(face - edges[i].position) * k * r
                face_inner.append((min(line, face), max(line, face), c))
    for _ in range(12):
        spans = [_edge_lines(e, r, edge_offset)[0] for e, r in zip(edges, res)]
        clash = [False] * len(edges)
        for i, (a, b) in enumerate(spans):
            if a < lo or b > hi:
                clash[i] = True
            for f in fixed:
                if a + 1e-15 < f < b - 1e-15:
                    clash[i] = True
            if i + 1 < len(spans) and spans[i + 1][0] < b - 1e-15:
                clash[i] = clash[i + 1] = True
        if not any(clash):
            break
        res = [r * 0.8 if c else r for r, c in zip(res, clash)]
    else:
        bad = [edges[i].position for i, c in enumerate(clash) if c]
        raise ValueError(
            "edge cells still collide with a face or with each other at a "
            f"fraction of dx; conflicting sheet edges at {bad} m. Move the "
            "face off the edge, widen the strip or gap, or lower dx.")
    lines = set(fixed)
    protected_spans, ends = [], []
    for e, r in zip(edges, res):
        (a, b), inside = _edge_lines(e, r, edge_offset)
        lines.update((a, b))
        protected_spans.append((a, b))
        ends.append(inside)
    pts = sorted(lines)
    merged = [pts[0]]
    for p in pts[1:]:
        if p - merged[-1] > 1e-12:
            merged.append(p)
    sizes, prot = [], []
    for a, b in zip(merged[:-1], merged[1:]):
        is_edge_cell = any(abs(pa - a) < 1e-12 and abs(pb - b) < 1e-12
                           for pa, pb in protected_spans)
        inner = [r for i, r in paired.items()
                 if min(ends[i], ends[i + 1]) - 1e-12 <= a
                 and b <= max(ends[i], ends[i + 1]) + 1e-12]
        inner.extend(c for left, right, c in face_inner
                     if left - 1e-12 <= a and b <= right + 1e-12)
        block = next((u for u in blocks if abs(a - u.lo) <= 1e-12
                      and abs(b - u.hi) <= 1e-12), None) if blocks else None
        if block is not None:
            sizes.append(block.cell)
            prot.append(True)
        elif is_edge_cell:
            sizes.append(b - a)
            prot.append(True)
        elif inner:
            sizes.append(inner[0])
            prot.append(True)
        else:
            sizes.append(dx)
            prot.append(False)
    from rfx.nonuniform import make_band_profile

    cells = make_band_profile(merged, sizes, max_ratio=max_ratio,
                              protected=prot, boundary_cell=boundary_cell)
    return cells, merged, ends, res


class _UniformBlock(NamedTuple):
    lo: float
    hi: float
    cell: float

    @property
    def count(self):
        return round((self.hi - self.lo) / self.cell)

    def covers(self, face):
        return self.lo - 1e-12 <= face <= self.hi + 1e-12

    def __str__(self):
        return f"uniform block {tuple(self)!r} m"


def _validate_blocks(request, lo, hi, dx, fixed, edges, min_cell):
    """Check all requested planes before combining them into uniform runs."""
    blocks = []
    for raw in request:
        try:
            a, b, size = map(float, raw)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"uniform block {raw!r} needs (lo, hi, cell)") from exc
        block = _UniformBlock(a, b, size)
        if min_cell is not None:
            raise ValueError(f"{block} cannot be combined with min_cell")
        if not 0 < size <= dx or not np.isfinite(size):
            raise ValueError(f"{block} needs 0 < cell <= dx")
        if not lo <= a < b <= hi:
            raise ValueError(f"{block} must lie inside [{lo}, {hi}] m")
        count = (b - a) / size
        if (not np.isfinite(count) or block.count < 1
                or abs(count - block.count) > 1e-9 * count):
            raise ValueError(f"{block} needs an integer number of cells")
        for edge in edges:
            if a <= edge.position <= b:
                raise ValueError(f"{block} touches the sheet edge at {edge.position} m")
        for face in fixed:
            if a < face < b:
                node = a + round((face - a) / size) * size
                if abs(face - node) > 1e-12:
                    raise ValueError(f"{block} has no node at face {face} m")
        blocks.append(block)
    blocks.sort()
    for left, right in zip(blocks, blocks[1:]):
        if right.lo < left.hi:
            raise ValueError(f"{right} overlaps {left}")
    return blocks


def _whole_blocks(trial, lo, dx, fixed, edges, cap, pin, offset, blocks):
    """Restore exact widths, then check the resulting nodes and edge cells."""
    cells = trial.cells.copy()
    for block in blocks:
        i = int(np.argmin(abs(trial.nodes - block.lo)))
        j = int(np.argmin(abs(trial.nodes - block.hi)))
        if j - i != block.count:
            return None
        cells[i:j] = block.cell
    nodes = lo + np.r_[0., np.cumsum(cells)]
    inner = cells if pin is None else cells[1:-1]
    ratios = cells[1:] / cells[:-1]
    if (np.any(inner > dx * (1 + 1e-9))
            or (pin is not None and not cells[0] == cells[-1] == pin)
            or np.any(np.maximum(ratios, 1 / ratios) > cap + 1e-9)
            or any(np.min(abs(nodes - f)) > 1e-12 for f in fixed)):
        return None
    ends, widths = [], []
    used = set()
    for edge, terminal in zip(edges, trial.metal_end_nodes):
        i = int(np.argmin(abs(nodes - terminal)))
        k = i - int(edge.metal_side == 1)
        if not 0 <= k < len(cells) or k in used:
            return None
        used.add(k)
        drawn = nodes[i] - edge.metal_side * offset * cells[k]
        if abs(drawn - edge.position) > 1e-9 * dx:
            return None
        ends.append(float(nodes[i]))
        widths.append(float(cells[k]))
    return EdgeAwareProfile(cells, nodes, tuple(ends), tuple(widths))


def _block_profile(lo, hi, dx, faces, edges, cap, pin, offset, blocks):
    """Accept a band construction only after checking its realized cells."""
    from rfx._edge_profile_search import _check_ceiling, _fallback

    _check_ceiling(lo, hi, dx, pin, minimum=sum(u.count for u in blocks))
    outside = {f for f in faces if not any(u.covers(f) for u in blocks)}
    ends = {x for u in blocks for x in (u.lo, u.hi)}
    fixed = sorted(outside | {lo, hi} | ends)
    band_pin = None if blocks[0].lo == lo and blocks[-1].hi == hi else pin
    try:
        trial = _today_profile(lo, hi, dx, fixed, edges, cap, band_pin, offset,
                               blocks=blocks)
    except ValueError:
        pass
    else:
        profile = _whole_blocks(trial, lo, dx, fixed, edges, cap, pin, offset, blocks)
        if profile is not None:
            return profile
    return _fallback(lo, hi, dx, faces, edges, cap, pin, offset, blocks=blocks)


def edge_aware_profile(
    lo: float,
    hi: float,
    dx: float,
    *,
    faces: Sequence[float] = (),
    sheet_edges: Sequence[SheetEdge] = (),
    max_ratio: float = 1.3,
    boundary_cell: float | None = None,
    edge_offset: float = EDGE_OFFSET,
    min_cell: float | None = None,
    uniform_blocks: Sequence[tuple[float, float, float]] = (),
    normal_cell: float | Sequence[float] | None = None,
) -> EdgeAwareProfile:
    """Cell sizes for one axis with a node ``edge_offset`` cell inside every
    sheet edge and a node ON every face.

    Parameters
    ----------
    lo, hi : float
        Axis extent (m). Both are faces.
    dx : float
        Target cell size (m).
    faces : sequence of float
        Coordinates that must lie ON a node: PEC walls, dielectric
        interfaces, port and probe planes.
    sheet_edges : sequence of SheetEdge
        In-plane edges of zero-thickness conductors along this axis.
    max_ratio, boundary_cell
        Passed to :func:`rfx.nonuniform.make_band_profile`.
    edge_offset : float
        Fraction of the edge cell between the last PEC node and the edge.
    normal_cell : float or sequence of float, optional
        The cell normal to the sheet in metres, one for all edges or one per
        entry of ``sheet_edges``. Every edge then gets two equal cells on
        each side of its last metal node, and that node lies
        ``1/4*sqrt(cell**2 + normal_cell**2)`` inside the metal
        (:func:`edge_offset_rule`). The cells above and below the sheet must
        both be ``normal_cell``. Not with ``edge_offset`` or ``min_cell``. On
        a resistive film keep ``normal_cell`` below 1.7 times the cell across
        the edge: above that the drawn film covers the cell past the node.
        Without this argument every mesh is as before.
    uniform_blocks : sequence of (lo, hi, cell), optional
        Intervals in metres tiled with exactly the requested cell size.
        Interior faces must coincide with block nodes to 1e-12 m. Blocks
        cannot overlap, contain sheet edges or be combined with min_cell.
        The search enforces both seams of each block at every ratio.
        A refusal names the conflicting constraints and offers no dx route.

    min_cell : float, optional
        Smallest permitted cell in metres. Pins both ends to boundary_cell
        or dx. Keep as many edge offsets as possible and warn about each
        remaining edge. The result's demoted_edges lists its axis, position,
        metal_side, terminal node coordinate and realized offset in cells.
        Omit for the original construction and search described below.

    Each edge gets ONE protected cell that straddles it, of size ``dx``
    unless a neighbouring constraint is closer than that, in which case the
    edge cell shrinks to fit (a strip narrower than ``(1 + 2*edge_offset)``
    cells, or a gap narrower than ``2*(1 - edge_offset)`` cells, is meshed
    with smaller edge cells rather than refused).

    The existing construction runs first and preserves its successful outputs.
    On construction failure, forward and mirrored interval searches enforce
    the ratio, faces and distinct edge cells, with a ``dx`` ceiling and a
    ``dx/10`` floor (R6). Pinned end cells are exempt from the ceiling. The
    floor applies only to the search. Free ends are face events. The search
    maximizes the smallest cell, then minimizes the number of cells and
    finally the total variation of adjacent cell sizes. The exact search
    runs for max_ratio >= 1.02; below that, construction errors explain
    the cutoff.

    Raises
    ------
    ValueError
        Invalid inputs, including max_ratio or boundary_cell.
    rfx.errors.EdgeAwareProfileRefusal
        No profile satisfies the search rule. ``axis`` identifies the axis
        ("unspecified" for this single-axis API). ``blocked_runs`` contains
        dictionaries with exact float ``lo``, ``hi``, ``gap``, ``nearest_below``
        and ``nearest_above`` (missing neighbours are None). ``diagnostic_kind``
        is "local" for locally impossible runs, or "forward" for the first
        empty forward set. Only ``route_dx`` and ``route_boundary_cell`` name
        a whole-axis building route; both are None when none is found down
        to dx/2. Printed limits are rounded inward to six significant digits.
    RuntimeError
        A structure declared feasible fails exact vertex/profile checks.
    """
    lo, hi, dx = float(lo), float(hi), float(dx)
    cap = float(max_ratio)
    if not (np.isfinite(cap) and cap > 1.0):
        raise ValueError(f"max_ratio must be a finite number > 1 (got {cap})")
    if cap < 1.0001:
        raise ValueError(
            f"max_ratio must be >= {1.0001} (got {cap!r}): a 2x "
            f"transition at that ratio already needs "
            f"{int(np.ceil(np.log(2.0) / np.log(1.0001)))} cells, and "
            "the plateau solve's cost grows with the ramp length")
    if boundary_cell is not None and not (float(boundary_cell) > 0.0):
        raise ValueError("boundary_cell must be > 0")
    if not (hi > lo and dx > 0.0):
        raise ValueError("need hi > lo and dx > 0")
    if not (0.0 <= edge_offset < 1.0):
        raise ValueError("edge_offset must be in [0, 1)")
    edges = sorted((SheetEdge(float(e.position), int(e.metal_side))
                    for e in sheet_edges), key=lambda e: e.position)
    for e in edges:
        if e.metal_side not in (-1, 1):
            raise ValueError("SheetEdge.metal_side must be -1 or +1")
        if not (lo < e.position < hi):
            raise ValueError(
                f"sheet edge at {e.position:g} m is outside ({lo:g}, {hi:g})")
    fixed = sorted({lo, hi, *(float(f) for f in faces)})
    for face in fixed:
        if not lo - 1e-9 * dx <= face <= hi + 1e-9 * dx:
            raise ValueError(f"face at {face:g} m is outside ({lo:g}, {hi:g})")

    _chain_pairs(edges, fixed, edge_offset)
    if normal_cell is not None:
        from rfx._edge_equal_cells import equal_cell_profile, sheet_edge

        if edge_offset != EDGE_OFFSET or min_cell is not None:
            raise ValueError("normal_cell places the edges by the rule and cannot be "
                             "combined with edge_offset or min_cell")
        normals = _normal_cells(normal_cell, sheet_edges)
        if edges:
            blocks = (_validate_blocks(uniform_blocks, lo, hi, dx, fixed, edges, None)
                      if len(uniform_blocks) else [])
            return equal_cell_profile(
                lo, hi, dx, fixed, [sheet_edge(e, n) for e, n in zip(edges, normals)],
                cap, boundary_cell, blocks)
    if len(uniform_blocks):
        blocks = _validate_blocks(uniform_blocks, lo, hi, dx, fixed, edges, min_cell)
        return _block_profile(lo, hi, dx, fixed, edges, cap, boundary_cell,
                              edge_offset, blocks)
    if min_cell is not None:
        from rfx._edge_floor import build_with_floor

        return build_with_floor(lo, hi, dx, fixed, edges, cap, boundary_cell, edge_offset, min_cell)
    try:
        return _today_profile(lo, hi, dx, fixed, edges, max_ratio, boundary_cell, edge_offset)
    except ValueError as exc:
        from rfx._edge_profile_search import _check_ceiling, _fallback

        _check_ceiling(lo, hi, dx, boundary_cell)
        if cap < 1.02:
            exc.args = (f"{exc}\nthe exact search runs for max_ratio >= 1.02; "
                        "raise max_ratio to let it look for a profile.",)
            raise
        return _fallback(lo, hi, dx, fixed, edges, cap, boundary_cell, edge_offset)


def _normal_cells(normal_cell, sheet_edges):
    """One cell normal to the sheet per edge, in the order of their positions."""
    count = len(sheet_edges)
    values = np.atleast_1d(np.asarray(normal_cell, dtype=float))
    if values.ndim != 1 or values.size not in (1, count) and count:
        raise ValueError(f"normal_cell needs one value or one per sheet edge ({count}), "
                         f"got {values.size}")
    if not np.all(np.isfinite(values) & (values > 0.0)):
        raise ValueError(f"normal_cell must be positive, got {normal_cell!r}")
    values = np.broadcast_to(values, (count,)) if values.size == 1 else values
    order = sorted(range(count), key=lambda i: float(sheet_edges[i].position))
    return [float(values[i]) for i in order]


def _today_profile(lo, hi, dx, fixed, edges, max_ratio, boundary_cell, edge_offset, *,
                   scales=(1.0, 0.95, 0.9, 0.85, 0.8, 0.75), blocks=()):
    """The original construction, including all partner toggles, runs first."""
    def _profile(partner_edges):
        best = None
        last_error = None
        for scale in scales:
            res = [dx * scale] * len(edges)
            try:
                for _ in range(8):
                    cells, merged, ends, res = _build(
                        lo, hi, dx, fixed, edges, res, edge_offset, max_ratio,
                        boundary_cell, partner_edges=partner_edges, blocks=blocks)
                    nodes = lo + np.concatenate([[0.0], np.cumsum(cells)])
                    realized = []
                    for e in edges:
                        k = int(np.searchsorted(nodes, e.position, side="right")) - 1
                        realized.append(float(nodes[k + 1] - nodes[k]))
                    if all(abs(a - b) <= 1e-9 * dx for a, b in zip(realized, res)):
                        break
                    res = [min(a, b) for a, b in zip(realized, res)]
                else:
                    raise ValueError(
                        "the edge cells did not settle under the ratio cap; "
                        "raise max_ratio or lower dx")
            except ValueError as exc:
                last_error = exc
                continue
            except RuntimeError as exc:
                if not partner_edges:
                    raise
                last_error = ValueError(str(exc))
                continue
            key = (float(cells.min()), -int(cells.size))
            if best is None or key > best[0]:
                best = (key, cells, nodes, ends, realized)
            if not edges:
                break
        if best is None:
            return last_error
        key, cells, nodes, ends, realized = best
        return key, EdgeAwareProfile(cells=cells, nodes=nodes,
                                    metal_end_nodes=tuple(ends),
                                    edge_cells=tuple(realized))

    old = _profile(frozenset())
    chains = _chains(_chain_pairs(edges, fixed, edge_offset))
    groups = [frozenset([chain[0][0], *(i + 1 for i, _ in chain)])
              for chain in chains]
    chained = frozenset(i for group in groups for i in group)
    groups.extend(frozenset([i]) for i in range(len(edges)) if i not in chained)
    groups.sort(key=min)
    partners = _face_pairs(edges, fixed, [dx] * len(edges), edge_offset,
                           frozenset(range(len(edges))))
    toggleable = [group for group in groups if group.intersection(partners)]
    if not toggleable:
        if isinstance(old, ValueError):
            raise old
        return old[1]

    cur = frozenset(i for group in toggleable for i in group)
    current = _profile(cur)
    best_p = None if isinstance(current, ValueError) else current
    for _ in range(3):
        changed = False
        for group in toggleable:
            flipped = cur.symmetric_difference(group)
            candidate = _profile(flipped)
            if isinstance(candidate, ValueError):
                continue
            if isinstance(current, ValueError) or candidate[0] > current[0]:
                cur, current = flipped, candidate
                changed = True
            if best_p is None or candidate[0] > best_p[0]:
                best_p = candidate
        if not changed:
            break
    if best_p is not None and (isinstance(old, ValueError)
                               or best_p[0][0] > old[0][0] + 1e-9 * dx):
        return best_p[1]
    if isinstance(old, ValueError):
        raise old
    return old[1]


def _box_corners(shape):
    lo = getattr(shape, "corner_lo", None)
    hi = getattr(shape, "corner_hi", None)
    if lo is None or hi is None:
        raise TypeError(
            "edge_aware_profiles reads axis-aligned Box shapes (corner_lo / "
            f"corner_hi); got {type(shape).__name__}. Pass its bounding faces "
            "through `faces=` instead.")
    return tuple(float(v) for v in lo), tuple(float(v) for v in hi)


def _spanned(start, stop, tol, pieces):
    """Whether the ``(lo, hi)`` pieces together cover ``start`` to ``stop`` without a gap."""
    for lo, hi in sorted(pieces):
        if lo > start + tol:
            break
        start = max(start, hi)
    return start >= stop - tol


def edge_aware_profiles(
    domain,
    dx: float,
    *,
    sheets: Sequence = (),
    solids: Sequence = (),
    faces=None,
    axes: str = "xy",
    max_ratio: float = 1.3,
    boundary_cell: float | None = None,
    edge_offset: float = EDGE_OFFSET,
    min_cell: float | dict[str, float] | None = None,
    uniform_blocks: dict[str, Sequence[tuple[float, float, float]]] | None = None,
    normal_cell: float | None = None,
    equal_normal_cells: bool = False,
) -> dict:
    """Profiles for ``Simulation(dx_profile=..., dy_profile=..., dz_profile=...)``
    straight from the drawing.

    Parameters
    ----------
    domain : (Lx, Ly, Lz)
        The same tuple the ``Simulation`` gets.
    dx : float
        Target cell size (m).
    sheets : sequence of Box
        Zero-thickness conductor Boxes (patches, strips, ground planes that
        end inside the domain). Along each in-plane axis both ends become
        sheet edges; a sheet edge that coincides with the domain boundary is
        a wall and is skipped, and so is an end that butts against another
        sheet in the same plane over its whole width (a seam inside one
        conductor), and an end that lies on a perpendicular sheet over its
        whole width (a junction: a shorting wall on its patch or ground).
        Several sheets may cover the width together.
        Two free ends of opposite sense at one coordinate -- on
        one plane or on different planes of a multilayer board -- cannot
        share a mesh line and are refused. The sheet's own plane becomes a
        face on its normal axis.
    solids : sequence of Box
        Volumes -- dielectric slabs, PEC blocks. Every face goes ON a node,
        except a face that coincides with a sheet edge: the edge rule wins
        there and the face lands ``edge_offset`` of a cell off the node.
        Solids carry no material here, so a PEC block at a sheet end is
        not recognised as a junction.
    faces : dict, optional
        Extra node planes per axis, ``{"x": [...], "z": [...]}``: port
        planes, probe planes, the faces of a shape that is not a Box. A
        declared face ON a sheet edge cannot be honoured and warns.
    axes : str
        Which profiles to build, any of ``"x"``, ``"y"``, ``"z"``.
    uniform_blocks : dict, optional
        Per-axis lists of (lo, hi, cell) in metres, as in edge_aware_profile.
        A block request cannot be combined with min_cell. Refusals for
        drawings with blocks do not suggest alternate group calls.
    boundary_cell : float, optional
        Pinned first/last cell (default ``dx``; the x/y absorber contract
        needs the two end cells equal).
    min_cell : float or dict, optional
        Lower bound in metres on all requested axes or only on named axes
        such as {"x": 0.2e-3}. Omitted axes retain the original construction.
        Each opted-in array exposes demoted_edges and each lost placement
        emits a ConfigurationWarning. Inspect these on the returned arrays
        before slicing or converting them. The usual sheet size preflight
        checks the realized footprint. Use snap="strict" to enforce it.
    normal_cell : float, optional
        The cell normal to the sheets in metres. Every free sheet edge gets
        two equal cells on each side and the offset of the edge rule, as in
        :func:`edge_aware_profile`. Where a solid that touches the sheet ends
        within two cells of the edge, such as a board cut to its ground, the
        rule does not apply and the edge keeps 0.35 cell, as in the size
        reports. An end that lies inside another sheet of the same plane over
        its whole width is not free and is skipped. A warning names a sheet
        whose normal cells in this call differ from it.
    equal_normal_cells : bool
        Also make the cell above and the cell below every sheet equal, on the
        normal axes in ``axes`` (``normal_cell`` where it is given, otherwise
        the largest that fits up to ``dx``). Without ``normal_cell`` the
        edges read their normal cell from the profile built here, so the
        normal axis must be in ``axes``.

    Returns
    -------
    dict
        ``{"dx_profile": cells, "dy_profile": cells, ...}`` for the axes
        asked for -- pass it as ``Simulation(..., dx=dx, **profiles)`` and
        draw the geometry at its TRUE size.

    Construction successes are preserved. Otherwise an interval search uses
    cells in [dx/10, dx], with pinned ends exempt from the ceiling; R6's floor
    binds only that search. The search maximizes the smallest cell, minimizes
    the cell count, then minimizes total variation. A refusal's route checks
    groups X (x) and YZ (requested y/z) separately. X pins its ends at dx;
    YZ uses boundary_cell, or its own dx' when omitted. One call per group
    builds all requested axes, keeping Simulation(dx=dx) unchanged.

    Raises
    ------
    rfx.errors.EdgeAwareProfileRefusal
        ``axis`` names the refused axis. ``blocked_runs`` lists exact float
        lo, hi, gap, nearest_below and nearest_above per run (None if absent).
        ``diagnostic_kind`` is "local" or "forward"; gap limits describe that
        run only. ``route_dx`` and ``route_boundary_cell`` describe the route
        for the refused axis's group, or are None if none builds down to dx/2.
        The message lists blocked runs under every refused axis's name and
        names each group's call. When a group has no route, it asks to move
        the drawing only if a blocked run in that group has a named gap.
    ValueError
        Invalid drawing or input parameters.
    RuntimeError
        A feasible structure fails exact vertex/profile checks.

    Example
    -------
    >>> patch = Box((xc - L/2, yc - W/2, h), (xc + L/2, yc + W/2, h))
    >>> slab = Box((0, 0, 0), (LX, LY, h))
    >>> prof = edge_aware_profiles((LX, LY, LZ), 1e-3, sheets=[patch],
    ...                            solids=[slab])
    >>> sim = Simulation(freq_max=5e9, domain=(LX, LY, LZ), dx=1e-3, **prof)
    >>> sim.add(slab, material="substrate"); sim.add(patch, material="pec")
    """
    names = {"x": 0, "y": 1, "z": 2}
    if not axes or any(a not in names for a in axes):
        raise ValueError("axes must be a non-empty subset of 'xyz'")
    blocks = {a: v for a, v in (uniform_blocks or {}).items() if len(v)}
    for axis, values in blocks.items():
        label = f"uniform block {values[0]!r}"
        if axis not in set(axes):
            raise ValueError(f"{label} on unrequested axis {axis!r}")
        if min_cell is not None:
            raise ValueError(f"{label} cannot be combined with min_cell")
    floors = min_cell if isinstance(min_cell, dict) else {a: min_cell for a in axes}
    for axis, value in floors.items():
        if axis not in set(axes) or (isinstance(min_cell, dict) and value is None):
            raise ValueError(f"invalid min_cell for axis {axis!r}: {value!r}")
    extra = {k: [float(v) for v in vals] for k, vals in (faces or {}).items()}
    pin = float(dx) if boundary_cell is None else float(boundary_cell)
    by_rule = normal_cell is not None or equal_normal_cells
    if by_rule and (edge_offset != EDGE_OFFSET or min_cell is not None):
        raise ValueError("normal_cell and equal_normal_cells place the edges by the rule and "
                         "cannot be combined with edge_offset or min_cell")
    if normal_cell is not None and not (np.isfinite(normal_cell) and normal_cell > 0.0):
        raise ValueError(f"normal_cell must be positive, got {normal_cell!r}")
    drawings = []
    edge_planes: dict = {}
    edge_solids: dict = {}
    for a in axes:
        k = names[a]
        hi_dom = float(domain[k])
        tol = 1e-9 * float(dx)
        declared = list(extra.get(a, ()))
        axis_faces = []
        for sh in solids:
            lo, hi = _box_corners(sh)
            axis_faces += [lo[k], hi[k]]
        ends = []
        for sh in sheets:
            lo, hi = _box_corners(sh)
            thin = [i for i in range(3) if abs(hi[i] - lo[i]) <= tol]
            if len(thin) != 1:
                raise ValueError(
                    "a sheet must be a Box with exactly one zero-thickness "
                    f"axis; got extents {tuple(upper - lower for lower, upper in zip(lo, hi))}")
            n = thin[0]
            if k == n:
                axis_faces.append(lo[k])
                continue
            t = 3 - k - n
            plane = (n, round(lo[n] / tol))
            for pos, side in ((lo[k], +1), (hi[k], -1)):
                if tol < pos < hi_dom - tol:
                    ends.append((pos, side, plane, (lo[t], hi[t]), lo[n]))
        axis_edges = {}
        for pos, side, plane, (t0, t1), c in ends:
            n = plane[0]
            t = 3 - k - n
            seams = [span for p2, s2, pl2, span, _ in ends if abs(p2 - pos) <= tol and s2 == -side and pl2 == plane]
            overlaps = [(lo[t], hi[t]) for lo, hi in map(_box_corners, sheets)
                        if by_rule and hi[n] - lo[n] <= tol and abs(lo[n] - c) <= tol
                        and lo[k] + tol < pos < hi[k] - tol]
            junctions = [(lo[t], hi[t]) for lo, hi in map(_box_corners, sheets)
                         if abs(hi[k] - lo[k]) <= tol and abs(lo[k] - pos) <= tol
                         and lo[n] - tol <= c <= hi[n] + tol]
            if not _spanned(t0, t1, tol, [*seams, *overlaps, *junctions]):
                axis_edges[(round(pos / tol), side)] = SheetEdge(pos, side)
                where = (a, round(pos / tol), side)
                edge_planes.setdefault(where, {})[plane] = ("xyz"[n], c)
                edge_solids.setdefault(where, []).extend(
                    face for lo, hi in map(_box_corners, solids)
                    if lo[n] - tol <= c <= hi[n] + tol and min(hi[t], t1) - max(lo[t], t0) > tol
                    for face in (lo[k], hi[k]))
        edge_pos = {}
        for (key, side), e in axis_edges.items():
            if key in edge_pos:
                raise ValueError(
                    f"{a} = {e.position:.6g} m is the upper end of one sheet "
                    "and the lower end of another (on the same plane without "
                    "one covering the other's width, or on different planes). "
                    "One mesh line cannot sit inside both metals: move one "
                    "of the two ends by at least a cell, or let the sheets "
                    "overlap.")
            edge_pos[key] = e
        if floors.get(a) is not None:
            from rfx._edge_floor import validate_floor

            required = sorted({0.0, hi_dom, *(f for f in axis_faces + declared if 0 < f < hi_dom)})
            validate_floor(a, required, float(dx), floors[a])
        for f in declared:
            e = edge_pos.get(round(f / tol))
            if e is not None and floors.get(a) is not None:
                warnings.warn(
                    f"edge_aware_profiles: the declared {a} face at {f:.6g} m "
                    "coincides with a sheet edge. Sheet placement takes precedence. "
                    "Inspect the realized mesh nodes for the final position.",
                    ConfigurationWarning, stacklevel=2)
            elif e is not None:
                warnings.warn(
                    f"edge_aware_profiles: the declared {a} face at {f:.6g} m "
                    "coincides with a sheet edge. No mesh line is put ON a "
                    f"sheet edge, so the nearest node is "
                    f"{'a fraction' if by_rule else format(edge_offset, '.2f')} of "
                    "the edge cell inside the metal. Move the plane off the "
                    "edge if it has to sit on a node.", ConfigurationWarning, stacklevel=2)
        axis_faces = [f for f in axis_faces + declared
                      if tol < f < hi_dom - tol and round(f / tol) not in edge_pos]
        drawings.append((a, 0.0, hi_dom, axis_faces, list(axis_edges.values())))
    if by_rule:
        return _rule_profiles(drawings, sheets, edge_planes, edge_solids, float(dx),
                              float(max_ratio), pin, blocks, normal_cell, equal_normal_cells)
    from rfx._edge_profile_search import _axis_call, _defer_refusal
    from rfx.errors import EdgeAwareProfileRefusal

    out = {}
    for a, lo, hi, axis_faces, axis_edges in cast(Any, drawings):
        try:
            with _axis_call(a):
                prof = edge_aware_profile(
                    lo, hi, dx, faces=axis_faces, sheet_edges=cast(Sequence[SheetEdge], axis_edges),
                    max_ratio=max_ratio, boundary_cell=pin, edge_offset=edge_offset,
                    min_cell=floors.get(a), uniform_blocks=blocks.get(a, ()))
        except EdgeAwareProfileRefusal as exc:
            if blocks:
                if not exc.args:
                    description = repr(blocks)

                    def explain(error):
                        error.args = (f"Axis {error.axis} cannot close runs {error.blocked_runs!r} "
                                      f"for uniform blocks {description}",)

                    exc._advice = explain
                raise
            raise _defer_refusal(exc, drawings, float(dx), float(max_ratio),
                                 boundary_cell, edge_offset) from None
        out[f"d{a}_profile"] = prof.cells
    return out


def _rule_profiles(drawings, sheets, edge_planes, edge_solids, dx, max_ratio, pin, blocks,
                   normal_cell, equal_normal_cells):
    """Profiles whose sheet edges follow the rule, each sheet's normal axis first."""
    from rfx._edge_equal_cells import equal_cell_profile, sheet_edge, sheet_plane

    tol = 1e-9 * dx
    if not np.isfinite(max_ratio) or max_ratio < 1.0001:
        raise ValueError(f"max_ratio must be a finite number >= 1.0001 (got {max_ratio})")
    planes: dict = {}
    for sheet in sheets:
        lo, hi = _box_corners(sheet)
        n = int(np.argmin(np.subtract(hi, lo)))
        planes.setdefault("xyz"[n], {})[round(lo[n] / tol)] = lo[n]
    built: dict = {}

    def beside(axis, position):
        nodes, cells = built[axis].nodes, built[axis].cells
        i = int(np.argmin(np.abs(nodes - position)))
        return [float(cells[k]) for k in (i - 1, i) if 0 <= k < len(cells)]

    def needed(axis, edges):
        """The normal axis and plane of every sheet that ends at each edge."""
        return [list(edge_planes[(axis, round(e.position / tol), e.metal_side)].values())
                for e in edges]

    waiting = list(drawings)
    while waiting:
        ready = next((d for d in waiting if normal_cell is not None or all(
            n in built for places in needed(d[0], d[4]) for n, _ in places)), None)
        if ready is None:
            missing = sorted({n for d in waiting for places in needed(d[0], d[4])
                              for n, _ in places if n not in built})
            raise ValueError(
                f"the sheet edges on {', '.join(d[0] for d in waiting)} need the cell normal to "
                f"their sheets along {', '.join(missing)}: put that axis in axes= or give "
                "normal_cell=")
        waiting.remove(ready)
        axis, lo, hi, faces, edges = ready
        edges = sorted(edges, key=lambda e: e.position)
        places = []
        for edge, sheet_planes in zip(edges, needed(axis, edges)):
            values = ([normal_cell] if normal_cell is not None else
                      [cell for n, c in sheet_planes for cell in beside(n, c)])
            if max(values) > min(values) * (1.0 + EQUAL_CELLS_TOL):
                raise ValueError(
                    f"the sheets that end at {axis} = {edge.position:.6g} m have different "
                    f"normal cells ({min(values):.6g} and {max(values):.6g} m), so their solved "
                    "edges differ and one node cannot serve both: give normal_cell=, or move "
                    "one of the edges")
            places.append(sheet_edge(edge, float(np.mean(values)), edge_solids[
                (axis, round(edge.position / tol), edge.metal_side)]))
        if equal_normal_cells:
            places += [sheet_plane(p, normal_cell) for p in planes.get(axis, {}).values()
                       if tol < p < hi - tol]
        fixed = sorted({lo, hi, *(float(f) for f in faces)})
        given = (_validate_blocks(blocks[axis], lo, hi, dx, fixed, edges, None)
                 if axis in blocks else [])
        built[axis] = (
            equal_cell_profile(lo, hi, dx, fixed, places, max_ratio, pin, given) if places else
            edge_aware_profile(lo, hi, dx, faces=faces, max_ratio=max_ratio, boundary_cell=pin,
                               uniform_blocks=blocks.get(axis, ())))
    if normal_cell is not None:
        for axis, positions in planes.items():
            for position in positions.values() if axis in built else ():
                cells = beside(axis, position)
                if (len(cells) == 2 and max(*cells, normal_cell)
                        > min(*cells, normal_cell) * (1.0 + EQUAL_CELLS_TOL)):
                    warnings.warn(
                        f"edge_aware_profiles: the cells below and above the sheet at {axis} = "
                        f"{position:.6g} m are {cells[0]:.6g} and {cells[1]:.6g} m, and its edges "
                        f"were placed for normal_cell = {normal_cell:.6g} m. Pass "
                        "equal_normal_cells=True, or build that axis with these two cells equal.",
                        ConfigurationWarning, stacklevel=3)
    return {f"d{d[0]}_profile": built[d[0]].cells for d in drawings}


class SolvedSheetSpan(NamedTuple):
    """Where a sheet's in-plane ends are SOLVED along one axis, in metres.

    At a free edge ``lo`` and ``hi`` lie a fraction of the cell just outside
    the edge beyond the last sheet node. ``offset_lo`` and ``offset_hi`` are
    the :class:`EdgeOffset` used there, None at an end that is not free or
    when no surroundings were given.
    """

    i0: int
    i1: int
    lo: float
    hi: float
    free_lo: bool
    free_hi: bool
    offset_lo: EdgeOffset | None = None
    offset_hi: EdgeOffset | None = None

    @property
    def offsets_text(self) -> str:
        """Which offset each free end used, "" when none was judged."""
        return edge_offsets_text(self.offset_lo, self.offset_hi)

    def comparison_bounds(self, declared_lo: float, declared_hi: float,
                          domain_hi: float) -> tuple[float, float]:
        """Comparison bounds whose residual counts only free ends.

        A seam, overlap, or domain end has no independently solved edge.
        Use its solved coordinate so that it contributes zero residual.
        ``domain_hi`` is retained for callers using the shared span API.
        """
        lo = float(declared_lo) if self.free_lo else self.lo
        hi = float(declared_hi) if self.free_hi else self.hi
        return lo, hi


def sheet_continuation_masks(entries, periodic, shape):
    """Sheet edges and volume edges from the reports' realized PEC entries.

    Volume continuation occupies the segment leaving the sheet end, not
    merely the next node: a one-cell vacuum gap must remain a free end.
    """
    from rfx.boundaries.pec import _sheet_edge_masks, with_joints
    sheets = []
    volume_edges = None
    for entry in entries:
        if entry.sheet is not None:
            sheets.extend(with_joints(entry.sheet))
        elif entry.kind == "compound":
            sheets.extend(entry.parts)
        elif entry.kind == "volume":
            edges = entry.edges(periodic, shape)
            volume_edges = (tuple(m.copy() for m in edges) if volume_edges is None
                            else tuple(a | b for a, b in zip(volume_edges, edges)))
    sheet_edges = (_sheet_edge_masks(sheets, shape, periodic) if sheets else None)
    return sheet_edges, volume_edges


def solved_sheet_span(footprint, axis: int, nodes, declared_lo: float,
                      declared_hi: float, domain_hi: float, *, union=None, volume_edges=None,
                      edge_offset: float | None = None, periodic: bool = False,
                      fed=None, normal_axis: int | None = None, surroundings=None):
    """The solved extent of a sheet along one of its in-plane axes.

    The one place the solved-edge model is written. Three reports read it:
    preflight's ``sheet_effective_size`` (solved size against drawn size),
    preflight's ``off_lattice_design_edges`` and
    ``rfx.fidelity.fidelity_report`` (each face as |solved edge - drawn
    edge|, so the two print the same face residual). A free edge is solved a
    fraction of the OUTSIDE cell beyond its last covered node (see the module
    docstring). ``surroundings`` (a
    ``rfx.model.sheet_surroundings.SheetSurroundings``) judges that fraction
    per end and the result records it. Without it, or with ``edge_offset``
    given, one number holds at both ends (default ``EDGE_OFFSET``). An end that is not a free edge adds nothing: an end drawn at
    or past the domain boundary (a wall, or a continuation into the absorber
    pad), and an end whose whole row continues into other sheet metal in
    ``union`` (the realized sheet edge tuple, a seam inside one conductor), or into realized PEC volume
    edges in ``volume_edges``. At each end node, continuation, touching PEC
    metal along the sheet's normal axis, or the optional grid-shaped ``fed``
    mask joins that node. The end is joined only when every end node is
    joined; partial contact leaves a free edge. Normal-axis metal is skipped
    on the 2-D lane (normal size one), is inspected only on the end rows,
    and never wraps across a periodic
    normal boundary. If ``normal_axis`` is omitted, infer the uniquely
    singleton occupied transverse axis; ambiguous footprints retain the
    continuation/fed rule alone.

    ``footprint`` is the sheet's node mask restricted to the domain interior
    (``interior_lattice_mask``), ``nodes`` the axis node coordinates in domain
    metres, indexed like the mask (extra trailing entries are ignored).
    On a periodic axis the span follows the drawing: ``i1`` runs on past the
    stored line where the sheet reaches or crosses the seam, and ``lo`` and
    ``hi`` lie in the period of the drawing. A drawing of a period or more
    spans the domain once.
    Legacy callers may still supply a node mask as ``union``; it retains
    index-declared continuation semantics. Report callers supply edge tuples.
    Returns ``None`` when the footprint is empty.
    """
    from rfx._internal._axis_frame import drawn_run, line_coordinate
    from rfx.boundaries.pec import SheetFootprint, SparsePlaneMask
    sparse = isinstance(footprint, (SheetFootprint, SparsePlaneMask))
    if sparse and footprint.normal_axis is None:
        return None
    if sparse:
        fp_plane_axis = int(footprint.normal_axis)
        sparse = (axis != fp_plane_axis and
                  (normal_axis is None or int(normal_axis) == fp_plane_axis))
    if sparse:
        fp = footprint
        k = int(fp.plane)
        plane_2d = fp.mask if isinstance(fp, SheetFootprint) else fp.plane_2d(fp_plane_axis, k)
        plane_axes = tuple(t for t in range(3) if t != fp_plane_axis)
    else:
        fp = np.asarray(footprint, dtype=bool)
    other = tuple(i for i in range(fp.ndim) if i != axis)
    idx = (np.flatnonzero(plane_2d.any(axis=1 - plane_axes.index(axis))) if sparse
           else np.flatnonzero(fp.any(axis=other)))
    if idx.size == 0:
        return None
    nodes = np.asarray(nodes, dtype=float)[:fp.shape[axis]]
    tol = 1e-9 * max(float(domain_hi), 1e-12)
    i0, i1, image = int(idx[0]), int(idx[-1]), 0
    if periodic:
        i0, i1, image = drawn_run(idx, nodes, float(declared_lo), float(declared_hi), float(domain_hi))

    def position(index):
        return (line_coordinate(nodes, index + image * nodes.size, nodes.size, float(domain_hi)) if periodic
                else float(nodes[index]))

    if normal_axis is None:
        if sparse:
            other_inplane = next(t for t in plane_axes if t != axis)
            if np.count_nonzero(plane_2d.any(axis=1 - plane_axes.index(other_inplane))) > 1:
                normal_axis = fp_plane_axis
        else:
            occupied = np.where(fp)
            candidates = [a for a in other if np.unique(occupied[a]).size == 1]
            if len(candidates) == 1 and all(
                    np.unique(occupied[a]).size > 1 for a in other if a != candidates[0]):
                normal_axis = candidates[0]

    def line(mask, index, normal=None):
        selection: list = [slice(None)] * 3
        selection[fp_plane_axis] = k if normal is None else normal
        selection[axis] = index
        return np.asarray(mask[tuple(selection)], dtype=bool)

    def _contact(i_end, i_next):
        """The sheet's nodes at one end, and those of them that a conductor joins."""
        edge_index = min(i_end, i_next)
        if periodic:
            i_end, i_next = i_end % fp.shape[axis], i_next % fp.shape[axis]
            edge_index %= fp.shape[axis]
        if sparse:
            end = np.take(plane_2d, i_end, axis=plane_axes.index(axis))
            joined = np.zeros_like(end)
            if normal_axis is not None and fp.shape[normal_axis] > 1:
                for edges in (union if isinstance(union, (tuple, list)) else None, volume_edges):
                    if edges is not None and edges[normal_axis] is not None:
                        if k < fp.shape[normal_axis] - 1:
                            joined |= line(edges[normal_axis], i_end)
                        if k > 0:
                            joined |= line(edges[normal_axis], i_end, k - 1)
            if union is not None:
                if isinstance(union, (tuple, list)):
                    if union[axis] is not None:
                        joined |= line(union[axis], edge_index)
                else:
                    joined |= line(union, i_next)
            if volume_edges is not None:
                joined |= line(volume_edges[axis], edge_index)
            if fed is not None:
                joined |= line(fed, i_end)
            return end, joined
        end = np.take(fp, i_end, axis=axis)
        joined = np.zeros_like(end)
        if normal_axis is not None and fp.shape[normal_axis] > 1:
            n = normal_axis
            row_index = [slice(None)] * fp.ndim
            row_index[axis] = i_end
            row_normal = n - (axis < n)
            lower = [slice(None)] * end.ndim
            upper = [slice(None)] * end.ndim
            lower[row_normal], upper[row_normal] = slice(None, -1), slice(1, None)
            lower, upper = tuple(lower), tuple(upper)
            for edges in (union if isinstance(union, (tuple, list)) else None, volume_edges):
                if edges is not None and edges[n] is not None:
                    metal = np.asarray(edges[n][tuple(row_index)], dtype=bool)
                    joined[lower] |= metal[lower]
                    joined[upper] |= metal[lower]
        if union is not None:
            if isinstance(union, (tuple, list)):
                if union[axis] is not None:
                    joined |= np.take(np.asarray(union[axis], dtype=bool), edge_index, axis=axis)
            else:
                joined |= np.take(np.asarray(union, dtype=bool), i_next, axis=axis)
        if volume_edges is not None:
            joined |= np.take(volume_edges[axis], edge_index, axis=axis)
        if fed is not None:
            joined |= np.take(fed, i_end, axis=axis)
        return end, joined

    def _joined(i_end, i_next):
        end, joined = _contact(i_end, i_next)
        return bool(end.any()) and bool(joined[end].all())

    def _offset(i_end, side):
        if edge_offset is not None or surroundings is None:
            return None
        n = fp_plane_axis if sparse else normal_axis
        if n is None:
            return EdgeOffset(EDGE_OFFSET, "fixed", "the sheet's normal axis is not known")
        count = fp.shape[axis]
        following, beyond = i_end + side, i_end + 1 if side > 0 else i_end - 2
        if periodic:
            following, beyond = following % count, beyond % count
        if sparse:
            plane = k
            rows = np.take(plane_2d, i_end % count, axis=plane_axes.index(axis))
        else:
            plane = int(np.flatnonzero(fp.any(axis=tuple(i for i in range(fp.ndim) if i != n)))[0])
            rows = np.take(np.take(fp, i_end % count, axis=axis), plane, axis=n - (axis < n))
        joined = _contact(i_end, i_end + side)[1]
        facing = rows & ~(joined if sparse else np.take(joined, plane, axis=n - (axis < n)))
        gap = False
        for edges in (union if isinstance(union, (tuple, list)) else None, volume_edges):
            for component in range(3):
                index = beyond if component == axis else following
                if edges is None or edges[component] is None or not 0 <= index < count:
                    continue
                if sparse:
                    metal = line(edges[component], index)
                else:
                    metal = np.take(np.take(np.asarray(edges[component], dtype=bool), index, axis=axis),
                                    plane, axis=n - (axis < n))
                gap = gap or bool(np.any(metal & facing))
        return surroundings.edge(axis, i_end, side, n, plane, rows,
                                 width=i1 - i0, one_cell_gap=gap)

    free_lo = bool((periodic or i0 > 0) and (periodic or float(declared_lo) > tol)
                   and not _joined(i0, i0 - 1))
    free_hi = bool((periodic or i1 + 1 < nodes.size)
                   and (periodic or float(declared_hi) < float(domain_hi) - tol)
                   and not _joined(i1, i1 + 1))
    lo, hi = position(i0), position(i1)
    default = EDGE_OFFSET if edge_offset is None else edge_offset
    below = position(i0) - position(i0 - 1) if free_lo else 0.0
    above = position(i1 + 1) - position(i1) if free_hi else 0.0
    drawn = (float(declared_hi) if free_hi else hi) - (float(declared_lo) if free_lo else lo)
    offset_lo, offset_hi = settled_offsets(
        (_offset(i0, -1) if free_lo else None, _offset(i1, 1) if free_hi else None),
        (below, above), drawn - (hi - lo))
    if free_lo:
        lo -= (default if offset_lo is None else offset_lo.cells) * below
    if free_hi:
        hi += (default if offset_hi is None else offset_hi.cells) * above
    return SolvedSheetSpan(i0, i1, lo, hi, free_lo, free_hi, offset_lo, offset_hi)
