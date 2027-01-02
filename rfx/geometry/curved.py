"""Curved surface primitives for conformal antenna geometries.

Uses staircase approximation: the curved surface is decomposed
into thin rectangular slices along the curvature axis.
"""

from __future__ import annotations

from copy import copy
from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np
import jax.numpy as jnp

from rfx.core.jax_utils import is_tracer
from rfx.errors import RfxRefusal
from rfx.geometry.csg import Box

if TYPE_CHECKING:
    from rfx.grid import Grid
    from rfx.model.graded_grid import NonUniformGrid


def solved_as_sheet(sim, shape):
    """A metal strip bent in a 3-D model is one sheet. In a 2-D cross-section it is filled."""
    return isinstance(shape, CurvedPatch) and getattr(sim, "_mode", "3d") == "3d"


class CurvedPatch:
    """A rectangular patch curved along one axis with a given radius.

    In a 3-D model a metal patch is one bent sheet of zero thickness.
    A cell along the bend belongs to it when the middle of the cell does,
    as for a solid, and holds a flat piece on the z plane nearest to the
    arc there, or to its lowest point in the cell that holds it. Upright
    pieces join two neighbours on different planes and lead each end to the
    plane nearest to its drawn height, so metal that touches the end is
    joined to it. Metal touches the arc when it is no farther from it than
    0.005 of the shortest side of the cell there, since the numbers of a
    drawing are rounded. Where metal drawn apart from the bend holds a node, the flat piece can take the next plane on the other side
    of the arc, and the end can stop a node before or a plane short. Where
    the bend and metal that it touches still share no node, edges lead the
    bend to it. An arc that crosses a wall of the domain ends on it. In an
    absorber it goes on, as other metal does. In a 2-D cross-section the
    patch fills the cell layer above the arc.

    Parameters
    ----------
    center : tuple (x, y, z)
        Center of the patch in 3D space.
    length : float
        Patch length along the curvature axis.
    width : float
        Patch width perpendicular to curvature.
    radius : float
        Curvature radius (larger = flatter).
    axis : str
        Axis along which the patch is curved ("x" or "y").
    """

    def __init__(self, *, center, length, width, radius, axis="x"):
        from rfx._traced_inputs import admit_traced_inputs
        admit_traced_inputs("CurvedPatch", {"length": length, "radius": radius})
        if not is_tracer(radius) and not (np.isfinite(radius) and radius > 0):
            raise RfxRefusal(f"CurvedPatch requires a radius > 0 and finite, got {radius!r}")
        self.center = center
        self.length = length
        self.width = width
        self.radius = radius
        self.axis = axis

    def bounding_box(self) -> tuple[tuple[float, float, float],
                                    tuple[float, float, float]]:
        cx, cy, cz = self.center
        hl = self.length / 2
        hw = self.width / 2
        s = min(hl, self.radius)
        z_arc = self.radius - np.sqrt(self.radius**2 - s**2)
        if self.axis == "x":
            return ((cx - hl, cy - hw, cz), (cx + hl, cy + hw, cz + z_arc))
        else:
            return ((cx - hw, cy - hl, cz), (cx + hw, cy + hl, cz + z_arc))

    def _mask_components(self, dx):
        """Expose child masks for the shared periodic image fold."""
        return self.to_staircase(dx)

    def mask_on_coords(
        self,
        x: jnp.ndarray | np.ndarray,
        y: jnp.ndarray | np.ndarray,
        z: jnp.ndarray | np.ndarray,
    ) -> jnp.ndarray:
        """Evaluate curved patch occupancy via staircase decomposition."""
        dx_est = float(x[1] - x[0]) if len(x) > 1 else 1e-3
        result = jnp.zeros((len(x), len(y), len(z)), dtype=jnp.bool_)
        for box in self.to_staircase(dx_est):
            result = result | box.mask_on_coords(x, y, z)
        return result

    def mask(self, grid: Grid | NonUniformGrid) -> jnp.ndarray:
        if getattr(grid, 'periodic_axes', ''):
            result = jnp.zeros(grid.shape, dtype=jnp.bool_)
            from rfx._internal._periodic import first_cell
            for box in self.to_staircase(first_cell(grid, 0)):
                result = result | box.mask(grid)
            return result
        from rfx.geometry.csg import _grid_coords
        x, y, z = _grid_coords(grid)
        return self.mask_on_coords(x, y, z)

    def to_staircase(self, dx: float) -> list[Box]:
        """Decompose curved patch into staircase boxes.

        Parameters
        ----------
        dx : float
            Grid cell size. Each box is approximately one cell wide
            along the curvature axis.

        Returns
        -------
        list of Box
            Flat box segments approximating the curved surface. Added one by
            one they leave the steps open. Add the CurvedPatch itself for a
            continuous metal sheet.
        """
        n_segments = max(2, int(np.ceil(self.length / dx)))
        boxes = []
        cx, cy, cz = self.center
        half_len = self.length / 2
        seg_width = self.length / n_segments

        for i in range(n_segments):
            s = -half_len + (i + 0.5) * seg_width
            s_clamped = min(abs(s), self.radius)
            z_offset = self.radius - np.sqrt(self.radius**2 - s_clamped**2)

            if self.axis == "x":
                box_center_x = cx + s
                box_center_y = cy
                box_center_z = cz + z_offset
                corner_lo = (
                    box_center_x - seg_width / 2,
                    box_center_y - self.width / 2,
                    box_center_z,
                )
                corner_hi = (
                    box_center_x + seg_width / 2,
                    box_center_y + self.width / 2,
                    box_center_z,
                )
            elif self.axis == "y":
                box_center_x = cx
                box_center_y = cy + s
                box_center_z = cz + z_offset
                corner_lo = (
                    box_center_x - self.width / 2,
                    box_center_y - seg_width / 2,
                    box_center_z,
                )
                corner_hi = (
                    box_center_x + self.width / 2,
                    box_center_y + seg_width / 2,
                    box_center_z,
                )
            else:
                raise ValueError(f"axis must be 'x' or 'y', got '{self.axis}'")

            boxes.append(Box(corner_lo=corner_lo, corner_hi=corner_hi))

        return boxes

    def _drawn_area(self):
        """Area of the drawn arc. Past one radius from its middle the patch is drawn level."""
        half = self.length / 2
        bent = min(half, self.radius)
        return float(2 * self.width * (self.radius * np.arcsin(bent / self.radius) + half - bent))

    def _height(self, s):
        """Height of the arc at distance *s* from its middle."""
        s = np.minimum(np.abs(s), self.radius)
        return self.center[2] + self.radius - np.sqrt(self.radius**2 - s**2)

    def _pec_sheets(self, coords, cell_sizes, *, name, grid, nominal_grid=None):
        """The bend as zero-thickness boxes between grid nodes, and the sheet of each."""
        from rfx.boundaries.pec import SheetGroup
        from rfx.geometry.sheet_plane import _sheet_plane_setup

        along = ("x", "y").index(self.axis)
        across = 1 - along
        for axis in (along, 2):
            if is_tracer(coords[axis]):
                raise RfxRefusal(
                    f"PEC CurvedPatch {name!r}: its steps are set by the nodes along the bend and in z, and axis "
                    f"{'xyz'[axis]} is a JAX tracer. Use a concrete profile there.")
        lo, hi = self.bounding_box()
        nominal = coords
        if is_tracer(coords[across]):
            setup = _sheet_plane_setup(
                Box(lo, (*hi[:2], lo[2])), coords, cell_sizes, normal_axis=2, name=name, grid=grid,
                nominal_grid=nominal_grid)
            nominal = setup.coords
        lines = [_unrolled_nodes(nominal, grid, a, lo[a], hi[a]) for a in range(3)]
        if any(hi[a] < lines[a][0] or lo[a] > lines[a][-1] for a in range(2)):
            return SheetGroup((), ())
        first, last = _covered_cells(lines[along], lo[along], hi[along])
        side = _covered_cells(lines[across], lo[across], hi[across])
        if first == last or side[0] == side[1]:
            short = along if first == last else across
            raise RfxRefusal(f"PEC CurvedPatch {name!r} covers no cell middle along {'xyz'[short]}. Refine the mesh there.")
        return BentLayout(self, lines, (first, last), side, coords, cell_sizes, name=name, grid=grid,
                          nominal_grid=nominal_grid).group()


class BentLayout:
    """The node planes on which one metal bend is built, cell by cell along the bend and across it."""

    def __init__(self, patch, lines, span, side, coords, cell_sizes, *, name, grid, nominal_grid):
        from rfx._internal._grid_metric import node_tie_tol
        self.patch, self.lines, self.side, self.coords, self.cell_sizes = patch, lines, side, coords, cell_sizes
        self.name, self.grid, self.nominal_grid = name, grid, nominal_grid
        self.first, self.last = span
        self.along = ("x", "y").index(patch.axis)
        self.across = 1 - self.along
        self.shape = (len(coords[0]), len(coords[1]), len(coords[2]))
        self.turn = {a: float(grid.domain[a]) for a in range(3) if "xyz"[a] in getattr(grid, "periodic_axes", "")}
        nodes, z = lines[self.along], lines[2]
        middle = patch.center[self.along]
        lo, hi = patch.bounding_box()
        starts, stops = nodes[self.first:self.last], nodes[self.first + 1:self.last + 1]
        tie = node_tie_tol(0., float((stops - starts).min()))
        self.heights = patch._height((starts + stops) / 2 - middle)
        self.heights[(starts - tie <= middle) & (middle <= stops + tie)] = patch.center[2]

        def plane(height):
            """Nearest node plane, or one step past the first or last where the arc lies outside the mesh."""
            tie = node_tie_tol(height, z[1] - z[0])
            return -1 if height < z[0] - tie else len(z) if height > z[-1] + tie else _nearest(z, height)
        columns = [plane(float(h)) for h in self.heights]
        self.level = np.repeat(np.array(columns)[:, None], side[1] - side[0], axis=1)
        self.ends = [self._clip(plane(float(patch._height(edge - middle)))) if nodes[0] - tie <= edge <= nodes[-1] + tie else None
                     for edge in (lo[self.along], hi[self.along])]

        def inside(a, start, stop):
            line = lines[a][start:stop + 1]
            tie = node_tie_tol(0., float(np.diff(lines[a]).min()))
            return (line >= lo[a] - tie) & (line <= hi[a] + tie)
        self.drawn = inside(self.along, self.first, self.last)[:, None] & inside(self.across, *side)[None]
        built = [k for k in (*columns, *self.ends) if k is not None and self._in_mesh(k)] or [0]
        self.planes = np.arange(max(min(built) - 1, 0), min(max(built) + 1, len(z) - 1) + 1)
        self.dropped = np.zeros((*self.drawn.shape, len(self.planes)), dtype=bool)
        self.early = np.zeros_like(self.dropped)
        self.over = np.zeros((2, *self.dropped.shape[1:]), dtype=bool)
        self.risers = np.zeros_like(self.dropped)
        self.bridges = np.zeros_like(self.dropped)
        self.nearest = np.zeros((self.last - self.first + 1, len(self.planes)), dtype=bool)
        for i, at in enumerate(nodes[self.first:self.last + 1]):
            k = plane(float(patch._height(at - middle)))
            if k in self.planes and k in columns[max(i - 1, 0):i + 1]:
                self.nearest[i, k - self.planes[0]] = True

    def _window(self, more):
        out = [self.planes] * 3
        out[self.along], out[self.across] = np.arange(self.first, self.last + 1), np.arange(self.side[0], self.side[1] + 1)
        for a in (self.along, 2):
            out[a] = np.arange(max(out[a][0] - more, 0), min(out[a][-1] + more, len(self.lines[a]) - 1) + 1)
        return out

    def window(self, more=0):
        """Mesh indices of the nodes that the bend can use, per axis, and *more* nodes on each side along the bend and in z."""
        return tuple(w % n for w, n in zip(self._window(more), self.shape, strict=True))

    def nodes(self, more=0):
        """Positions of the window's nodes where the bend is drawn, not at another period."""
        return tuple(line[w] for w, line in zip(self._window(more), self.lines, strict=True))

    def frame(self):
        """The layout with one more node on each side along the bend and in z, in which edges can lead it to other metal."""
        wide, now = self._window(1), copy(self)
        now.first, now.last, now.planes = int(wide[self.along][0]), int(wide[self.along][-1]), wide[2]
        return now

    def _in_mesh(self, k):
        return 0 <= k < len(self.lines[2])

    def _clip(self, k):
        return np.clip(k, 0, len(self.lines[2]) - 1)

    def _spans(self, level):
        """``(axis, nodes along, nodes across, planes)`` of each flat piece and each step, every span with both ends."""
        flat, pieces = self._clip(level), []
        for i, row in enumerate(level):
            pieces += [(2, (i, i + 1), rows, (k, k)) for rows, (k,) in _runs(row) if self._in_mesh(k)]
        for i, (a, b) in enumerate(zip(flat, flat[1:], strict=False), 1):
            pieces += [(self.along, (i, i), rows, (min(pair), max(pair))) for rows, pair in _runs(a, b) if pair[0] != pair[1]]
        for j, (a, b) in enumerate(zip(flat.T, flat.T[1:], strict=False), 1):
            pieces += [(self.across, span, (j, j), (min(pair), max(pair))) for span, pair in _runs(a, b) if pair[0] != pair[1]]
        for node, k, row in ((0, self.ends[0], flat[0]), (len(flat), self.ends[1], flat[-1])):
            if k is not None:
                pieces += [(self.along, (node, node), rows, (min(k, p), max(k, p))) for rows, (p,) in _runs(row) if p != k]
        return pieces

    def _block(self, along, across, planes):
        base = int(self.planes[0])
        return (slice(along[0], along[1] + 1), slice(across[0], across[1] + 1), slice(planes[0] - base, planes[1] - base + 1))

    def avoid(self, taken):
        """The bend kept off the *taken* nodes of its window, or None when nothing changes.

        An end that cannot reach its drawn height at the last node goes up or down one node before, as far as it can, and from there on to
        the last node where that is free.
        A node on the plane nearest to the arc stays, as in a flat sheet. Elsewhere a cell moves to the next plane
        beside the arc, and metal beyond the drawn outline and the last steps to an end height are left out.
        Each strip of cells along the bend is decided by the nodes on its own two sides.
        """
        taken = np.moveaxis(taken, self.across, 1)
        base = int(self.planes[0])
        taken = taken & ~(self.drawn[..., None] & self.nearest[:, None])
        blocked = taken & self.drawn[..., None]
        level, routes = self.level.copy(), {}
        for s in range(level.shape[1]):
            beside = blocked[:, s] | blocked[:, s + 1]
            if beside.any():
                key = level[:, s].tobytes(), beside.tobytes()
                if key not in routes:
                    routes[key] = level[:, s] if self._cost(level[:, s], beside) < 1e3 else self._route(beside)
                level[:, s] = routes[key]
        used = np.zeros_like(taken)
        for _, along, across, planes in self._spans(level):
            used[self._block(along, across, planes)] = True
        dropped, early, over = used & taken & ~self.drawn[..., None], np.zeros_like(taken), np.zeros_like(self.over)
        flat = self._clip(level)
        for end, node, before, starts in ((0, 0, 1, flat[0]), (1, len(flat), len(flat) - 1, flat[-1])):
            k = self.ends[end]
            for s, start in enumerate(starts):
                if k is None:
                    continue
                at = np.arange(start, k + 1) - base if k >= start else np.arange(start, k - 1, -1) - base
                for r in (s, s + 1):
                    lost = taken[node, r, at]
                    lost[0] &= not self.drawn[node, r] and len(level) > 1
                    beyond = np.logical_or.accumulate(lost)
                    dropped[node, r, at] |= beyond
                    if len(at) > 1 and len(level) > 1 and lost.any():
                        free = ~np.logical_or.accumulate(taken[before, r, at])
                        early[before, r, at] |= free
                        if free.any():
                            top = np.flatnonzero(free)[-1]
                            over[end, r, at[top]] |= beyond[top] and not taken[node, r, at[top]]
        if all((new == old).all() for new, old in ((level, self.level), (dropped, self.dropped), (early, self.early), (over, self.over))):
            return None
        now = copy(self)
        now.level, now.dropped, now.early, now.over = level, dropped, early, over
        return now.group()

    def reach(self, bridges, risers):
        """The bend with further edges from the marked nodes of its frame: *bridges* along the bend and upright *risers*."""
        now = copy(self)
        now.bridges, now.risers = bridges, risers
        return now.group()

    def _links(self):
        """``(piece, nodes left out, starts of the edges in its needed direction)`` of the edges that lead to a contact."""
        def span(marks, more):
            on = np.flatnonzero(marks)
            return int(on[0]), int(on[-1]) + more
        found = []
        for axis, edges in ((self.along, self.risers), (2, self.bridges)):
            step = 2 if axis == self.along else 0
            held = edges | np.roll(edges, 1, axis=step)
            for at in np.flatnonzero(edges.any(axis=(1, 2) if axis == self.along else (0, 1))):
                on = np.take(edges, at, axis=0 if axis == self.along else 2)
                rows = span(on.any(axis=1 if axis == self.along else 0), 0)
                start = min(rows[0], edges.shape[1] - 2)
                rows, run = (start, max(rows[1], start + 1)), span(on.any(axis=0 if axis == self.along else 1), 1)
                base = int(self.planes[0])
                piece = (axis, (at, at), rows, (run[0] + base, run[1] + base)) if axis == self.along else (axis, run, rows, (at + base, at + base))
                block = self._block(*piece[1:])
                found.append((piece, ~held[block], edges[block]))
        return found

    def _cost(self, level, blocked):
        cost = sum(self._column(i, k, blocked) for i, k in enumerate(level))
        return cost + sum(self._step(i + 1, a, b, blocked) for i, (a, b) in enumerate(zip(level, level[1:], strict=False)))

    def _column(self, i, k, blocked):
        z = self.lines[2]
        if not self._in_mesh(k):
            return 0.
        return abs(z[k] - self.heights[i]) / (z[-1] - z[0]) * len(z) + 1e3 * bool(blocked[i:i + 2, k - self.planes[0]].any())

    def _step(self, node, a, b, blocked):
        low, high = sorted(int(self._clip(k)) for k in (a, b))
        base = int(self.planes[0])
        return 1e-6 * (high - low) + (1e3 * bool(blocked[node, low - base:high - base + 1].any()) if low != high else 0.)

    def _route(self, blocked):
        """The planes nearest to the arc, one of the two beside it per cell, that keep off the blocked nodes."""
        z = self.lines[2]
        choices = []
        for h, k in zip(self.heights, self.level[:, 0], strict=True):
            above = int(np.searchsorted(z, h))
            choices.append([p for p in (above - 1, above) if p in self.planes] if self._in_mesh(k) else [k])
        best = {k: (self._column(0, k, blocked), [k]) for k in choices[0]}
        for i, pair in enumerate(choices[1:], 1):
            best = {k: min(((cost + self._step(i, path[-1], k, blocked) + self._column(i, k, blocked), [*path, k])
                            for cost, path in best.values()), key=lambda item: item[0]) for k in pair}
        return min(best.values(), key=lambda item: item[0])[1]

    def group(self):
        from rfx.boundaries.pec import SheetGroup
        from rfx.geometry.rasterize_grid import sheet_spec_from_shape
        pieces = [(*piece, self.dropped[self._block(*piece[1:])]) for piece in self._spans(self.level)]
        for end, p in np.argwhere(self.over.any(axis=1)):
            start, k, rows = (0, len(self.level) - 1)[end], int(self.planes[p]), self.over[end, :, p]
            pieces.append((2, (start, start + 1), (0, len(rows) - 1), (k, k), ~np.repeat(rows[None, :, None], 2, axis=0)))
        extra = self.early
        for i in np.flatnonzero(extra.any(axis=(1, 2))):
            rows, planes = (np.flatnonzero(extra[i].any(axis=a)) for a in (1, 0))
            start = min(rows[0], extra.shape[1] - 2)
            rows = start, max(rows[-1], start + 1)
            planes = int(self.planes[planes[0]]), int(self.planes[planes[-1]])
            if planes[0] != planes[1]:
                pieces.append((self.along, (i, i), rows, planes, ~extra[self._block((i, i), rows, planes)]))
        parts, boxes = [], []
        frame = self.frame()
        for place, (normal, along, across, planes), lost, starts in [*((self, piece[:4], piece[4], None) for piece in pieces),
                                                                     *((frame, *link) for link in frame._links())]:
            window, piece = place.window(), place._box(along, across, planes)
            part = replace(sheet_spec_from_shape(piece, self.coords, self.cell_sizes, normal_axis=normal, name=self.name,
                                                 grid=self.grid, nominal_grid=self.nominal_grid), join_by_bounds=False)
            if lost.any() or starts is not None:
                block = place._block(along, across, planes)
                index = [window[a][block[2 if a == 2 else int(a != self.along)]] for a in range(3) if a != normal]

                def on_plane(marks):
                    whole = np.zeros([n for a, n in enumerate(self.shape) if a != normal], dtype=bool)
                    np.logical_or.at(whole, np.ix_(*index), np.moveaxis(marks, 1, self.across).squeeze(axis=normal))
                    return whole
                part = self._without(part, on_plane(lost), self.along if normal == 2 else 2, None if starts is None else on_plane(starts))
                if part is None:
                    continue
            parts.append(part)
            boxes.append(piece)
        return SheetGroup(tuple(parts), tuple(boxes), self)

    def _box(self, along, across, planes):
        corners = np.zeros((2, 3))
        for a, start, span in ((self.along, self.first, along), (self.across, self.side[0], across), (2, 0, planes)):
            corners[:, a] = self.lines[a][[start + span[0], start + span[1]]]
        for a, period in self.turn.items():
            corners[:, a] -= np.floor(corners[0, a] / period + 1e-9) * period
        (x, y, z), (u, v, w) = corners.tolist()
        return Box((x, y, z), (u, v, w))

    def _without(self, part, gone, needed, starts=None):
        """A sheet without some of its nodes, or None when no edge along its in-plane axis ``needed`` is left.

        With *starts*, only the edges from these nodes are kept along that axis.
        """
        from rfx.boundaries.pec import SheetFootprint
        kept = ~gone
        plane = tuple(a for a in range(3) if a != part.normal_axis)
        for t, a in enumerate(plane):
            if a in self.turn:
                kept = np.concatenate((kept, np.take(kept, [0], axis=t)), axis=t)
                starts = starts if starts is None else np.concatenate((starts, np.take(starts, [0], axis=t)), axis=t)
        u, v = np.asarray(part.edge_u), np.asarray(part.edge_v)
        u = u & (kept[:-1] & kept[1:])[:u.shape[0], :u.shape[1]]
        v = v & (kept[:, :-1] & kept[:, 1:])[:v.shape[0], :v.shape[1]]
        if starts is not None:
            u, v = (m & starts[:m.shape[0], :m.shape[1]] if a == needed else m for a, m in zip(plane, (u, v), strict=True))
        if not (u, v)[plane.index(needed)].any():
            return None
        raw = part.unwrapped_footprint
        return replace(
            part, edge_u=u, edge_v=v,
            footprint=SheetFootprint(self.shape, part.normal_axis, part.plane, part.footprint.mask & ~gone),
            unwrapped_footprint=None if raw is None else SheetFootprint(
                raw.shape, part.normal_axis, part.plane, raw.mask & kept[:raw.mask.shape[0], :raw.mask.shape[1]]))


def _unrolled_nodes(coords, grid, axis, lo, hi):
    """Grid nodes of an axis, repeated over every period that a drawn span reaches."""
    line = np.asarray(coords[axis], dtype=np.float64)
    if "xyz"[axis] not in getattr(grid, "periodic_axes", ""):
        return line
    period = float(grid.domain[axis])
    turns = np.arange(np.floor(lo / period) - 1, np.floor(hi / period) + 2)
    return np.append((line + turns[:, None] * period).ravel(), (turns[-1] + 1) * period)


def _runs(*rows):
    """``((first cell, last cell + 1), values)`` of each stretch over which all rows keep their values."""
    pairs = np.array(rows).T
    starts = [0, *(np.flatnonzero((pairs[1:] != pairs[:-1]).any(axis=1)) + 1), len(pairs)]
    return [((int(a), int(b)), tuple(int(v) for v in pairs[a])) for a, b in zip(starts, starts[1:], strict=False)]


def _nearest(line, value):
    from rfx._internal._grid_metric import nearest_node_index
    k = int(np.clip(np.searchsorted(line, value) - 1, 0, len(line) - 2))
    return nearest_node_index(line, value, line[k + 1] - line[k])


def _covered_cells(line, lo, hi):
    """First and last node of the cells whose middle lies on the drawn span."""
    from rfx._internal._grid_metric import node_tie_tol
    middle, width = (line[:-1] + line[1:]) / 2, np.diff(line)
    inside = np.flatnonzero((middle >= lo - node_tie_tol(lo, width)) & (middle <= hi + node_tie_tol(hi, width)))
    return (int(inside[0]), int(inside[-1]) + 1) if inside.size else (0, 0)
