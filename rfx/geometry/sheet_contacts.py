"""Joints of drawn PEC sheets that meet other metal inside a cell.

A sheet covers whole cell edges, a solid the cells whose middle it holds. Where the two touch inside a cell, neither
may own that cell. A joint is the missing edges, kept with the sheet they belong to.

One rule keeps drawn gaps open. A joint is made only where all metal on its nodes, and all other joints that ask for a
node that no drawing holds, belong together. Pieces belong together at a node when their drawings touch within ``REACH`` cells
of it, directly or through other metal, in the same row across the corner and in the same period. A touch counts only in
the rows that it covers in the drawing, so no edge is added across a node line that lies in a drawn slot, also where the grid
rounds a piece into the slot. A slot not much wider than a cell can still close, because metal is rounded to the grid: one between
two node lines has no row of its own.
The edge between two joined rows follows only where the drawn metal runs from one to the other. The drawing order has no effect.

A bend is built on nodes near its arc before any joint is made. By the same rule it keeps off the nodes of metal drawn apart from it.
Last, the bend filled as a solid is the judge of its contacts. Where a drawing touches the arc and the filled bend shares a node column with
that metal, but the sheet does not, the shortest free way leads the sheet to the metal there.
"""
from __future__ import annotations

from dataclasses import replace
from functools import cached_property
from itertools import combinations, product
from typing import NamedTuple

import jax
import numpy as np

from rfx._internal._grid_metric import NODE_TOUCH_REL
from rfx.boundaries.pec import SheetFootprint, SheetGroup, SheetSpec, WireSpec, _shift, sheet_members, sheet_sparse_edge_masks
from rfx.core.jax_utils import is_tracer
from rfx.geometry.arc_contacts import Arc, Touch, distance_to
from rfx.geometry.csg import Box
from rfx.geometry.curved import CurvedPatch

REACH = 1
ARC_TOUCH_REL = 5e-3
"""How far from an arc metal still touches it, over the shortest side of the cell there. The numbers of a drawing are rounded."""


def _host_lattice(grid, coords, cell_sizes, domain_faces):
    """Node lines, cell sizes and domain walls as host arrays. A traced mesh is read at its nominal profiles, as its sheets are."""
    if any(is_tracer(v) for v in (*coords[:3], *cell_sizes)):
        from rfx.geometry.rasterize_grid import cell_sizes_from_nonuniform_grid, coords_from_nonuniform_grid, volume_domain_faces
        from rfx.model.graded_grid import host_nominal_grid
        with jax.ensure_compile_time_eval():
            nominal = host_nominal_grid(grid)
            coords, cell_sizes = coords_from_nonuniform_grid(nominal), cell_sizes_from_nonuniform_grid(nominal)
            domain_faces = volume_domain_faces(nominal)
    return ([np.asarray(line, dtype=np.float64) for line in coords[:3]],
            [np.asarray(size, dtype=np.float64) for size in cell_sizes], domain_faces)


def _host_box(lo, hi):
    if any(v is None or is_tracer(v) for v in (*lo, *hi)):
        return None
    pair = np.array([lo, hi], dtype=float)
    return pair.min(axis=0), pair.max(axis=0)


class _Piece:
    """One drawn piece of metal: its shape and its sheet, group of sheets or filament. A solid has none of these."""

    def __init__(self, shape, solved, wall=None):
        self.shape, self.solved, self.wall = shape, solved, wall
        self.blocks = self._blocks()
        self.arc = isinstance(shape, CurvedPatch)
        self.slanted, self.straight = self._segments() if self.blocks is None and isinstance(solved, WireSpec) else ([], [])
        self.held: tuple = (None,)
        bounds = None
        if self.blocks:
            bounds = (np.min([low - r for low, _, r in self.blocks], axis=0), np.max([high + r for _, high, r in self.blocks], axis=0))
        elif self.blocks is None and hasattr(shape, "bounding_box"):
            try:
                bounds = _host_box(*shape.bounding_box())
            except (AttributeError, TypeError, ValueError, NotImplementedError):
                bounds = None
        self.bounds = bounds

    def _blocks(self):
        """The drawing as blocks with a radius around each, or None for a shape that is not made of such blocks."""
        if isinstance(self.shape, Box):
            box = _host_box(self.shape.corner_lo, self.shape.corner_hi)
            return [] if box is None else [(*box, 0.)]
        points = getattr(self.shape, "points", None)
        if points is None or any(is_tracer(v) for p in points for v in p):
            return None
        boxes = [_host_box(a, b) for a, b in zip(points[:-1], points[1:])]
        if any(box is None or np.count_nonzero(box[1] - box[0]) > 1 for box in boxes):
            return None
        return [(*box, float(self.shape.radius or 0.)) for box in boxes if box is not None]

    def _segments(self):
        """The segments of a wire with a slanted part: the slanted ones by their ends, the others as blocks."""
        if any(is_tracer(v) for p in self.shape.points for v in p):
            return [], []
        points = [np.array(p, dtype=float) for p in self.shape.points]
        radius, slanted, straight = float(self.shape.radius or 0.), [], []
        for a, b in zip(points[:-1], points[1:], strict=True):
            if np.count_nonzero(a != b) > 1:
                slanted.append((a, b, radius))
            else:
                straight.append((np.minimum(a, b), np.maximum(a, b), radius))
        return slanted, straight

    @cached_property
    def wire_nodes(self):
        masks = [np.asarray(m) for m in self.solved.edges]
        return np.logical_or.reduce([m | np.roll(m, 1, axis=a) for a, m in enumerate(masks)])


class _StepsInsideThePeriod:
    """The steps of a filled bend, each moved by whole periods of z into the domain. A plane drawn outside is refused there."""

    def __init__(self, bend, period):
        self.bend, self.period = bend, period
        self.mask_on_coords = bend.mask_on_coords

    def _mask_components(self, dx):
        steps = []
        for box in self.bend._mask_components(dx):
            down = float(np.floor(box.corner_lo[2]/self.period)*self.period)
            steps.append(replace(box, corner_lo=(*box.corner_lo[:2], box.corner_lo[2] - down), corner_hi=(*box.corner_hi[:2], box.corner_hi[2] - down)))
        return steps


class _DrawnMetal:
    """All drawn metal of one model on its host lattice, closed walls included."""

    def __init__(self, metal, pinned, *, grid, coords, cell_sizes, domain_faces):
        self.nodes, self.sizes, self.faces = _host_lattice(grid, coords, cell_sizes, domain_faces)
        self.grid = grid
        self.shape = (len(self.nodes[0]), len(self.nodes[1]), len(self.nodes[2]))
        self.periodic = tuple(a in getattr(grid, "periodic_axes", "") for a in "xyz")
        self.period = [float(size.sum()) if p else 0. for size, p in zip(self.sizes, self.periodic, strict=True)]
        self.tol = np.array([1e-6*size.min() for size in self.sizes])
        self.arc_tol = np.array([2*ARC_TOUCH_REL*size.max() for size in self.sizes])
        self.pieces = [_Piece(shape, solved) for shape, solved in metal]
        self.pieces += [_Piece(None, sheet) for sheet in pinned]
        self.pieces += self._walls()
        self.count = len(metal)
        self._contacts: dict = {}
        self._touches: dict = {}
        self._blocks: dict = {}
        self._partners: dict = {}
        self._level: dict = {}
        nowhere = np.full(3, -np.inf), np.full(3, np.inf)
        self.low, self.high = (np.array([(p.bounds or nowhere)[side] for p in self.pieces]) for side in (0, 1))

    def _walls(self):
        walls = []
        lo = [line[0] for line in self.nodes]
        hi = [line[0] + period if period else line[-1] for line, period in zip(self.nodes, self.period, strict=True)]
        for face in sorted(getattr(self.grid, "pec_faces", None) or ()):
            a, high = "xyz".index(face[0]), face.endswith("hi")
            if self.periodic[a] or self.shape[a] < 2:
                continue
            index = self.shape[a] - 1 - int(getattr(self.grid, f"pad_{face[0]}_hi", 0)) if high else int(
                getattr(self.grid, f"pad_{face[0]}_lo", 0))
            at = self.nodes[a][index]
            drawn = float(self.faces[a][0]) if high and self.faces is not None and self.faces[a] is not None else at
            low, up = list(lo), list(hi)
            low[a], up[a] = min(drawn, at), max(drawn, at)
            walls.append(_Piece(Box((low[0], low[1], low[2]), (up[0], up[1], up[2])), None, wall=(a, index)))
        return walls

    def window(self, lo, hi):
        """Node indices per axis of the cells between *lo* and *hi*, at most one period."""
        out = []
        for a in range(3):
            line, n = self.nodes[a], self.shape[a]
            if self.periodic[a]:
                first, last = (int(np.searchsorted(line, v - np.floor(v/self.period[a])*self.period[a]) + np.floor(v/self.period[a])*n)
                               for v in (lo[a] + self.tol[a], hi[a] - self.tol[a]))
                first = first - 1
                out.append(np.arange(n) if last - first >= n else np.arange(first, last + 1) % n)
            else:
                first = np.searchsorted(line, lo[a] + self.tol[a]) - 1
                last = np.searchsorted(line, hi[a] - self.tol[a])
                out.append(np.arange(max(first, 0), min(last, n - 1) + 1))
        return tuple(out)

    def holds(self, piece, window):
        """Which nodes of a window the piece holds, with the joints it has so far."""
        held = np.zeros([len(w) for w in window], dtype=bool)
        if piece.wall is not None:
            a, index = piece.wall
            return held | (window[a] == index).reshape([-1 if b == a else 1 for b in range(3)])
        if isinstance(piece.solved, WireSpec):
            return piece.wire_nodes[np.ix_(*window)]
        if piece.solved is None and piece.arc:
            return self._filled_bend(piece, window)
        if piece.solved is None:
            return self._solid(piece.shape, window)
        layout = getattr(piece.solved, "layout", None)
        if layout is None:
            return self._sheet_nodes(piece.solved, window)
        if piece.held[0] is not piece.solved:
            lines = [np.unique(w) for w in layout.frame().window()]
            piece.held = piece.solved, lines, np.pad(self._sheet_nodes(piece.solved, lines), ((0, 1),)*3)
        _, lines, nodes = piece.held
        places = [np.searchsorted(line, w) for line, w in zip(lines, window, strict=True)]
        return nodes[np.ix_(*(np.where(np.append(line, -1)[at] == w, at, len(line)) for line, at, w in zip(lines, places, window, strict=True)))]

    def _sheet_nodes(self, sheet, window):
        held = np.zeros([len(w) for w in window], dtype=bool)
        for part in sheet_members(sheet):
            if _is_flat(part):
                a = part.normal_axis
                on = np.ix_(*(w for b, w in enumerate(window) if b != a))
                rows = np.logical_or.reduce([sheet.footprint.mask[on] for sheet in (part, part.joints) if sheet is not None])
                held |= np.expand_dims(rows, a) & (window[a] == part.plane).reshape([-1 if b == a else 1 for b in range(3)])
        return held

    def _filled_bend(self, piece, window):
        """The nodes of a bend solved as cells. Its steps depend on the first cell of the mesh, so it is read on the whole mesh."""
        if piece.held[0] is not self:
            shape = _StepsInsideThePeriod(piece.shape, self.period[2]) if self.period[2] else piece.shape
            piece.held = self, self._solid(shape, [np.arange(n) for n in self.shape])
        return piece.held[1][np.ix_(*window)]

    def _solid(self, shape, window):
        from rfx.geometry.rasterize_grid import GridCoords, pec_volume_cell_mask
        lines, sizes, corners = [], [], []
        for a, w in enumerate(window):
            below = (w - 1) % self.shape[a] if self.periodic[a] else w - 1
            cells = np.unique(np.concatenate((w, below[below >= 0])))
            lines.append(self.nodes[a][cells] + .5*self.sizes[a][cells])
            sizes.append(self.sizes[a][cells])
            corners.append([np.searchsorted(cells, w), np.where(below >= 0, np.searchsorted(cells, below), len(cells))])
        with jax.ensure_compile_time_eval():
            cells = np.asarray(pec_volume_cell_mask(
                shape, GridCoords(lines[0], lines[1], lines[2], shape=(len(lines[0]), len(lines[1]), len(lines[2]))), sizes,
                grid=self.grid, domain_faces=self.faces))
        cells = np.pad(cells, ((0, 1),)*3)
        return np.logical_or.reduce([cells[np.ix_(*choice)] for choice in product(*corners)])

    def _images(self, first, second, margin):
        """Shifts by whole periods that bring the second block within *margin* of the first."""
        turns = []
        for a, period in enumerate(self.period):
            if not period:
                turns.append(np.zeros(1))
                continue
            least = np.ceil((first[0][a] - second[1][a] - margin[a])/period)
            turns.append(np.arange(least, np.floor((first[1][a] - second[0][a] + margin[a])/period) + 1))
        return [np.array(turn)*self.period for turn in product(*turns)]

    def contacts(self, i, j):
        """Blocks that hold the points where two drawings touch, over all periodic images. The same for both orders.

        Each block lies beside the drawing of the lower number and comes with the shift of the higher one.
        """
        i, j = min(i, j), max(i, j)
        if (i, j) not in self._contacts:
            first, second = self.pieces[i], self.pieces[j]
            found: list = []
            if first.bounds is not None and second.bounds is not None:
                for shift in self._images(first.bounds, second.bounds, self.arc_tol):
                    if i == j and not shift.any():
                        continue
                    found += [(low, high, shift) for low, high in self._touching(first, second, shift)]
            self._contacts[i, j] = found
        return self._contacts[i, j]

    def _touching(self, first, second, shift):
        """Blocks where two drawings touch. An arc touches what lies within ``ARC_TOUCH_REL`` cells."""
        if first.arc:
            return self.touch(first, second, shift).blocks
        if second.arc:
            return [(low + shift, high + shift) for low, high in self.touch(second, first, -shift).blocks]
        if not (first.blocks and second.blocks):
            return self._sampled(first, second, shift)
        found = []
        for (low, high, r), (lower, upper, q) in product(first.blocks, second.blocks):
            inner, outer = np.maximum(low, lower + shift), np.minimum(high, upper + shift)
            apart = np.maximum(inner - outer, 0)
            if (apart <= self.tol).all() or r + q > 0 and np.linalg.norm(apart) <= r + q + self.tol.min():
                found.append((np.minimum(inner, outer), np.maximum(inner, outer)))
        return found

    def touch(self, bend, other, shift):
        """Where the drawing of another piece, moved by *shift*, touches the arc of a bend."""
        key = id(bend), id(other), tuple(np.round(shift/self.tol).tolist())
        if key not in self._touches:
            self._touches[key] = self._touch_arc(bend, other, shift)
        return self._touches[key]

    def _touch_arc(self, bend, other, shift):
        distance = distance_to(other)
        if distance is None:
            blocks = self._sampled_arc(bend, other, shift) if other.solved is None and other.bounds is not None else []
            return Touch(np.array([side for block in blocks for side in block]).reshape(-1, 3), blocks)
        low, high = other.bounds[0] + shift - self.arc_tol, other.bounds[1] + shift + self.arc_tol
        if (low > bend.bounds[1]).any() or (high < bend.bounds[0]).any():
            return Touch(np.zeros((0, 3)), [])
        arc = Arc(bend.shape)
        lines = [self._lines(a, bend.bounds[0][a], bend.bounds[1][a]) for a in (arc.along, arc.across)]
        return arc.touch(lambda points: distance(points - shift), self._reach, low, high, lines)

    def _lines(self, a, low, high):
        """The grid nodes of an axis, repeated over the periods that lie between *low* and *high*."""
        line, period = self.nodes[a], self.period[a]
        if not period:
            return line
        return (line + np.arange(np.floor((low - line[0])/period) - 1, np.floor((high - line[0])/period) + 2)[:, None]*period).ravel()

    def _reach(self, points):
        """The distance within which metal touches an arc: ``ARC_TOUCH_REL`` of the shortest side of the cell at each point."""
        sides = []
        for a, (line, size) in enumerate(zip(self.nodes, self.sizes, strict=True)):
            at = line[0] + (points[:, a] - line[0]) % self.period[a] if self.period[a] else points[:, a]
            sides.append(size[np.clip(np.searchsorted(line, at + self.tol[a], side="right") - 1, 0, len(line) - 1 if self.period[a] else len(line) - 2)])
        return ARC_TOUCH_REL*np.minimum.reduce(sides)

    def _sampled(self, first, second, shift):
        """Contacts with a solid of another shape, from points of the other drawing four to a cell. Its end faces count as touched."""
        if first.blocks is None and not first.arc:
            first, second, shift = second, first, -shift
            back = -shift
        else:
            back = np.zeros(3)
        if not (first.blocks or first.arc) or second.solved is not None or second.bounds is None:
            return []
        if first.arc:
            return [(low + back, high + back) for low, high in self._sampled_arc(first, second, shift)]
        lo, hi = np.maximum(first.bounds[0], second.bounds[0] + shift), np.minimum(first.bounds[1], second.bounds[1] + shift)
        found = []
        for lower, upper, r in first.blocks:
            low, high = np.maximum(lo, lower - r), np.minimum(hi, upper + r)
            if (low - high > self.tol).any():
                continue
            points = [self._points(a, low[a], high[a]) for a in range(3)]
            inside = [np.clip(line - by, least + tol, most - tol)
                      for line, by, least, most, tol in zip(points, shift, *second.bounds, self.tol, strict=True)]
            cell = min(size.min() for size in self.sizes)
            parts = second.shape._mask_components(cell/4) if hasattr(second.shape, "_mask_components") else [second.shape]
            with jax.ensure_compile_time_eval():
                held = np.zeros([len(line) for line in points], dtype=bool)
                for part in parts:
                    held |= np.asarray(part.mask_on_coords(*inside))
            for a in range(3):
                runs = np.diff(np.pad(np.moveaxis(held, a, 2).astype(np.int8), ((0, 0), (0, 0), (1, 1))), axis=2)
                others = [points[b] for b in range(3) if b != a]
                for start, end in zip(np.argwhere(runs == 1), np.argwhere(runs == -1), strict=True):
                    beside = [line[k] for line, k in zip(others, start[:2], strict=True)]
                    found.append((np.insert(beside, a, points[a][start[2]]) + back, np.insert(beside, a, points[a][end[2] - 1]) + back))
        return found

    def _sampled_arc(self, bend, solid, shift):
        """Contacts of a drawn arc with a solid of another shape, row by row across the bend."""
        along = "xy".index(bend.shape.axis)
        across, found = 1 - along, []
        low, high = np.maximum(bend.bounds[0], solid.bounds[0] + shift), np.minimum(bend.bounds[1], solid.bounds[1] + shift)
        if (low - high > self.arc_tol).any():
            return []
        rows = self._points(across, low[across], high[across])
        middle, bottom, radius = bend.shape.center[along], bend.shape.center[2], bend.shape.radius
        out = np.sqrt(np.maximum(radius**2 - np.clip(radius - self._points(2, low[2], high[2]) + bottom, 0, radius)**2, 0))
        steep = np.concatenate((middle - out, middle + out))
        for at in np.unique(np.concatenate((self._points(along, low[along], high[along]), steep[(steep >= low[along]) & (steep <= high[along])]))):
            spot = np.zeros(3)
            spot[along], spot[2] = at, bend.shape._height(at - bend.shape.center[along])
            if not low[2] - self.arc_tol[2] <= spot[2] <= high[2] + self.arc_tol[2]:
                continue
            axes = [np.clip(rows if a == across else spot[a:a + 1], low[a] + self.tol[a], high[a] - self.tol[a]) - shift[a] for a in range(3)]
            with jax.ensure_compile_time_eval():
                held = np.asarray(solid.shape.mask_on_coords(*axes)).ravel()
            for start, end in np.flatnonzero(np.diff(np.r_[False, held, False].astype(np.int8))).reshape(-1, 2):
                block = np.array([spot, spot])
                block[:, across] = rows[[start, end - 1]]
                found.append((block[0], block[1]))
        return found

    def _points(self, a, low, high):
        """Positions along an axis four to a cell, with every grid node between the two ends."""
        high = max(low, high)
        nodes, period = self.nodes[a], self.period[a]
        if period:
            nodes = (nodes + np.arange(np.floor((low - nodes[0])/period) - 1, np.floor((high - nodes[0])/period) + 1)[:, None]*period).ravel()
        steps = np.linspace(low, high, int(min(4*(high - low)//self.sizes[a].min() + 2, 400)))
        return np.unique(np.concatenate((steps, nodes[(nodes >= low) & (nodes <= high)])))

    def meets(self, block, a, line):
        """Which rows along an axis a contact covers in the drawing."""
        return (line >= block[0][a] - self.tol[a]) & (line <= block[1][a] + self.tol[a])

    def beside(self, lo, hi, margin):
        """Indices of the pieces whose bounds lie within *margin* of a block. A piece without bounds counts as near."""
        near = np.ones(len(self.pieces), dtype=bool)
        for a, period in enumerate(self.period):
            least, most = lo[a] - margin[a] - self.high[:, a], hi[a] + margin[a] - self.low[:, a]
            near &= np.floor(most/period) >= np.ceil(least/period) if period else (least <= 0) & (most >= 0)
        return [int(k) for k in np.flatnonzero(near)]

    def _direct(self, i):
        """``(j, low, high, shift)`` for each contact of the drawing ``i`` as it lies, with the shift of the other drawing."""
        if i not in self._partners:
            found = []
            for j in self.beside(self.low[i], self.high[i], self.arc_tol):
                if j != i:
                    found += [(j, low, high, shift) if i < j else (j, low - shift, high - shift, -shift)
                              for low, high, shift in self.contacts(i, j)]
            self._partners[i] = found
        return self._partners[i]

    def _extends(self, i, j):
        """Whether two flat sheets lie on one plane."""
        first, second = self.pieces[i].solved, self.pieces[j].solved
        return _is_flat(first) and _is_flat(second) and (first.normal_axis, first.plane) == (second.normal_axis, second.plane)

    def _coplanar(self, i):
        """The contacts of the drawing ``i`` with sheets that lie on its plane."""
        if i not in self._level:
            self._level[i] = [contact for contact in self._direct(i) if self._extends(i, contact[0])]
        return self._level[i]

    def _within_half_a_cell(self, first, second):
        """Whether two blocks lie at most half a cell apart along every axis, as a drawing from its node."""
        for a, (nodes, sizes) in enumerate(zip(self.nodes, self.sizes, strict=True)):
            low, high = max(first[0][a], second[0][a]), min(first[1][a], second[1][a])
            if low - high > self.tol[a]:
                at = high % self.period[a] if self.period[a] else high
                if low - high > .5*sizes[np.clip(np.searchsorted(nodes, at, side="right") - 1, 0, len(sizes) - 1)]:
                    return False
        return True

    def partners(self, i):
        """The other drawings that ``i`` meets: ``{j: [(low, high, shift), ...]}``.

        A sheet drawn in parts meets what its parts meet: a contact counts for each part within half a cell of it.
        """
        parts: list = [(i, np.zeros(3), None)]
        parts += [(k, shift, (low, high)) for k, low, high, shift in self._coplanar(i)]
        found: dict = {}
        for k, moved, seam in parts:
            for j, low, high, shift in self._direct(k):
                block, shift = (low + moved, high + moved), shift + moved
                if seam is not None and not self._within_half_a_cell(seam, block):
                    continue
                ends = [(j, shift)]
                ends += [(m, shift + further) for m, lower, upper, further in self._coplanar(j)
                         if self._within_half_a_cell((lower + shift, upper + shift), block)]
                for m, shift_m in ends:
                    if m != i:
                        found.setdefault(m, []).append((*block, shift_m))
        return found

    def turned(self, shift):
        """A shift as whole periods along each axis."""
        return tuple(int(round(s/p)) if p else 0 for s, p in zip(shift, self.period, strict=True))

    def turns(self, low, high):
        """Shifts by whole periods that bring nodes of the mesh to a block."""
        along = []
        for a, period in enumerate(self.period):
            cell = self.sizes[a].max()
            along.append(np.arange(np.floor((low[a] - cell)/period), np.floor((high[a] + cell)/period) + 1)*period if period else np.zeros(1))
        return [np.array(turn) for turn in product(*along)]

    def reaches(self, i, shift, at):
        """Which positions along each axis the drawing of ``i`` holds where it lies, not at another period.

        A solid holds the cells whose middle it covers, a wire the nearest nodes, and the plane of a sheet or a step of a bend lies up to one cell from it.
        """
        sheet, rows = self.pieces[i].solved, []
        for a, line in enumerate(at):
            if not self.period[a]:
                rows.append(np.ones(len(line), dtype=bool))
                continue
            beyond = 1. if a == (2 if isinstance(sheet, SheetGroup) else getattr(sheet, "normal_axis", None)) else (
                NODE_TOUCH_REL if _is_flat(sheet) else .5 + NODE_TOUCH_REL)
            beyond = beyond*self.sizes[a].max()
            rows.append((line >= self.low[i][a] + shift[a] - beyond) & (line <= self.high[i][a] + shift[a] + beyond))
        return rows[0][:, None, None] & rows[1][None, :, None] & rows[2][None, None, :]

    def foreign(self, line, along, turn, owners):
        """``(taken, belongs)``: the rows of a node line that foreign metal holds, and those at which each piece belongs to the owners.

        Pieces are told apart by the period they lie in: ``(number, whole periods along each axis)``.
        A piece that ends before a row, and holds nothing there but nodes that pieces of the owners hold too, is not foreign there.
        """
        index, at, middle = [], [], []
        for a, w in enumerate(line):
            if a == along:
                index.append(w)
                at.append(self.nodes[a][w] + turn[a])
                continue
            n, k = self.shape[a], int(w[0]) + np.arange(-REACH, REACH + 1)
            k = k if self.periodic[a] else k[(k >= 0) & (k < n)]
            middle.append(int(np.flatnonzero(k == w[0])[0]))
            index.append(k % n)
            at.append(self.nodes[a][k % n] + (k // n)*self.period[a] + turn[a])
        margin = np.array([size.max() for size in self.sizes])
        lo, hi = np.array([row.min() for row in at]), np.array([row.max() for row in at])
        held, drawn = {}, {}
        beside = {*self.beside(lo, hi, margin), *(k for k, _ in owners)}
        if len(beside) == len(owners) and not any(self.period):
            return np.zeros(len(at[along]), dtype=bool), {name: np.ones(len(at[along]), dtype=bool) for name in owners}
        for k in beside:
            nodes, bounds = self.holds(self.pieces[k], index), self.pieces[k].bounds
            shifts = [np.zeros(3)] if bounds is None else self._images((lo, hi), bounds, margin)
            for shift in shifts:
                name = k, self.turned(shift)
                here = nodes if bounds is None else nodes & self.reaches(k, shift, at)
                held[name] = np.moveaxis(here, along, 0)
                drawn[name] = np.ones(len(at[along]), dtype=bool) if bounds is None else self.meets(
                    (bounds[0] + shift, bounds[1] + shift), along, at[along])
        belongs = {name: np.full(len(at[along]), name in owners) for name in {*held, *owners}}
        links = [(first, second, rows) for first, second in combinations(sorted(held), 2)
                 if not (first in owners and second in owners)
                 and (rows := self._linked(first, second, line, along, turn, at)).any()]
        while True:
            before = sum(int(b.sum()) for b in belongs.values())
            for first, second, rows in links:
                belongs[first] |= belongs[second] & rows
                belongs[second] |= belongs[first] & rows
            if sum(int(b.sum()) for b in belongs.values()) == before:
                break
        taken = np.zeros(len(at[along]), dtype=bool)
        for name, nodes in held.items():
            rows = nodes[(slice(None), *middle)] & ~belongs[name]
            for r in np.flatnonzero(rows & ~drawn[name]):
                whole = [index[a][r:r + 1] if a == along else np.arange(n) for a, n in enumerate(self.shape)]
                others = [self.holds(self.pieces[k], whole) for k in {k for (k, _), there in belongs.items() if there[r]}]
                rows[r] = (self.holds(self.pieces[name[0]], whole) & ~np.logical_or.reduce(others)).any()
            taken |= rows
        return taken, belongs

    def clear(self, line, across, step, along, turn, owners):
        """The rows at which no foreign metal holds the node one ``step`` along ``across`` from a node line."""
        node = int(line[across][0]) + step
        n, line, turn = self.shape[across], list(line), np.array(turn, dtype=float)
        if not self.periodic[across] and not 0 <= node < n:
            return np.zeros(len(line[along]), dtype=bool)
        line[across] = np.array([node % n])
        turn[across] += (node // n)*self.period[across]
        return ~self.foreign(tuple(line), along, turn, owners)[0]

    def unbroken(self, line, t, starts):
        """The nodes of *starts* along a node line whose edge to the next node has no drawn gap between the metal on its two ends."""
        if not len(starts):
            return starts
        lo, hi = np.array([self.nodes[a][starts[0] if a == t else line[a]] for a in range(3)]), np.zeros(3)
        hi[:] = lo
        begin, end = self.nodes[t][starts], self.nodes[t][starts] + self.sizes[t][starts]
        hi[t], margin = end[-1], np.array([size.max() for size in self.sizes])
        held = []
        for k in self.beside(lo, hi, margin):
            bounds = self.pieces[k].bounds
            for shift in [np.zeros(3)] if bounds is None else self._images((lo, hi), bounds, margin):
                sides = []
                for nodes, where in ((starts, begin), ((starts + 1) % self.shape[t], end)):
                    on = self.holds(self.pieces[k], [nodes if a == t else np.array([line[a]]) for a in range(3)])
                    if bounds is not None:
                        on = on & self.reaches(k, shift, [where if a == t else lo[a:a + 1] for a in range(3)])
                    sides.append(on.ravel())
                if np.any(sides):
                    held.append((k, shift, sides))
        kept = []
        for e in range(len(starts)):
            lo[t], hi[t] = begin[e], end[e]
            first, last = ([(k, shift) for k, shift, sides in held if sides[side][e]] for side in (0, 1))
            if not first or not last or any(self._touch(one, other, lo, hi) for one in first for other in last):
                kept.append(starts[e])
        return np.array(kept, dtype=int)

    def _touch(self, first, second, lo, hi):
        """Whether two pieces are one, or their drawings touch beside the edge from *lo* to *hi*."""
        (i, moved), (j, shifted) = sorted((first, second), key=lambda piece: piece[0])
        if i == j and (np.abs(moved - shifted) <= self.tol).all():
            return True
        reach = np.where(hi > lo, 0., REACH*np.array([size.max() for size in self.sizes])) + self.tol
        return any((np.abs(shift - (shifted - moved)) <= self.tol).all() and (low + moved <= hi + reach).all()
                   and (high + moved >= lo - reach).all() for low, high, shift in self.contacts(i, j))

    def _linked(self, first, second, line, along, turn, at):
        """The rows of a node line at which the drawings of two pieces touch."""
        (i, turned), (j, moved) = first, second
        turned, moved = np.multiply(turned, self.period), np.multiply(moved, self.period)
        found = self.contacts(i, j)
        if not found:
            return np.zeros(len(at[along]), dtype=bool)
        if (i, j) not in self._blocks:
            self._blocks[i, j] = tuple(np.array(side) for side in zip(*found, strict=True))
        low, high, shift = self._blocks[i, j]
        near, low, high = (np.abs(shift - (moved - turned)) <= self.tol).all(axis=1), low + turned, high + turned
        for a, w in enumerate(line):
            if a != along:
                k, node = int(w[0]), self.nodes[a][w[0]] + turn[a]
                near &= np.maximum(low[:, a] - node, node - high[:, a]) <= REACH*max(self.sizes[a][k], self.sizes[a][k - 1]) + self.tol[a]
        return self.meets((low[near].T[..., None], high[near].T[..., None]), along, at[along]).any(axis=0)

    def between_nodes(self, a, value):
        from rfx._internal._grid_metric import node_tie_tol
        nodes, sizes = self.nodes[a], self.sizes[a]
        value = value % self.period[a] if self.period[a] else value
        k = int(np.clip(np.searchsorted(nodes, value) - 1, 0, len(sizes) - 1))
        return np.abs(np.append(nodes, nodes[-1] + sizes[-1]) - value).min() > node_tie_tol(value, sizes[k])


class _Edges:
    """Joint edges of each sheet on its own node plane."""

    def __init__(self, metal):
        self.metal, self.found = metal, {}
        self.lines: dict = {}

    def cover(self, i, row, node, low, high):
        """Record that a contact covers the drawing from *low* to *high* along a row that the joints of ``i`` reach."""
        sheet = self.metal.pieces[i].solved
        self.lines.setdefault((sheet.normal_axis, sheet.plane, row, int(node)), set()).add((float(low), float(high)))

    def covered(self, sheet, row, node, t):
        """Which edges along a row the recorded contacts cover from end to end, one after the other without a gap."""
        nodes, size, tol = self.metal.nodes[t], self.metal.sizes[t], self.metal.tol[t]
        whole, joined = np.zeros(len(nodes), dtype=bool), None
        for low, high in [*sorted(self.lines.get((sheet.normal_axis, sheet.plane, row, int(node)), ())), (np.inf, np.inf)]:
            if joined is not None and low <= joined[1] + tol:
                joined = joined[0], max(joined[1], high)
                continue
            if joined is not None:
                whole |= (nodes >= joined[0] - tol) & (nodes + size <= joined[1] + tol)
            joined = low, high
        return whole

    def add(self, i, axis, starts):
        """Edges along *axis* from the given nodes to the next ones."""
        sheet = self.metal.pieces[i].solved
        plane = tuple(a for a in range(3) if a != sheet.normal_axis)
        masks = self.found.setdefault(i, [np.zeros([self.metal.shape[a] for a in plane], dtype=bool) for _ in plane])
        masks[plane.index(axis)][tuple(starts[:, a] for a in plane)] = True

    def sheet(self, i):
        metal, sheet = self.metal, self.metal.pieces[i].solved
        plane = tuple(a for a in range(3) if a != sheet.normal_axis)
        u, v = self.found[i]
        ends = [np.roll(m, 1, axis=t) for t, m in enumerate((u, v))]
        return SheetSpec(normal_axis=sheet.normal_axis, plane=sheet.plane, name=sheet.name, join_by_bounds=False,
                         edge_u=u if metal.periodic[plane[0]] else u[:-1], edge_v=v if metal.periodic[plane[1]] else v[:, :-1],
                         footprint=SheetFootprint(metal.shape, sheet.normal_axis, sheet.plane, u | v | ends[0] | ends[1]))


def _is_flat(sheet):
    return isinstance(sheet, SheetSpec) and isinstance(sheet.footprint, SheetFootprint)


def _step(metal, held, axis, at):
    """Nodes of a window whose next node along *axis* is marked in *held*, where the window has it."""
    ahead = np.zeros_like(held)
    line, source = np.moveaxis(ahead, axis, 0), np.moveaxis(held, axis, 0)
    line[:-1] = source[1:]
    follows = (at[:-1] + 1) % metal.shape[axis] == at[1:]
    line[:-1][~follows] = False
    if metal.periodic[axis] and len(at) == metal.shape[axis]:
        line[-1] = source[0]
    return ahead


def _find_joints(metal):
    """The joint edges of the flat sheets."""
    edges, corners = _Edges(metal), []
    ending = [k for k, piece in enumerate(metal.pieces[:metal.count]) if piece.blocks and _is_flat(piece.solved)
              and any(metal.between_nodes(a, side[a]) for a in range(3) if a != piece.solved.normal_axis for side in piece.bounds)]
    flat = [k for k, piece in enumerate(metal.pieces[:metal.count]) if piece.blocks and _is_flat(piece.solved)]
    for i in ending:
        sheet, normal = metal.pieces[i].solved, metal.pieces[i].solved.normal_axis
        for j, blocks in metal.partners(i).items():
            other = metal.pieces[j]
            if other.wall or not (isinstance(other.solved, SheetGroup) or other.blocks and (other.solved is None or _is_flat(other.solved))):
                continue
            if _is_flat(other.solved) and other.solved.normal_axis == normal:
                continue
            for low, high, shift in blocks:
                window = metal.window(low, high)
                on_plane = (window[normal] == sheet.plane).reshape([-1 if a == normal else 1 for a in range(3)])
                own = metal.holds(metal.pieces[i], window)
                theirs = metal.holds(other, window) & on_plane
                size = [metal.sizes[a][w] for a, w in enumerate(window)]
                for turn in metal.turns(low, high):
                    at = [metal.nodes[a][w] + turn[a] for a, w in enumerate(window)]
                    here = own & metal.reaches(i, np.zeros(3), at), theirs & metal.reaches(j, shift, at)
                    for a in (a for a in range(3) if a != normal):
                        t = 3 - normal - a
                        rows = metal.meets((low, high), t, at[t])
                        beyond = [line + size[a] if b == a else line for b, line in enumerate(at)]
                        ahead = (_step(metal, own, a, window[a]) & metal.reaches(i, np.zeros(3), beyond),
                                 _step(metal, theirs, a, window[a]) & metal.reaches(j, shift, beyond))
                        cross = here[0] & ~here[1] & ahead[1] & ~ahead[0] | here[1] & ~here[0] & ahead[0] & ~ahead[1]
                        met = (at[a] <= high[a] + metal.tol[a]) & (at[a] + size[a] >= low[a] - metal.tol[a])
                        starts = np.argwhere(cross & met.reshape([-1 if b == a else 1 for b in range(3)])
                                             & rows.reshape([-1 if b == t else 1 for b in range(3)]))
                        for m in np.unique(starts[:, a]):
                            line = tuple(w if b == t else np.array([w[m] if b == a else sheet.plane]) for b, w in enumerate(window))
                            pair = (i, (0, 0, 0)), (j, metal.turned(shift))
                            clear = np.logical_and.reduce([metal.clear(line, a, step, t, turn, pair) for step in (0, 1)])
                            kept = starts[(starts[:, a] == m) & clear[starts[:, t]]]
                            if len(kept):
                                edges.add(i, a, np.stack([window[b][kept[:, b]] for b in range(3)], axis=1))
                                for node in (window[a][m], (window[a][m] + 1) % metal.shape[a]):
                                    edges.cover(i, a, node, low[t] - turn[t], high[t] - turn[t])
    for i in flat:
        for j, blocks in metal.partners(i).items():
            if j in flat and i < j and metal.pieces[i].solved.normal_axis != metal.pieces[j].solved.normal_axis:
                for low, high, shift in blocks:
                    corners += _corner(metal, i, j, low, high, shift)
    _add_corners(metal, edges, corners)
    _fill_rows(metal, edges)
    return edges


class _Corner(NamedTuple):
    """The node line where two sheets at a right angle both stop one node short of each other, in one period."""

    line: tuple
    along: int
    turn: np.ndarray
    owners: tuple
    rows: np.ndarray
    sides: list
    span: tuple


def _corner(metal, i, j, low, high, shift):
    first, second = metal.pieces[i], metal.pieces[j]
    planes = first.solved.normal_axis, second.solved.normal_axis
    along = 3 - sum(planes)
    window = list(metal.window(low, high))
    window[planes[0]], window[planes[1]] = np.array([first.solved.plane]), np.array([second.solved.plane])
    line = tuple(window)
    empty = ~np.logical_or.reduce([metal.holds(piece, line).ravel() for piece in (first, second)])
    owners = (i, (0, 0, 0)), (j, metal.turned(shift))
    corners = []
    for turn in metal.turns(low, high):
        at = [metal.nodes[a][w] + turn[a] for a, w in enumerate(line)]
        if not all(low[a] - metal.sizes[a].max() < at[a][0] < high[a] + metal.sizes[a].max() for a in planes):
            continue
        sides = []
        for k, moved, piece, across in ((i, np.zeros(3), first, planes[1]), (j, shift, second, planes[0])):
            found = []
            for step in (-1, 1):
                beside = int(line[across][0]) + step
                if metal.periodic[across]:
                    beside %= metal.shape[across]
                if 0 <= beside < metal.shape[across]:
                    there = [np.array([beside]) if a == across else w for a, w in enumerate(line)]
                    cell = step*metal.sizes[across][beside if step < 0 else line[across][0]]
                    near = metal.reaches(k, moved, [row + cell if a == across else row for a, row in enumerate(at)])
                    held = empty & (metal.holds(piece, tuple(there)) & near).ravel()
                    if held.any():
                        found.append((step, beside, held & metal.clear(line, across, step, along, turn, owners)))
            sides.append(found)
        rows = empty & metal.meets((low, high), along, at[along])
        rows &= np.logical_and.reduce([np.logical_or.reduce([np.zeros_like(empty), *(held for _, _, held in found)]) for found in sides])
        if rows.any():
            corners.append(_Corner(line, along, turn, owners, rows, sides, (low[along] - turn[along], high[along] - turn[along])))
    return corners


def _add_corners(metal, edges, corners):
    """Accept the corner nodes that no foreign metal holds and no foreign corner asks for."""
    checked = []
    claims: dict = {}
    for number, corner in enumerate(corners):
        taken, belongs = metal.foreign(corner.line, corner.along, corner.turn, corner.owners)
        checked.append((corner.rows & ~taken, belongs))
        for r in np.flatnonzero(checked[number][0]):
            claims.setdefault(tuple(int(w[r if a == corner.along else 0]) for a, w in enumerate(corner.line)), []).append((number, r))
    for asked in claims.values():
        for number, r in asked:
            rows, belongs = checked[number]
            for other, _ in asked:
                if other == number:
                    continue
                turns = [round((v - w)/p) if p else 0 for v, w, p in zip(corners[number].turn, corners[other].turn, metal.period, strict=True)]
                owners = [(k, tuple(int(s + t) for s, t in zip(shift, turns, strict=True))) for k, shift in corners[other].owners]
                if not any(name in belongs and belongs[name][r] for name in owners):
                    rows[r] = False
    for corner, (rows, _) in zip(corners, checked, strict=True):
        line, along = corner.line, corner.along
        at = np.stack([line[a] if a == along else np.full(len(rows), line[a][0]) for a in range(3)], axis=1)
        for (k, _), (partner, _), found in ((*corner.owners, corner.sides[0]), (*corner.owners[::-1], corner.sides[1])):
            across = metal.pieces[partner].solved.normal_axis
            for step, beside, held in found:
                starts = at[rows & held].copy()
                if step < 0:
                    starts[:, across] = beside
                if len(starts):
                    edges.add(k, across, starts)
                    edges.cover(k, across, line[across][0], *corner.span)


def _plane(mask, like):
    """The plane of a sheet's sparse edge mask."""
    view = np.zeros_like(like)
    _, on, (row, column), crop = mask._parts()
    if on is not None:
        view[row:row + crop.shape[0], column:column + crop.shape[1]] = crop
    return view


def _fill_rows(metal, edges):
    """A sheet grows by whole cells: the edges between the neighbouring nodes that its joints reach.

    A row goes on into another sheet of the same plane that touches this one. An edge needs drawn metal from end to end.
    """
    own, reached, solved = {}, {}, {}
    for i in edges.found:
        sheet = metal.pieces[i].solved
        plane = tuple(a for a in range(3) if a != sheet.normal_axis)
        around, own[i] = [metal.periodic[a] for a in plane], sheet.footprint.mask
        solved[i] = [_plane(mask, own[i]) for mask in sheet_sparse_edge_masks(replace(sheet, joints=None), metal.shape, metal.periodic)]
        for t, joints in enumerate(edges.found[i]):
            up, down = _shift(joints & own[i], t, around, 1, xp=np) & ~own[i], joints & _shift(own[i], t, around, -1, xp=np) & ~own[i]
            reached[i, 1 - t] = up, down
    for (i, t), sides in reached.items():
        sheet = metal.pieces[i].solved
        plane = tuple(a for a in range(3) if a != sheet.normal_axis)
        around = [metal.periodic[a] for a in plane]
        starts = np.logical_or.reduce([row & _shift(row, t, around, -1, xp=np) & _shift(solved[i][plane[t]], 1 - t, around, by, xp=np)
                                       for row, by in zip(sides, (1, -1), strict=True)])
        row = np.logical_or.reduce(sides)
        for j in metal.partners(i):
            other = metal.pieces[j].solved
            if not metal._extends(i, j):
                continue
            theirs = np.logical_or.reduce([other.footprint.mask, *(reached.get((j, t), ()))])
            starts |= row & _shift(theirs, t, around, -1, xp=np) | theirs & _shift(row, t, around, -1, xp=np)
        for node in np.flatnonzero(starts.any(axis=t)):
            asked = (np.take(starts, node, axis=1 - t) & ~np.take(solved[i][t], node, axis=1 - t)
                     & edges.covered(sheet, plane[1 - t], node, plane[t]))
            line = [sheet.plane]*3
            line[plane[1 - t]] = node
            kept = metal.unbroken(line, plane[t], np.flatnonzero(asked))
            index = (kept, node) if t == 0 else (node, kept)
            edges.found[i][t][index] = True


def _nodes_of_others(metal, k, layout):
    """The nodes in the window of a bend that metal drawn apart from it holds, and that no metal it touches holds in the same row.

    Where metal that the bend touches is itself solved on metal drawn apart, such as a wall less than half a cell away, the two are
    one conductor and the bend may use the nodes of both beside the contact.
    """
    across, window = layout.across, layout.window()
    taken = np.zeros([len(w) for w in window], dtype=bool)
    own = layout.nodes()
    lo, hi = np.array([v.min() for v in own]), np.array([v.max() for v in own])
    margin = np.array([size.max() for size in metal.sizes])
    others = [metal.holds(metal.pieces[m], window) for m in metal.beside(lo, hi, margin) if m != k]
    if not others:
        return taken
    moved = [np.round((v - metal.nodes[a][w])/(metal.period[a] or 1.)) for a, (v, w) in enumerate(zip(own, window, strict=True))]
    rows = np.moveaxis(taken, across, 2)
    for spot in np.argwhere(np.moveaxis(np.logical_or.reduce(others), across, 2).any(axis=2)):
        at = np.insert(spot, across, 0)
        for turn in np.unique(moved[across]):
            part = moved[across] == turn
            line = tuple(w[part] if a == across else w[at[a]:at[a] + 1] for a, w in enumerate(window))
            by = np.array([turn if a == across else moved[a][at[a]] for a in range(3)])*metal.period
            foreign, belongs = metal.foreign(line, across, by, ((k, (0, 0, 0)),))
            here = [metal.nodes[a][w] + by[a] for a, w in enumerate(line)]
            for (m, turned), there in belongs.items():
                if m != k and (foreign & there).any():
                    held = metal.holds(metal.pieces[m], line) & metal.reaches(m, np.multiply(turned, metal.period), here)
                    foreign &= ~(there & held.ravel())
            rows[tuple(spot)][part] = foreign
    contacts = _bend_contacts(metal, k, layout, more=1)
    pieces = [metal.holds(metal.pieces[m], layout.window(1)) for m in metal.beside(lo - margin, hi + margin, margin) if m != k and contacts]
    inner = [np.isin(more, less) for more, less in zip(layout.nodes(1), own, strict=True)]
    for held, there, covered, near in contacts:
        free = held & there if not covered else np.zeros_like(held)
        same = [(on & held & there).any(axis=(layout.along, 2), keepdims=True) for on in pieces]
        merged = np.logical_or.reduce([on & rows for on, rows in zip(pieces, same, strict=True)])
        apart = np.logical_or.reduce([on & ~rows for on, rows in zip(pieces, same, strict=True)])
        free |= merged & near & there & ~apart
        taken &= ~free[np.ix_(*inner)]
    return taken


def _bend_contacts(metal, k, layout, more=0):
    """``(nodes, rows, covered, near)`` for each contact of a bend: the nodes that the other metal holds *near* it, within a cell, and its rows.

    Where two drawings touch only between two rows, as a thin wire does, the contact is not *covered*. It counts for the nearest row
    in which the other metal has a node.
    """
    across, own, window = layout.across, layout.nodes(more), layout.window(more)
    found, holds = [], {}
    for m, low, high, shift in metal._direct(k):
        if m not in holds:
            holds[m] = metal.holds(metal.pieces[m], window)
        near = np.ones([len(w) for w in window], dtype=bool)
        for a in (layout.along, 2):
            reach = REACH*metal.sizes[a].max() + metal.tol[a]
            near &= ((own[a] >= low[a] - reach) & (own[a] <= high[a] + reach)).reshape([-1 if b == a else 1 for b in range(3)])
        held = near & holds[m] & metal.reaches(m, shift, own)
        rows = metal.meets((low, high), across, own[across])
        covered = bool(rows.any())
        if not covered:
            away = np.maximum(low[across] - own[across], own[across] - high[across])
            usable = held.any(axis=(layout.along, 2)) & (away <= metal.sizes[across].max() + metal.tol[across])
            away = np.where(usable, away, np.inf) if usable.any() else away
            rows = away <= min(away.min(), metal.sizes[across].max()) + metal.tol[across]
        found.append((held, rows.reshape([-1 if b == across else 1 for b in range(3)]), covered, near))
    return found


def _shortest_ways(metal, start, stop, free, along, z):
    """The edges of all shortest ways over *free* nodes of one row, as marks at their lower nodes along the bend and along z."""
    steps = [np.diff(line).reshape(shape) for line, shape in ((along, (-1, 1)), (z, (1, -1)))]

    def distances(ends):
        far = np.where(ends & free, 0., np.inf)
        while True:
            old = far.copy()
            for axis, step in enumerate(steps):
                low, high = ((slice(None),)*axis + (side,) for side in (slice(None, -1), slice(1, None)))
                for one, other in ((low, high), (high, low)):
                    far[one] = np.minimum(far[one], np.where(free[one], far[other] + step, np.inf))
            if (far == old).all():
                return far
    out, back = distances(start), distances(stop)
    whole = np.where(stop, out, np.inf).min()
    marks = [np.zeros_like(free), np.zeros_like(free)]
    if np.isfinite(whole):
        for axis, step in enumerate(steps):
            low, high = ((slice(None),)*axis + (side,) for side in (slice(None, -1), slice(1, None)))
            marks[axis][low] = np.minimum(out[low] + back[high], out[high] + back[low]) + step <= whole + metal.tol.min()
    return marks


def _filled(drawn_metal, pinned, **lattice):
    """The same metal with each bend filled as a solid, and with the joints that the sheets have to it there."""
    metal = _DrawnMetal([(shape, None if isinstance(solved, SheetGroup) else solved) for shape, solved in drawn_metal], pinned, **lattice)
    edges = _find_joints(metal)
    for i in edges.found:
        metal.pieces[i].solved = replace(metal.pieces[i].solved, joints=edges.sheet(i))
    return metal


def _open_columns(metal, filled, k, layout):
    """``(row, node along the bend, held)`` of each contact at which the filled bend shares a node with the other metal and the sheet does not.

    A point where two drawings touch stands for the node columns within half a cell of it at which the filled bend is joined, or for
    the nearest one within a cell. So each foot of a wire is asked for by itself. ``held`` marks the nodes of the other metal.
    """
    window, own = layout.window(), layout.nodes()
    mine, solid = metal.holds(metal.pieces[k], window), filled.holds(filled.pieces[k], window)
    solid = solid & filled.reaches(k, np.zeros(3), own)
    found = []
    for m, turn in dict.fromkeys((m, metal.turned(shift)) for m, _, _, shift in metal._direct(k)):
        shift = np.multiply(turn, metal.period)
        there = metal.reaches(m, shift, own)
        theirs = metal.holds(metal.pieces[m], window) & there
        joined = (solid & filled.holds(filled.pieces[m], window) & there).any(axis=2)
        lost = joined & ~(mine & theirs).any(axis=2)
        if not lost.any():
            continue
        columns = np.argwhere(joined)
        at = np.stack([own[a][columns[:, a]] for a in range(2)], axis=1)
        asked = np.zeros_like(joined)
        for point in metal.touch(metal.pieces[k], metal.pieces[m], shift).points:
            away = np.max([np.abs(at[:, a] - point[a])/_cell_at(own[a], point[a]) for a in range(2)], axis=0)
            near = columns[away <= max(.5, min(away.min(), 1.)) + ARC_TOUCH_REL]
            asked[near[:, 0], near[:, 1]] = True
        for i, j in np.argwhere(asked & lost):
            found.append(((j, i) if layout.along == 0 else (i, j)) + (theirs,))
    return found


def _cell_at(line, value):
    k = int(np.clip(np.searchsorted(line, value) - 1, 0, len(line) - 2))
    return line[k + 1] - line[k]


def _reach_contacts(metal, fill):
    """Lead each bend, over the shortest free way, to the metal it touches where the filled bend is joined to it and the sheet is not yet.

    ``fill`` gives the same metal with filled bends. It is asked only where a bend touches other metal.
    """
    touching = [k for k, piece in enumerate(metal.pieces[:metal.count]) if getattr(piece.solved, "layout", None) is not None and metal._direct(k)]
    if not touching:
        return
    filled, changed = fill(), {}
    for k in touching:
        piece = metal.pieces[k]
        layout = piece.solved.layout
        if not (open_ := _open_columns(metal, filled, k, layout.frame())):
            continue
        frame, across = layout.frame(), layout.across
        own = frame.nodes()
        mine = np.moveaxis(metal.holds(piece, frame.window()), across, 1)
        taken = np.moveaxis(_nodes_of_others(metal, k, frame), across, 1)
        marks = [np.zeros_like(mine), np.zeros_like(mine)]
        for r, node, theirs in open_:
            held, around = np.moveaxis(theirs, across, 1)[:, r], np.zeros_like(mine[:, 0])
            for wide in (0, 1):
                around[max(node - wide, 0):node + wide + 1] = True
                ways = _shortest_ways(metal, mine[:, r], held & around, around & ~taken[:, r], own[layout.along], own[2])
                if any(way.any() for way in ways):
                    break
            for mark, way in zip(marks, ways, strict=True):
                mark[:, r] |= way
        if marks[0].any() or marks[1].any():
            changed[k] = layout.reach(*marks)
    before = {k: metal.pieces[k].solved for k in changed}
    for k, group in changed.items():
        metal.pieces[k].solved = group
    for k in [k for k, group in changed.items() if _links_meet_others(metal, k, group.layout)]:
        metal.pieces[k].solved = before[k]


def _links_meet_others(metal, k, layout):
    """Whether an edge that leads a bend to a contact ends on metal drawn apart from it, which another bend has reached at the same time."""
    ends = np.logical_or.reduce([m | np.roll(m, 1, axis=a) for m, a in ((layout.bridges, 0), (layout.risers, 2))])
    return bool((ends & np.moveaxis(_nodes_of_others(metal, k, layout.frame()), layout.across, 1)).any())


def _fit_bends(metal):
    """Keep each bend off the nodes of metal drawn apart from it."""
    bends = [k for k, piece in enumerate(metal.pieces[:metal.count]) if getattr(piece.solved, "layout", None) is not None]
    for _ in range(3):
        now = {}
        for k in bends:
            layout = metal.pieces[k].solved.layout
            if (fitted := layout.avoid(_nodes_of_others(metal, k, layout))) is not None:
                now[k] = fitted
        if not now:
            break
        for k, group in now.items():
            metal.pieces[k].solved = group


def _swap(items, old, new):
    """Put *new* where *old* stands in a list, by identity."""
    gone = {id(item) for item in old}
    at = next((n for n, item in enumerate(items) if id(item) in gone), None)
    if at is not None:
        items[at:] = [*new, *(item for item in items[at:] if id(item) not in gone)]


def join_sheets_to_metal(drawn_metal, sheets, shapes, assembly_entries, *, grid, coords, cell_sizes, domain_faces=None, pinned=()):
    """Give each drawn sheet its joints to the metal it touches, in place in the three collectors.

    ``drawn_metal`` lists ``(solved shape, solved form)`` for each PEC entry: a sheet, a group of sheets, a filament or None for a
    solid. ``pinned`` lists sheets that were given by node numbers.
    """
    sheeted = [solved for _, solved in drawn_metal if isinstance(solved, (SheetGroup, SheetSpec))]
    if not any(isinstance(solved, SheetGroup) for solved in sheeted) and (len(drawn_metal) < 2 or not sheeted):
        return
    lattice = dict(grid=grid, coords=coords, cell_sizes=cell_sizes, domain_faces=domain_faces)
    metal = _DrawnMetal(drawn_metal, pinned, **lattice)
    if min(metal.shape) < 2:
        return
    first = {k: piece.solved for k, piece in enumerate(metal.pieces[:metal.count])}
    _fit_bends(metal)
    edges = _find_joints(metal)
    joined = {i: replace(metal.pieces[i].solved, joints=edges.sheet(i)) for i in edges.found}
    for i, sheet in joined.items():
        metal.pieces[i].solved = sheet
    _reach_contacts(metal, lambda: _filled(drawn_metal, pinned, **lattice))
    changed = {}
    for k, old in first.items():
        new = metal.pieces[k].solved
        if new is not old:
            changed[id(old)] = new
            _swap(sheets, sheet_members(old), sheet_members(new))
            if isinstance(old, SheetGroup):
                _swap(shapes, old.boxes, new.boxes)
    if changed and assembly_entries is not None:
        assembly_entries[:] = [(key, cells, changed.get(id(sheet), sheet), wire, shape)
                               for key, cells, sheet, wire, shape in assembly_entries]
