"""The bodies a smoother reads, as the solver sees them.

Every smoother samples the drawing around an edge or a node. The solver reads that drawing with three
rules of its own: a coordinate is a number whatever array type carries it, a periodic axis repeats the
cell, and a magnetic wall shows its mirror image. ``solver_pairs`` applies them once, before any sampling.
"""
from __future__ import annotations

from copy import copy
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from rfx._internal._periodic import cell_bound, seamless
from rfx._traced_check import traced_check
from rfx.core.jax_utils import is_tracer
from rfx.errors import RfxUnsupported
from rfx.geometry._smoothing_reach import can_join
from rfx.geometry._smoothing_stack import bound_rounding, with_span
from rfx.geometry._smoothing_support import (
    RodEnds, concrete_number, double_number, end_parts, in_double, keep_double, redrawn, span, with_ends, with_numbers)
from rfx.geometry.csg import Box, Cylinder, Sphere
from rfx.model.line_streams import _cell_stream


def _plain(shape):
    """The shape with every concrete coordinate a Python number; the shape itself where they already are."""
    plain, exact = with_numbers(shape, concrete_number), getattr(shape, "_in_double", None)
    return plain if exact is None or plain is shape else keep_double(plain, exact)


def _closed(grid, shapes):
    """The shapes with each one that spans a period carried on past both ends of the cell, in both precisions."""
    closed = seamless(grid, shapes)
    for old, new in zip(shapes, closed):
        if new is not old and getattr(old, "_in_double", None) is not None:
            keep_double(new, seamless(grid, [in_double(old)])[0])
    return closed


def _carry(grid, old, new):
    """Report the fill of a redrawn body under the declaration it came from."""
    from rfx.model.realization_integrals import quantities
    store = quantities(grid)
    owners = store.get("owners", {})
    if new is not old and id(old) in owners:
        owners[id(new)] = owners[id(old)]
        store.setdefault("seamless", []).append(new)
    return new


class Bodies(list):
    """(shape, value) pairs; ``images`` holds the positions of mirror images.

    An image fills the space behind a wall. Inside the domain the drawn body holds all of it, so it
    never gives a sample its surface: it takes part in the content around one only. ``rounding`` holds the
    rounding of the ends of each body, ``exact`` that of the same drawing untraced (:func:`bound_rounding`).
    """
    images: frozenset = frozenset()
    rounding: tuple = ()
    exact: tuple = ()


class _Wall(NamedTuple):
    """A magnetic face: its axis, its plane, the sign of the direction into the domain and the grid's length there."""
    axis: int
    plane: Any
    inward: int
    reach: Any
    length: Any

    @property
    def name(self):
        return f"{'xyz'[self.axis]}_{'lo' if self.inward > 0 else 'hi'}"


def magnetic_walls(grid):
    """The magnetic faces of a grid that have a cell to mirror."""
    from rfx.geometry.rasterize_grid import coords_from_nonuniform_grid, coords_from_uniform_grid
    faces = getattr(grid, "pmc_faces", None)
    if not faces:
        return []
    coords = (coords_from_nonuniform_grid if hasattr(grid, "dx_arr") else coords_from_uniform_grid)(grid)
    reach = cell_bound(grid)
    walls = []
    for face in sorted(faces):
        axis = "xyz".index(face[0])
        if grid.shape[axis] == 1 or face[0] in getattr(grid, "periodic_axes", ""):
            continue
        low = face.endswith("lo")
        plane, other = (coords[axis][end] for end in ((0, -1) if low else (-1, 0)))
        length = abs(other - plane)
        walls.append(_Wall(axis, plane if is_tracer(plane) else float(plane), 1 if low else -1, reach, length))
    return walls


def _set(values, axis, value):
    return tuple(value if a == axis else v for a, v in enumerate(values))


def _reflected(shape, axis, plane, inward, joined):
    """A body whose ends are traced and its image, both the whole of the two where they touch: what is drawn behind the
    wall has no image. The end that stays keeps the numbers it was drawn with."""
    low, high = end_parts(shape, axis)

    def other(end):
        point, reach = end
        return 2 * plane - point, reach

    def choose(mirrored, drawn):
        return tuple(jnp.where(joined, a, b) for a, b in zip(mirrored, drawn))
    if inward > 0:
        ends, image = RodEnds(choose(other(high), low), high), RodEnds(other(high), choose(high, other(low)))
    else:
        ends, image = RodEnds(low, choose(other(low), high)), RodEnds(choose(low, other(high)), other(low))
    return [with_ends(shape, axis, ends, joined), with_ends(shape, axis, image, True)]


def _mirrored_span(shape, wall, tie):
    """The body and its image behind the wall; one body where they touch. ``tie`` is for ends in double precision."""
    axis, w, inward, reach, _ = wall
    lo, hi = span(shape, axis)
    near, far = (lo - w, hi - w) if inward > 0 else (w - hi, w - lo)

    def between(a, b):
        low, high = (w + a, w + b) if inward > 0 else (w - b, w - a)
        moved, form = with_span(shape, axis, low, high), getattr(shape, "_in_double", None)
        return moved if form is None or moved is shape else keep_double(moved, with_span(form, axis, low, high))

    if any(map(is_tracer, (near, far, reach))):
        def validate(b):
            if b <= 0:
                raise RfxUnsupported(
                    f"subpixel smoothing: a traced {type(shape).__name__} lies wholly behind the magnetic wall "
                    f"{wall.name}, where the field is the mirror image of the inside; keep it inside the domain")
        traced_check("subpixel smoothing", "body behind a magnetic wall", validate, far, ordered=True)
        exact = in_double(shape)
        with jax.enable_x64():
            plane = double_number(w)
            lo, hi = span(exact, axis)
            joined = jnp.asarray((lo - plane if inward > 0 else plane - hi) <= tie)
            forms = _reflected(exact, axis, plane, inward, joined)
        return [keep_double(body, form) for body, form in zip(_reflected(shape, axis, w, inward, joined), forms)]
    if near == far or near >= reach:
        return [shape]
    if far <= 0:
        return []
    return [between(-far, far)] if near <= tie else [shape, between(-far, -near)]


def _mirrored_curve(shape, wall, tie):
    """A curved body and its image; the image of its part behind the wall lies inside the body.

    ``tie`` is for a centre in double precision.
    """
    axis, w, inward, reach, length = wall
    offset = (shape.center[axis] - w) * inward

    def validate(offset, radius, tie):
        if tie - radius < offset < -tie:
            raise RfxUnsupported(
                f"subpixel smoothing at the magnetic wall {wall.name}: the centre of a {type(shape).__name__} lies "
                f"{float(-offset)} m behind the wall and the body reaches inside. The wall shows the mirror image of "
                "the part inside, which is no sphere or cylinder. Put the centre on the wall or inside the domain, "
                "or use subpixel_smoothing=False")

    def pair(form, w, outside):
        """The body and its image, both far behind the wall where the body lies ``outside``."""
        place = form.center[axis]
        away = place - 2 * inward * (form.radius + length)
        return [redrawn(form, center=_set(form.center, axis, jnp.where(outside, away, at)))
                for at in (place, 2 * w - place)]

    if any(map(is_tracer, (offset, shape.radius, reach, tie))):
        exact = in_double(shape)
        with jax.enable_x64():
            plane = double_number(w)
            depth = (exact.center[axis] - plane) * inward
            traced_check("subpixel smoothing", "curved body at a magnetic wall", validate, depth, exact.radius, tie,
                         ordered=True)
            outside = jnp.asarray(depth <= tie - exact.radius)
            forms = pair(exact, plane, outside)
        return [keep_double(body, form) for body, form in zip(pair(shape, w, outside), forms)]
    validate(offset, shape.radius, tie)
    if offset <= tie - shape.radius:
        return []
    image = redrawn(shape, center=_set(shape.center, axis, 2 * w - shape.center[axis]))
    return [shape] if abs(offset) <= tie or offset - shape.radius >= reach else [shape, image]


def _mirrored(grid, pairs, wall):
    out = Bodies()
    kept: list = []
    images: set = set()
    for index, (shape, eps) in enumerate(pairs):
        bodies = [shape]
        rounding, exact = pairs.rounding[index], pairs.exact[index]
        if type(shape) in (Box, Cylinder, Sphere):
            rule = _mirrored_curve if span(shape, wall.axis) is None else _mirrored_span
            bodies = rule(shape, wall, exact[int(wall.inward < 0)][wall.axis])
        if bodies:
            _carry(grid, shape, bodies[0])
        images.update(range(len(out) + (index not in pairs.images), len(out) + len(bodies)))
        out += [(body, eps) for body in bodies]
        if bodies:
            kept.append((rounding, exact))
        if len(bodies) == 2:
            kept.append(tuple(tuple(_set(side, wall.axis, opposite[wall.axis])
                                    for side, opposite in zip(ends, reversed(ends))) for ends in (rounding, exact)))
    out.images = frozenset(images)
    out.rounding, out.exact = (tuple(ends[n] for ends in kept) for n in range(2))
    return out


def _solved_rounding(drawn, solved, exact):
    """The rounding of the ends of a drawn body (:func:`bound_rounding`); no traced one where ``solved`` holds no traced
    number: a rod longer than a period fills it wherever its traced centre lies."""
    from rfx.geometry.smoothing import _host_path, _shape_parameters
    found = bound_rounding(drawn, exact=exact)
    if not _host_path(*_shape_parameters(solved)):
        return found
    ends = bound_rounding(solved, exact=exact)
    return tuple(tuple(b if is_tracer(a) else a for a, b in zip(*sides)) for sides in zip(found, ends))


def solver_pairs(grid, pairs, closed=True):
    """The declared (shape, value) pairs as the solver sees them: numbers, periods and mirror images.

    ``closed`` lets a body that nearly fills a period fill it.
    """
    carried = [(_carry(grid, shape, _plain(shape)), concrete_number(eps)) for shape, eps in pairs]
    if closed:
        carried = list(zip(_closed(grid, [shape for shape, _ in carried]), (eps for _, eps in carried)))
    bodies = Bodies(carried)
    bodies.rounding, bodies.exact = (
        tuple(_solved_rounding(shape, solved, exact) for (shape, _), (solved, _) in zip(pairs, carried))
        for exact in (False, True))
    for wall in magnetic_walls(grid):
        bodies = _mirrored(grid, bodies, wall)
    return bodies


def solver_media(grid, pairs, samples, keys):
    """``solver_pairs`` with the material samples and the medium key of every body, images included."""
    if samples is None:
        return solver_pairs(grid, pairs), None, None
    found = solver_pairs(grid, [(shape, index) for index, (shape, _) in enumerate(pairs)])
    declared = [index for _, index in found]
    bodies = Bodies((shape, concrete_number(pairs[index][1])) for shape, index in found)
    bodies.images, bodies.rounding, bodies.exact = found.images, found.rounding, found.exact

    def each(values):
        return tuple(values[index] for index in declared)
    return bodies, tuple((tuple(map(concrete_number, each(eps))), tuple(map(each, along))) for eps, along in samples), each(keys)


def mirror_wall_nodes(xp, grid, triplets, region=None):
    """Give the octants behind a magnetic wall the mirror image of the octants inside.

    A reflection turns the sign of the couplings with the wall's normal and keeps the rest.
    """
    from rfx.geometry.triplet_tensor import SIGNS
    for wall in magnetic_walls(grid):
        a = wall.axis
        index = np.arange(grid.shape[a])
        if region is not None:
            index = index[region[a]]
        hit = index == (0 if wall.inward > 0 else grid.shape[a] - 1)
        if not hit.any():
            continue
        hit = hit.reshape(tuple(-1 if b == a else 1 for b in range(3)) + (1, 1))
        flip = np.asarray([-1. if b == a else 1. for b in range(3)])
        flip = xp.asarray(flip[:, None] * flip[None, :], dtype=triplets.dtype)
        outer = 1 if wall.inward > 0 else 0
        order = [SIGNS.index(_set(signs, a, 1 - outer)) for signs in SIGNS]
        behind = np.asarray([signs[a] == outer for signs in SIGNS]).reshape(8, 1, 1, 1, 1, 1)
        triplets = xp.where(hit[None] & behind, triplets[np.asarray(order)] * flip, triplets)
    return triplets


class _Pieces:
    """The pieces of one medium as arrays: outer bounds, kind, and what each end lies against."""

    def __init__(self, grid, shapes, rounding=None, xp=np):
        from rfx.geometry.csg import declared_bounds
        self.shapes, self.xp = shapes, xp
        self.errors = xp.array([bound_rounding(s) for s in shapes] if rounding is None else rounding, dtype=float)
        bounds = xp.asarray([declared_bounds(shape) for shape in shapes], dtype=float)
        self.drawn = bounds
        self.lo, self.hi = bounds[:, 0].copy(), bounds[:, 1].copy()
        self.axis = np.asarray(["xyz".index(s.axis) if type(s) is Cylinder else -1 for s in shapes])
        self.radius = xp.asarray([s.radius if type(s) is Cylinder else 0. for s in shapes], dtype=float)
        if xp is jnp:
            self.source = jnp.broadcast_to(jnp.arange(len(shapes), dtype=np.int32)[:, None, None], (len(shapes), 3, 2))
            self.turns = jnp.zeros((len(shapes), 3, 2))
        self.period = np.asarray([float(grid.domain[a]) if "xyz"[a] in getattr(grid, "periodic_axes", "") else 0.
                                  for a in range(3)])

    def _images(self, gap, axis):
        """The whole periods nearest to a gap, as lengths; zero on an axis that does not repeat."""
        xp = self.xp
        p = self.period[axis]
        return xp.round(gap / p) * p if p else xp.zeros_like(gap)

    def _middle_gap(self, axis):
        middle = (self.lo[:, axis] + self.hi[:, axis]) / 2
        return middle[None, :] - middle[:, None]

    def _tolerance(self, axis, side):
        error = self.errors[:, side, axis]
        return error[:, None] + error[None, :]

    def holds_section(self, axis):
        """[outer, inner]: the outer body's section across an axis holds the inner one's."""
        xp = self.xp
        others = [b for b in range(3) if b != axis]
        square = xp.ones((len(self.shapes),) * 2, dtype=bool)
        corner = centre = 0.
        tie = np.inf
        for b in others:
            shift = self._images(self._middle_gap(b), b)
            lo, hi = self.lo[None, :, b] - shift, self.hi[None, :, b] - shift
            lower, upper = self._tolerance(b, 0), self._tolerance(b, 1)
            square &= (self.lo[:, None, b] <= lo + lower) & (hi - upper <= self.hi[:, None, b])
            tie = xp.minimum(tie, xp.minimum(lower, upper))
            middle = (self.lo[:, None, b] + self.hi[:, None, b]) / 2
            corner = corner + xp.maximum(0., xp.maximum(abs(lo - middle) - lower, abs(hi - middle) - upper)) ** 2
            centre = centre + xp.maximum(0., abs((lo + hi) / 2 - middle) - lower) ** 2
        both_round = (self.axis[None, :] == axis) & (self.axis[:, None] == axis)
        reach = xp.where(both_round, xp.sqrt(centre) + self.radius[None, :] - tie, xp.sqrt(corner))
        disc = (self.axis[:, None] == axis) & (reach <= self.radius[:, None])
        return xp.where(self.axis[:, None] < 0, square, disc)

    def planar(self, axis):
        return (self.axis < 0) | (self.axis == axis)

    def lengthen(self, axis, allowed):
        """Carry every body on through the partners against its ends on one axis."""
        xp = self.xp
        lo, hi = self.lo[:, axis], self.hi[:, axis]
        flat = self.planar(axis)
        partner = allowed & flat[:, None] & flat[None, :] & self.holds_section(axis)
        if self.period[axis]:
            partner &= (hi - lo < self.period[axis] * (1 - 1e-9))[None, :]
        first, last = lo.copy(), hi.copy()
        lower, upper = self.errors[:, 0, axis], self.errors[:, 1, axis]
        left, right = lower.copy(), upper.copy()
        if xp is jnp:
            source, turns = [[given[:, axis, side] for side in range(2)] for given in (self.source, self.turns)]
        tolerance = lower[:, None] + upper[None, :]
        gaps = (self._middle_gap(axis), hi[None, :] - lo[:, None], lo[None, :] - hi[:, None])
        for gap in gaps if xp is np or self.period[axis] else gaps[:1]:
            shift = self._images(gap, axis)
            start, end = lo[:, None] + shift, hi[:, None] + shift
            meets = partner & (start <= hi[None, :] + tolerance) & (end >= lo[None, :] - tolerance.T)
            starts, ends = xp.where(meets, start, np.inf), xp.where(meets, end, -np.inf)
            low, high = starts.min(axis=0), ends.max(axis=0)
            if xp is jnp:
                order = jnp.arange(len(lo), dtype=jnp.int32)[:, None]
                left_index = jnp.where(starts == low, order, len(lo)).min(axis=0)
                right_index = jnp.where(ends == high, order, len(lo)).min(axis=0)
            else:
                left_index, right_index = starts.argmin(axis=0), ends.argmax(axis=0)
            left = xp.where(low < first, lower[left_index], left)
            right = xp.where(high > last, upper[right_index], right)
            if xp is jnp:
                here = np.arange(len(lo))
                for side, index, past in ((0, left_index, low < first), (1, right_index, high > last)):
                    moved = shift[index, here] / self.period[axis] if self.period[axis] else 0.
                    source[side] = jnp.where(past, self.source[index, axis, side], source[side])
                    turns[side] = jnp.where(past, self.turns[index, axis, side] + jnp.round(moved), turns[side])
            first, last = xp.minimum(first, low), xp.maximum(last, high)
        if xp is jnp:
            self.lo = self.lo.at[:, axis].set(first)
            self.hi = self.hi.at[:, axis].set(last)
            self.errors = self.errors.at[:, 0, axis].set(left).at[:, 1, axis].set(right)
            self.source = self.source.at[:, axis].set(jnp.stack(source, axis=1))
            self.turns = self.turns.at[:, axis].set(jnp.stack(turns, axis=1))
            return
        changed = bool(xp.any(first < lo) or xp.any(last > hi))
        self.lo[:, axis], self.hi[:, axis] = first, last
        self.errors[:, 0, axis], self.errors[:, 1, axis] = left, right
        return changed

    def held(self):
        """[outer, inner]: the outer body holds all of the inner one, up to the rounding of the bounds."""
        xp = self.xp
        result = xp.ones((len(self.shapes),) * 2, dtype=bool)
        for a in range(3):
            shift = self._images(self._middle_gap(a), a)
            result &= ((self.lo[:, None, a] <= self.lo[None, :, a] - shift + self._tolerance(a, 0))
                       & (self.hi[None, :, a] - shift <= self.hi[:, None, a] + self._tolerance(a, 1)))
            if xp is np or np.any(self.axis == a):
                result &= (self.axis[:, None] != a) | self.holds_section(a)
        return result

    def extend(self, allowed):
        """Each pass reads the ends and their rounding from the previous pass."""
        passes = 2 * len(self.shapes) + 2
        if self.xp is np:
            for _ in range(passes):
                if not any([self.lengthen(axis, allowed) for axis in range(3)]):
                    break
            return

        def step(state, _):
            pieces = copy(self)
            pieces.lo, pieces.hi, pieces.errors, pieces.source, pieces.turns = state
            for a in range(3):
                if self.planar(a).sum() > 1:
                    pieces.lengthen(a, allowed)
            return pieces.lo, pieces.hi, pieces.errors, pieces.source, pieces.turns

        state = self.lo, self.hi, self.errors, self.source, self.turns
        self.lo, self.hi, self.errors, self.source, self.turns = _cell_stream(
            jnp, step, state, np.arange(passes, dtype=np.int32))

    def shape(self, index):
        shape = self.shapes[index]
        for a in range(3):
            lo, hi = float(self.lo[index, a]), float(self.hi[index, a])
            if (lo, hi) != tuple(self.drawn[index, :, a]):
                shape = with_span(shape, a, lo, hi)
        return shape


def _overpainted(grid, declared, group_of, key, members, rounding, xp=np):
    """The pieces with a foreign body painted before them over an earlier piece of their medium.

    Such a piece must not be carried on through the earlier ones: it would paint over that body. On a periodic axis
    two bodies meet wherever whole periods bring them together.
    """
    from rfx.geometry.csg import declared_bounds
    repeats = np.asarray([axis in getattr(grid, "periodic_axes", "") for axis in "xyz"])
    turn = np.asarray([float(grid.domain[a]) if repeats[a] else 1. for a in range(3)])

    def bounds(index):
        found = declared_bounds(declared[index][0])
        if found is None:
            return np.full(3, -np.inf), np.full(3, np.inf)
        if xp is jnp:
            low, high = jnp.asarray(found, dtype=float)
            lower, upper = jnp.asarray(rounding[index], dtype=float)
            return low - lower, high + upper
        return np.subtract(found[0], rounding[index][0]), np.add(found[1], rounding[index][1])
    blocked = {}
    over = False
    for k in range(members[0], members[-1] + 1):
        if group_of[k] == key:
            blocked[k] = over
        elif xp is jnp or not over:
            lo, hi = bounds(k)
            earlier = xp.asarray([bounds(m) for m in members if m < k], dtype=float)
            first, last = (earlier[:, 0] - hi) / turn, (earlier[:, 1] - lo) / turn
            meets = xp.where(repeats, xp.ceil(first) <= xp.floor(last), (first <= 0) & (last >= 0))
            over = over | xp.any(xp.all(meets, axis=1))
    return blocked


def _needless(held, real, xp=np):
    """The pieces that another one of the solid holds; of pieces that hold each other, the first drawn stays.

    ``held`` allows for rounding, so of three copies of one piece the first can hold the second and the second the
    third while the third holds the first. A piece therefore counts as held through others too, which leaves one
    piece of every such ring in place.
    """
    holds = held & real[:, None] & real[None, :]
    for _ in range(len(real).bit_length()):
        count = holds.astype(np.float32)
        further = holds | ((count @ count if xp is np else jnp.matmul(count, count, precision="highest")) > 0)
        if xp is np and np.array_equal(further, holds):
            break
        holds = further
    return xp.any(holds & (~holds.T | np.triu(np.ones(holds.shape, dtype=bool), 1)), axis=0)


def _extended(grid, declared, group_of, key, ids, images, rounding, xp):
    """A later piece may extend through an earlier one only where that preserves the paint order."""
    shapes = [declared[i][0] for i in ids]
    pieces = _Pieces(grid, shapes, [rounding[i] for i in ids], xp)
    blocked = _overpainted(grid, declared, group_of, key, ids, rounding, xp)
    real = np.asarray([i not in images for i in ids])
    order = np.asarray(ids)
    allowed = (order[:, None] != order[None, :]) & real[None, :]
    allowed = allowed & ((order[:, None] > order[None, :]) | ~xp.asarray([blocked[i] for i in ids])[None, :])
    pieces.extend(allowed)
    return pieces, allowed


@jax.enable_x64()
def _traced_ends(grid, declared, group_of, key, ids, images, exact, dtype):
    """What a drawing of plain numbers decides, from traced ones: which piece gives each end, and the pieces held.

    Returns for each side of each axis the piece whose drawn end is taken and the periods it is moved by, whether the
    body fills a period, the rounding of its ends, and the pieces that another one holds.
    """
    from rfx._internal._periodic import drawn_tol
    double = [(in_double(shape), eps) for shape, eps in declared]
    pieces, allowed = _extended(grid, double, group_of, key, ids, images, exact, jnp)
    changed = jnp.any(pieces.source != np.arange(len(ids))[:, None, None]) | jnp.any(pieces.turns != 0)
    fills = jnp.zeros((len(ids), 3), dtype=bool)
    for a, period in enumerate(pieces.period):
        if period:
            lo, hi = pieces.lo[:, a], pieces.hi[:, a]
            flat = pieces.planar(a)
            full = flat & (hi - lo >= period - drawn_tol(period))
            changed = changed | jnp.any(full)
            back = jnp.where(flat, jnp.floor((lo + hi) / (2 * period)), 0.)
            pieces.lo = pieces.lo.at[:, a].set(jnp.where(full, -period, lo - period * back))
            pieces.hi = pieces.hi.at[:, a].set(jnp.where(full, 2 * period, hi - period * back))
            pieces.turns = pieces.turns.at[:, a].add(-back[:, None])
            fills = fills.at[:, a].set(full)
    held = pieces.held()
    omit = _needless(held, np.asarray([i not in images for i in ids]), jnp)
    omit = omit & (changed | jnp.any(allowed & held))
    return pieces, pieces.turns.astype(dtype), fills, omit


def _traced_join(grid, declared, group_of, key, ids, images, rounding, exact, dtype):
    """The joined pieces in the field arithmetic, each end taken from the numbers of the piece that gives it.

    An end that no joint can move keeps its plain number: what is read from it then needs no compiled code.
    """
    joined, errors = [], [[list(side) for side in rounding[i]] for i in ids]
    shapes = [declared[i][0] for i in ids]
    exact_shapes = [in_double(shape) for shape in shapes]
    moves, holds = can_join(grid, shapes, exact_shapes, [exact[i] for i in ids], [i not in images for i in ids])
    omit = [np.bool_(False)] * len(ids)
    if moves.any() or holds.any():
        pieces, turns, fills, held = _traced_ends(grid, declared, group_of, key, ids, images, exact, dtype)
        source = pieces.source
        omit = [held[n] if holds[n] else omit[n] for n in range(len(ids))]

    def take(shapes, n, a, side, dtype):
        """The end as a point and the reach beyond it, from the numbers of the piece that gives it."""
        here, period = source[n, a, side], pieces.period[a]
        drawn = [end_parts(shapes[m], a)[side] if pieces.planar(a)[m] else (0., 0.) for m in range(len(ids))]
        point, reach = (jnp.asarray(values, dtype=dtype)[here] for values in zip(*drawn))
        if period:
            point = jnp.where(fills[n, a], (2 * side - 1) * (1 + side) * period,
                              point + turns[n, a, side].astype(dtype) * period)
            reach = jnp.where(fills[n, a], 0., reach)
        return point, reach

    for n, (shape, form) in enumerate(zip(shapes, exact_shapes)):
        for a in np.flatnonzero(moves[n]):
            ends = RodEnds(*(take(shapes, n, a, side, dtype) for side in range(2)))
            moved = jnp.any(source[n, a] != n) | jnp.any(turns[n, a] != 0) | fills[n, a]
            with jax.enable_x64():
                form = with_ends(form, a, RodEnds(*(take(exact_shapes, n, a, side, jnp.float64) for side in range(2))),
                                 moved)
            for side in range(2):
                errors[n][side][a] = jnp.asarray([rounding[i][side][a] for i in ids], dtype=dtype)[source[n, a, side]]
            shape = with_ends(shape, a, ends, moved)
        if shape is shapes[n]:
            shape = copy(shape)
        keep_double(shape, form)
        object.__setattr__(shape, "_omitted", omit[n])
        joined.append(shape)
    return joined, [tuple(map(tuple, error)) for error in errors]


def join_groups(grid, groups):
    """The medium groups with every cut body joined; ``pieces`` keeps what was drawn, for the report."""
    from rfx.geometry.smoothing import _has_sdf
    groups.pieces, groups.stacks = {}, None
    joined = join_pieces(grid, groups.declared, groups.declaration_groups, groups.images, groups.rounding,
                         groups.exact)
    if joined is None:
        return groups
    groups.declared, groups.declaration_groups, groups.images, groups.rounding = joined
    for key, (eps_r, drawn) in groups.items():
        solid = [shape for i, (shape, _) in enumerate(groups.declared)
                 if groups.declaration_groups[i] == key and i not in groups.images]
        if len(solid) != len(drawn) or any(a is not b for a, b in zip(solid, drawn)):
            groups[key] = (eps_r, solid)
            groups.pieces[key] = [s for s in drawn if _has_sdf(s)]
    return groups


def join_pieces(grid, declared, group_of, images, rounding, exact):
    """Carry each piece of a cut body on to the real faces of the solid.

    A Box face or a Cylinder cap against another piece of the same medium group is inside the solid. The piece
    goes on through every partner whose section holds its own, until its ends are ends of the solid, and a piece
    that another one then holds is left out. A traced drawing keeps a slot for each piece.
    Returns the joined entries, their group keys and image positions, or None where nothing touches.
    """
    from rfx._internal._periodic import seamless
    from rfx.geometry.smoothing import _host_path, _shape_parameters
    members: dict = {}
    for index, key in enumerate(group_of):
        shape = declared[index][0]
        if type(shape) in (Box, Cylinder):
            members.setdefault(key, []).append(index)
    members = {key: ids for key, ids in members.items() if sum(i not in images for i in ids) > 1}
    if not members:
        return None
    errors = list(rounding)
    bodies = [shape for shape, _ in declared]
    left_out = set()
    for key, ids in members.items():
        if any(not _host_path(*_shape_parameters(declared[i][0])) for i in range(ids[0], ids[-1] + 1)):
            joined, moved = _traced_join(grid, declared, group_of, key, ids, images, rounding, exact,
                                         jnp.asarray(0.).dtype)
            for n, i in enumerate(ids):
                bodies[i], errors[i] = joined[n], moved[n]
            continue
        pieces, allowed = _extended(grid, declared, group_of, key, ids, images, rounding, np)
        joined = seamless(grid, [pieces.shape(n) for n in range(len(ids))])
        if all(new is bodies[i] for new, i in zip(joined, ids)) and not np.any(allowed & pieces.held()):
            continue
        held = pieces.held() | _Pieces(grid, joined, pieces.errors).held()
        needless = _needless(held, np.asarray([i not in images for i in ids]))
        for n, i in enumerate(ids):
            bodies[i] = joined[n]
            errors[i] = pieces.errors[n]
            if needless[n]:
                left_out.add(i)
    if all(new is old for new, (old, _) in zip(bodies, declared)) and not left_out:
        return None
    keep = [i for i in range(len(declared)) if i not in left_out]
    return (tuple((bodies[i], declared[i][1]) for i in keep), tuple(group_of[i] for i in keep),
            frozenset(new for new, i in enumerate(keep) if i in images), tuple(errors[i] for i in keep))


def capture_solid(grid, lattice, capture, groups, key, solids, fraction, owner, normal, component):
    """Report the fill of one medium group under its drawn bodies."""
    drawn = groups.pieces.get(key)
    if owner is not None and groups.images and not is_tracer(fraction):
        from rfx.model.realization_fill import only_boxes
        _, boxed = only_boxes(grid, [*solids, *(drawn or ())])
        fraction = _fill_inside(grid, lattice, fraction, normal, component, ~boxed[np.asarray(owner)])
    if drawn is None:
        capture(grid, solids, fraction, owner, component)
    else:
        capture(grid, solids, fraction, owner, component, drawn=drawn)


def _fill_inside(grid, lattice, fraction, normal, component, where):
    """The fill of the part of each cell inside the domain, for the report of a curved body.

    On a magnetic wall a cell is its inner half and the image of it. A face that looks at the wall from inside
    fills twice the share of the inner half that it fills of the whole.
    """
    for wall in magnetic_walls(grid):
        a = wall.axis
        if component == a:
            continue
        nodes = lattice._local(a, np.arange(grid.shape[a]))
        there = (nodes == (0 if wall.inward > 0 else grid.shape[a] - 1)) & (np.asarray(normal[a]) == -wall.inward)
        fraction = np.where(where & there & (np.asarray(fraction) < .5), 2 * np.asarray(fraction), fraction)
    return fraction
