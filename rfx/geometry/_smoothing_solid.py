"""The bodies a smoother reads, as the solver sees them.

Every smoother samples the drawing around an edge or a node. The solver reads that drawing with three
rules of its own: a coordinate is a number whatever array type carries it, a periodic axis repeats the
cell, and a magnetic wall shows its mirror image. ``solver_pairs`` applies them once, before any sampling.
"""
from __future__ import annotations

from dataclasses import replace
from itertools import product
from typing import Any, NamedTuple

import jax.numpy as jnp
import numpy as np

from rfx._internal._periodic import _largest_cell, seamless_pairs
from rfx._traced_check import traced_check
from rfx.core.jax_utils import is_tracer
from rfx.errors import RfxUnsupported
from rfx.geometry._smoothing_stack import bound_rounding, support_ends, whole_periods, with_span
from rfx.geometry._smoothing_support import span
from rfx.geometry.csg import Box, Cylinder, Sphere


def _number(value):
    """A concrete array scalar as the Python float it holds."""
    if is_tracer(value) or isinstance(value, (int, float)) or np.ndim(value):
        return value
    return float(value)


def _plain(shape):
    """The shape with every concrete coordinate a Python number; the shape itself where they already are."""
    old: dict[str, Any]
    if type(shape) is Box:
        old = dict(corner_lo=shape.corner_lo, corner_hi=shape.corner_hi)
    elif type(shape) is Sphere:
        old = dict(center=shape.center, radius=shape.radius)
    elif type(shape) is Cylinder:
        old = dict(center=shape.center, radius=shape.radius, height=shape.height)
    else:
        return shape
    new = {name: tuple(map(_number, value)) if name in ("center", "corner_lo", "corner_hi") else _number(value)
           for name, value in old.items()}
    same = all(a is b for name in old for a, b in zip(
        *((tuple(v[name]) if isinstance(new[name], tuple) else (v[name],)) for v in (old, new)), strict=True))
    return shape if same else replace(shape, **new)


def _carry(grid, old, new, *, same=False):
    """Report the fill of a redrawn body under the declaration it came from; ``same`` where only number types differ."""
    from rfx.model.realization_integrals import quantities
    store = quantities(grid)
    owners = store.get("owners", {})
    if new is not old and id(old) in owners:
        owners[id(new)] = owners[id(old)]
        store.setdefault("seamless", []).append(new)
        if same and id(old) in store.get("exact_boxes", ()):
            store["exact_boxes"].add(id(new))
    return new


class Bodies(list):
    """(shape, value) pairs; ``images`` holds the positions of mirror images.

    An image fills the space behind a wall. Inside the domain the drawn body holds all of it, so it
    never gives a sample its surface: it takes part in the content around one only.
    """
    images: frozenset = frozenset()
    rounding: tuple = ()


class _Wall(NamedTuple):
    """A magnetic face: its axis, its plane and the sign of the direction into the domain."""
    axis: int
    plane: Any
    inward: int
    reach: Any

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
    reach = _largest_cell(grid)
    walls = []
    for face in sorted(faces):
        axis = "xyz".index(face[0])
        if grid.shape[axis] == 1 or face[0] in getattr(grid, "periodic_axes", ""):
            continue
        low = face.endswith("lo")
        plane = coords[axis][0 if low else -1]
        walls.append(_Wall(axis, plane if is_tracer(plane) else float(plane), 1 if low else -1, reach))
    return walls


def _set(values, axis, value):
    return tuple(value if a == axis else v for a, v in enumerate(values))


def _mirrored_span(shape, wall, tie):
    """The body and its image behind the wall; one body where they touch."""
    axis, w, inward, reach = wall
    lo, hi = span(shape, axis)
    near, far = (lo - w, hi - w) if inward > 0 else (w - hi, w - lo)

    def between(a, b):
        return with_span(shape, axis, *((w + a, w + b) if inward > 0 else (w - b, w - a)))

    if any(map(is_tracer, (near, far, reach))):
        def validate(b):
            if b <= 0:
                raise RfxUnsupported(
                    f"subpixel smoothing: a traced {type(shape).__name__} lies wholly behind the magnetic wall "
                    f"{wall.name}, where the field is the mirror image of the inside; keep it inside the domain")
        traced_check("subpixel smoothing", "body behind a magnetic wall", validate, far, ordered=True)
        near = jnp.where(near <= tie, -far, near)
        return [between(near, far), between(-far, -near)]
    if near == far or near >= reach or (near <= -reach and far >= reach):
        return [shape]
    if far <= 0:
        return []
    return [between(-far, far)] if near <= tie else [shape, between(-far, -near)]


def _mirrored_curve(shape, wall, tie):
    """A curved body and its image; the image of its part behind the wall lies inside the body."""
    axis, w, inward, reach = wall
    offset = (shape.center[axis] - w) * inward
    image = replace(shape, center=_set(shape.center, axis, 2 * w - shape.center[axis]))

    def validate(offset, radius):
        if -radius < offset < -tie:
            raise RfxUnsupported(
                f"subpixel smoothing at the magnetic wall {wall.name}: the centre of a {type(shape).__name__} lies "
                f"{float(-offset)} m behind the wall and the body reaches inside. The wall shows the mirror image of "
                "the part inside, which is no sphere or cylinder. Put the centre on the wall or inside the domain, "
                "or use subpixel_smoothing=False")

    if any(map(is_tracer, (offset, shape.radius, reach, tie))):
        traced_check("subpixel smoothing", "curved body at a magnetic wall", validate, offset, shape.radius,
                     ordered=True)
        return [shape, image]
    validate(offset, shape.radius)
    if offset <= -shape.radius:
        return []
    return [shape] if abs(offset) <= tie or offset - shape.radius >= reach else [shape, image]


def _mirrored(grid, pairs, wall):
    out = Bodies()
    errors = []
    images: set = set()
    for index, (shape, eps) in enumerate(pairs):
        bodies = [shape]
        rounding = pairs.rounding[index]
        if type(shape) in (Box, Cylinder, Sphere):
            tie = rounding[int(wall.inward < 0)][wall.axis]
            rule = _mirrored_curve if span(shape, wall.axis) is None else _mirrored_span
            bodies = rule(shape, wall, tie)
        if bodies:
            _carry(grid, shape, bodies[0])
        images.update(range(len(out) + (index not in pairs.images), len(out) + len(bodies)))
        out += [(body, eps) for body in bodies]
        if bodies:
            errors.append(rounding)
        if len(bodies) == 2:
            errors.append(tuple(_set(side, wall.axis, opposite[wall.axis])
                                for side, opposite in zip(rounding, reversed(rounding))))
    out.images = frozenset(images)
    out.rounding = tuple(errors)
    return out


def solver_pairs(grid, pairs):
    """The declared (shape, value) pairs as the solver sees them: numbers, periods and mirror images."""
    bodies = Bodies(seamless_pairs(grid, [(_carry(grid, shape, _plain(shape), same=True), _number(eps))
                                          for shape, eps in pairs]))
    bodies.rounding = tuple(bound_rounding(shape) for shape, _ in pairs)
    for wall in magnetic_walls(grid):
        bodies = _mirrored(grid, bodies, wall)
    return bodies


def solver_media(grid, pairs, samples, keys):
    """``solver_pairs`` with the material samples and the medium key of every body, images included."""
    if samples is None:
        return solver_pairs(grid, pairs), None, None
    found = solver_pairs(grid, [(shape, index) for index, (shape, _) in enumerate(pairs)])
    declared = [index for _, index in found]
    bodies = Bodies((shape, _number(pairs[index][1])) for shape, index in found)
    bodies.images, bodies.rounding = found.images, found.rounding

    def each(values):
        return tuple(values[index] for index in declared)
    return bodies, tuple((tuple(map(_number, each(eps))), tuple(map(each, along))) for eps, along in samples), each(keys)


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

    def __init__(self, grid, shapes, rounding=None):
        from rfx.geometry.csg import declared_bounds
        self.shapes = shapes
        self.errors = np.array([bound_rounding(s) for s in shapes] if rounding is None else rounding, dtype=float)
        bounds = np.asarray([declared_bounds(shape) for shape in shapes], dtype=float)
        self.drawn = bounds
        self.lo, self.hi = bounds[:, 0].copy(), bounds[:, 1].copy()
        self.axis = np.asarray(["xyz".index(s.axis) if type(s) is Cylinder else -1 for s in shapes])
        self.radius = np.asarray([s.radius if type(s) is Cylinder else 0. for s in shapes], dtype=float)
        self.period = np.asarray([float(grid.domain[a]) if "xyz"[a] in getattr(grid, "periodic_axes", "") else 0.
                                  for a in range(3)])

    def _images(self, gap, axis):
        """The whole periods nearest to a gap, as lengths; zero on an axis that does not repeat."""
        p = self.period[axis]
        return np.round(gap / p) * p if p else np.zeros_like(gap)

    def _middle_gap(self, axis):
        middle = (self.lo[:, axis] + self.hi[:, axis]) / 2
        return middle[None, :] - middle[:, None]

    def _tolerance(self, axis, side):
        error = self.errors[:, side, axis]
        return error[:, None] + error[None, :]

    def holds_section(self, axis):
        """[outer, inner]: the outer body's section across an axis holds the inner one's."""
        others = [b for b in range(3) if b != axis]
        square = np.ones((len(self.shapes),) * 2, dtype=bool)
        corner = centre = 0.
        tie = np.inf
        for b in others:
            shift = self._images(self._middle_gap(b), b)
            lo, hi = self.lo[None, :, b] - shift, self.hi[None, :, b] - shift
            lower, upper = self._tolerance(b, 0), self._tolerance(b, 1)
            square &= (self.lo[:, None, b] <= lo + lower) & (hi - upper <= self.hi[:, None, b])
            tie = np.minimum(tie, np.minimum(lower, upper))
            middle = (self.lo[:, None, b] + self.hi[:, None, b]) / 2
            corner = corner + np.maximum(0., np.maximum(abs(lo - middle) - lower, abs(hi - middle) - upper)) ** 2
            centre = centre + np.maximum(0., abs((lo + hi) / 2 - middle) - lower) ** 2
        both_round = (self.axis[None, :] == axis) & (self.axis[:, None] == axis)
        reach = np.where(both_round, np.sqrt(centre) + self.radius[None, :] - tie, np.sqrt(corner))
        disc = (self.axis[:, None] == axis) & (reach <= self.radius[:, None])
        return np.where(self.axis[:, None] < 0, square, disc)

    def planar(self, axis):
        return (self.axis < 0) | (self.axis == axis)

    def lengthen(self, axis, allowed):
        """Carry every body on through the partners against its ends on one axis."""
        lo, hi = self.lo[:, axis], self.hi[:, axis]
        flat = self.planar(axis)
        partner = allowed & flat[:, None] & flat[None, :] & self.holds_section(axis)
        if self.period[axis]:
            partner &= (hi - lo < self.period[axis] * (1 - 1e-9))[None, :]
        first, last = lo.copy(), hi.copy()
        lower, upper = self.errors[:, 0, axis], self.errors[:, 1, axis]
        left, right = lower.copy(), upper.copy()
        tolerance = lower[:, None] + upper[None, :]
        for gap in (self._middle_gap(axis), hi[None, :] - lo[:, None], lo[None, :] - hi[:, None]):
            shift = self._images(gap, axis)
            start, end = lo[:, None] + shift, hi[:, None] + shift
            meets = partner & (start <= hi[None, :] + tolerance) & (end >= lo[None, :] - tolerance.T)
            starts, ends = np.where(meets, start, np.inf), np.where(meets, end, -np.inf)
            low, high = starts.min(axis=0), ends.max(axis=0)
            left = np.where(low < first, lower[starts.argmin(axis=0)], left)
            right = np.where(high > last, upper[ends.argmax(axis=0)], right)
            first, last = np.minimum(first, low), np.maximum(last, high)
        changed = bool(np.any(first < lo) or np.any(last > hi))
        self.lo[:, axis], self.hi[:, axis] = first, last
        self.errors[:, 0, axis], self.errors[:, 1, axis] = left, right
        return changed

    def held(self):
        """[outer, inner]: the outer body holds all of the inner one, up to the rounding of the bounds."""
        result = np.ones((len(self.shapes),) * 2, dtype=bool)
        for a in range(3):
            shift = self._images(self._middle_gap(a), a)
            result &= ((self.lo[:, None, a] <= self.lo[None, :, a] - shift + self._tolerance(a, 0))
                       & (self.hi[None, :, a] - shift <= self.hi[:, None, a] + self._tolerance(a, 1)))
            result &= (self.axis[:, None] != a) | self.holds_section(a)
        return result

    def shape(self, index):
        shape = self.shapes[index]
        for a in range(3):
            lo, hi = float(self.lo[index, a]), float(self.hi[index, a])
            if (lo, hi) != tuple(self.drawn[index, :, a]):
                shape = with_span(shape, a, lo, hi)
        return shape


def _overpainted(declared, group_of, key, members, rounding):
    """The pieces with a foreign body painted before them over an earlier piece of their medium.

    Such a piece must not be carried on through the earlier ones: it would paint over that body.
    """
    from rfx.geometry.csg import declared_bounds
    from rfx.geometry.smoothing import _host_path

    def bounds(index):
        found = declared_bounds(declared[index][0])
        if found is None or not _host_path(*found[0], *found[1]):
            return ((-np.inf,) * 3, (np.inf,) * 3)
        return np.subtract(found[0], rounding[index][0]), np.add(found[1], rounding[index][1])
    blocked = {}
    over = False
    for k in range(members[0], members[-1] + 1):
        if group_of[k] == key:
            blocked[k] = over
        elif not over:
            lo, hi = bounds(k)
            earlier = np.asarray([bounds(m) for m in members if m < k], dtype=float)
            over = bool(np.any(np.all((earlier[:, 0] <= hi) & (lo <= earlier[:, 1]), axis=1)))
    return blocked


def join_groups(grid, groups):
    """The medium groups with every cut body joined; ``pieces`` keeps what was drawn, for the report."""
    from rfx.geometry.smoothing import _has_sdf
    groups.pieces, groups.stacks = {}, None
    joined = join_pieces(grid, groups.declared, groups.declaration_groups, groups.images, groups.rounding)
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


def join_pieces(grid, declared, group_of, images, rounding):
    """Carry each piece of a cut body on to the real faces of the solid.

    A Box face or a Cylinder cap against another piece of the same medium group is inside the solid. The piece
    goes on through every partner whose section holds its own, until its ends are ends of the solid, and a piece
    that another one then holds is left out. A cut body becomes the body in one. Traced bodies stay as drawn.
    Returns the joined entries, their group keys and image positions, or None where nothing touches.
    """
    from rfx._internal._periodic import seamless
    from rfx.geometry.smoothing import _host_path, _shape_parameters
    members: dict = {}
    for index, key in enumerate(group_of):
        shape = declared[index][0]
        if type(shape) in (Box, Cylinder) and _host_path(*_shape_parameters(shape)):
            members.setdefault(key, []).append(index)
    members = {key: ids for key, ids in members.items() if sum(i not in images for i in ids) > 1}
    if not members:
        return None
    errors = list(rounding)
    bodies = [shape for shape, _ in declared]
    left_out = set()
    for key, ids in members.items():
        pieces = _Pieces(grid, [bodies[i] for i in ids], [rounding[i] for i in ids])
        blocked = _overpainted(declared, group_of, key, ids, rounding)
        order = np.asarray(ids)
        allowed = (order[:, None] != order[None, :]) & np.asarray([i not in images for i in ids])[None, :]
        allowed &= (order[:, None] > order[None, :]) | ~np.asarray([blocked[i] for i in ids])[None, :]
        for _ in range(2 * len(ids) + 2):
            if not any([pieces.lengthen(axis, allowed) for axis in range(3)]):
                break
        joined = seamless(grid, [pieces.shape(n) for n in range(len(ids))])
        if all(new is bodies[i] for new, i in zip(joined, ids)) and not np.any(allowed & pieces.held()):
            continue
        held = _Pieces(grid, joined, pieces.errors).held()
        for n, i in enumerate(ids):
            bodies[i] = joined[n]
            errors[i] = pieces.errors[n]
            others = [m for m in range(len(ids)) if m != n and ids[m] not in images and held[m, n]]
            if i not in images and any(not held[n, m] or m < n for m in others):
                left_out.add(i)
    if all(new is old for new, (old, _) in zip(bodies, declared)) and not left_out:
        return None
    keep = [i for i in range(len(declared)) if i not in left_out]
    return (tuple((bodies[i], declared[i][1]) for i in keep), tuple(group_of[i] for i in keep),
            frozenset(new for new, i in enumerate(keep) if i in images), tuple(errors[i] for i in keep))


def _overlap(grid, lattice, axis, line, ends, low, high):
    """The length of an interval, periodic images included, inside each support that lies in the domain."""
    nodes = lattice.lines[0][axis]
    left, right = line - ends[0], line + ends[1]
    if "xyz"[axis] not in getattr(grid, "periodic_axes", ""):
        left, right = np.maximum(left, nodes[0]), np.minimum(right, nodes[-1])
    total = sum(np.maximum(np.minimum(high - p, right) - np.maximum(low - p, left), 0.)
                for p in whole_periods(grid, axis, low, high, _largest_cell(grid)))
    return np.minimum(total, np.maximum(right - left, 0.))


def capture_solid(grid, lattice, capture, groups, key, solids, fraction, owner, coords, normal, component):
    """Report the fill of one medium group under its drawn bodies, counted inside the domain."""
    if owner is not None and groups.images:
        fraction = _fill_inside(grid, lattice, fraction, normal, component)
    if owner is not None and key in groups.pieces:
        _capture_pieces(grid, lattice, capture, solids, groups.pieces[key], fraction, owner, coords, component)
    else:
        capture(grid, solids, fraction, owner, component)


def _fill_inside(grid, lattice, fraction, normal, component):
    """The fill of the part of each cell inside the domain, for the report.

    On a magnetic wall a cell is its inner half and the image of it. A face that looks at the wall from inside
    fills twice the share of the inner half that it fills of the whole.
    """
    if is_tracer(fraction):
        return fraction
    for wall in magnetic_walls(grid):
        a = wall.axis
        if component == a:
            continue
        nodes = lattice._local(a, np.arange(grid.shape[a]))
        there = (nodes == (0 if wall.inward > 0 else grid.shape[a] - 1)) & (np.asarray(normal[a]) == -wall.inward)
        fraction = np.where(there & (np.asarray(fraction) < .5), 2 * np.asarray(fraction), fraction)
    return fraction


def _homes(grid, solids, pieces):
    """The place of the joined Box that holds each drawn Box, or None where some body is no Box or has no home."""
    if any(type(shape) is not Box for shape in (*solids, *pieces)):
        return None
    held = _Pieces(grid, [*solids, *pieces]).held()[:len(solids), len(solids):]
    return None if not held.any(axis=0).all() else np.argmax(held, axis=0)


def _axis_parts(grid, lattice, members, axis, line, ends, whole):
    """Disjoint intervals in one period, with their owners and fraction of the solid on this axis."""
    periodic = "xyz"[axis] in getattr(grid, "periodic_axes", "")
    spans = []
    for n, piece in enumerate(members):
        low, high = span(piece, axis)
        if periodic:
            period = float(grid.domain[axis])
            width = min(high - low, period)
            low = low % period
            high = low + width
            if high > period:
                spans.append((n, 0., high - period))
                high = period
        spans.append((n, low, high))
    cuts = sorted({v for _, low, high in spans for v in (low, high)})
    for left, right in zip(cuts, cuts[1:]):
        owners = {n for n, low, high in spans if low <= left and right <= high}
        if owners:
            length = _overlap(grid, lattice, axis, line, ends, left, right)
            yield owners, np.divide(length, whole, out=np.zeros_like(length), where=whole > 0)


def _capture_pieces(grid, lattice, capture, solids, pieces, fraction, owner, coords, component):
    """Report the fill of joined bodies under their drawn pieces, so that the parts add up to the whole.

    A Box drawn in several gives each piece its part of the fill, an overlap in equal parts to all that share it,
    and each piece its own size on every axis. Any other solid is divided among the pieces by the nearest one.
    """
    from rfx.model.realization_integrals import _separate_box
    if is_tracer(fraction):
        return
    homes = _homes(grid, solids, pieces)
    if homes is None:
        capture(grid, pieces, fraction, _piece_owner(grid, pieces, coords), component)
        return
    sample = None if component == 3 else component
    everywhere = np.zeros(np.shape(fraction), dtype=np.int32)
    ends = [support_ends(lattice, sample, a) for a in range(3)]
    for n, solid in enumerate(solids):
        members = [piece for piece, home in zip(pieces, homes) if home == n]
        apart = len(solids) == 1 or not getattr(grid, "periodic_axes", "") and _separate_box(solid, solids)
        whole = [_overlap(grid, lattice, a, coords[a], ends[a], *span(solid, a)) for a in range(3)]
        shares = []
        for piece in members:
            share = np.where(np.asarray(owner) == n, 1., 0.)
            for a in range(3):
                own = _overlap(grid, lattice, a, coords[a], ends[a], *span(piece, a))
                share = share * np.where(whole[a] > 0, own / np.where(whole[a] > 0, whole[a], 1.), 0.)
            shares.append(share)
        divided = shares
        if len(members) > 1 and np.any(sum(shares) > 1.):
            divided = [np.zeros_like(share) for share in shares]
            parts = [_axis_parts(grid, lattice, members, a, coords[a], ends[a], whole[a]) for a in range(3)]
            for (ix, x), (iy, y), (iz, z) in product(*parts):
                covering = ix & iy & iz
                if covering:
                    part = np.where(owner == n, x * y * z / len(covering), 0.)
                    for index in covering:
                        divided[index] += part
        for piece, share, volume in zip(members, shares, divided):
            capture(grid, [piece], fraction * volume, everywhere, component, group=pieces, extents=False)
            if apart:
                capture(grid, [piece], fraction * share, everywhere, component, group=pieces, volume=False)


def _piece_owner(grid, pieces, coords):
    """Which drawn piece each sample belongs to."""
    from rfx._internal._periodic import periodic_sdf
    from rfx.geometry.smoothing import _get_sdf_fn
    from rfx.model.realization_integrals import host_owner
    owner = union = None
    for index, shape in enumerate(pieces):
        distance = periodic_sdf(grid, shape, coords, _get_sdf_fn(shape), xp=np)
        owner = host_owner(distance) if union is None else host_owner(distance, index, owner, union)
        union = distance if union is None else np.minimum(union, distance)
    return owner
