"""The averaging cell of a smoothed sample: its widths, and how far it reaches on each side.

An edge or a node of the grid stands for the volume halfway to its neighbours. Across the edge that is half
the cell below it and half the cell above it, so on a graded axis the sample is not the centre of its volume.
"""
from __future__ import annotations

from dataclasses import replace
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from rfx.core.jax_utils import is_tracer
from rfx.geometry.csg import Box, Cylinder, Sphere


_NUMBERS = {Box: ("corner_lo", "corner_hi"), Cylinder: ("center", "radius", "height"), Sphere: ("center", "radius")}
_CORNERS = ("center", "corner_lo", "corner_hi")


class CellSupport(NamedTuple):
    """Widths of an averaging cell per axis, and per axis its reach (below, above) from the sample."""
    widths: tuple
    halves: tuple


class NormalSupport(NamedTuple):
    """The same cell seen along an outward normal: its length, and its reach into and out of the body."""
    length: Any
    inner: Any
    outer: Any

    def fill(self, xp, distance):
        """The part of the cell behind a plane at this signed distance from the sample."""
        half = self.length / 2
        centred = 0.5 - distance / self.length
        if self.inner is self.outer:
            return xp.clip(centred, 0.0, 1.0)
        shifted = (self.inner - distance) / self.length
        if xp is not np:
            centred = shifted + jax.lax.stop_gradient(centred - shifted)
        return xp.clip(xp.where((self.inner == half) & (self.outer == half), centred, shifted), 0.0, 1.0)


def root(xp, value, otherwise=0.):
    """The square root of ``value`` where it is above zero, else ``otherwise``, with a finite slope everywhere.

    A compiled call can form ``value`` twice with unlike rounding, and the two copies may differ in sign. The root is
    therefore taken of ``value`` itself and never of a stand-in such as 1, which would be a length of 1 m.
    """
    least = float(np.finfo(getattr(value, "dtype", float)).tiny)
    return xp.where(value > 0, xp.sqrt(xp.maximum(value, least)), otherwise)


def rounding(*places):
    """The rounding of a length that a compiled call forms from these places, for every sample."""
    size = sum(jnp.abs(place) for place in places)
    return jax.lax.stop_gradient(4 * float(np.finfo(size.dtype).eps) * size)


def end_rounding(shape, point, low, high, width):
    """The rounding of each end of a body as a compiled call sees it from ``point``, in a cell of this width.

    A Box is read from the end itself, so one that lies far beyond the grid leaves the other as exact as it is. The
    ends of other bodies are formed from a centre and a size, and both numbers count. It never exceeds one percent of the cell.
    """
    first, last = (rounding(point, end) for end in (low, high))
    if type(shape) is not Box:
        first = last = rounding(point, low, high)
    return tuple(jnp.minimum(jnp.where(jnp.isfinite(end), end, 0.), .01 * width) for end in (first, last))


def entry_rounding(surface, shapes, length):
    """How far rounding alone can carry the face that each sample sees past the end of its cell in a compiled call.

    ``length`` is the reach of the cell along the normal. More than one percent of it is never rounding.
    """
    from rfx.geometry.csg import declared_bounds
    size = 0.
    bounds = [declared_bounds(shape) or ((0.,) * 3,) * 2 for shape in shapes]
    round_body = jnp.asarray([type(shape) is not Box for shape in shapes])[surface.source]
    for axis, (n, points, image) in enumerate(zip(surface.normal, surface.coords, surface.image)):
        low, high = (jnp.stack([jnp.abs(jnp.asarray(ends[side][axis])) for ends in bounds]) for side in (0, 1))
        low, high = (jnp.where(jnp.isfinite(end), end, 0.)[surface.source] for end in (low, high))
        ends = jnp.where(round_body, low + high, jnp.where(n > 0, high, low))
        if getattr(surface.grid, "domain", None) is not None:
            ends = ends + jnp.abs(image) * float(surface.grid.domain[axis])
        size = size + jnp.abs(n) * (jnp.abs(points) + ends)
    return jnp.minimum(rounding(size) / 2, .01 * length)


def ranked(marks, step):
    """The ends of bodies on a traced line in their order, the end at each place, and the rank of each end.

    A compiled call can form one number twice and round it differently. So no end is compared a second time: a body
    covers what lies between the ranks of its ends. Ends closer than ``step`` keep the order in which they are given.
    """
    number = jnp.arange(marks.shape[0]).reshape((-1,) + (1,) * (marks.ndim - 1))
    order = jnp.argsort(jax.lax.stop_gradient(marks + step * number), axis=0)
    marks = jnp.take_along_axis(marks, order, axis=0)
    marks = marks + jax.lax.stop_gradient(jax.lax.cummax(marks, axis=0) - marks)
    return marks, order, jnp.argsort(order, axis=0)


def node_support(lengths):
    """The dual cell of a node, from the (preceding, following) primal widths on each axis."""
    return CellSupport(tuple((minus + plus) / 2 for minus, plus in lengths),
                       tuple((minus / 2, plus / 2) for minus, plus in lengths))


def edge_supports(lengths):
    """The cell of each E edge: primal width along the component, dual widths across it."""
    dual = node_support(lengths)
    return {name: CellSupport(
        tuple(lengths[a][1] if a == component else dual.widths[a] for a in range(3)),
        tuple((lengths[a][1] / 2,) * 2 if a == component else dual.halves[a] for a in range(3)))
        for component, name in enumerate(('ex', 'ey', 'ez'))}


def normal_support(xp, cell, normal):
    """Project an averaging cell on a unit normal; a scalar is the width of a cube centred on its sample.

    Along one axis the reach is the cell's own; for an oblique normal the centre of the cell is projected.
    """
    if not isinstance(cell, CellSupport):
        half = cell / 2
        return NormalSupport(cell, half, half)
    square = sum((n * d) ** 2 for n, d in zip(normal, cell.widths))
    widest = xp.maximum(xp.maximum(cell.widths[0], cell.widths[1]), cell.widths[2])
    length = root(xp, square, widest)
    shift = sum(n * (above - below) / 2 for n, (below, above) in zip(normal, cell.halves))
    inner, outer = length / 2 - shift, length / 2 + shift
    for n, (below, above) in zip(normal, cell.halves):
        inner = xp.where(n == 1, below, xp.where(n == -1, above, inner))
        outer = xp.where(n == 1, above, xp.where(n == -1, below, outer))
    return NormalSupport(length, inner, outer)


def concrete_number(value):
    """A concrete array scalar as the Python float it holds."""
    if is_tracer(value) or isinstance(value, (int, float)) or np.ndim(value):
        return value
    return float(value)


def _pick(there, moved, drawn):
    """``moved`` where ``there`` holds; a traced condition selects."""
    if is_tracer(there):
        return jnp.where(there, moved, drawn)
    return moved if there else drawn


class WallEnd(NamedTuple):
    """The axis of a rod whose high end is solved at ``wall`` where ``there`` holds: the drawn centre and height.

    They are Python floats unless traced. A traced centre and height in single precision cannot move one end and keep
    the other, so both ends are read here.
    """

    center: Any
    height: Any
    there: Any
    wall: float

    def ends(self, number=lambda value: value):
        """The two ends, from the drawn numbers in the precision that ``number`` gives them."""
        center, half = number(self.center), number(self.height) / 2
        return center - half, _pick(self.there, self.wall, center + half)

    def distance(self, xp, coordinate):
        """Signed distance of a coordinate on the axis to the nearer end."""
        delta, half = coordinate - self.center, self.height / 2.0
        return _pick(self.there, xp.maximum(-delta - half, coordinate - self.wall), xp.abs(delta) - half)

    def parts(self):
        """Each end as a point and how far the end lies beyond it."""
        center, half = self.center, self.height / 2
        return (center, half), (_pick(self.there, self.wall, center), _pick(self.there, 0., half))


class RodEnds(NamedTuple):
    """The ends of a traced rod joined from several pieces, each as the piece that gives it was drawn.

    An end is a point and the reach beyond it: a rod's centre and half height, or the wall or a Box face and zero.
    A single centre and height would round the end that stays while the other one moves.
    """

    low: Any
    high: Any

    def ends(self, number=lambda value: value):
        """The two ends, from the drawn numbers in the precision that ``number`` gives them."""
        (low, below), (high, above) = self
        return number(low) - number(below), number(high) + number(above)

    def parts(self):
        """Each end as a point and how far the end lies beyond it."""
        return self

    def distance(self, xp, coordinate):
        """Signed distance of a coordinate on the axis to the nearer end."""
        (low, below), (high, above) = self
        return xp.maximum(low - coordinate - below, coordinate - high - above)


def end_parts(shape, axis):
    """The two planar ends of a drawn body on an axis, each as a point and its reach beyond it."""
    if type(shape) is Box:
        return (shape.corner_lo[axis], 0.), (shape.corner_hi[axis], 0.)
    if wall_end(shape) is not None:
        return wall_end(shape).parts()
    return ((shape.center[axis], shape.height / 2),) * 2


def with_ends(shape, axis, ends, moved):
    """The body between two other planar ends where ``moved`` holds; elsewhere it keeps the numbers it was drawn with."""
    low, high = ends.ends()

    def put(values, value):
        return tuple(jnp.where(moved, value, v) if a == axis else v for a, v in enumerate(values))
    if type(shape) is Box:
        return redrawn(shape, corner_lo=put(shape.corner_lo, low), corner_hi=put(shape.corner_hi, high))
    return _with_end(redrawn(shape, center=put(shape.center, (low + high) / 2),
                             height=jnp.where(moved, high - low, shape.height)), ends)


def with_numbers(shape, number):
    """The body with ``number`` applied to each coordinate and length; the body itself where that changes none."""
    old = {name: getattr(shape, name) for name in _NUMBERS.get(type(shape), ())}
    new = {name: tuple(map(number, value)) if name in _CORNERS else number(value) for name, value in old.items()}
    if all(a is b for name in old for a, b in (zip(old[name], new[name]) if name in _CORNERS
                                               else ((old[name], new[name]),))):
        return shape
    return redrawn(shape, **new)


@jax.enable_x64()
def double_number(value):
    """The number as it was drawn, promoted before any arithmetic on it; without a derivative."""
    if is_tracer(value):
        return jnp.asarray(jax.lax.stop_gradient(value), dtype=float)
    return float(value)


def in_double(shape):
    """The body as a plain drawing of the same numbers holds it, in double precision and without a derivative.

    A traced body is moved in the precision of the fields, which rounds its ends anew. Every rule that moves one
    moves this form of it too (:func:`keep_double`), and every choice between two bodies is made on this form, so that
    a traced drawing and a plain one choose alike.
    """
    kept = getattr(shape, "_in_double", None)
    return with_numbers(shape, double_number) if kept is None else kept


def keep_double(shape, exact):
    """``shape``, a body moved in the precision of the fields, with ``exact``, the same moved in double precision."""
    object.__setattr__(shape, "_in_double", exact)
    return shape


def omitted(shape):
    """A traced piece held by another has a slot in the drawing but supplies no surface or fill."""
    return getattr(shape, "_omitted", None)


def wall_end(shape):
    """The :class:`WallEnd` of a rod that :func:`end_rod_at_wall` moved, or a joined rod's :class:`RodEnds`."""
    return getattr(shape, "_wall_end", None)


def _with_end(shape, end):
    object.__setattr__(shape, "_wall_end", end)
    return shape


def redrawn(shape, **changes):
    """``dataclasses.replace`` for a change that leaves the axis of a rod as it is."""
    new, end = replace(shape, **changes), wall_end(shape)
    return new if end is None else _with_end(new, end)


def end_rod_at_wall(shape, wall, there):
    """The rod with its high end at ``wall`` where ``there`` holds; its centre and height are floats unless traced."""
    axis = "xyz".index(shape.axis)
    end = WallEnd(concrete_number(shape.center[axis]), concrete_number(shape.height), there, wall)
    low, high = end.ends()
    center = list(shape.center)
    center[axis] = _pick(there, (low + high) / 2, end.center)
    return _with_end(replace(shape, center=tuple(center), height=_pick(there, high - low, end.height)), end)


def span(shape, axis):
    """The interval of a body with planar ends on an axis, else None."""
    if type(shape) is Box:
        return shape.corner_lo[axis], shape.corner_hi[axis]
    if type(shape) is Cylinder and shape.axis == "xyz"[axis]:
        if wall_end(shape) is not None:
            return wall_end(shape).ends()
        return shape.center[axis] - shape.height / 2, shape.center[axis] + shape.height / 2
    return None


def _cutting_face(xp, shape, points, cell, distance, normal, kept, tie):
    """The face that cuts most off the cell, where the nearest faces of a body around the sample miss it.

    On unequal cells a farther face can cut the wide side while the nearest one misses the narrow side. Faces of
    different axes that cut equally much within ``tie`` share the normal, as equally near ones do. Of equally near
    faces of which one alone cuts the cell, this one has the normal. A cell that no face cuts is full: a normal
    between two near faces would take some of it away, so there one of them has the normal. Beside the body the
    normal to its edge or corner can reach a cell that lies wholly past one of its faces, and that cell is empty.
    """
    support = normal_support(xp, cell, normal)
    fill = support.fill(xp, distance)
    past = xp.zeros((), dtype=bool)
    for a in range(3):
        ends = span(shape, a)
        if ends is not None:
            below, above = cell.halves[a]
            past = past | (ends[0] - points[a] >= above - tie) | (points[a] - ends[1] >= below - tie)
    empty = past & (fill > 0) & ~kept
    around = (distance < 0) & ~kept
    if xp is np and not np.any(around):
        return np.where(empty, support.inner + tie, distance), normal
    faces = []
    for a in range(3):
        ends = span(shape, a)
        if ends is not None:
            (below, above), width = cell.halves[a], cell.widths[a]
            down, up = points[a] - ends[0], ends[1] - points[a]
            upper = above - up >= below - down
            sign = xp.where(upper, 1., -1.)
            faces.append((xp.where(upper, up, down), xp.maximum(above - up, below - down) / width, width,
                          tuple(sign * (b == a) for b in range(3)), xp.minimum(up, down)))
    if type(shape) is Cylinder:
        offset = [0. if span(shape, a) is not None else points[a] - shape.center[a] for a in range(3)]
        square = sum(d ** 2 for d in offset)
        radial = xp.sqrt(xp.where(square > 0, square, 1.))
        outward = tuple(d / radial for d in offset)
        across = normal_support(xp, cell, outward)
        depth = shape.radius - radial
        faces.append((depth, xp.where(square > 0, (across.outer - depth) / across.length, 0.), across.length,
                      outward, depth))
    largest, near, cutting, alone = 0., 0, 0, False
    outer, single = 0., (0., 0., 0.)
    for depth, share, width, outward, nearest in reversed(faces):
        close, cut = nearest <= tie - distance, share > tie / width
        near, cutting, alone = near + close, cutting + cut, alone | (close & cut)
        largest = xp.maximum(largest, share)
        outer = xp.where(close, xp.maximum(depth, depth + share * width), outer)
        single = tuple(xp.where(close, n, d) for d, n in zip(single, outward))
    count, reach, direction = 0, 0., (0., 0., 0.)
    for depth, share, width, outward, _ in faces:
        tied = (share > 0) & (share >= largest - tie / width)
        count = count + tied
        reach = reach + xp.where(tied, depth, 0.)
        direction = tuple(d + xp.where(tied, n, 0.) for d, n in zip(direction, outward))
    misses = fill >= 1 - tie / support.length
    cuts = around & xp.where(alone & ~misses, (near > 1) & (cutting == 1), cutting > 0)
    full = around & (near > 1) & (cutting == 0)
    square = sum(d ** 2 for d in direction)
    size = root(xp, square, 1.)
    distance = xp.where(cuts, -reach / xp.maximum(count, 1), xp.where(full, -outer - tie, distance))
    distance = xp.where(empty, support.inner + tie, distance)
    return distance, tuple(xp.where(cuts, new / size, xp.where(full, one, old))
                           for new, one, old in zip(direction, single, normal))


class Surface:
    """The face that the pieces of one medium show to each sample, and the piece and periodic image it is on.

    Of several pieces the one that holds the sample deepest supplies it. On unequal cells that is the piece that
    fills most of the cell.
    """

    def __init__(self, xp, grid, coords, cell):
        self.xp, self.grid, self.coords, self.cell = xp, grid, coords, cell
        self.distance = self.normal = self.source = self.image = self.owner = self._fill = None

    def add(self, index, shape, distance, normal, image, carried=()):
        """Take in one piece; ``carried`` holds its readings carried on through partners, whose face is settled."""
        from rfx.geometry.smoothing import _normal_tie
        xp = self.xp
        fill = None
        if isinstance(self.cell, CellSupport):
            if type(shape) in (Box, Cylinder):
                points = tuple(p + k * float(self.grid.domain[a]) if "xyz"[a] in getattr(self.grid, "periodic_axes", "") else p
                               for a, (p, k) in enumerate(zip(self.coords, image)))
                kept = xp.zeros(np.shape(distance), dtype=bool)
                for reader in carried:
                    kept = kept | reader.taken
                distance, normal = _cutting_face(xp, shape, points, self.cell, distance, normal, kept,
                                                 _normal_tie(self.grid))
            fill = normal_support(xp, self.cell, normal).fill(xp, distance)
        if (hidden := omitted(shape)) is not None:
            distance = xp.where(hidden, xp.inf, distance)
            if fill is not None:
                fill = xp.where(hidden, -1., fill)
        if self.distance is None:
            self.distance, self.normal, self.image, self._fill = distance, normal, image, fill
            self.source = xp.asarray(index, dtype=xp.int32)
            self.owner = None if is_tracer(distance) else np.zeros(np.shape(distance), dtype=np.int32)
            return
        closer = distance < self.distance
        if fill is not None:
            closer = (fill > self._fill) | ((fill == self._fill) & closer)
            self._fill = xp.maximum(fill, self._fill)
        if self.owner is not None and not is_tracer(closer):
            np.copyto(self.owner, index, where=np.asarray(closer))
        else:
            self.owner = None
        self.source = xp.where(closer, index, self.source)
        self.image = tuple(xp.where(closer, k, old) for k, old in zip(image, self.image))
        self.normal = tuple(xp.where(closer, n, old) for n, old in zip(normal, self.normal))
        self.distance = (xp.minimum(self.distance, distance) if fill is None
                         else xp.where(closer, distance, self.distance))


def _cell_width_pairs(xp, sizes, periodic_axes):
    """Broadcast preceding/current primal widths at each node."""
    lengths = []
    for axis, size in enumerate(sizes):
        plus = xp.asarray(size)
        minus = (xp.roll(plus, 1) if 'xyz'[axis] in periodic_axes else
                 xp.concatenate((plus[:1], plus[:-1])))
        shape = tuple(len(plus) if a == axis else 1 for a in range(3))
        lengths.append((minus.reshape(shape), plus.reshape(shape)))
    return tuple(lengths)
