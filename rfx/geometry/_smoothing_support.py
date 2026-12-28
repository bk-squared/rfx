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
from rfx.geometry.csg import Box, Cylinder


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
    positive = square > 0
    widest = xp.maximum(xp.maximum(cell.widths[0], cell.widths[1]), cell.widths[2])
    length = xp.where(positive, xp.sqrt(xp.where(positive, square, 1.0)), widest)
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


def wall_end(shape):
    """The :class:`WallEnd` of a rod that :func:`end_rod_at_wall` moved, else None."""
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
    """The face that cuts most off the cell, where the nearest face of a body around the sample lies outside it.

    On unequal cells a farther face can cut the wide side while the nearest one misses the narrow side. Faces of
    different axes that cut equally much within ``tie`` share the normal, as equally near ones do.
    """
    bulk = (distance < 0) & (normal_support(xp, cell, normal).fill(xp, distance) >= 1) & ~kept
    if xp is np and not np.any(bulk):
        return distance, normal
    faces = []
    for a in range(3):
        ends = span(shape, a)
        if ends is not None:
            (below, above), width = cell.halves[a], cell.widths[a]
            down, up = points[a] - ends[0], ends[1] - points[a]
            upper = above - up >= below - down
            sign = xp.where(upper, 1., -1.)
            faces.append((xp.where(upper, up, down), xp.maximum(above - up, below - down) / width, width,
                          tuple(sign * (b == a) for b in range(3))))
    if type(shape) is Cylinder:
        offset = [0. if span(shape, a) is not None else points[a] - shape.center[a] for a in range(3)]
        square = sum(d ** 2 for d in offset)
        radial = xp.sqrt(xp.where(square > 0, square, 1.))
        outward = tuple(d / radial for d in offset)
        support = normal_support(xp, cell, outward)
        depth = shape.radius - radial
        faces.append((depth, xp.where(square > 0, (support.outer - depth) / support.length, 0.), support.length,
                      outward))
    largest = 0.
    for _, share, _, _ in faces:
        largest = xp.maximum(largest, share)
    count, reach, direction = 0, 0., (0., 0., 0.)
    for depth, share, width, outward in faces:
        tied = (share > 0) & (share >= largest - tie / width)
        count = count + tied
        reach = reach + xp.where(tied, depth, 0.)
        direction = tuple(d + xp.where(tied, n, 0.) for d, n in zip(direction, outward))
    cuts = bulk & (count > 0)
    square = sum(d ** 2 for d in direction)
    size = xp.sqrt(xp.where(cuts, square, 1.))
    distance = xp.where(cuts, -reach / xp.maximum(count, 1), distance)
    return distance, tuple(xp.where(cuts, new / size, old) for new, old in zip(direction, normal))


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
