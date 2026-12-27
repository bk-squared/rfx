"""Plane identities for dielectric smoothing, before field conversion.

A float64 bound is on a line when the two differ by at most 2**-46 of the
larger of them, with the smallest cell on that axis as the floor, so a drawing
that reaches a uniform-axis line through different arithmetic still touches it.
A graded axis sums its cells, so its far lines can round beyond this band.
Float32 bounds, traced ones without x64 included, round beyond it too.

Uniform equality uses the smoother's node + dx/2, not the rasterizer's
(i + 1/2)*dx. Graded equality uses the realized node and centre lines.
Only the predicates widen traced inputs. Field arithmetic keeps its dtype.
"""
from copy import copy
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from rfx.core.jax_utils import is_tracer
from rfx.geometry._smoothing_support import wall_end
from rfx.geometry.csg import Box, Cylinder


@jax.custom_batching.custom_vmap
def _batch_hit(hit):
    """Keep the outer conditional scalar. The inner selection is per drawing."""
    return hit


@_batch_hit.def_vmap
def _batch_hit_vmap(axis_size, in_batched, hit):
    return _batch_hit(jnp.any(hit)), False


_ROUNDING = 2.0 ** -46


def _near(xp, a, b, *scales):
    """Equal, or finite and within float64 rounding of the largest operand or scale."""
    size = xp.maximum(xp.abs(a), xp.abs(b))
    for scale in scales:
        size = xp.maximum(size, xp.abs(scale))
    gap = a - b
    return (a == b) | (xp.isfinite(gap) & (xp.abs(gap) <= _ROUNDING * size))


def _coordinate(value):
    """Promote the represented value before any concrete bound arithmetic."""
    if is_tracer(value):
        return jnp.asarray(jax.lax.stop_gradient(value), dtype=jnp.float64)
    return float(value)


class Plane(NamedTuple):
    lower: Any
    upper: Any
    before: Any
    after: Any
    minus: Any
    plus: Any

    def offset(self, xp, raw, index):
        """Bound minus sample, retaining the derivative of the moving bound."""
        hit = (self.lower, self.upper)[index]
        adjacent = xp.where(self.before[index], -self.minus, self.plus) / 2
        value = xp.where(hit, 0., adjacent)
        if xp is jnp:
            value = jax.lax.stop_gradient(value) + (raw - jax.lax.stop_gradient(raw))
        return xp.where(hit | self.before[index] | self.after[index], value, raw)

    def distance(self, xp, raw, delta, half):
        """Replace cancellation at the face or its adjacent staggered sample."""
        left = delta <= 0
        near_minus = xp.where(left, self.before[0], self.before[1])
        near_plus = xp.where(left, self.after[0], self.after[1])
        adjacent = xp.where(near_minus, -self.minus, self.plus) / 2
        adjacent = xp.where(left, adjacent, -adjacent)
        value = xp.where(self.lower | self.upper, 0., adjacent)
        if xp is jnp:
            oriented = xp.where(self.lower, -delta - half, delta - half)
            tangent = xp.where(self.lower | self.upper, oriented, raw)
            value = jax.lax.stop_gradient(value) + (tangent - jax.lax.stop_gradient(tangent))
        return xp.where(self.lower | self.upper | near_minus | near_plus, value, raw)


class Contact(NamedTuple):
    planes: dict
    wall: Any = None
    active: Any = None

    def apply(self, calculate):
        """Use ordinary image arithmetic when a different traced image hit."""
        if self.active is None:
            return calculate(self)
        return jax.lax.cond(self.active, lambda: calculate(self), lambda: calculate(None))

    def masks(self):
        if self.wall is not None:
            yield self.wall
        for plane in self.planes.values():
            yield from (plane.lower, plane.upper, *plane.before, *plane.after)

    def planar_sdf(self, xp, raw, distances):
        """Use the signed coordinate itself at zero, avoiding min's half JVP."""
        for a, plane in self.planes.items():
            raw = xp.where((plane.lower | plane.upper) & (raw == 0), distances[a], raw)
        return raw


class ContactGrid:
    """Keep global staggered neighbours even in a cropped or wrapped host slab."""

    def __init__(self, grid, nodes, centres=None, widths=None, region=None):
        self.grid = grid
        self.region = region or (slice(None),) * 3
        self.cache = {}
        self.planes = {}
        if centres is None:
            centres = tuple(a + grid.dx * .5 for a in nodes[:3])
        self.lines = (nodes[:3], centres[:3])
        self.widths = widths if widths is not None else ((grid.dx, grid.dx),) * 3

    def _local(self, a, values):
        if np.ndim(values) == 0:
            return values
        shape = ((-1, 1, 1), (1, -1, 1), (1, 1, -1))[a]
        return values.reshape(-1)[self.region[a]].reshape(shape)

    def floor(self, a):
        """The smallest cell on an axis, the rounding floor near its origin."""
        widths = [jnp.asarray(w, dtype=jnp.float64) if is_tracer(w) else np.asarray(w, dtype=np.float64)
                  for w in self.widths[a]]
        xp = jnp if any(map(is_tracer, widths)) else np
        return xp.min(xp.stack([xp.min(w) for w in widths]))

    def widths_at(self, component, a):
        minus, plus = self.widths[a]
        return self._local(a, plus if component == a else minus), self._local(a, plus)

    def _line(self, a, centre, k):
        line = self.lines[int(centre)][a]
        return line + k * float(self.grid.domain[a]) if k else line

    def _plane(self, a, centre, k, low, high):
        p = self._line(a, centre, k)
        other = self._line(a, not centre, k)
        xp = jnp if is_tracer(p) or is_tracer(other) else np
        periodic = 'xyz'[a] in self.grid.periodic_axes
        step = 1 if centre else -1
        seam = self._line(a, not centre, k + step) if periodic else other
        neighbour = (xp.concatenate((other[1:], seam[:1])) if centre else
                     xp.concatenate((seam[-1:], other[:-1])))
        valid = (xp.arange(len(p)) != (len(p) - 1 if centre else 0)) | periodic
        before, after = (other, neighbour) if centre else (neighbour, other)
        floor = self.floor(a)
        hits = []
        for line in (p, before, after):
            for bound in (low, high):
                ops = jnp if is_tracer(bound) or is_tracer(floor) else xp
                hit = _near(ops, ops.asarray(line, dtype=np.float64), _coordinate(bound), floor)
                if line is neighbour:
                    hit = hit & valid
                hits.append(self._local(a, hit))
        if not any(map(is_tracer, hits)) and not any(np.any(v) for v in hits):
            return None
        minus, plus = self.widths_at(a if centre else None, a)
        return Plane(hits[0], hits[1], hits[2:4], hits[4:], minus, plus)

    def contact(self, component, shape, image):
        key = (component, id(shape), image)
        if key not in self.cache:
            self.cache[key] = self._build(component, shape, image)
        return self.cache[key]

    def evaluate(self, xp, shapes, nominal_h_max, evaluate, *, nodes=False):
        """Resolve each shape image independently, keeping known contacts in both paths.

        Form the ordinary result outside the conditional for eager remat. Under
        vmap a mapped predicate would turn the conditional into a select and
        fuse the two calculations, changing rounding even in an all-miss batch.
        """
        from rfx.geometry.outside_content import _outside_images

        if xp is np:
            return evaluate(self)
        widths = tuple(self.grid.cells(a) for a in range(3))
        h_max = nominal_h_max if any(map(is_tracer, widths)) else max(float(np.max(w)) for w in widths)
        components = (None, 0, 1, 2) if nodes else (0, 1, 2)
        fixed = set()
        pending = {}
        for shape, _ in shapes:
            if not isinstance(shape, (Box, Cylinder)):
                continue
            for image in _outside_images(self.grid, shape, h_max):
                key = (id(shape), image)
                masks = [mask for component in components
                         if (contact := self.contact(component, shape, image)) is not None
                         for mask in contact.masks()]
                if any(np.any(m) for m in masks if not is_tracer(m)):
                    fixed.add(key)
                elif masks:
                    pending[key] = jnp.any(jnp.stack([jnp.any(m) for m in masks]))
        if not pending:
            return evaluate(self if fixed else None)
        known = None
        if fixed:
            known = copy(self)
            known.cache = {k: c if k[1:] in fixed else None for k, c in self.cache.items()}
        ordinary = evaluate(known)
        if len(pending) > 1:
            for k, contact in self.cache.items():
                if contact is not None and k[1:] in pending:
                    self.cache[k] = contact._replace(active=pending[k[1:]])
        hit = jnp.any(jnp.stack(list(pending.values())))

        def corrected():
            return jax.tree.map(lambda a, b: jnp.where(hit, a, b), evaluate(self), ordinary)

        return jax.lax.cond(_batch_hit(hit), corrected, lambda: ordinary)

    @jax.enable_x64()
    def _build(self, component, shape, image):
        """Plane bounds within rounding of a line; cylinder walls exactly, before squaring."""
        planes = {}
        wall = None
        if isinstance(shape, Box):
            axes: tuple[int, ...] = (0, 1, 2)
            low, high = shape.corner_lo, shape.corner_hi
        elif isinstance(shape, Cylinder):
            axis = 'xyz'.index(shape.axis)
            axes = (axis,)
            center = tuple(map(_coordinate, shape.center))
            radius = _coordinate(shape.radius)
            low, high = Cylinder(center, radius, _coordinate(shape.height), shape.axis).bounding_box()
            if wall_end(shape) is not None:
                low, high = (tuple(end if a == axis else v for a, v in enumerate(corner)) for corner, end in
                             zip((low, high), wall_end(shape).ends(_coordinate), strict=True))
            b, c = (a for a in range(3) if a != axis)
            x, y = (self._local(a, self._line(a, component == a, image[a])) for a in (b, c))
            cx, cy = center[b], center[c]
            xp = jnp if any(map(is_tracer, (x, y, cx, cy, radius))) else np
            x, y = (xp.asarray(v, dtype=np.float64) for v in (x, y))
            wall = xp.sqrt((x - cx)**2 + (y - cy)**2) == radius
            wall = xp.where(y == cy, (x == low[b]) | (x == high[b]), wall)
            wall = xp.where(x == cx, (y == low[c]) | (y == high[c]), wall)
            if xp is np and not wall.any():
                wall = None
        else:
            return None
        for a in axes:
            key = (id(shape), a, component == a, image[a])
            if key not in self.planes:
                self.planes[key] = self._plane(a, component == a, image[a], low[a], high[a])
            plane = self.planes[key]
            if plane is not None:
                planes[a] = plane
        return Contact(planes, wall) if planes or wall is not None else None
