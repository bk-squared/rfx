"""Prove complete replacement before choosing a grid, without allocating cells."""

from math import hypot

from rfx._traced_inputs import declared_as_pec
from rfx.core.jax_utils import is_tracer
from rfx.geometry.csg import Box, Cylinder, Sphere, declared_bounds


def _read(obj, key, default):
    return obj.get(key, default) if isinstance(obj, dict) else getattr(obj, key, default)


def _subtract(bounds, cover):
    """Disjoint half-open boxes left after removing one later box."""
    lo, hi = map(list, bounds)
    a, b = cover
    if any(a[i] >= hi[i] or b[i] <= lo[i] for i in range(3)):
        yield bounds
        return
    for i in range(3):
        if lo[i] < a[i]:
            end = hi.copy()
            end[i] = a[i]
            yield tuple(lo), tuple(end)
            lo[i] = a[i]
        if hi[i] > b[i]:
            start = lo.copy()
            start[i] = b[i]
            yield tuple(start), tuple(hi)
            hi[i] = b[i]


def _inside_round(shape, bounds, cover):
    """Bound the farthest point from a later sphere centre or cylinder axis."""
    axes = [0, 1, 2]
    lo, hi = bounds
    if type(cover) is Cylinder:
        axis = "xyz".index(cover.axis)
        start, end = cover.bounding_box()
        if lo[axis] < start[axis] or hi[axis] > end[axis]:
            return False
        axes = [i for i in axes if i != axis]
    if type(shape) is Sphere or (type(shape) is Cylinder and type(cover) is Cylinder
                                 and shape.axis == cover.axis):
        distance = hypot(*(shape.center[i] - cover.center[i] for i in axes)) + shape.radius
    else:
        distance = hypot(*(max(abs(lo[i] - cover.center[i]), abs(hi[i] - cover.center[i])) for i in axes))
    return distance <= cover.radius


def visible_geometry(geometry, materials, pec_threshold=1.e6):
    """Keep original indices. Only a later non-PEC volume writes over a body."""
    keep = []
    boxes: list = []
    round_bodies: list = []
    seen = set()
    for i, (shape, name) in reversed(list(enumerate(geometry))):
        mat = materials.get(name, {})
        metal = declared_as_pec(_read(mat, "sigma", 0.), pec_threshold, name)
        if not metal and not _read(mat, "surface_only", False):
            bounds = declared_bounds(shape)
            if bounds is not None and not any(is_tracer(x) for corner in bounds for x in corner):
                if id(shape) in seen or any(_inside_round(shape, bounds, other) for other in round_bodies):
                    continue
                lo, hi = bounds
                if all(a < b for a, b in zip(lo, hi)):
                    remaining = [bounds]
                    for cover in boxes:
                        remaining = [part for box in remaining for part in _subtract(box, cover)]
                        if not remaining:
                            break
                    if not remaining:
                        continue
                    if type(shape) is Box:
                        boxes.append(bounds)
                    elif type(shape) in (Cylinder, Sphere):
                        round_bodies.append(shape)
                seen.add(id(shape))
        keep.append((i, shape, name, metal))
    return reversed(keep)
