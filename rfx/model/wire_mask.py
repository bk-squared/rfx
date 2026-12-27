"""Rasterize a polyline tube on explicit node coordinates."""

import numpy as np
import jax
import jax.numpy as jnp

from rfx._internal._grid_metric import round_volume_mask, surface_tie_tol
from rfx.core.jax_utils import host_value, is_tracer


def is_filament(shape):
    """A ``PolylineWire`` of radius 0: a filament whose realized edges are all of its metal."""
    from rfx.geometry.csg import PolylineWire
    return (isinstance(shape, PolylineWire) and not is_tracer(shape.radius)
            and float(shape.radius) == 0.0)


def polyline_tube_mask(points, radius, x, y, z, *, cell_sizes=None):
    """Traced coordinates carry the run dtype, with a float32 floor."""
    pts = np.array(points, dtype=np.float64)
    radius, x, y, z = (host_value(v) for v in (radius, x, y, z))
    cell_sizes = None if cell_sizes is None else [host_value(v) for v in cell_sizes]

    A = pts[:-1]
    B = pts[1:]
    D = B - A
    seg_len2 = np.sum(D ** 2, axis=1)
    valid = seg_len2 > 1e-30
    A = A[valid]
    B = B[valid]
    D = D[valid]
    seg_len2 = seg_len2[valid]

    if len(A) == 0:
        return jnp.zeros((len(x), len(y), len(z)), dtype=jnp.bool_)

    traced = any(is_tracer(c) for c in (x, y, z, *(cell_sizes or ())))
    xp = jnp if traced else np
    lines = tuple(xp.asarray(c, dtype=None if traced else np.float64).reshape(
        tuple(-1 if k == a else 1 for k in range(3))) for a, c in enumerate((x, y, z)))
    if cell_sizes is None or (not is_tracer(radius) and radius == 0):
        threshold = (radius + surface_tie_tol(float(np.max(np.abs(pts))) + radius, x, y, z)) ** 2
        local = None
    else:
        local = [xp.asarray(d).reshape(c.shape) for d, c in zip(cell_sizes, lines)]

    def segment(start, end, direction, length2):
        """The distance is measured from the nearer end of the segment, so that neither tip is rounded away."""
        ahead = [c - a for c, a in zip(lines, start)]
        behind = [c - b for c, b in zip(lines, end)]
        t = xp.clip(sum(v * d for v, d in zip(ahead, direction)) / length2, 0., 1.)
        back = xp.clip(-sum(v * d for v, d in zip(behind, direction)) / length2, 0., 1.)
        offsets = [xp.where(t <= back, v - t * d, w + back * d) for v, w, d in zip(ahead, behind, direction)]
        if local is None:
            return sum(v**2 for v in offsets) <= threshold
        return round_volume_mask(lines, local, offsets, radius)

    if not traced:
        mask_np = np.zeros((len(x), len(y), len(z)), dtype=bool)
        for a, b, d, length2 in zip(A, B, D, seg_len2):
            mask_np |= segment(a, b, d, length2)
        return jnp.asarray(mask_np)

    dtype = jnp.result_type(jnp.float32, *(line.dtype for line in lines))
    A_j = jnp.array(A, dtype=dtype)
    B_j = jnp.array(B, dtype=dtype)
    D_j = jnp.array(D, dtype=dtype)
    seg_len2_j = jnp.array(seg_len2, dtype=dtype)

    def _scan_step(mask_acc, i):
        return mask_acc | segment(A_j[i], B_j[i], D_j[i], seg_len2_j[i]), None

    init_mask = jnp.zeros((len(x), len(y), len(z)), dtype=jnp.bool_)
    mask, _ = jax.lax.scan(
        _scan_step, init_mask, jnp.arange(len(A_j)))

    return mask
