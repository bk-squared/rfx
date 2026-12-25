"""Widths of the dual strips carried by a sheet's tangential E edges."""

import jax
import jax.numpy as jnp
import numpy as np

from rfx._internal._grid_metric import node_tie_tol
from rfx.core.jax_utils import is_tracer
from rfx.geometry.coverage import sheet_edge_coverage
from rfx.geometry.csg import Box


def _rectangular_faces(shape, normal, lo, hi):
    """A bounding rectangle must carry edges, not just touch the outline at points."""
    if isinstance(shape, Box):
        return True
    with jax.ensure_compile_time_eval():
        corners = tuple(np.array(pair, dtype=float) for pair in zip(lo, hi))
        coverage = sheet_edge_coverage(
            shape, None, normal_axis=normal, plane=.5 * (lo[normal] + hi[normal]),
            coords=corners, cell_sizes=None)
        return bool(coverage.faces4[0, 0])


def _axis_weights(nodes, cells, occupied, lo, hi, period, rectangle):
    """Measure outwards from each extreme covered node to its own drawn face.

    At the low rim the right half-cell is inside, at the high rim the left
    one is inside. When both rims land on one row only the two gaps remain.
    Periodic distances run into the strip from each face, including across
    the seam. Rows continuing through a whole period stay full. A wall row
    owns only its half inside the domain, and has no rim on the wall's side.
    """
    xp = jnp if any(is_tracer(v) for v in (nodes, cells, occupied, lo, hi)) else np
    x, right = xp.asarray(nodes), xp.asarray(cells)
    left = xp.roll(right, 1)
    active = xp.asarray(occupied)
    if period is None:
        indices = xp.arange(x.size)
        free_lo, free_hi = indices > 0, indices < x.size - 1
        left, right = xp.where(free_lo, left, 0.), xp.where(free_hi, right, 0.)
    else:
        free_lo = free_hi = hi - lo < period - node_tie_tol(period, xp.min(right), x.dtype)
    dual = .5 * (left + right)

    def rim(face, distance, free):
        shorter = xp.minimum(left, right)
        tol = node_tie_tol(face, xp.where(shorter > 0, shorter, xp.maximum(left, right)), x.dtype)
        if period is not None:
            distance = distance % period
            distance = xp.where(distance >= period - tol, 0., distance)
        gap = xp.where(xp.abs(distance) <= tol, 0., distance)
        nearest = xp.min(xp.where(active, gap, xp.inf))
        return active & free & (gap == nearest), xp.maximum(gap, 0.)

    low, d_lo = rim(lo, x - lo, free_lo)
    high, d_hi = rim(hi, hi - x, free_hi)
    if not rectangle:
        aligned = free_lo & free_hi & ((low & (d_lo == 0)) | (high & (d_hi == 0)))
        return xp.where(aligned, .5, 1.), None
    width = xp.where(low, d_lo, .5 * left) + xp.where(high, d_hi, .5 * right)
    return xp.where(low | high, width / dual, 1.), (low, high)


def sheet_row_weights(shape, normal, coords, sizes, mask, grid):
    """Return one dimensionless width vector per transverse axis and its two rims."""
    from rfx.materials.thin_conductor import sheet_bounds

    lo, hi = sheet_bounds(shape)
    rectangle = _rectangular_faces(shape, normal, lo, hi)
    weights, rims = [None] * 3, [None] * 3
    for t, nodes in enumerate(coords[:3]):
        if t == normal or len(nodes) < 2 or hi[t] == lo[t]:
            continue
        period = float(grid.domain[t]) if 'xyz'[t] in getattr(grid, 'periodic_axes', '') else None
        occupied = mask.any(axis=tuple(i for i in range(3) if i != t))
        weights[t], rims[t] = _axis_weights(
            nodes, sizes[t], occupied, lo[t], hi[t], period, rectangle)
    return tuple(weights), tuple(rims)
