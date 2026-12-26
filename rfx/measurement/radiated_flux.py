"""Shared radiated-flux envelope for the uniform and graded decay loops."""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np


def flux_box_bounds(grid, box):
    """Resolve closed normal planes and half-open tangential cell windows."""
    from rfx._internal._axis_frame import AxisExtent
    from rfx._internal._periodic import interval_indices
    lo, hi = interval_indices(grid, *box)
    return tuple(v for a in range(3) for v in AxisExtent.of(grid, a).cells(lo[a], hi[a]))


def make_radiated_power(grid, box):
    """Bind the stop reader once, with a single common scale for the entire box.

    Each co-located sample represents its half-open primal rectangle. In 2-D
    the four side integrals measure flux per unit length along invariant z.
    """
    bounds = flux_box_bounds(grid, box)
    two_d = bool(getattr(grid, "is_2d", False))
    axes = "xy" if two_d else "xyz"
    widths = tuple(grid.cells(axis)[lo:hi]
                   for axis, lo, hi in zip(axes, bounds[::2], bounds[1::2]))
    scale = max((float(w.max()) for w in widths if w.size), default=1.0)
    weights = None
    if any(np.any(w != scale) for w in widths):
        x, y = widths[0] / scale, widths[1] / scale
        areas: tuple[np.ndarray, ...]
        if two_d:
            areas = (y[:, None], x[:, None])
        else:
            z = widths[2] / scale
            areas = (np.outer(y, z), np.outer(x, z), np.outer(x, y))
        weights = tuple(jnp.asarray(area) for area in areas)
    return partial(radiated_power, bounds=bounds, shape=grid.shape,
                   weights=weights, two_d=two_d)


def radiated_power(state, bounds, shape, *, weights=None, two_d=False) -> jax.Array:
    """Signed co-located flux in common units for the decay ratio.

    Use unit weights only for equal measures. The Yee half-cell sample
    offsets are neglected as in the original stop criterion.
    """
    ex, ey, ez = state.ex, state.ey, state.ez
    hx, hy, hz = state.hx, state.hy, state.hz
    il, ih, jl, jh, kl, kh = bounds
    jj, kk = slice(jl, jh), slice(kl, kh)
    ii = slice(il, ih)
    il, ih = il % shape[0], ih % shape[0]
    jl, jh = jl % shape[1], jh % shape[1]
    kl, kh = kl % shape[2], kh % shape[2]

    dtype = jnp.result_type(ex, ey, ez, hx, hy, hz, jnp.float32)

    def face(axis, key, a, b, c, d):
        u, v, w, t = (jnp.asarray(field[key], dtype=dtype) for field in (a, b, c, d))
        flux = u * v - w * t
        if weights is not None:
            flux = flux * weights[axis].astype(dtype)
        return jnp.sum(flux)

    p = face(0, (ih, jj, kk), ey, hz, ez, hy)
    p -= face(0, (il, jj, kk), ey, hz, ez, hy)
    p += face(1, (ii, jh, kk), ez, hx, ex, hz)
    p -= face(1, (ii, jl, kk), ez, hx, ex, hz)
    if not two_d:
        p += face(2, (ii, jj, kh), ex, hy, ey, hx)
        p -= face(2, (ii, jj, kl), ex, hy, ey, hx)
    return p


def make_power_ahead(power, side_step, interval, max_steps):
    """``largest(carry, count)``: the largest |power| over the next ``interval`` steps, read at every step.

    The power of a ringing mode passes zero twice per period. Readings that lie a whole number of half periods
    apart can all fall there, so the stop asks this before it ends a run. The steps are the loop's own
    program on a copy of ``carry``; ``side_step`` is that of ``make_decay_stop``. At the step cap it is 0.
    """
    program, xs_of, extra = side_step

    @jax.jit
    def scan(carry, xs, extra):
        def body(c, x):
            c = program(c, jax.tree_util.tree_map(lambda v: v[None], x), extra)
            return c, jnp.abs(power(c["fdtd"]))
        return jnp.max(jax.lax.scan(body, carry, xs)[1])

    def largest(carry, count):
        rows = [xs_of(n) for n in range(count, min(count + interval, max_steps))]
        if not rows:
            return 0.0
        xs = jax.tree_util.tree_map(lambda *v: jnp.concatenate(v), *rows)
        return float(scan(carry, xs, extra))

    return largest
