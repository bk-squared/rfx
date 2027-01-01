"""A box that fills a period has no end there, also where jit traces its ends."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx import Box, Cylinder
from rfx.geometry.smoothing import compute_smoothed_eps
from rfx.grid import Grid

H = 2.**-10


def _edges(lo_y, hi_y):
    grid = Grid(1e9, (7 * H,) * 3, dx=H, cpml_layers=0, periodic_axes="y")
    box = Box((4 * H, lo_y * H, 3.5 * H), (6.265520125834289 * H, hi_y * H, 6.6217243966230885 * H)), 4.5
    rod = Cylinder((5 * H, 4.972618082343452 * H, 2.5470679042990834 * H), 2.2873404954826473 * H, 4.624851516305298 * H, "x"), 2.
    return jnp.stack(compute_smoothed_eps(grid, [box, rod], dtype=jnp.float64))


@pytest.mark.parametrize("ends", [(0., 7.), (0., 7. * (1 - 2.**-24)), (.25, 6.5), (0., 6.75)], ids=["whole", "rounded", "inside", "one-end"])
@jax.enable_x64()
def test_traced_ends_over_a_period_give_the_plain_values(ends):
    np.testing.assert_allclose(jax.jit(_edges)(*map(jnp.float64, ends)), _edges(*ends), rtol=1e-12)
    np.testing.assert_allclose(jax.jit(lambda q: _edges(ends[0], q))(jnp.float64(ends[1])), _edges(*ends), rtol=1e-12)


@jax.enable_x64()
def test_the_slope_of_an_end_inside_the_period_is_kept():
    f, s = lambda q: _edges(.25, q).sum(), 1e-5
    np.testing.assert_allclose(jax.grad(f)(6.4), (f(6.4 + s) - f(6.4 - s)) / (2 * s), rtol=1e-6)


@jax.enable_x64()
def test_traced_bounds_that_leave_a_part_of_the_cell_open_are_still_refused():
    with pytest.raises(Exception, match="must lie inside"):
        jax.block_until_ready(jax.jit(_edges)(jnp.float64(-9.), jnp.float64(-3.)))
        jax.effects_barrier()
