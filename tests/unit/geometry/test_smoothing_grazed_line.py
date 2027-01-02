"""A line that touches the side of a rod: rounding decides whether it meets the rod, and no end may jump on that."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx.geometry._smoothing_support import root
from rfx.geometry.csg import Cylinder, Sphere
from rfx.geometry.outside_content import _line_interval

REACH = 1e-3


def _ends(shape, off, dtype):
    """Both ends of ``shape`` on lines along y at the distances ``off`` from its centre, as a compiled call has them."""
    points = (jnp.zeros_like(off), jnp.full_like(off, 2e-4), off)
    normal = tuple(jnp.asarray(n, dtype) for n in (0., 1., 0.))
    return tuple(np.asarray(end) for end in _line_interval(jnp, shape, points, normal, REACH))


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("body", [lambda r: Cylinder((0., 0., 0.), r, 1., "x"), lambda r: Sphere((0., 0., 0.), r)])
def test_an_end_does_not_jump_where_the_line_touches(body, dtype):
    with jax.enable_x64(dtype is jnp.float64):
        radius, eps = jnp.asarray(7e-4, dtype), float(jnp.finfo(dtype).eps)
        off = radius * (1 + eps * jnp.arange(-2, 3, dtype=dtype))
        low, high = _ends(body(radius), off, dtype)
        assert np.ptp(low) <= 8 * np.sqrt(eps) * 7e-4 and np.ptp(high) <= 8 * np.sqrt(eps) * 7e-4
        assert np.allclose(low, -2e-4, atol=8 * np.sqrt(eps) * 7e-4, rtol=0)


def test_a_clear_hit_and_a_clear_miss_are_unchanged():
    with jax.enable_x64(True):
        off = jnp.asarray([3e-4, 6.999e-4, 7.001e-4, 9e-4])
        rod = Cylinder((0., 0., 0.), 7e-4, 1., "x")
        low, high = _ends(rod, off, jnp.float64)
        half = np.sqrt(7e-4 ** 2 - np.asarray(off[:2]) ** 2)
        assert np.allclose(low[:2], -2e-4 - half, rtol=1e-9) and np.allclose(high[:2], -2e-4 + half, rtol=1e-9)
        assert (low[2:] == REACH).all() and (high[2:] == -REACH).all()


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_the_root_stays_small_where_its_number_is_zero_up_to_rounding(dtype):
    """Also with a test that says "above zero" for a number that is not, as another copy of the calculation may."""
    class Yes:
        """Array functions with a ``where`` that always takes the first choice."""
        sqrt, maximum = staticmethod(jnp.sqrt), staticmethod(jnp.maximum)
        where = staticmethod(lambda condition, first, other: first)

    with jax.enable_x64(dtype is jnp.float64):
        tiny = jnp.asarray([0., -1e-20, 1e-20], dtype)
        assert np.abs(np.asarray(root(Yes, tiny))).max() <= 1.1e-10
        slope = jax.vmap(jax.grad(lambda v: root(jnp, v)))(jnp.asarray([0., -1e-20, 4.], dtype))
        assert np.asarray(slope).tolist() == [0., 0., .25]
