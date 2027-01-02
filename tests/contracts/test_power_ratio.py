"""The ratio of two flux powers of an ordinary drive has a gradient in single precision."""
import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx import power_ratio
from rfx.optimize import _run_optimizer
from rfx.optimizers import _Adam
from tests._weak_power_scene import weak_powers
from tests._x64_compat import enable_x64

EPS = 3.2


@pytest.mark.parametrize("ghz,drive", [(5.8, "port"), (77, "field")])
def test_transmission_through_a_block_has_the_slope_of_double_precision(ghz, drive):
    with enable_x64():
        double = weak_powers(ghz, drive, "float64")
        exact = float(jax.grad(lambda e: (lambda p: p[0] / p[1])(double(e)))(jnp.float64(EPS)))
    single = weak_powers(ghz, drive)
    powers, pullback = jax.vjp(single, jnp.float32(EPS))
    ratio, seeds = jax.vjp(lambda p: power_ratio(p[0], p[1]), powers)
    assert np.asarray(ratio).tobytes() == np.asarray(powers[0] / powers[1]).tobytes()
    assert float(pullback(seeds(jnp.float32(1))[0])[0]) == pytest.approx(exact, rel=1e-3, abs=0)


@pytest.mark.parametrize("ghz,drive", [(24, "field"), (77, "field"), (77, "port")])
def test_one_power_over_a_fixed_reference_has_the_slope_of_double_precision(ghz, drive):
    with enable_x64():
        value, slope = jax.value_and_grad(lambda e: weak_powers(ghz, drive, "float64")(e)[0])(jnp.float64(EPS))
        exact = float(slope / value)
    single = weak_powers(ghz, drive)
    reference = float(single(jnp.float32(EPS))[0])
    slope = jax.grad(lambda e: power_ratio(single(e)[0], reference))(jnp.float32(EPS))
    assert float(slope) == pytest.approx(exact, rel=1e-3, abs=0)


@pytest.mark.parametrize("size", [1e-36, 1e-28, 1e-15, 1.])
@pytest.mark.parametrize("wrap", [lambda f: f, jax.jit], ids=["plain", "jit"])
def test_the_slope_of_a_ratio_does_not_depend_on_the_size_of_the_powers(size, wrap):
    size = np.float32(size)

    def ratio(t):
        return power_ratio(size * (2 + t), -size * (3 + t))

    for slope in (jax.grad, jax.jacfwd):
        assert float(wrap(slope(ratio))(0.)) == pytest.approx(-1 / 9, rel=1e-6, abs=0)


def _stopped(fun):
    with pytest.warns(match="non-finite loss/gradient") as caught:
        _run_optimizer(_Adam(.1), fun, jnp.asarray([.5], jnp.float32), None, n_iters=2, jit=False)
    return str(caught[0].message)


def test_the_optimizer_names_a_small_divisor_beside_a_diverged_run():
    small = jnp.float32(1e-28)
    assert "power_ratio" in _stopped(lambda x: jnp.sum(small * x * (small * (1 + x)) ** -1))
    diverged = _stopped(lambda x: jnp.sum(x) * jnp.nan)
    assert "power_ratio" not in diverged and "almost certainly diverged" in diverged
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _, history, *_ = _run_optimizer(_Adam(.1), lambda x: jnp.sum(power_ratio(small * x, small * (1 + x))),
                                        jnp.asarray([.5], jnp.float32), None, n_iters=2, jit=False)
    assert history[1] < history[0]
