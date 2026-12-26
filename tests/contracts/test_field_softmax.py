"""Peak leakage across selected frequencies and planes."""

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx.observables import field_softmax
from rfx.optimize import _adam_multistart


def _leakage(amplitude):
    bins = jnp.stack((amplitude, 1j * amplitude))[:, None, None]
    return field_softmax("read", beta=10.0)(SimpleNamespace(dft_planes={"read": bins}))


def _opposing_bins(q, beta, amplitude=1.0):
    powers = jnp.stack((1 + q, 1 - 0.1 / beta - 1.11 * q))
    bins = amplitude * jnp.sqrt(powers)[:, None, None]
    cost = field_softmax("read") if beta == 1 else field_softmax("read", beta=beta)
    return cost(SimpleNamespace(dft_planes={"read": bins}))


@pytest.mark.parametrize("beta", [1, 5, 10, 20, 50])
def test_softmax_gradient_tracks_score_when_peak_rises_and_mean_falls(beta):
    def score(q):
        return _opposing_bins(q, beta)

    with jax.enable_x64():
        q = jnp.asarray(0.0, dtype=jnp.float64)
        slope = jax.grad(score)(q)
        assert slope > 0
        for h in (1e-5, 5e-6):
            difference = (score(q + h) - score(q - h)) / (2 * h)
            np.testing.assert_allclose(slope, difference, rtol=1e-5, atol=0)


def test_softmax_tiny_moving_peak_retains_both_derivatives_in_float32():
    def score(q):
        return _opposing_bins(q, 10, amplitude=1e-11)

    def slopes(q):
        _, tangent = jax.jvp(score, (q,), (jnp.ones_like(q),))
        return tangent, jax.grad(score)(q)

    weights = np.array([1.0, np.exp(-0.1)])
    weights /= weights.sum()
    entropy = -np.dot(weights, np.log(weights))
    expected = 1e-22 * (weights[0] - 1.11 * weights[1] + entropy / 10)
    with jax.enable_x64(False):
        actual = jax.jit(slopes)(jnp.asarray(0.0, dtype=jnp.float32))
        np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=0)


@pytest.mark.parametrize("x64", [False, True])
def test_dark_plane_has_zero_value_and_gradient_beside_resolved_leaks(x64):
    def evaluate(a):
        value, tangent = jax.jvp(_leakage, (a,), (jnp.ones_like(a),))
        return value, tangent, jax.grad(_leakage)(a)

    with jax.enable_x64(x64):
        amplitudes = jnp.array([0.0, 2.0**-46, 1.0])
        expected = np.asarray(amplitudes, dtype=float)
        rtol = 1e-12 if x64 else 1e-6
        for run in (jax.vmap(evaluate), jax.jit(jax.vmap(evaluate))):
            values, tangents, gradients = run(amplitudes)
            np.testing.assert_allclose(
                values, expected**2 * (1 + np.log(2) / 10), rtol=rtol, atol=0,
            )
            for slopes in (tangents, gradients):
                np.testing.assert_allclose(
                    slopes, 2 * expected * (1 + np.log(2) / 10), rtol=rtol, atol=0,
                )


def test_dark_plane_cannot_hide_a_leak_or_invalid_sample_on_another_plane():
    objective = field_softmax(["dark", "other"], beta=10.0)

    def cost(a):
        planes = {"dark": jnp.zeros((2, 1, 1)), "other": a.reshape(1, 1, 1)}
        return objective(SimpleNamespace(dft_planes=planes))

    values = jax.jit(jax.vmap(cost))(jnp.array([1.0, jnp.nan]))
    expected = np.asarray(np.logaddexp(np.log(2), 10) / 10, dtype=values.dtype)
    np.testing.assert_array_max_ulp(np.asarray(values[0]), expected, maxulp=9)
    assert np.isnan(values[1])


@pytest.mark.parametrize("drive", [1e-14, 1.0])
def test_best_iterate_prefers_balanced_second_start_at_either_drive_scale(drive):
    def cost(gain):
        return _leakage(drive * (1 - gain[0]))

    gain, history, histories, winner = _adam_multistart(
        cost, [jnp.array([0.0]), jnp.array([1.0])],
        n_iters=1, lr=0.01, best_iterate=True,
    )
    assert histories[0][0] > 0
    assert winner == 1
    assert history == [0.0]
    np.testing.assert_array_equal(gain, [1.0])
