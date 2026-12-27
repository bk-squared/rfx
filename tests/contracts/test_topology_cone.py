"""Independent layouts through the compiled density filter."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import rfx


def test_complementary_volumes_filter_independently():
    point = jnp.zeros((3, 3, 3), dtype=jnp.float32).at[1, 1, 1].set(1.)
    pair = jnp.stack([point, 1. - point])
    values = rfx.apply_density_filter(pair, 1.25)
    assert values.shape == pair.shape
    np.testing.assert_allclose(values[:, 1, 1, 1], [5/11, 6/11], rtol=0,
                               atol=9 * np.spacing(np.float32(6/11)))


@pytest.mark.parametrize("shape", [(5, 4), (5, 4, 3), (2, 3, 5, 4, 3)])
def test_compiled_cone_and_pullback_match_spatial_distance_weights(shape):
    spatial = shape[-3:]
    sites = np.indices(spatial).reshape(len(spatial), -1).T
    distances = np.linalg.norm(sites[:, None] - sites[None, :], axis=-1)
    cone = np.maximum(0., 1. - distances / 2.5)
    weights = cone / cone.sum(axis=1, keepdims=True)
    rng = np.random.default_rng(72)
    layouts = rng.random(shape)
    seed = rng.standard_normal(shape)
    if len(shape) > 3:
        seed[0, 1] = 0.

    @jax.jit
    def filtered(x):
        return rfx.apply_density_filter(x, 2.5)

    with jax.enable_x64():
        values, pullback = jax.vjp(filtered, jnp.asarray(layouts))
        gradient, = pullback(jnp.asarray(seed))
        expected = layouts.reshape(-1, len(sites)) @ weights.T
        derivative = seed.reshape(-1, len(sites)) @ weights
        np.testing.assert_allclose(values, expected.reshape(shape), atol=5e-14, rtol=0)
        np.testing.assert_allclose(gradient, derivative.reshape(shape), atol=5e-14, rtol=0)
        if len(shape) > 3:
            np.testing.assert_array_equal(gradient[0, 1], 0.)
