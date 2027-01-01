"""Graded port columns remain connected to the same design inputs."""

import jax
import jax.numpy as jnp
import numpy as np

from tests.contracts.test_graded_lumped_s import BINS, scene


def test_passive_column_tracks_the_material_under_compilation():
    sim = scene('lumped_wire')
    shape = sim._build_nonuniform_grid().shape

    def matrix(eps):
        return sim.forward(
            port_s11_freqs=BINS, eps_override=jnp.full(shape, eps),
            checkpoint=False, skip_preflight=True, n_steps=32).s_params

    e = jnp.asarray(1.5, jnp.float32)
    expected, tangent = jax.jvp(matrix, (e,), (jnp.ones_like(e),))
    assert np.isfinite(tangent).all()
    assert np.all(np.max(np.abs(tangent), axis=(0, 2)) > 0)
    compiled = jax.jit(matrix)(e)
    mapped = jax.vmap(matrix)(jnp.stack([e, e + .1]))
    remat = jax.checkpoint(matrix)(e)
    for value in (compiled, mapped[0], remat):
        np.testing.assert_allclose(value, expected, rtol=0, atol=1e-4 * np.max(np.abs(expected)))
    np.testing.assert_allclose(mapped[1], matrix(e + .1), rtol=0, atol=1e-4 * np.max(np.abs(mapped[1])))
