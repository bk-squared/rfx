"""Record extension for plain complex reflection on a deformed patch."""

import jax
import jax.numpy as jnp
import numpy as np

from tests.unit.autodiff.test_wire_port_on_traced_mesh import DX, FREQS, _board


def _reflection_gradient(steps):
    def reflection(displacement):
        result = _board(displacement).forward(
            n_steps=steps, port_s11_freqs=FREQS, skip_preflight=True)
        return result.s_params[0, 0], result

    value, gradient, result = jax.jvp(
        reflection, (jnp.float32(.25 * DX),), (jnp.float32(1),), has_aux=True)
    assert result.ringdown is None
    assert value.shape == gradient.shape == FREQS.shape
    assert np.isfinite(value).all()
    assert np.isfinite(gradient).all() and np.any(np.asarray(gradient) != 0)
    return np.asarray(gradient, np.complex128)


def test_in_record_reflection_gradient_on_a_traced_patch_edge():
    earlier = _reflection_gradient(4000)
    for steps in (6000, 9000):
        later = _reflection_gradient(steps)
        np.testing.assert_allclose(earlier, later, rtol=.01, atol=0)
        earlier = later
