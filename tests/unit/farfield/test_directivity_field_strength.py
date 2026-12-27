"""Directivity and its derivative do not depend on the strength of the source (#3718).

Closed forms. A short dipole, E = sin(theta), has D = 1.5. For E = sin(theta) (1 + a cos(theta)^2) with a < 1/2 the
maximum stays at broadside, U_max = 1 and P = 2 pi (4/3 + 8 a / 15 + 4 a^2 / 35).
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx.farfield import FarFieldResult, directivity

STRENGTHS = [1.0, 1e-10, 1e-17, 1e-18, 1e-30, 1e18]


def _read(e_theta, steps):
    theta, phi = np.linspace(0, np.pi, steps + 1), np.arange(2 * steps) * np.pi / steps
    e_theta = e_theta[:, :, None] * np.ones(phi.size, np.float32)
    return directivity(FarFieldResult(e_theta, 0 * e_theta, theta, phi, np.arange(1, e_theta.shape[0] + 1) * 1e9))


def _shape(a, steps):
    theta = np.linspace(0, np.pi, steps + 1)
    return jnp.asarray(np.sin(theta), jnp.complex64) * (1 + a * jnp.asarray(np.cos(theta) ** 2, jnp.float32))


@pytest.mark.parametrize("steps", [18, 72])
@pytest.mark.parametrize("strength", STRENGTHS)
@pytest.mark.parametrize("phase", [1, 1j])
def test_dipole_at_every_strength(strength, steps, phase):
    field = np.complex64(strength * phase) * _shape(0.0, steps)[None]
    for read in (_read, jax.jit(_read, static_argnums=1)):
        assert abs(float(read(field, steps)[0]) - 10 * np.log10(1.5)) < 1e-3


@pytest.mark.parametrize("strength", STRENGTHS)
def test_derivative_at_every_strength(strength):
    a = 0.25
    expected = -10 / np.log(10) * (8 / 15 + 8 * a / 35) / (4 / 3 + 8 * a / 15 + 4 * a**2 / 35)
    slope = jax.jit(jax.grad(lambda a: _read(np.float32(strength) * _shape(a, 72)[None], 72)[0]))(a)
    assert abs(float(slope) - expected) < 1e-3


def test_weak_and_dark_frequencies_beside_a_strong_one():
    strengths = jnp.asarray([1.0, 1e-18, 0.0], jnp.complex64)[:, None]
    for read in (_read, jax.jit(_read, static_argnums=1)):
        values = np.asarray(read(strengths * _shape(0.0, 72)[None], 72))
        assert np.abs(values[:2] - 10 * np.log10(1.5)).max() < 1e-3
        assert values[2] == -100
