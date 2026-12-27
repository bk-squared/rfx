"""The Kerr step returns the field that satisfies D = eps0 (eps_r + chi3 |E|^2) E.

Each case starts from a known field, forms the linear update that leads to it, and asks for the field back,
so the expected value needs no solver.
"""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx.core.yee import init_state
from rfx.stepping.kerr import apply_kerr_ade

SHAPE = (2, 2, 2)
DIRECTION = np.array([0.6, -0.48, 0.64])


def _solve(linear_field, chi3, eps_r):
    full = lambda value: jnp.full(SHAPE, value, jnp.float32)
    zero = full(0.0)
    state = init_state(SHAPE)._replace(ex=full(linear_field[0]), ey=full(linear_field[1]), ez=full(linear_field[2]))
    out = apply_kerr_ade(state, (zero, zero, zero), full(chi3), full(eps_r))
    return jnp.stack([out.ex[1, 1, 1], out.ey[1, 1, 1], out.ez[1, 1, 1]])


@pytest.mark.parametrize("eps_r", [1.0, 4.0])
@pytest.mark.parametrize("strength", [-0.25, -0.1, 1e-4, 0.1, 0.3, 0.5, 1.0, 3.0, 100.0])
def test_kerr_step_returns_the_field_of_the_constitutive_relation(strength, eps_r):
    """strength is chi3 |E|^2 / eps_r at the wanted field."""
    amplitude = 2.5e6
    wanted = amplitude * DIRECTION
    chi3 = strength * eps_r / amplitude ** 2
    got = np.asarray(_solve(wanted * (1.0 + strength), chi3, eps_r))
    np.testing.assert_allclose(got, wanted, rtol=2e-6)


@pytest.mark.parametrize("strength", [-0.2, 0.0, 0.5, 3.0])
def test_kerr_step_gradient_is_the_inverse_differential_permittivity(strength):
    """Along the field dE/dE_lin = 1 / (1 + 3 strength); at zero field it is 1."""
    amplitude = 2.0
    chi3 = strength / amplitude ** 2
    along = lambda linear: _solve((linear, 0.0, 0.0), chi3, 1.0)[0]
    slope = float(jax.grad(along)(amplitude * (1.0 + strength)))
    assert slope == pytest.approx(1.0 / (1.0 + 3.0 * strength), rel=1e-5)
    assert float(jax.grad(along)(0.0)) == pytest.approx(1.0, rel=1e-6)


def test_negative_chi3_past_its_largest_displacement_is_not_a_number():
    """At eps_r 1 and chi3 -1 the largest D/eps0 is 2 / (3 sqrt 3) = 0.385; no field gives more."""
    assert np.isfinite(np.asarray(_solve((0.38, 0.0, 0.0), -1.0, 1.0))).all()
    assert np.isnan(np.asarray(_solve((0.39, 0.0, 0.0), -1.0, 1.0))[0])
