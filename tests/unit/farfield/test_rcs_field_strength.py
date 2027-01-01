"""`compute_rcs_jax` and its derivatives do not depend on the strength of the plane wave (#3718).

Closed form. A surface current H = t E_inc / eta0 on one face cell of area d**2 radiates k d**2 t E_inc / (4 pi) along
the face normal, so the area it stands for is 4 pi (k d**2 t / (4 pi))**2, whatever E_inc is.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx.grid import C0, Grid
from rfx.measurement.farfield import NTFFBox, init_ntff_data
from rfx.rcs import compute_rcs_jax

ETA0, CELL = 376.730313668, 2e-3
FREQS = np.array([3e9, 4e9, 5e9])
EXACT = 4 * np.pi * (2 * np.pi * FREQS / C0 * CELL**2 / (4 * np.pi)) ** 2


def _area(t, incident):
    grid = Grid(5e9, (0.056,) * 3, dx=CELL, cpml_layers=0)
    box = NTFFBox(9, 17, 10, 18, 11, 19, jnp.asarray(FREQS))
    blank = init_ntff_data(box)
    record = blank._replace(x_hi=blank.x_hi.at[:, 4, 3, 3].set(-t * incident / ETA0))
    return compute_rcs_jax(record, box, grid, np.array([np.pi / 2]), np.array([np.pi]), incident)[:, 0, 0]


@pytest.mark.parametrize("strength", [1.0, 1e-10, 1e-14, 1e-18, 1e-22, 1e18])
@pytest.mark.parametrize("compiled_in", [True, False])
def test_area_and_both_derivatives_at_every_strength(strength, compiled_in):
    incident = jnp.asarray(np.array([1.0, 0.6 - 0.8j, 1j]) * strength, jnp.complex64)

    def read(t, wave):
        area, forward = jax.jvp(lambda t: _area(t, wave), (t,), (1.0,))
        return area, forward, jax.jacrev(lambda t: _area(t, wave))(t)

    area, forward, reverse = jax.jit(lambda t: read(t, incident))(1.0) if compiled_in else jax.jit(read)(1.0, incident)
    np.testing.assert_allclose(area, EXACT, rtol=1e-5)
    np.testing.assert_allclose(forward, 2 * EXACT, rtol=1e-5)
    np.testing.assert_allclose(reverse, 2 * EXACT, rtol=1e-5)


def test_weak_and_dark_frequencies_beside_a_strong_one():
    incident = jnp.asarray([1.0, 1e-20, 0.0], jnp.complex64)
    for read in (_area, jax.jit(_area)):
        np.testing.assert_allclose(read(1.0, incident), EXACT * [1, 1, 0], rtol=1e-5)
        np.testing.assert_array_equal(read(0.0, incident), 0)
