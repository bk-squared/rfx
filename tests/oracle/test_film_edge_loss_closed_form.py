"""The loss of a resistive disc against its closed form, and the preflight estimate of its excess.

A closed PEC box of 100 x 40 x 100 mm rings in its lowest mode, 2.12 GHz, with E along y. A disc of
4 mm radius lies at the middle, in a plane that holds E. A disc in a uniform in-plane field E0 is
polarized as c * sqrt(a^2 - r^2) with c = (8 eps0 E0 / pi) / (1 + 1.91 j x) and x = R w eps0 a, so it
loses R w^2 |c|^2 pi a^4 / 4 out of a stored energy eps0 E0^2 V / 8. That is one current shape, exact
for x = 0 and 11 % low for very large x, and it leaves out terms of (k a)^2 = 0.03.
"""

import re

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx import Cylinder, Simulation
from rfx.core.yee import EPS_0
from rfx.grid import C0
from rfx.harminv import matrix_pencil

BOX = (0.1, 0.04, 0.1)
A = 4e-3
T = 1e-5
F0 = C0 / 2 * np.hypot(1 / BOX[0], 1 / BOX[2])


def graded(length, fine, cell):
    """Equal cells about the middle, growing by at most 1.25 towards both walls."""
    count = int(np.ceil(fine / cell - 1e-9))
    left, outer, size = length / 2 - count * cell, [], cell
    while sum(outer) < left:
        size = min(1.25 * size, 2.5e-3)
        outer.append(size)
    outer = np.asarray(outer) * left / sum(outer)
    return np.concatenate([outer[::-1], np.full(2 * count, cell), outer])


def solved_excess(resistance, cells, freq_max):
    """Excess of the solved energy decay over the closed form, and the estimate."""
    cell = A / cells
    x, y, z = (graded(length, fine, cell) for length, fine in zip(BOX, (1.5 * A, 1.5 * A, 0.5 * A)))
    sim = Simulation(freq_max=freq_max, domain=BOX, dx=float(x[0]), dx_profile=x, dy_profile=y,
                     dz_profile=z, boundary="pec", snap="declared", precision="float64")
    sim.add_thin_conductor(Cylinder((0.05, 0.02, 0.05), A, 0.0),
                           sigma_bulk=1 / (resistance * T), thickness=T)
    width = 0.25e-9
    sim.add_source((0.05, 0.02, 0.025), "ey", waveform=lambda t: (
        jnp.exp(-0.5 * ((t - 5 * width) / width) ** 2) * jnp.cos(2 * jnp.pi * F0 * (t - 5 * width))))
    sim.add_probe((0.05, 0.02, 0.075), "ey")
    line, = sim.preflight(check_ntff=False).by_code("film_edge_loss")
    found = re.search(r"up to about \d+% too much at low frequency and up to about (\d+)% at 2.12 GHz", str(line))
    estimate = float(found.group(1)) / 100
    dt = float(sim._build_nonuniform_grid().dt)
    record = np.asarray(sim.run(n_steps=round(9e-9 / dt)).time_series, float)[round(3e-9 / dt):, 0]
    mode = max(matrix_pencil(record, dt, 1.5e9, 2.8e9), key=lambda m: abs(m.amplitude))
    omega = 2 * np.pi * mode.freq
    polarization = (8 * EPS_0 / np.pi) ** 2 / (1 + (1.91 * resistance * omega * EPS_0 * A) ** 2)
    lost = resistance * omega**2 * polarization * np.pi * A**4 / 4
    return 2 * mode.decay * (EPS_0 * np.prod(BOX) / 8) / lost - 1, estimate


@pytest.mark.slow
@pytest.mark.parametrize("resistance", (150.0, 1000.0))
def test_the_estimate_bounds_the_excess_of_a_disc_in_a_cavity(resistance):
    """Measured at 150 ohm per square: 59 and 43 % on two places of the mesh, printed 63 %."""
    with jax.enable_x64():
        excess, estimate = solved_excess(resistance, 6, F0)
    assert 0.4 * estimate <= excess <= 1.15 * estimate, (excess, estimate)
