"""The excess loss of a film that carries its current along two free edges, against a calculation without a mesh.

A closed PEC box of 40 x 30 mm holds an Ez mode near 7.9 GHz. A resistive film 12 mm wide lies in it at y = 10 mm. Its
current runs along z, parallel to both edges, and leaves no charge. With J in Legendre polynomials the film obeys
R J(x) = -j w mu0 int G(x, x') J(x') dx', where G is the sine series of the box, and the mode is where the matrix of
this equation is singular.
"""
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.linalg import eigvals
from scipy.special import spherical_jn

from rfx import Box, Simulation
from rfx.core.yee import MU_0
from rfx.grid import C0
from rfx.harminv import matrix_pencil

WIDE, HIGH, LEVEL = 0.040, 0.030, 0.010
FILM = (0.014, 0.026)
T = 1e-4


def _matrix(omega, resistance, order=40, terms=6000):
    q = np.arange(1, terms + 1) * np.pi / WIDE
    half, middle = (FILM[1] - FILM[0]) / 2, (FILM[0] + FILM[1]) / 2
    kappa = np.sqrt(q**2 - (omega / C0) ** 2 + 0j)
    below, above, both = (1 - np.exp(-2 * kappa * y) for y in (LEVEL, HIGH - LEVEL, HIGH))
    n = np.arange(order)
    waves = np.array([spherical_jn(i, q * half) for i in n]) * np.exp(1j * q * middle)
    parts = 2 * half * np.imag((1j**n)[:, None] * waves)
    system = 1j * omega * MU_0 * 2 / WIDE * (parts * below * above / (2 * kappa * both)) @ parts.T
    system[n, n] += resistance * 2 * half / (2 * n + 1)
    scale = np.sqrt((2 * n + 1) / (2 * half))
    return system * scale[:, None] * scale


def calculated_mode(resistance):
    """The complex angular frequency of the mode, by successive linear problems."""
    omega = 2 * np.pi * 7.94e9 + 1e8j
    for _ in range(40):
        step = 1e-6 * abs(omega)
        slope = (_matrix(omega + step, resistance) - _matrix(omega - step, resistance)) / (2 * step)
        shifts = eigvals(_matrix(omega, resistance), slope)
        shift = shifts[np.argmin(abs(np.where(np.isfinite(shifts), shifts, np.inf)))]
        omega -= shift
        if abs(shift) < 1e-11 * abs(omega):
            return omega
    raise AssertionError("no mode")


def solved_mode(resistance, cell, frequency, decay):
    sim = Simulation(9e9, (WIDE, HIGH, cell), dx=cell, boundary="pec", mode="2d_tmz", precision="float64", snap="declared")
    sim.add_thin_conductor(Box((FILM[0], LEVEL, 0), (FILM[1], LEVEL, cell)), sigma_bulk=1 / (resistance * T), thickness=T)
    width = 0.15e-9
    sim.add_source((0.020, 0.022, 0), "ez", waveform=lambda t: (
        jnp.exp(-0.5 * ((t - 5 * width) / width) ** 2) * jnp.cos(2 * jnp.pi * frequency * (t - 5 * width))))
    sim.add_probe((0.020, 0.018, 0), "ez")
    dt = float(sim._build_grid().dt)
    record = np.asarray(sim.run(n_steps=round((2e-9 + 3 / decay) / dt), skip_preflight=True).time_series, float)[:, 0]
    every = max(1, int(1 / (12 * frequency) / dt))
    modes = matrix_pencil(record[round(2e-9 / dt)::every], dt * every, 0.9 * frequency, 1.1 * frequency)
    return max(modes, key=lambda mode: abs(mode.amplitude))


@pytest.mark.slow
def test_the_loss_is_too_high_and_a_first_refinement_raises_it():
    """At 2.4 ohm per square: 18, 21 and 17 % too much on cells of 1, 0.5 and 0.25 mm."""
    omega = calculated_mode(2.4)
    assert omega.real / (2 * np.pi) == pytest.approx(7.94005e9, rel=1e-5) and omega.imag == pytest.approx(1.6298e8, rel=1e-3)
    with jax.enable_x64():
        modes = [solved_mode(2.4, cell, omega.real / (2 * np.pi), omega.imag) for cell in (1e-3, 0.5e-3, 0.25e-3)]
    excess = [mode.decay / omega.imag - 1 for mode in modes]
    np.testing.assert_allclose(excess, [0.18, 0.21, 0.17], atol=0.015)
    assert abs(modes[2].freq / (omega.real / (2 * np.pi)) - 1) < 1.5e-3


@pytest.mark.slow
@pytest.mark.parametrize("cells_over_reach, least, most", [(2.97, 0.08, 0.11), (4, 0.11, 0.30), (40, 0.11, 0.30)])
def test_the_range_that_preflight_names(cells_over_reach, least, most):
    """The cell over R / (omega mu0) of 2.97 and 59 are its ends, 800 and 40 ohm times the cell over the wavelength."""
    cell = 0.5e-3
    resistance = cell * 2 * np.pi * 7.94e9 * MU_0 / cells_over_reach
    omega = calculated_mode(resistance)
    with jax.enable_x64():
        mode = solved_mode(resistance, cell, omega.real / (2 * np.pi), omega.imag)
    assert least < mode.decay / omega.imag - 1 < most


@pytest.mark.slow
@pytest.mark.parametrize("wide, excess", [(0.020, 0.10), (0.028, 0.02)])
def test_a_wider_film_loses_less_too_much(monkeypatch, wide, excess):
    """At 100 ohm times the cell over the wavelength, for a film 0.55 and 0.78 of a wavelength wide."""
    monkeypatch.setitem(globals(), "FILM", (0.020 - wide / 2, 0.020 + wide / 2))
    cell = 1e-3
    resistance = 100 * cell * 7.94e9 / C0
    omega = calculated_mode(resistance)
    with jax.enable_x64():
        mode = solved_mode(resistance, cell, omega.real / (2 * np.pi), omega.imag)
    assert mode.decay / omega.imag - 1 == pytest.approx(excess, abs=0.015)
