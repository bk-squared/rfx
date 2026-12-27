"""A small loss beside a pole keeps its declared rate in single precision."""

import jax.numpy as jnp
import numpy as np
import pytest

from rfx import Box, GaussianPulse, Simulation
from rfx.core.yee import EPS_0
from rfx.materials.debye import DebyePole, debye_e_component, debye_e_coeffs, debye_pole_coeffs
from rfx.materials.lorentz import LorentzPole
from tests._x64_compat import enable_x64

CELL = 1e-3
BOX = (12 * CELL, 10 * CELL, 3 * CELL)
F0 = 299792458.0 / (2 * np.sqrt(3.0)) * np.hypot(1 / BOX[0], 1 / BOX[1])
DEBYE = [DebyePole(1.0, 1e-6)]
LORENTZ = [LorentzPole(3e11, 0.0, 9e22)]
POLES = {"debye": dict(debye_poles=DEBYE), "lorentz": dict(lorentz_poles=LORENTZ),
         "both": dict(debye_poles=DEBYE, lorentz_poles=LORENTZ)}


def _rate(precision, kind, tangent, steps, pole_width=BOX[0]):
    sim = Simulation(freq_max=2 * F0, domain=BOX, dx=CELL, boundary="pec", precision=precision)
    medium = dict(eps_r=2.0, sigma=2 * np.pi * F0 * EPS_0 * 3.0 * tangent)
    sim.add_material("host", **medium)
    sim.add_material("fill", **medium, **POLES[kind])
    sim.add(Box((0, 0, 0), BOX), material="host")
    sim.add(Box((0, 0, 0), (pole_width, *BOX[1:])), material="fill")
    sim.add_source((4 * CELL, 4 * CELL, CELL), "ez", waveform=GaussianPulse(f0=F0, bandwidth=0.4),
                   amplitude_kind="field")
    sim.add_probe((7 * CELL, 6 * CELL, CELL), "ez")
    series = np.asarray(sim.run(n_steps=steps, skip_preflight=True, compute_s_params=False).time_series, float)[:, 0]
    window = steps // 4
    early, late = series[1000:1000 + window], series[-window:]
    return np.log(np.linalg.norm(early) / np.linalg.norm(late)) / (steps - 1000 - window)


@pytest.mark.parametrize("kind", list(POLES))
@pytest.mark.parametrize("tangent, steps", [(1e-3, 8000), (1e-4, 40000), (1e-5, 160000)])
def test_a_cavity_with_poles_decays_at_the_declared_rate(kind, tangent, steps):
    single = _rate("float32", kind, tangent, steps)
    with enable_x64():
        double = _rate("float64", kind, tangent, steps)
    print(f"\n[{kind}, loss tangent {tangent:g}] rate per step {double:.6e}, float32 off by {single / double - 1:.2e}")
    assert abs(single / double - 1) <= 1e-3


@pytest.mark.parametrize("kind", list(POLES))
def test_a_cavity_partly_filled_with_poles_decays_at_the_declared_rate(kind):
    """The poles step on their own box; the loss acts inside and outside it."""
    single = _rate("float32", kind, 1e-5, 80000, pole_width=5 * CELL)
    with enable_x64():
        double = _rate("float64", kind, 1e-5, 80000, pole_width=5 * CELL)
    assert abs(single / double - 1) <= 1e-3


@pytest.mark.parametrize("ratio", [1e-3, 1e-5, 1e-6])
def test_a_slow_debye_pole_keeps_its_static_strength(ratio):
    """The polarization that no longer changes in a held field is ``eps0 * delta_eps * E``."""
    dt = 1e-12
    relax, beta = debye_pole_coeffs([DebyePole(3.0, dt / ratio)], dt, (1, 1, 1), [None])
    strength = 2 * np.asarray(beta[0], float) / np.asarray(relax, float) / EPS_0
    assert abs(strength.item() / 3.0 - 1) <= 1e-6


def test_the_loss_of_one_step_is_not_rounded_beside_one():
    dt, sigma = np.float32(1e-12), 1e-7
    one = jnp.ones((1, 1, 1), jnp.float32)
    relax, beta = debye_pole_coeffs([DebyePole(1e-6, 1e-9)], dt, (1, 1, 1), [None])
    coeffs = debye_e_coeffs(((2 * one,) * 3, (sigma * one,) * 3), dt, relax, beta)
    share = 2e-6 * 1e-12 / (2e-9 + 1e-12) + sigma * 1e-12 / EPS_0
    np.testing.assert_allclose(np.asarray(coeffs.loss[2], float), share / (2 + share / 2), rtol=1e-6)
    still, _ = debye_e_component(coeffs, 2, one, 0 * one, 0 * one[None])
    assert still.dtype == jnp.float32
