"""The Debye polarization answers the field a step ends with, whatever added to it."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx import Box, Simulation
from rfx.boundaries.spec import Boundary, BoundarySpec
from rfx.materials.library import MATERIAL_LIBRARY

EVERYWHERE = Box((-1.0,) * 3, (1.0,) * 3)
EPS0 = 8.8541878128e-12
WATER = MATERIAL_LIBRARY["water_20c"]
STATIC = WATER["eps_r"] + sum(pole.delta_eps for pole in WATER["debye_poles"])


@pytest.mark.parametrize("entry", ("run", "forward"))
@pytest.mark.parametrize("mesh", ({}, {"dz_profile": np.full(6, 1e-3)}), ids=("uniform", "graded"))
def test_a_current_source_in_water_leaves_its_whole_charge(mesh, entry):
    """A current moment that has passed leaves +-(its time integral)/dx at its two ends, by Gauss's law."""
    sim = Simulation(freq_max=2.5e9, domain=(6e-3,) * 3, dx=1e-3, boundary="pec", **mesh)
    sim.add(EVERYWHERE, material="water_20c")
    sim.add_source((3e-3,) * 3, "ez", amplitude_kind="current",
                   waveform=lambda t: jnp.where(t < 1e-9, 1e-6 * jnp.sin(jnp.pi * t / 1e-9) ** 2, 0.0))
    sim.add_probe((3e-3,) * 3, "ez")
    result = getattr(sim, entry)(n_steps=656)
    state = result.state if entry == "run" else None
    if state is None:
        reference = np.asarray(sim.run(n_steps=656).time_series)
        assert np.array_equal(np.asarray(result.time_series), reference)
        return
    x, y, z = (np.asarray(getattr(state, c), float) for c in ("ex", "ey", "ez"))
    flux = (x[3, 3, 3] - x[2, 3, 3] + y[3, 3, 3] - y[3, 2, 3] + z[3, 3, 3] - z[3, 3, 2]) * 1e-6
    charge = 1e-6 * 0.5e-9 / 1e-3
    assert EPS0 * STATIC * flux / charge == pytest.approx(1.0, rel=1e-4)


def _probe(cells):
    sim = Simulation(freq_max=2.5e9, domain=(cells * 1e-3, 4e-3, 4e-3), dx=1e-3, cpml_layers=16,
                     boundary=BoundarySpec(x="cpml", y="periodic", z="periodic"))
    sim.add(EVERYWHERE, material="water_20c")
    sim.add_source((30e-3, 2e-3, 2e-3), "ez")
    sim.add_probe((45e-3, 2e-3, 2e-3), "ez")
    return np.asarray(sim.run(n_steps=2600).time_series)[:, 0], float(sim._build_realized_grid().dt)


def test_the_absorber_takes_a_wave_that_reaches_it_in_water():
    """Against the same line made longer, 16 layers return less than -50 dB, as they do in a plain dielectric."""
    (near, dt), (far, _) = _probe(60), _probe(260)
    turn = np.exp(-2j * np.pi * np.array([0.5e9, 1e9, 1.5e9, 2e9])[:, None] * np.arange(len(near)) * dt)
    assert np.max(np.abs(turn @ (near - far)) / np.abs(turn @ far)) < 10 ** (-50 / 20)


@pytest.mark.parametrize("wall", ("pec", "pmc"))
@pytest.mark.parametrize("graded", (False, True), ids=("uniform", "graded"))
def test_two_devices_give_one_devices_field_in_water(graded, wall):
    """A magnetic wall on a graded mesh takes an older step loop, which packs the poles device by device.

    The last bit of a pole coefficient depends on how it was compiled. The bar is that rounding, summed over
    the steps, of the largest field, which is at the source.
    """
    if len(jax.devices()) < 2:
        pytest.skip("needs two devices")
    mesh = {"dz_profile": np.array([1.2e-3, 1e-3, 0.8e-3, 1e-3, 1e-3, 1e-3])} if graded else {}
    sim = Simulation(freq_max=2.5e9, domain=(24e-3, 6e-3, 6e-3), dx=1e-3, cpml_layers=8,
                     boundary=BoundarySpec(x="cpml", y=Boundary(lo=wall, hi="pec"), z="pec"), **mesh)
    sim.add(EVERYWHERE, material="water_20c")
    sim.add_source((12e-3, 3e-3, 3e-3), "ez")
    for x in (12e-3, 17e-3):
        sim.add_probe((x, 3e-3, 3e-3), "ez")
    one = np.asarray(sim.run(n_steps=600).time_series, dtype=np.float64)
    two = np.asarray(sim.run(n_steps=600, devices=jax.devices()[:2]).time_series, dtype=np.float64)
    assert (np.abs(one).max(axis=0) > 0).all()
    largest = np.abs(one).max(axis=1)
    assert (np.abs(two - one).max(axis=1) <= 1.2e-7 * np.cumsum(largest)).all()
