"""An objective far below one meets the fixed floors of the optimizers."""
import re
import warnings

import jax.numpy as jnp
import numpy as np
import pytest

import rfx
from rfx import DesignRegion, GaussianPulse, Simulation, TopologyDesignRegion, optimize, topology_optimize
from rfx.errors import ConfigurationWarning

WAVENUMBER = 2 * np.pi * 10e9 / 299792458.0 * 2.0
BEST_MM = np.pi / WAVENUMBER * 1e3
START_MM = 7.3
START_POWER = .5625 * np.sin(WAVENUMBER * START_MM * 1e-3) ** 2
START_POWER /= 1 + START_POWER


def _held(caught):
    return [w for w in caught if "fixed floors" in str(w.message)]


def _solve(method, power, n_iters=200, start=START_MM):
    def reflected(x):
        s = .5625 * jnp.sin(WAVENUMBER * x[0] * 1e-3) ** 2
        return power * s / (1.0 + s)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = rfx.minimize(reflected, [start], bounds=[(6.0, 11.0)], method=method, n_iters=n_iters)
    return result, _held(caught)


@pytest.mark.parametrize("method", ("adam", "projected_adam", "mma", "gcmma"))
def test_a_design_held_at_its_start_is_reported_once(method):
    result, held = _solve(method, 1e-12)
    assert abs(float(result.x[0]) - START_MM) < .001
    assert len(held) == 1 and issubclass(held[0].category, ConfigurationWarning)
    assert held[0].filename == __file__


@pytest.mark.parametrize("method, power, reported", (
    ("adam", 1e-6, False), ("adam", 1e-7, True), ("adam", 1e-8, True),
    ("projected_adam", 1e-7, False), ("projected_adam", 1e-8, True),
    ("mma", 1e-3, False), ("mma", 1e-4, True), ("mma", 1e-6, True),
))
def test_the_message_gives_the_length_of_the_step_that_was_taken(method, power, reported):
    result, held = _solve(method, power, n_iters=2)
    divided, _ = _solve(method, 1 / START_POWER, n_iters=2)
    share = abs(float(result.x_history[1, 0]) - START_MM) / abs(float(divided.x_history[1, 0]) - START_MM)
    assert len(held) == reported and reported == (share < .5)
    if reported:
        told = float(re.search(r"first step is about (\S+) of the step", str(held[0].message)).group(1))
        assert told == pytest.approx(share, rel=.051)


@pytest.mark.parametrize("power", (1e-4, 1e-5, 2e-6))
def test_gcmma_is_silent_where_its_accepted_step_is_not_shortened(power):
    result, held = _solve("gcmma", power, n_iters=60)
    free, _ = _solve("gcmma", 1.0, n_iters=2)
    step, full = (abs(float(r.x_history[1, 0]) - START_MM) for r in (result, free))
    assert .9 < step / full < 1.1 and not held
    assert abs(float(result.x[0]) - BEST_MM) < 1e-3


@pytest.mark.parametrize("method", ("adam", "projected_adam", "mma", "gcmma"))
def test_an_objective_near_one_is_silent(method):
    result, held = _solve(method, 1.0)
    assert not held
    if method != "mma":
        assert abs(float(result.x[0]) - BEST_MM) < 1e-3


@pytest.mark.parametrize("method", ("adam", "projected_adam", "mma", "gcmma"))
def test_a_start_at_the_minimum_of_an_ordinary_objective_is_silent(method):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        rfx.minimize(lambda x: .01 + (x[0] - .5) ** 2, [.5 + 1e-7], bounds=[(0., 1.)], method=method, n_iters=3)
    assert not _held(caught)


@pytest.mark.parametrize("size", (1.0, 1e-9))
@pytest.mark.parametrize("method", ("adam", "projected_adam", "mma", "gcmma"))
def test_a_design_of_many_cells_is_judged_by_all_its_slopes(method, size):
    count = 10_000
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = rfx.minimize(lambda x: size * (.1 + jnp.mean((x - .8) ** 2)), [.3] * count,
                              bounds=[(0., 1.)] * count, method=method, n_iters=5)
    moved = float(np.max(np.abs(np.asarray(result.x) - .3)))
    assert moved > .005 and not _held(caught) if size == 1 else moved < .001 and len(_held(caught)) == 1


def _box():
    sim = Simulation(freq_max=10e9, domain=(.02, .02, .02), dx=2e-3, boundary="pec")
    sim.add_material("fg", eps_r=4.0)
    sim.add_source((.004, .01, .01), "ez", waveform=GaussianPulse(f0=6e9, bandwidth=.6))
    sim.add_probe((.016, .01, .01), "ez")
    return sim


REGION = (.008, .006, .006), (.012, .014, .014)


@pytest.mark.parametrize("scale, count", ((6e-13, 0), (6e-22, 1)))
def test_topology_optimize_reports_a_small_objective(scale, count):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        topology_optimize(_box(), TopologyDesignRegion(*REGION, "air", "fg"),
                          lambda result: scale * jnp.sum(result.time_series ** 2),
                          n_iterations=2, learning_rate=.1, verbose=False)
    held = _held(caught)
    assert len(held) == count
    assert all(w.filename == __file__ and "topology_optimize" in str(w.message) for w in held)


def test_several_starts_report_a_small_objective_once():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        optimize(_box(), DesignRegion(*REGION, (1., 4.)), lambda result: 6e-22 * jnp.sum(result.time_series ** 2),
                 n_iters=1, n_starts=3, verbose=False)
    assert len(_held(caught)) == 1
