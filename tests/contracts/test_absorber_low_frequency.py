"""The absorber works over the declared band, and preflight names what it still returns below it."""

import re

import jax.numpy as jnp
import numpy as np
import pytest

from rfx import CustomWaveform, Simulation
from rfx.boundaries.cpml import _cpml_profile, init_cpml
from rfx.boundaries.absorber_reflection import normal_reflection

C0 = 299792458.
CELL = .01


def returned_wave(freq_max, dx, freqs, *, graded=False, carrier=.8,
                  behind=800, steps=2600):
    """Field returned by one face over the incident field, from a plane wave in a long line."""
    f0 = carrier * freq_max
    near = 20

    def record(ahead):
        cells = behind + ahead
        profile = dict(dx_profile=np.full(cells, dx)) if graded else {}
        sim = Simulation(freq_max=freq_max, domain=(cells * dx, 2 * dx, 2 * dx), dx=dx,
                         boundary=dict(x="cpml", y="periodic", z="periodic"), **profile)
        length = 2.5 / f0
        wave = CustomWaveform(lambda t: jnp.where(t < length, jnp.sin(jnp.pi * t / length) ** 4
                                                  * jnp.sin(2 * jnp.pi * f0 * (t - length / 2)), 0.))
        for j in range(2):
            for k in range(2):
                sim.add_source((behind * dx, j * dx, k * dx), "ez", amplitude_kind="current", waveform=wave)
        sim.add_probe(((behind + near) * dx, 0., 0.), "ez")
        result = sim.run(n_steps=steps)
        return np.asarray(result.time_series, dtype=float)[:, 0], float(result.dt)

    (seen, dt), (alone, _) = record(2 * near), record(behind)
    t = np.arange(len(seen)) * dt
    transform = np.exp(-2j * np.pi * np.asarray(freqs)[:, None] * t)
    return np.abs(transform @ (seen - alone)) / np.abs(transform @ alone), dt


@pytest.mark.parametrize("graded", [False, True])
def test_a_low_band_model_absorbs_its_own_band(graded):
    dx = C0 / 80e6 / 20
    returned, _ = returned_wave(80e6, dx, [48e6, 64e6, 80e6], graded=graded)
    assert np.all(returned < 1e-3)


def test_the_estimate_is_the_reflection_of_a_run():
    freqs = [100e6, 150e6, 200e6]
    returned, dt = returned_wave(1e9, CELL, freqs, carrier=.15, behind=3200, steps=11000)
    expected = [normal_reflection(f, CELL, dt, 16, alpha_max=.05) for f in freqs]
    np.testing.assert_allclose(returned, expected, rtol=1e-3)


@pytest.mark.parametrize("freq_max", [1e9, 10e9])
def test_from_one_gigahertz_the_profile_is_the_shipped_one(freq_max):
    grid = Simulation(freq_max=freq_max, domain=(.3, .3, .3), dx=.01, boundary="cpml")._build_grid()
    params, _ = init_cpml(grid)
    shipped = _cpml_profile(grid.cpml_layers, grid.dt, .01, dtype=jnp.float32)
    for name in ("b", "c", "alpha"):
        np.testing.assert_array_equal(getattr(params.x_lo, name), getattr(shipped, name))


def finding(layers, freqs, freq_max=10e9, dx=1e-3):
    sim = Simulation(freq_max=freq_max, domain=(20 * dx,) * 3, dx=dx, boundary="cpml", cpml_layers=layers)
    sim.add_source((10 * dx,) * 3, "ez", amplitude_kind="current")
    sim.add_dft_plane_probe(axis="x", coordinate=15 * dx, component="ez", name="read", freqs=freqs)
    return sim.preflight().by_code("absorber_low_frequency")


def test_preflight_is_silent_where_the_absorber_works():
    assert not finding(16, None)
    assert not finding(16, np.array([.5e9, 1e9]))


@pytest.mark.parametrize("axis, component", [("x", "ey"), ("y", "ex")])
def test_the_planes_of_the_microstrip_s_matrix_are_named_by_what_they_read(axis, component):
    from rfx.api._spec import _LineModePlaneEntry
    from rfx.preflight.absorber_band import lowest_read

    sim = Simulation(freq_max=5e9, domain=(20e-3, 20e-3, 20e-3), dx=1e-3)
    sim.add_dft_plane_probe(axis=axis, coordinate=10e-3, component=component, freqs=jnp.array([1e9]), name="_internal")
    assert lowest_read(sim)[1] == "DFT plane '_internal'"
    sim._dft_planes[-1] = _LineModePlaneEntry(**vars(sim._dft_planes[-1]))
    assert lowest_read(sim) == (1e9, "microstrip S-matrix")


@pytest.mark.parametrize("layers,freq,percent", [(16, 80e6, "10 %"), (8, .5e9, "2.7 %")])
def test_preflight_names_the_reflection_and_a_depth_that_is_enough(layers, freq, percent):
    issue, = finding(layers, np.array([freq, 2e9]))
    text = str(issue)
    assert percent in text and "'read'" in text and f"with {layers} layers" in text
    enough = int(text.split("cpml_layers=")[1].split()[0])
    assert enough > layers
    assert not finding(enough, np.array([freq, 2e9]))


@pytest.mark.parametrize("layers,lo,hi,settings", [
    (16, 4, None, {"x.lo_thickness"}),
    (8, None, 1, {"cpml_layers", "x.hi_thickness"}),
    (4, 1, 4, {"cpml_layers", "x.lo_thickness", "x.hi_thickness"}),
    (1, None, None, {"cpml_layers"}),
])
def test_the_recommended_settings_fix_every_absorbing_face(layers, lo, hi, settings):
    from rfx.boundaries.spec import Boundary, BoundarySpec

    def issues(budget, left, right):
        boundary = BoundarySpec(x=Boundary("cpml", "cpml", left, right), y="periodic", z="periodic")
        sim = Simulation(freq_max=10e9, domain=(.03, .006, .006), dx=.001, boundary=boundary, cpml_layers=budget)
        sim.add_tfsf_source(f0=8e9)
        sim.add_flux_monitor(axis="x", coordinate=.012, freqs=[.5e9], name="p")
        return sim.preflight().by_code("absorber_low_frequency")

    issue, = issues(layers, lo, hi)
    values = {key: int(value) for key, value in re.findall(r"([a-z._]+)=(\d+)", str(issue))}
    assert values.keys() == settings
    assert not issues(values.get("cpml_layers", layers), values.get("x.lo_thickness", lo),
                      values.get("x.hi_thickness", hi))


def test_an_angle_override_launches_through_the_same_low_band_absorber():
    dx = C0 / 80e6 / 20
    sim = Simulation(freq_max=80e6, domain=(24 * dx, 2 * dx, 2 * dx), dx=dx, cpml_layers=8,
                     boundary=dict(x="cpml", y="periodic", z="periodic"))
    sim.add_tfsf_source(f0=60e6, bandwidth=.3, polarization="ez", angle_deg=30.)
    sim.add_probe((12 * dx, 0., 0.), "ez")
    declared = np.asarray(sim.forward(n_steps=1500, skip_preflight=True).time_series)
    override = np.asarray(sim.forward(n_steps=1500, skip_preflight=True, tfsf_angle_override=30.).time_series)
    assert np.abs(declared).max() > 0
    np.testing.assert_allclose(override, declared, rtol=0., atol=1e-5 * np.abs(declared).max())
