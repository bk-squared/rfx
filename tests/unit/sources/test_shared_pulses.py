"""Sources that share a waveform store it once, and the fields are those of one stored waveform per source."""
from contextlib import nullcontext

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx import Box, Simulation
from rfx.core.drives import ScaledPulse, shared_pulse, shared_pulses

H = 1e-3


def _model(graded, kinds, count):
    profile = dict(dz_profile=np.array([1e-3] * 5 + [.5e-3] * 6 + [1e-3] * 4)) if graded else {}
    height = float(profile["dz_profile"].sum()) if graded else .014
    sim = Simulation(freq_max=10e9, domain=(.014, .014, height), dx=H, boundary="cpml", cpml_layers=4, **profile)
    sim.add_material("fill", eps_r=4., sigma=.03)
    sim.add(Box((0, 0, 0), (.014, .014, .005)), material="fill")
    for n in range(count):
        sim.add_source((.004, (2 + n) * H, .004 + (n % 3) * H), "ez", amplitude_kind=kinds[n % len(kinds)],
                       waveform=lambda t: jnp.exp(-((t - 6e-11) / 2e-11)**2))
    sim.add_probe((.010, .008, .006), "ez")
    return sim


def _store_every_source(monkeypatch):
    monkeypatch.setattr("rfx.core.drives.shared_pulses", nullcontext)


def _pulses(monkeypatch, sim, **run):
    import rfx.runners.nonuniform as graded
    import rfx.runners.uniform as uniform
    from rfx.sources.port_drive import PortSourceQueue
    assert uniform and graded
    built = []
    original = PortSourceQueue.resolve

    def resolve(self, *args, **kw):
        sources = original(self, *args, **kw)
        built[:] = sources
        return sources

    monkeypatch.setattr(PortSourceQueue, "resolve", resolve)
    sim.run(compute_s_params=False, **run)
    waves = [s.waveform if hasattr(s, "waveform") else s[4] for s in built]
    return len(waves), len({id(getattr(w, "pulse", w)) for w in waves})


@pytest.mark.parametrize("graded", [False, True])
def test_stored_waveforms_do_not_grow_with_the_sources(monkeypatch, graded):
    for count in (3, 9):
        assert _pulses(monkeypatch, _model(graded, ("current", "field"), count), n_steps=4) == (count, 1)


@pytest.mark.parametrize("run", [dict(n_steps=80), dict(until_decay=1e-2, decay_max_steps=300)],
                         ids=["steps", "decay"])
@pytest.mark.parametrize("graded", [False, True])
def test_fields_equal_those_of_one_waveform_per_source(monkeypatch, graded, run):
    def fields():
        result = _model(graded, ("current", "field"), 9).run(compute_s_params=False, **run)
        return jax.tree.map(np.asarray, (result.time_series, result.state[:6]))

    shared = fields()
    _store_every_source(monkeypatch)
    stored = fields()
    assert np.abs(stored[0]).max() > 0
    jax.tree.map(np.testing.assert_array_equal, shared, stored)


@pytest.mark.parametrize("design", ["eps", "occupancy"])
def test_gradient_equals_that_of_one_waveform_per_source(monkeypatch, design):
    """The design reaches the edges of the sources, so their coefficients or weights are traced."""
    def objective(value):
        sim = _model(False, ("current", "field"), 9)
        shape = sim._build_grid().shape
        override = (dict(eps_override=jnp.full(shape, 2.).at[6:10].set(value)) if design == "eps" else
                    dict(pec_occupancy_override=jnp.zeros(shape).at[6:10].set(value)))
        return jnp.sum(sim.forward(n_steps=60, skip_preflight=True, **override).time_series**2)

    shared = jax.value_and_grad(objective)(.3 if design == "occupancy" else 3.)
    _store_every_source(monkeypatch)
    stored = jax.value_and_grad(objective)(.3 if design == "occupancy" else 3.)
    assert float(stored[1]) != 0
    np.testing.assert_array_equal(shared, stored)


def test_a_scaled_pulse_reads_as_the_product_of_its_factors():
    samples = jnp.asarray(np.random.default_rng(3074).normal(size=32), jnp.float32)
    with shared_pulses():
        first, second = shared_pulse(samples, 1.7, .3), shared_pulse(jnp.array(samples), .9)
        assert first.pulse is second.pulse
        assert jax.jit(lambda c: c * samples if shared_pulse(samples, c) is None else 0 * samples)(2.)[0] != 0
    expected = (samples * jnp.float32(1.7)) * jnp.float32(.3)
    np.testing.assert_array_equal(np.asarray(first), expected)
    np.testing.assert_array_equal(jnp.asarray(first)[3:7], first[3:7])
    assert shared_pulse(samples) is None
    assert isinstance(jax.tree.map(lambda a: a, first), ScaledPulse)


def test_a_coax_port_stores_single_precision_samples_of_a_double_precision_pulse():
    from rfx.grid import Grid
    from rfx.sources.coaxial_port import CoaxialPort, build_coaxial_tem_plane_source_specs

    def pulse(t):
        return jnp.exp(-((jnp.asarray(t, jnp.float64) - 1.2e-10) / 4e-11)**2)

    with jax.enable_x64():
        port = CoaxialPort(position=(.004, .004, .008), face="top", pin_length=2e-3, pin_radius=.635e-3,
                           outer_radius=2.055e-3, impedance=50., excitation=pulse)
        spec = build_coaxial_tem_plane_source_specs(
            grid=Grid(10e9, (.008, .008, .016), dx=.5e-3, cpml_layers=0), port=port, n_steps=120)
        sources = [*spec.electric_sources, *spec.magnetic_sources]
        assert {s.waveform.dtype for s in sources} == {jnp.dtype("float32")}
        assert len({id(s.waveform.pulse) for s in sources}) == 2
