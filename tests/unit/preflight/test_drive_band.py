"""A run names the drive that is far below its own peak at a requested frequency (bk-squared/rfx#3573)."""
import json
import warnings

import jax
import numpy as np
import pytest

from rfx import GaussianPulse, ModulatedGaussian, Simulation
from rfx.boundaries.spec import Boundary, BoundarySpec
from rfx.interop import design_to_json, simulation_from_design
from rfx.preflight.drive_band import drive_spectrum

BAND = np.linspace(1.30e9, 1.50e9, 5)
LOW = GaussianPulse(f0=1.41e9, bandwidth=0.3)
CODE = "drive_far_below_peak"


def _sim(waveform, *, port=True, **kwargs):
    sim = Simulation(freq_max=1.5e9, domain=(0.06, 0.06, 0.06), dx=6e-3, cpml_layers=4, **kwargs)
    if port:
        sim.add_port((0.03, 0.03, 0.03), "ez", impedance=50.0, waveform=waveform)
    else:
        sim.add_source((0.03, 0.03, 0.03), "ez", waveform=waveform)
    sim.add_probe((0.036, 0.03, 0.03), "ez")
    return sim


def _texts(call):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        call()
    return [str(w.message) for w in caught if "below the peak of the drive's spectrum" in str(w.message)]


@pytest.mark.parametrize("waveform, ratios", [
    (LOW, (0.7, 1.3, 3.0, 5.0)),
    (GaussianPulse(1.41e9, 0.3, cutoff=2.5), (0.7, 3.0, 5.0)),
    (ModulatedGaussian(1.41e9, 0.3), (0.35, 0.7, 1.3)),
    (ModulatedGaussian(1.4e9, 0.3, cutoff=1.5), (0.32, 0.7, 1.6)),
])
def test_level_is_the_level_of_the_pulse_the_run_plays(waveform, ratios):
    with jax.enable_x64(True):
        dt = waveform.tau / 997
        t = np.arange(int(waveform.t0 / dt) + 7 * 997) * dt
        samples = np.asarray(waveform(t), dtype=np.float64)
    peak, level = drive_spectrum(waveform)
    bins = peak * np.array([1.0, *ratios])
    sampled = np.abs(np.exp(-2j * np.pi * np.outer(bins, t)) @ samples)
    np.testing.assert_allclose(level(bins), 20 * np.log10(sampled / sampled[0]), atol=0.3)


def test_run_and_forward_name_the_weak_drive_and_the_remedy():
    run = _texts(lambda: _sim(LOW).run(n_steps=4, compute_s_params=True, s_param_freqs=BAND))
    forward = _texts(lambda: _sim(LOW).forward(n_steps=4, port_s11_freqs=BAND))
    for texts in (run, forward):
        assert len(texts) == 1
        assert "5 of 5 requested S frequencies" in texts[0] and "ModulatedGaussian(f0=1.4e+09)" in texts[0]


@pytest.mark.parametrize("waveform", [None, ModulatedGaussian(1.4e9, 0.5)])
def test_a_drive_that_covers_the_band_is_silent(waveform):
    bins = np.linspace(0.15e9, 1.5e9, 10) if waveform is None else BAND
    assert _texts(lambda: _sim(waveform).run(n_steps=4, compute_s_params=True, s_param_freqs=bins)) == []


def test_frequencies_nobody_named_are_silent():
    assert _texts(lambda: _sim(LOW).run(n_steps=4, compute_s_params=True)) == []


def test_s_frequencies_of_a_run_without_s_are_ignored():
    for unused in (BAND, object()):
        assert _texts(lambda: _sim(LOW).run(n_steps=4, compute_s_params=False, s_param_freqs=unused)) == []


def test_a_field_monitor_is_judged_on_the_strongest_drive():
    sim = _sim(LOW, port=False)
    sim.add_dft_plane_probe(axis="z", coordinate=0.036, component="ez", freqs=BAND)
    assert [issue.code for issue in sim.preflight()].count(CODE) == 1
    sim.add_source((0.03, 0.036, 0.03), "ez", waveform=ModulatedGaussian(1.4e9, 0.5))
    assert CODE not in [issue.code for issue in sim.preflight()]


def test_a_soft_source_is_not_sent_to_a_pulse_that_leaves_a_static_field():
    sim = _sim(LOW, port=False)
    sim.add_dft_plane_probe(axis="z", coordinate=0.036, component="ez", freqs=BAND)
    text, = [str(issue) for issue in sim.preflight() if issue.code == CODE]
    assert "ModulatedGaussian(f0=" not in text and "GaussianPulse with f0*bandwidth" in text and "static field" in text


def test_a_position_given_as_an_array_is_named_not_refused():
    sim = Simulation(freq_max=1.5e9, domain=(0.06, 0.06, 0.06), dx=6e-3, cpml_layers=4)
    sim.add_port(np.array([0.03, 0.03, 0.03]), "ez", impedance=50.0, waveform=LOW)
    assert len(_texts(lambda: sim.run(n_steps=4, compute_s_params=True, s_param_freqs=BAND))) == 1


@pytest.mark.parametrize("waveform, freqs, count", [
    (LOW, None, 0), (LOW, BAND, 1), (ModulatedGaussian(0.75e9, 0.2), [0.15e9], 1)])
def test_far_field_frequencies_count_only_when_named(waveform, freqs, count):
    sim = _sim(waveform, port=False)
    sim.add_ntff_box((0.012,) * 3, (0.048,) * 3, freqs=freqs)
    for model in (sim, simulation_from_design(json.loads(design_to_json(sim)))):
        assert [issue.code for issue in model.preflight()].count(CODE) == count


def test_a_silent_second_source_does_not_cover_the_band():
    sim = _sim(LOW, port=False)
    sim.add_dft_plane_probe(axis="z", coordinate=0.036, component="ez", freqs=BAND)
    sim.add_source((0.03, 0.036, 0.03), "ez", waveform=ModulatedGaussian(1.4e9, 0.5, amplitude=0.0))
    assert [issue.code for issue in sim.preflight()].count(CODE) == 1


@pytest.mark.parametrize("bandwidth, count", [(0.1, 1), (0.5, 0)])
def test_a_waveguide_port_is_judged_at_its_own_frequencies(bandwidth, count):
    sim = Simulation(freq_max=10e9, domain=(0.12, 0.04, 0.02), dx=2e-3, cpml_layers=8, boundary=BoundarySpec(
        x="cpml", y=Boundary("pec", "pec"), z=Boundary("pec", "pec")))
    sim.add_waveguide_port(0.03, direction="+x", mode=(1, 0), mode_type="TE", freqs=np.linspace(5e9, 9e9, 5),
                           f0=7e9, bandwidth=bandwidth)
    assert [issue.code for issue in sim.preflight()].count(CODE) == count


class _Fixed(GaussianPulse):
    def __init__(self):
        super().__init__(f0=1.41e9, bandwidth=0.3)

    def __call__(self, t):
        return jax.lax.cond(t < 0.0, lambda: 0.0 * t, lambda: super(_Fixed, self).__call__(t))


def test_a_pulse_class_of_the_user_runs_and_is_not_judged():
    assert _texts(lambda: _sim(_Fixed()).run(n_steps=4, compute_s_params=True, s_param_freqs=BAND)) == []


def test_frequencies_a_floquet_port_does_not_read_are_silent():
    sim = Simulation(freq_max=10e9, domain=(0.012, 0.012, 0.03), dx=1.5e-3, cpml_layers=4,
                     boundary=BoundarySpec(x="periodic", y="periodic", z="cpml"))
    with pytest.warns(UserWarning, match="not read"):
        sim.add_floquet_port(0.003, axis="z", f0=9e9, bandwidth=0.2, freqs=np.array([9e9]))
    assert CODE not in [issue.code for issue in sim.preflight()]
