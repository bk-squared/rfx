"""A run names the drive that is far below its own peak at a requested frequency (bk-squared/rfx#3573)."""
import warnings

import numpy as np
import pytest

from rfx import GaussianPulse, ModulatedGaussian, Simulation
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


@pytest.mark.parametrize("waveform", [LOW, GaussianPulse(1e9, 1.2), ModulatedGaussian(1.41e9, 0.3)])
def test_level_is_the_level_of_the_sampled_pulse(waveform):
    dt = waveform.tau / 200
    t = np.arange(int((2 * waveform.t0) / dt)) * dt
    samples = np.array(waveform(t), dtype=np.float64)
    peak, level = drive_spectrum(waveform)
    bins = peak * np.array([0.7, 1.0, 1.3])
    sampled = np.abs(np.exp(-2j * np.pi * np.outer(bins, t)) @ samples)
    np.testing.assert_allclose(level(bins), 20 * np.log10(sampled / sampled[1]), atol=0.05)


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
