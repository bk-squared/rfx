"""Mesh convergence of a single resonance seen by the first probe."""

from types import SimpleNamespace

import numpy as np
import pytest

from rfx import GaussianPulse, Simulation, quick_convergence


@pytest.mark.gpu
def test_band_tracks_second_mode_of_closed_box():
    a, b = 0.080, 0.050
    sim = Simulation(freq_max=6e9, domain=(a, b, 0.010), dx=0.0025, boundary="pec")
    sim.add_source((0.022, 0.025, 0.005), "ez", amplitude_kind="current",
                   waveform=GaussianPulse(f0=3.7e9, bandwidth=0.95))
    sim.add_probe((0.057, 0.025, 0.005), "ez")
    study = quick_convergence(sim, dx_factors=[0.8, 0.5, 1.0],
                              resonance_band=(4.5e9, 5.1e9), run_kwargs={"num_periods": 45})
    exact = 299_792_458.0 * np.hypot(2 / a, 1 / b) / 2
    np.testing.assert_allclose(study.metrics, exact, rtol=0.005)
    assert study.extrapolated == pytest.approx(exact, rel=1e-4)


def _study(monkeypatch, spectra, **kwargs):
    records = iter(spectra)

    def run(self, **kw):
        modes = [SimpleNamespace(freq=f) for f in next(records)]
        return SimpleNamespace(find_resonances=lambda: modes)

    monkeypatch.setattr(Simulation, "run", run)
    sim = Simulation(freq_max=7e9, domain=(0.042, 0.036, 0.018), dx=1e-3, boundary="pec")
    return quick_convergence(sim, dx_factors=[1, 3, 2][:len(spectra)], **kwargs)


def test_shifts_follow_finest_frequency_when_amplitude_order_flips(monkeypatch):
    study = _study(monkeypatch, [[3.1e9, 5.391e9], [3.101e9, 5.396e9], [5.399e9, 3.102e9]])
    np.testing.assert_allclose(study.metrics, [5.391e9, 5.396e9, 5.399e9])
    assert study.extrapolated == pytest.approx(5.4e9)
    summary = study.summary()
    assert "strongest resonance on the finest mesh" in summary
    assert "5.399e+09 Hz" in summary


@pytest.mark.parametrize("missing", [0, 1])
def test_a_mode_missing_on_one_mesh_is_not_replaced_by_its_neighbour(monkeypatch, missing):
    spectra = [[4.091e9, 4.62e9], [4.096e9, 4.63e9], [4.099e9, 4.64e9]]
    spectra[missing] = [4.61e9]
    with pytest.raises(ValueError, match=r"4\.64e\+09 Hz on the finest mesh.*4610000000"):
        _study(monkeypatch, spectra)


def test_a_mode_moved_by_one_cell_of_the_drawing_is_followed(monkeypatch):
    study = _study(monkeypatch, [[4.29e9, 4.88e9], [4.10e9, 4.63e9], [4.64e9, 4.099e9]],
                   resonance_band=(3.9e9, 4.4e9))
    np.testing.assert_allclose(study.metrics, [4.29e9, 4.10e9, 4.099e9])


def test_band_excludes_even_a_near_mode(monkeypatch):
    with pytest.raises(ValueError, match="4099000000"):
        _study(monkeypatch, [[4.091e9], [4.096e9], [4.099e9]], resonance_band=(4.09e9, 4.098e9))


def test_only_the_finest_mesh_sees_the_target(monkeypatch):
    with pytest.raises(ValueError, match="3100000000"):
        _study(monkeypatch, [[3.1e9], [3.1e9], [5.4e9, 3.1e9]])
