import jax
import numpy as np
import pytest

import rfx
from rfx import CustomWaveform, CWSource, GaussianPulse, ModulatedGaussian, Simulation

F0, CENTRE = 3e9, (.03,) * 3
PULSE = ModulatedGaussian(f0=F0, bandwidth=.5, amplitude=2., cutoff=4.)


def _source(polarization, waveform):
    sim = Simulation(freq_max=6e9, domain=(.06,) * 3, dx=2e-3, boundary="cpml", cpml_layers=8)
    return sim.add_polarized_source(CENTRE, polarization=polarization, waveform=waveform, amplitude_kind="current")


def _drives(polarization, waveform, t):
    return {p.component: np.asarray(jax.vmap(p.waveform)(t), np.float64) for p in _source(polarization, waveform)._ports}


@pytest.mark.parametrize("polarization, weights", [
    ("rhcp", (1, -1j)), ("circular", (1, -1j)), ("lhcp", (1, 1j)), ("slant45", (1, 1)), ((1, .5 - 1j), None), ((1j, 1), None),
])
def test_each_component_is_the_callers_pulse_times_its_weight(polarization, weights):
    weights = np.array(weights or polarization, complex)
    t = np.arange(4000) * 1e-12
    drives = _drives(polarization, PULSE, t)
    kernel = np.exp(-2j * np.pi * np.outer([.8 * F0, F0, 1.2 * F0], t))
    given = kernel @ np.asarray(jax.vmap(PULSE)(t), np.float64)
    got = np.stack([kernel @ drives[c] for c in ("ex", "ey")], axis=1) / given[:, None]
    np.testing.assert_allclose(got, np.broadcast_to(weights / np.linalg.norm(weights), (3, 2)), atol=1e-4)


def test_the_default_circular_pulse_is_circular_down_to_half_its_centre():
    t = np.arange(8000) * 1e-12
    drives = _drives("rhcp", None, t)
    ex, ey = (np.exp(-2j * np.pi * np.outer([.5 * F0, F0, 1.5 * F0], t)) @ drives[c] for c in ("ex", "ey"))
    np.testing.assert_allclose(ey / ex, -1j, atol=2e-3)


def test_a_rounded_imaginary_part_is_a_real_weight():
    drives = _drives((1, np.exp(1j * np.pi)), GaussianPulse(f0=F0), np.arange(400) * 1e-12)
    np.testing.assert_array_equal(drives["ex"], -drives["ey"])


@pytest.mark.parametrize("weak", [1e-10, -8e-11, 1e-13, 8e-11j])
@pytest.mark.parametrize("strong", ["ex", "ey"])
def test_a_weight_far_below_the_other_keeps_its_share(weak, strong):
    t = np.arange(4000) * 1e-12
    drives = _drives((1, weak) if strong == "ex" else (weak, 1), PULSE, t)
    given, *legs = (np.exp(-2j * np.pi * F0 * t) @ np.asarray(x, np.float64)
                    for x in (jax.vmap(PULSE)(t), drives[strong], drives["ey" if strong == "ex" else "ex"]))
    np.testing.assert_allclose(np.array(legs) / given, [1, weak], rtol=2e-4)


def test_a_right_angle_gives_one_component():
    assert [*_drives((np.cos(np.pi / 2), np.sin(np.pi / 2)), GaussianPulse(f0=F0), np.zeros(1))] == ["ey"]


@pytest.mark.parametrize("waveform", [
    PULSE, GaussianPulse(f0=F0, bandwidth=.7, cutoff=4.), CWSource(f0=F0, ramp_steps=3),
    CustomWaveform(func=lambda t: 3e9 * t),
])
def test_real_weights_scale_the_waveform_that_was_passed(waveform):
    t = np.arange(400) * 1e-12
    drives, given = _drives((3., -4.), waveform, t), np.asarray(jax.vmap(waveform)(t), np.float64)
    np.testing.assert_allclose(drives["ex"], .6 * given, rtol=1e-5, atol=1e-7)
    np.testing.assert_allclose(drives["ey"], -.8 * given, rtol=1e-5, atol=1e-7)


@pytest.mark.parametrize("waveform", [GaussianPulse(f0=F0), CustomWaveform(func=lambda t: t)])
def test_a_waveform_without_a_carrier_is_refused_for_a_complex_weight(waveform):
    with pytest.raises(ValueError, match=f"{type(waveform).__name__} has none"):
        _source("rhcp", waveform)


def test_a_third_weight_is_refused():
    with pytest.raises(ValueError, match="two weights"):
        _source((1, 0, 1), PULSE)


@pytest.mark.parametrize("name, sense", [("rhcp", 1), ("lhcp", -1)])
def test_the_radiated_wave_is_circular_with_the_named_hand(name, sense):
    sim = _source(name, ModulatedGaussian(f0=F0, bandwidth=.35, amplitude=2., cutoff=4.))
    sim.add_ntff_box((.012,) * 3, (.048,) * 3, freqs=np.array([.8, 1., 1.2]) * F0)
    result = sim.run(n_steps=900, compute_s_params=False)
    far = rfx.compute_far_field(result.ntff_data, result.ntff_box, result.grid, np.array([0., np.pi]), np.array([0.]))
    assert np.all(rfx.axial_ratio_dB(far) < .01)
    np.testing.assert_array_equal(rfx.polarization_sense(far)[:, :, 0], [[sense, -sense]] * 3)
