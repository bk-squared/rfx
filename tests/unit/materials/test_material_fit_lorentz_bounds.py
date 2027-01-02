"""Lorentz fits on flat-loss tables and on sampled and unsampled resonances."""

import warnings

import numpy as np
import pytest

from rfx.errors import AccuracyWarning
from rfx.material_fit import fit_lorentz
from rfx.model.pole_stability import largest_growth


def _lorentz_sum(freqs, eps_inf, poles):
    omega = 2 * np.pi * freqs
    return eps_inf + sum(
        p.kappa / (p.omega_0 ** 2 - omega ** 2 + 2j * omega * p.delta)
        for p in poles)


def _parameters(result):
    poles = sorted(result.poles, key=lambda p: (p.omega_0, 2 * p.delta))
    return np.array([result.eps_inf] + [
        value for p in poles
        for value in (p.omega_0, 2 * p.delta, p.kappa / p.omega_0 ** 2)])


@pytest.fixture(scope="module", params=[2, 3])
def fr4_fit(request):
    freqs = np.geomspace(1e9, 40e9, 100)
    results = [fit_lorentz(freqs, np.full(freqs.shape, target), request.param)
               for target in (4.4 - 0.088j, 4.4 - 1j * 4.4 * 0.02)]
    return request.param, results


def test_fr4_floor_and_span(fr4_fit):
    _, results = fr4_fit
    for result in results:
        assert result.eps_inf >= 1.0
        assert all(2 * np.pi * 1e9 * (1 - 1e-12) <= p.omega_0
                   <= 2 * np.pi * 40e9 * (1 + 1e-12) for p in result.poles)


def test_fr4_loss_tangent(fr4_fit):
    n_poles, results = fr4_fit
    inner = np.geomspace(2e9, 20e9, 10001)
    for result in results:
        fitted = _lorentz_sum(inner, result.eps_inf, result.poles)
        tan_delta = -fitted.imag / fitted.real
        error = np.max(np.abs(tan_delta / 0.02 - 1))
        assert error <= {2: 0.12, 3: 0.035}[n_poles], error


def test_fr4_growth(fr4_fit):
    _, results = fr4_fit
    budget = 3 * 299792458.0 ** 2 / 1e-3 ** 2
    dt = 0.99 / np.sqrt(budget)
    for result in results:
        growth = largest_growth(result.eps_inf, 0, result.poles, dt, 4 * dt ** 2 * budget)
        assert growth <= 1 + 1e-9, growth


def test_fr4_reproducibility(fr4_fit):
    _, results = fr4_fit
    a, b = map(_parameters, results)
    scale = np.maximum(np.abs(a), np.abs(b))
    relative = np.divide(np.abs(a - b), scale, out=np.zeros_like(scale), where=scale != 0)
    assert np.all(relative <= 0.01), relative


@pytest.mark.parametrize("resonance", [7.94e9, 8.5e9])
def test_top_of_band_resonance(resonance):
    freqs = np.linspace(1e9, 10e9, 60)
    omega = 2 * np.pi * freqs
    omega_0 = 2 * np.pi * resonance
    gamma = 2 * np.pi * 0.5e9
    measured = 1.5 + 2.0 * omega_0 ** 2 / (omega_0 ** 2 - omega ** 2 + 1j * omega * gamma)
    result = fit_lorentz(freqs, measured)
    assert abs(result.poles[0].omega_0 / omega_0 - 1) < 0.05
    fitted = _lorentz_sum(freqs, result.eps_inf, result.poles)
    expected_error = np.sqrt(np.mean(np.abs(fitted - measured) ** 2)) / np.sqrt(
        np.mean(np.abs(measured) ** 2))
    assert result.fit_error == pytest.approx(expected_error, rel=1e-12, abs=1e-15)
    assert result.fit_error < 0.05


@pytest.mark.parametrize("n_poles", [2, 3])
def test_heavy_loss_floor(n_poles):
    freqs = np.geomspace(1e9, 40e9, 100)
    with pytest.warns(AccuracyWarning, match="at the floor"):
        result = fit_lorentz(freqs, np.full(freqs.shape, 1.1 - 0.11j), n_poles)
    assert result.eps_inf >= 1.0
    budget = 3 * 299792458.0 ** 2 / 1e-3 ** 2
    dt = 0.99 / np.sqrt(budget)
    assert largest_growth(result.eps_inf, 0, result.poles, dt, 4 * dt ** 2 * budget) <= 1 + 1e-9


@pytest.mark.parametrize("freqs", [[2e9], [2e9, 2e9], [0.1, 0.5, 1.0]])
def test_no_frequency_span_refused(freqs):
    with pytest.raises(ValueError, match="frequency span"):
        fit_lorentz(freqs, np.full(len(freqs), 4.4 - 0.088j))


@pytest.mark.parametrize("f0,width", [(3e9, 0.02), (3.05e9, 0.01)])
def test_fixed_background_recovers_a_weak_resonance(f0, width):
    freqs = np.linspace(1e9, 10e9, 91)
    if f0 == 3.05e9:
        freqs = freqs[::-1]
    w0 = 2 * np.pi * f0
    w = 2 * np.pi * freqs
    measured = 2.5 + 0.1 * w0**2 / (w0**2 - w**2 + 1j * w * (width * w0))
    with warnings.catch_warnings():
        warnings.simplefilter("error", AccuracyWarning)
        result = fit_lorentz(freqs, measured, eps_inf=2.5)
    assert result.eps_inf == 2.5
    pole, = result.poles
    assert pole.kappa / pole.omega_0**2 == pytest.approx(0.1, rel=1e-6)
    assert pole.omega_0 == pytest.approx(w0, rel=1e-6)
    assert 2 * pole.delta / pole.omega_0 == pytest.approx(width, rel=1e-6)
    assert result.fit_error < 1e-6
    check = np.r_[freqs, f0]
    ratio = check / f0
    reference = 2.5 + 0.1 / (1 - ratio**2 + 1j * width * ratio)
    fitted = _lorentz_sum(check, result.eps_inf, result.poles)
    np.testing.assert_allclose(fitted.imag, reference.imag, rtol=0.01, atol=0)


def test_a_pole_at_the_strength_floor_can_still_carry_the_loss():
    freqs = np.linspace(1e9, 10e9, 91)
    ratio = freqs / 3e9
    measured = 2.5 + 1e-4 / (1 - ratio**2 + 0.02j * ratio)
    with pytest.warns(AccuracyWarning, match="delta_eps=.*floor") as caught:
        result = fit_lorentz(freqs, measured, eps_inf=2.5)
    assert len(caught) == 1
    assert "fewer poles" not in str(caught[0].message)
    fitted = _lorentz_sum(freqs, result.eps_inf, result.poles)
    np.testing.assert_allclose(fitted.imag, measured.imag, rtol=0.01, atol=0)


def test_exact_pole_beyond_the_band_warns_and_stays_bounded():
    freqs = np.linspace(1e9, 10e9, 91)
    ratio = freqs / 15e9
    measured = 2.5 + 0.3 / (1 - ratio**2 + 0.02j * ratio)
    with pytest.warns(AccuracyWarning, match="failed.*bounds"):
        result = fit_lorentz(freqs, measured, eps_inf=2.5)
    assert result.poles[0].omega_0 <= 2 * np.pi * max(freqs) * (1 + 1e-12)


@pytest.mark.parametrize("free", [False, True])
@pytest.mark.parametrize("background,span,oscillators", [
    (1.4698, (1e9, 10e9), [(0.4893, 1.9085e9, 0.2277e9), (0.2740, 2.2330e9, 0.1041e9)]),
    (1.5891, (1e9, 20e9), [(0.0634, 3.1090e9, 0.1963e9), (0.2299, 3.3454e9, 0.1463e9)]),
    (3.7809, (1e9, 20e9), [(3.1096, 5.5241e9, 0.1495e9), (0.1376, 5.9203e9, 0.8410e9), (1.1004, 16.7762e9, 0.4113e9)]),
])
def test_an_exact_table_of_several_resonances_comes_back(background, span, oscillators, free):
    freqs = np.linspace(*span, 91) if span[1] == 10e9 else np.geomspace(*span, 61)
    table = np.full(len(freqs), background, dtype=complex)
    for strength, f0, width in oscillators:
        table += strength * f0**2 / (f0**2 - freqs**2 + 1j * freqs * width)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fit = fit_lorentz(freqs, table, len(oscillators), eps_inf=None if free else background)
    assert fit.eps_inf == pytest.approx(background, rel=1e-6)
    found = sorted((pole.omega_0 / 2 / np.pi, pole.kappa / pole.omega_0**2, pole.delta / np.pi) for pole in fit.poles)
    np.testing.assert_allclose(found, [(f0, strength, width) for strength, f0, width in oscillators], rtol=1e-6)


def test_a_poor_fit_is_named():
    freqs = np.linspace(1e9, 10e9, 91)
    table = 2 + sum(f0**2 / (f0**2 - freqs**2 + 0.2e9j * freqs) for f0 in (3e9, 7e9))
    with pytest.warns(Warning, match="weighted RMS residual"):
        fit_lorentz(freqs, table, 1)
