"""The ring-down window adds no resonance to a closed-form record.

find_resonances and matrix_pencil_from_probe used to put modes into the band that
the record does not contain: unfiltered subsampling of long windows folded
out-of-band content in (an alias reported as a mode), and the FFT band-pass
fallback made undamped modes at k/(N*dt) on short windows. This contract pins
that the window steps (start, DC projection, truncation in time) add none. The
estimator's own limits are outside it: its rank cut is
relative, so a noise-only record still yields poles; it reports modes up to
10 % beyond the band; its anti-aliasing filter is finite.
"""

import warnings

import numpy as np
import pytest

import importlib

import rfx

_harminv_module = importlib.import_module("rfx.harminv")


_DT = 1.9e-12
_BAND = (6e9, 14e9)
_ORDINARY = ((9e9, 40, 1, 0.3), (11e9, 200, 0.05, 1.1))
_FROZEN = (
    (8999999999.999994, 706858347.0577135, 39.9999999999994,
     0.5000000000000048, 0.30000000000002713, 0.01201452003571557),
    (10999999999.999994, 172787595.94741186, 200.0000000000309,
     0.02499999999999781, 1.1000000000000993, 0.002950307155427323),
)


def _record(n, dt, modes):
    t = np.arange(n, dtype=np.float64) * dt
    return sum(amplitude * np.exp(-np.pi * freq * t / quality)
               * np.cos(2 * np.pi * freq * t + phase)
               for freq, quality, amplitude, phase in modes)


@pytest.fixture(params=["find_resonances", "matrix_pencil_from_probe"])
def extract(request):
    def call(series, dt, **kwargs):
        if request.param == "matrix_pencil_from_probe":
            return rfx.matrix_pencil_from_probe(
                series, dt, _BAND, source_decay_time=0, **kwargs,
            )
        result = rfx.Result(state=None, s_params=None, freqs=None, dt=dt,
                            time_series=series[:, None], freq_range=_BAND)
        return result.find_resonances(source_decay_time=0, **kwargs)
    return request.param, call


def _assert_modes(modes, expected, freq_rtol, q_rtol):
    assert len(modes) == len(expected)
    for mode, (freq, quality) in zip(sorted(modes, key=lambda m: m.freq), expected):
        assert mode.freq == pytest.approx(freq, rel=freq_rtol)
        assert mode.Q == pytest.approx(quality, rel=q_rtol)


def test_case1_alias_is_not_a_record_mode(extract):
    _, call = extract
    series = _record(60_000, _DT, (
        (10e9, 30, 1, 0.3), (1 / (6 * _DT) - 10.5e9, 200, 0.1, 2.0),
    ))
    _assert_modes(call(series, _DT), [(10e9, 30)], 1e-6, 1e-4)


def test_case2_short_window_has_no_in_band_mode(extract):
    _, call = extract
    dt = 1.9066e-12
    series = _record(84, dt, ((30e9, 5, 1, 0.4),))
    assert call(series, dt) == []


def test_case3_ordinary_record_is_unchanged(extract):
    """The last bits a different BLAS can move were measured earlier at 4.5e-13."""
    name, call = extract
    series = _record(8000, _DT, _ORDINARY)
    modes = call(series, _DT)
    _assert_modes(modes, [(9e9, 40), (11e9, 200)], 1e-9, 1e-6)
    if name == "find_resonances":
        np.testing.assert_allclose(np.asarray(modes, dtype=np.float64),
                                   np.asarray(_FROZEN, dtype=np.float64), rtol=1e-10, atol=0)
        probe = rfx.matrix_pencil_from_probe(series, _DT, _BAND)
        assert np.asarray(modes, dtype=np.float64).tobytes() == np.asarray(
            probe, dtype=np.float64).tobytes()


def test_case4_long_record_keeps_both_record_modes():
    series = _record(200_000, _DT, _ORDINARY)
    result = rfx.Result(state=None, s_params=None, freqs=None, dt=_DT,
                        time_series=series[:, None], freq_range=_BAND)
    _assert_modes(result.find_resonances(source_decay_time=0), [(9e9, 40), (11e9, 200)],
                  1e-6, 1e-3)


@pytest.mark.parametrize("n,quality,phase", [(90, 10_000, .87), (208, 50_000, 1.035)])
def test_fractional_cycles_keep_positive_decay(n, quality, phase):
    dt, freq, band = 5e-12, 5e9, (3e9, 7e9)
    series = _record(n, dt, [(freq, quality, 1., phase)])
    result = rfx.Result(state=None, s_params=None, freqs=None, dt=dt,
                        time_series=series[:, None], freq_range=band)
    for modes in (result.find_resonances(source_decay_time=0),
                  rfx.matrix_pencil_from_probe(series, dt, band),
                  rfx.matrix_pencil(series, dt, *band)):
        _assert_modes(modes, [(freq, quality)], 1e-9, 1e-6)
        assert modes[0].decay == pytest.approx(np.pi * freq / quality, rel=1e-6)


@pytest.mark.parametrize("n,offset,decimate,fraction", [
    (90, 0., False, .33), (90, 4., False, .33), (512, 4. + 2j, "auto", .5),
])
def test_two_poles_fit_a_real_cosine_even_with_an_offset(n, offset, decimate, fraction):
    dt, freq, quality, phase = 5e-12, 5e9, 200., 1.6
    ring = offset + _record(n, dt, [(freq, quality, 1., phase)])
    record = np.r_[np.full(12, 100.), ring]
    modes = rfx.matrix_pencil_from_probe(record, dt, (3e9, 7e9),
                                         source_decay_time=11.5 * dt,
                                         max_modes=2, decimate=decimate,
                                         pencil_parameter=fraction)
    _assert_modes(modes, [(freq, quality)], 1e-9, 1e-6)
    assert modes[0].decay == pytest.approx(np.pi * freq / quality, rel=1e-6)
    assert modes[0].amplitude == pytest.approx(.5, rel=1e-9)
    assert modes[0].phase == pytest.approx(phase, abs=1e-9)


def test_probe_offset_alone_is_empty_and_true_growth_stays_negative():
    dt, freq, band = 5e-12, 5e9, (3e9, 7e9)
    assert rfx.matrix_pencil_from_probe(np.full(512, 3.25), dt, band, max_modes=2) == []
    series = 3.25 + _record(90, dt, [(freq, -200., 1., 1.6)])
    mode, = rfx.matrix_pencil_from_probe(series, dt, band, max_modes=2)
    assert mode.decay == pytest.approx(-np.pi * freq / 200., rel=1e-6)


@pytest.mark.parametrize("cells", [28, 32, 36])
def test_fixed_drive_lossy_slab_recovers_the_yee_decay(cells):
    """Step the fundamental sine mode of a 20 mm PEC slab in normalized E and H."""
    dt = 1e-12
    f = 299_792_458. / (2 * .020 * np.sqrt(2.25))
    g = np.pi * f * dt / 20_000
    curl = 4 * f * dt * cells * np.sin(np.pi / (2 * cells))
    drive = np.zeros(850)
    n = np.arange(400)
    drive[:400] = .01 * np.sin(np.pi * n / 400)**2 * np.cos(2 * np.pi * f * dt * n + .80805)
    e = h = 0.
    samples = np.empty_like(drive)
    for i, kick in enumerate(drive):
        h += curl * e
        e = ((1 - g) * e - curl * h) / (1 + g) + kick
        samples[i] = e
    result = rfx.Result(state=None, s_params=None, freqs=None, dt=dt,
                        time_series=samples[:, None], freq_range=(3e9, 7e9))
    mode, = result.find_resonances(source_decay_time=399.5 * dt)
    assert mode.decay == pytest.approx(np.arctanh(g) / dt, rel=1e-6)


@pytest.mark.parametrize("entry, n, options", [
    ("find_resonances", 200_000, {}), ("find_resonances", 60_000, {}),
    ("matrix_pencil_from_probe", 200_000, {}), ("matrix_pencil_from_probe", 60_000, {}),
    ("matrix_pencil_from_probe", 200_000, {"decimate": False}),
])
def test_truncation_keeps_the_longest_early_window(monkeypatch, entry, n, options):
    """The pencil gets the first n_keep samples, n_keep the largest kept-<=10,000 length."""
    series = _record(n, _DT, _ORDINARY)
    received = []
    monkeypatch.setattr(_harminv_module, "_matrix_pencil",
                        lambda signal, *args, **kwargs: received.append(signal) or [])
    if entry == "find_resonances":
        rfx.Result(state=None, s_params=None, freqs=None, dt=_DT, time_series=series[:, None],
                   freq_range=_BAND).find_resonances(source_decay_time=0)
    else:
        rfx.matrix_pencil_from_probe(series, _DT, _BAND, source_decay_time=0, **options)
    plan = dict(decimate=options.get("decimate", "auto"), pencil_parameter=0.33, max_modes=50)
    n_keep = n
    while _harminv_module._decimation_plan(n_keep, _DT, _BAND[1], **plan)[1] > 10_000:
        n_keep -= 1
    (signal,) = received
    expected = series[:n_keep]
    assert signal.tobytes() == expected.tobytes()


def test_case5_zero_window_is_empty_and_removed_options_warn(extract):
    name, call = extract
    series = np.zeros(84, dtype=np.float64)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert call(series, _DT) == []
        if name == "find_resonances":
            assert call(series, _DT, bandpass=False) == []
    assert not caught
    options = {"bandpass": True} if name == "find_resonances" else {"max_samples": 10}
    with pytest.warns(DeprecationWarning) as caught:
        assert call(series, _DT, **options) == []
    assert len(caught) == 1
    assert caught[0].filename == __file__
