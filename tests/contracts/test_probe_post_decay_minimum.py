"""Probe selectors require 20 samples at or after the requested decay time."""

from types import SimpleNamespace

import numpy as np
import pytest

import rfx
from rfx import _declarations
from rfx.convergence import quick_convergence


_module = rfx.harminv
_DT = 0.125
_BAND = (1.0, 3.0)
_RECORD = np.array([
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9,
    10, 11, 12, 13, 14, 15, 16, 17, 18, 19,
    20, 21, 22, 23, 24, 25, 26, 27, 28, 29,
    30, 31, 32, 33, 34, 35, 36, 37, 38, 39,
], dtype=np.float64)
_SUFFIX_19 = np.array([
    19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29,
    30, 31, 32, 33, 34, 35, 36, 37, 38, 39,
], dtype=np.float64)
_SUFFIX_20 = np.array([
    20, 21, 22, 23, 24, 25, 26, 27, 28, 29,
    30, 31, 32, 33, 34, 35, 36, 37, 38, 39,
], dtype=np.float64)
_TWENTY = np.array([
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9,
    10, 11, 12, 13, 14, 15, 16, 17, 18, 19,
], dtype=np.float64)


def _result(series, band=_BAND):
    return rfx.Result(state=None, time_series=series[:, None], s_params=None,
                      freqs=None, dt=_DT, freq_range=band)


def _extract(entry, series, decay):
    if entry == "result":
        return _result(series).find_resonances(source_decay_time=decay)
    if entry == "alias":
        with pytest.warns(DeprecationWarning, match="matrix_pencil_from_probe"):
            return _module.harminv_from_probe(
                series, _DT, _BAND, source_decay_time=decay,
            )
    return rfx.matrix_pencil_from_probe(
        series, _DT, _BAND, source_decay_time=decay,
    )


def _diagnostic(n_post, n):
    """Literal contract text shared by the independently enumerated cases."""
    return (
        f"matrix_pencil_from_probe: n_post={n_post} post-decay samples; "
        f"required 20 (N={n}, dt=0.125). "
        "Use a longer record or an earlier source_decay_time."
    )


@pytest.mark.parametrize("entry", ["probe", "alias", "result"])
@pytest.mark.parametrize("requested_start, decay, n_post, suffix", [
    (19, 2.375, 21, _SUFFIX_19),
    (20, 2.5, 20, _SUFFIX_20),
])
def test_exact_post_decay_suffix_reaches_estimator(
    monkeypatch, entry, requested_start, decay, n_post, suffix,
):
    assert decay / _DT == requested_start
    received = []
    sentinel = object()

    def estimator(signal, dt, f_min, f_max, **kwargs):
        received.append(signal)
        assert (dt, f_min, f_max) == (_DT, *_BAND)
        return sentinel

    monkeypatch.setattr(_module, "_matrix_pencil", estimator)
    assert _extract(entry, _RECORD, decay) is sentinel
    assert len(received) == 1
    assert len(received[0]) == n_post
    assert received[0].tobytes() == suffix.tobytes()


@pytest.mark.parametrize("requested_periods, decay, n_post", [
    (21, 2.625, 19),
    (40, 5.0, 0),
    (41, 5.125, -1),
    (20.5, 2.5625, 19),
])
def test_insufficient_suffix_refuses_identically_before_preprocessing(
    monkeypatch, requested_periods, decay, n_post,
):
    assert decay / _DT == requested_periods
    reached = []

    def forbidden(*args, **kwargs):
        reached.append(True)
        pytest.fail("insufficient suffix reached preprocessing or estimator")

    monkeypatch.setattr(_module, "_matrix_pencil", forbidden)
    monkeypatch.setattr(_module, "_decimation_plan", forbidden)
    monkeypatch.setattr(_module.np, "mean", forbidden)
    messages = []
    for entry in ("probe", "alias", "result"):
        with pytest.raises(ValueError) as caught:
            _extract(entry, _RECORD, decay)
        assert type(caught.value) is ValueError
        messages.append(str(caught.value))
    assert messages == [_diagnostic(n_post, 40)] * 3
    assert reached == []


@pytest.mark.parametrize("entry", ["probe", "alias", "result"])
def test_zero_decay_accepts_exactly_twenty_samples(monkeypatch, entry):
    received = []
    monkeypatch.setattr(_module, "_matrix_pencil",
                        lambda signal, *args, **kwargs: received.append(signal) or [])
    assert _extract(entry, _TWENTY, 0.0) == []
    assert len(received) == 1
    assert received[0].tobytes() == _TWENTY.tobytes()


@pytest.mark.parametrize("entry", ["probe", "alias", "result"])
@pytest.mark.parametrize("series, n_post", [
    (np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9,
               10, 11, 12, 13, 14, 15, 16, 17, 18], dtype=np.float64), 19),
    (np.array([], dtype=np.float64), 0),
])
def test_zero_decay_short_record_refuses(monkeypatch, entry, series, n_post):
    received = []
    monkeypatch.setattr(_module, "_matrix_pencil",
                        lambda *args, **kwargs: received.append(args) or [])
    with pytest.raises(ValueError) as caught:
        _extract(entry, series, 0.0)
    assert type(caught.value) is ValueError
    assert str(caught.value) == _diagnostic(n_post, n_post)
    assert received == []


@pytest.mark.parametrize("entry", ["probe", "alias", "result"])
def test_negative_finite_decay_is_invalid(monkeypatch, entry):
    received = []
    monkeypatch.setattr(_module, "_matrix_pencil",
                        lambda *args, **kwargs: received.append(args) or [])
    with pytest.raises(ValueError) as caught:
        _extract(entry, _RECORD, -0.125)
    assert type(caught.value) is ValueError
    assert str(caught.value) == (
        "matrix_pencil_from_probe: source_decay_time must be nonnegative; got -0.125."
    )
    assert received == []


def test_result_forwards_selector_exception_by_identity(monkeypatch):
    sentinel = ValueError("selector sentinel")
    received = []

    def selector(series, dt, f_min, f_max, decay, *, first_sample):
        assert first_sample == 0
        received.append((series, dt, f_min, f_max, decay))
        raise sentinel

    monkeypatch.setattr(_module, "_ring_down_modes", selector)
    with pytest.raises(ValueError) as caught:
        _result(_RECORD).find_resonances(source_decay_time=2.625)
    assert caught.value is sentinel
    assert len(received) == 1
    series, dt, f_min, f_max, decay = received[0]
    assert series.tobytes() == _RECORD.tobytes()
    assert (dt, f_min, f_max, decay) == (_DT, *_BAND, 2.625)


def test_quick_convergence_resonance_propagates_real_refusal(monkeypatch):
    """The positive auto decay is below dt, so 19 samples leave exactly 18."""
    short = _result(_TWENTY[:-1], band=(1e9, 5e9))
    sim = SimpleNamespace(_precision="float32")
    grid = SimpleNamespace(dx=0.001)
    declarations = []
    runs = []
    estimator_calls = []

    class Declaration:
        def _build_realized_grid(self):
            return grid

        def run(self, **kwargs):
            runs.append(kwargs)
            return short

    def declaration(original, factor=1.0, *, caller, _base_grid=None):
        assert original is sim
        assert caller == "quick_convergence"
        assert _base_grid is None or _base_grid is grid
        declarations.append(factor)
        return Declaration()

    monkeypatch.setattr(_declarations, "declaration_at_dx", declaration)
    monkeypatch.setattr(_module, "_matrix_pencil",
                        lambda *args, **kwargs: estimator_calls.append(args) or [])
    with pytest.raises(ValueError) as caught:
        quick_convergence(sim, metric="resonance", dx_factors=[2.0, 1.0], n_steps=19)
    assert type(caught.value) is ValueError
    assert str(caught.value) == _diagnostic(18, 19)
    assert declarations == [1.0, 2.0, 1.0]
    assert runs == [{"n_steps": 19}]
    assert estimator_calls == []
