"""Per-channel weights of the stacked ring-down pencil.

Two float32 channels ring in a 2.34 GHz, Q 75 mode and a 3.54 GHz, Q 22 mode.
A weak channel holds a 4.42 GHz mode at 1e-4 of them and carries their float32
rounding, as a far-field channel in a pattern null or a cancelling sum does.
At unit RMS such a channel's noise passes the rank cut and fills the pencil, so
on short windows the in-band pole moves by up to two half-bandwidths. A channel
whose noise reaches the cut is scaled down toward the noise of the channels kept
at unit RMS, continuously in every channel's noise, and keeps its own mode while
that mode stands clear of its noise. Every other record keeps unit RMS exactly.
numpy only.
"""

from __future__ import annotations

import numpy as np
import pytest

from rfx import ringdown as rd
from rfx.measurement import _hankel_svd
from rfx.measurement import matrix_pencil as raw

DT = 0.78e-12
FREQ_MAX = 37e9
SV_REL = 1e-6
PARAMETER = 0.33


def _pole(f, q):
    w = 2*np.pi*f
    return complex(-w/(2*q), w)


IN_BAND = _pole(2.34e9, 75.0)
SECOND = _pole(3.54e9, 22.0)
WEAK = _pole(4.42e9, 2000.0)


def _mode(t, s, a, phase):
    return a*np.real(np.exp(s*t + 1j*phase))


def _rounded(x, scale):
    return np.float32(x/scale).astype(np.float64)*scale


def _record(n, n_weak, seed=20261221, t0=4.5e-9):
    rng = np.random.default_rng(seed)
    t = t0 + np.arange(n)*DT
    a = _mode(t, IN_BAND, 1.0, 0.3) + _mode(t, SECOND, 0.2, 1.1)
    b = _mode(t, IN_BAND, 0.7, 2.0) + _mode(t, SECOND, 0.1, 0.4)
    scale = np.max(np.abs(a))
    weak = [_mode(t, WEAK, 1e-4, 0.9 + k) + rng.normal(0.0, 2.0**-24*scale/np.sqrt(3.0), n)
            for k in range(n_weak)]
    return np.stack([_rounded(a, scale), _rounded(b, scale)] + weak, axis=1)


def _in_band_error(model):
    """In-band pole error in half-bandwidths, for the pole with the largest residues."""
    s = np.asarray(model.s)
    f = s.imag/(2*np.pi)
    f0 = IN_BAND.imag/(2*np.pi)
    band = np.flatnonzero((f >= 0.9*f0) & (f <= 1.1*f0))
    assert band.size, "no pole near 2.34 GHz"
    pick = band[np.argmax(np.linalg.norm(np.atleast_2d(model.c)[band], axis=1))]
    return float(abs(s[pick] - IN_BAND)/abs(IN_BAND.real))


def _divisors(Y):
    rms = np.sqrt(np.mean(np.abs(Y)**2, axis=0))
    return rms, raw._channel_divisors(Y, rms, raw._pencil_columns(Y.shape[0], PARAMETER), SV_REL)


@pytest.mark.parametrize("window_ns", [0.10, 0.15, 0.20])
def test_weak_channels_carrying_rounding_leave_the_in_band_pole(window_ns):
    n = int(round(window_ns*1e-9/DT))
    Y = _record(n, 4)
    model = rd.identify(Y, DT, 0, n, freq_max=FREQ_MAX)
    assert _in_band_error(model) <= 1e-2
    assert model.rank <= 8


def test_weak_channels_carrying_rounding_keep_their_own_mode():
    n = int(round(0.50e-9/DT))
    Y = _record(n, 4)
    rms, divisors = _divisors(Y)
    assert np.all(divisors[2:] > rms[2:])
    model = rd.identify(Y, DT, 0, n, freq_max=FREQ_MAX)
    s = np.asarray(model.s)
    f0 = WEAK.imag/(2*np.pi)
    near = np.flatnonzero(np.abs(s.imag/(2*np.pi) - f0) <= 1e-2*f0)
    assert near.size, "no pole near 4.42 GHz"
    c = np.abs(np.atleast_2d(model.c)[near])/rms
    assert np.max(c[:, 2:]) > np.max(c[:, :2])


def test_no_divisor_jumps_as_a_channel_crosses_the_cut():
    x_cut = 1e-6
    rms = np.array([1.0, 2.0, 3.0])
    crossing = x_cut*np.logspace(-0.3, 0.9, 4001)
    weak = np.array([raw._divisors_from_noise(np.array([1e-8, a, 1e-3]), x_cut, rms)[2]
                     for a in crossing])
    assert np.max(np.abs(np.diff(np.log(weak)))) < 1e-2
    below, above = (raw._divisors_from_noise(np.array([1e-8, x_cut*(1 + e), 1e-3]), x_cut, rms)
                    for e in (-1e-12, 1e-12))
    np.testing.assert_allclose(above, below, rtol=1e-9)


def test_a_mode_only_a_clean_small_channel_carries_is_kept():
    n = int(round(0.50e-9/DT))
    t = 4.5e-9 + np.arange(n)*DT
    Y = _record(n, 0)
    lone = _mode(t, WEAK, 1e-7*np.max(np.abs(Y[:, 0])), 0.9)
    Y = np.column_stack([Y, _rounded(lone, np.max(np.abs(lone)))])
    rms, divisors = _divisors(Y)
    assert np.array_equal(divisors, rms)
    model = rd.identify(Y, DT, 0, n, freq_max=FREQ_MAX)
    f = np.asarray(model.s).imag/(2*np.pi)
    assert np.min(np.abs(f - WEAK.imag/(2*np.pi)))/(WEAK.imag/(2*np.pi)) <= 1e-4


@pytest.mark.parametrize("channel", [1, 3], ids=["strong", "weak"])
def test_a_channel_unit_does_not_move_the_poles(channel):
    n = int(round(0.50e-9/DT))
    Y = _record(n, 2)
    scaled = Y.copy()
    scaled[:, channel] *= 1e-3
    a = rd.identify(Y, DT, 0, n, freq_max=FREQ_MAX)
    b = rd.identify(scaled, DT, 0, n, freq_max=FREQ_MAX)
    assert a.rank == b.rank
    pa = np.asarray(a.s)[np.argsort(np.asarray(a.s).imag)]
    pb = np.asarray(b.s)[np.argsort(np.asarray(b.s).imag)]
    assert pa.shape == pb.shape
    np.testing.assert_allclose(pb, pa, rtol=1e-9)


def _clean_four_mode(n):
    t = np.arange(n)*DT
    poles = [_pole(1.9e9, 120.0), _pole(2.6e9, 60.0), _pole(3.1e9, 300.0), _pole(4.0e9, 40.0)]
    amps = [[1.0, 0.4, 0.2, 0.6], [0.3, 1.0, 0.5, 0.1], [0.05, 0.2, 1.0, 0.3]]
    return np.stack([sum(a*np.real(np.exp(p*t + 1j*(k + c))) for k, (a, p) in enumerate(zip(row, poles)))
                     for c, row in enumerate(amps)], axis=1)


@pytest.mark.parametrize("record", ["float32 strong pair", "float64 four modes"])
def test_records_without_a_noisy_channel_keep_unit_rms_exactly(record):
    Y = _record(int(round(0.30e-9/DT)), 0) if record == "float32 strong pair" else _clean_four_mode(769)
    rms, divisors = _divisors(Y)
    assert np.array_equal(divisors, rms)


def test_a_clean_channel_with_many_modes_stays_at_unit_rms():
    dt = 50e-12
    n = 155
    t = np.arange(n)*dt
    rng = np.random.default_rng(3)
    strong = _mode(t, IN_BAND, 1.0, 0.3) + _mode(t, SECOND, 0.2, 1.1)
    many = sum(_mode(t, _pole(f, 500.0), 1.0, ph)
               for f, ph in zip(np.linspace(1.05e9, 4.85e9, 20), rng.uniform(0, 2*np.pi, 20)))
    Y = np.stack([_rounded(strong, np.max(np.abs(strong))), _rounded(many, np.max(np.abs(many)))], axis=1)
    rms, divisors = _divisors(Y)
    assert np.array_equal(divisors, rms)


def test_complex_records_are_weighted_by_their_own_noise():
    n = int(round(0.20e-9/DT))
    rng = np.random.default_rng(5)
    t = 4.5e-9 + np.arange(n)*DT
    a = np.exp(IN_BAND*t + 0.3j) + 0.2*np.exp(SECOND*t + 1.1j)
    b = 0.7*np.exp(IN_BAND*t + 2.0j) + 0.1*np.exp(SECOND*t + 0.4j)
    scale = np.max(np.abs(a))
    rounded = [(x/scale).astype(np.complex64).astype(np.complex128)*scale for x in (a, b)]
    weak = [1e-4*np.exp(WEAK*t + 0.9j + 1j*k)
            + (rng.normal(size=n) + 1j*rng.normal(size=n))*2.0**-24*scale/np.sqrt(6.0)
            for k in range(4)]
    Y = np.stack(rounded + weak, axis=1)
    model = rd.identify(Y, DT, 0, n, freq_max=FREQ_MAX)
    assert _in_band_error(model) <= 1e-2


def test_the_partial_path_receives_the_same_weighted_record(monkeypatch):
    n = int(round(0.30e-9/DT))
    Y = _record(n, 3)
    rms, divisors = _divisors(Y)
    assert np.all(divisors[2:] > rms[2:]) and np.array_equal(divisors[:2], rms[:2])
    seen = {}

    def spy(y, columns, sv_rel, fits, **options):
        seen["y"] = y
        raise RuntimeError("stop after capture")

    monkeypatch.setattr(_hankel_svd, "_partial_svd", spy)
    with pytest.raises(RuntimeError, match="stop after capture"):
        raw._pencil(Y, SV_REL, 1e-6, pencil_parameter=PARAMETER, svd="partial", fits=lambda b: True)
    assert seen["y"].tobytes() == (Y.astype(np.complex128)/divisors).tobytes()


def test_the_long_window_branch_gates_the_channels_the_dense_branch_gates(monkeypatch):
    n = int(round(0.50e-9/DT))
    Y = _record(n, 2)
    rms, dense = _divisors(Y)
    monkeypatch.setattr(raw, "NOISE_BLOCK_SAMPLES", 256)
    _, blocked = _divisors(Y)
    assert np.array_equal(dense > rms, blocked > rms)
    assert np.array_equal(dense[:2], blocked[:2])
    np.testing.assert_allclose(np.log(blocked[2:]/rms[2:]), np.log(dense[2:]/rms[2:]), rtol=0.5)
