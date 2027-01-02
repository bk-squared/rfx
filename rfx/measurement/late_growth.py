"""Name a probe record that keeps growing after the drive has ended.

Only a record whose level rises over its last half is judged, at its own late
frequency, by the settling identification that S records use. A pole is named only
where its own growth makes up at least half of the rise, and where the third and
the last quarter of the record each hold it on their own, at one frequency and
one growth rate. Modes that beat, a late echo and a resonator that still fills
through a small opening all rise without such a pole. The identification takes
seconds on a long record, so a fit of 300 samples around the late line first turns
away most records that hold none.
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np

_FEWEST_SAMPLES = 256
_FEWEST_PERIODS = 8.0
_LEVEL_FLOOR = 1e-6
_CHANNELS = 3
_BLOCKS = 8
_LEAST_RISE = 0.01
_LEAST_POLE_SHARE = 0.5
_RATE_SPREAD = 0.3
_LINE_SPREAD = 0.1
_LONG_RECORD = 4000
_BAND_SAMPLES = 300
_FIRST_SHARE = 3e-3
_MAIN_SHARE = 0.1
_FIRST_SPREAD = 0.43


def late_frequency(record, dt):
    """Frequency (Hz) of the largest line in the last half of ``record``, or None for a static or short one."""
    late = record[len(record) // 2:]
    late = late - late.mean()
    window = np.hanning(len(late))
    size = np.abs(np.fft.rfft(late * window))
    k = int(np.argmax(size[1:])) + 1
    if k < _FEWEST_PERIODS or k + 1 >= len(size):
        return None
    left, mid, right = size[k - 1:k + 2]
    curve = left - 2.0 * mid + right
    shift = 0.0 if curve == 0.0 else 0.5 * (left - right) / curve
    return (k + shift) / (len(late) * dt)


def level_rise(late):
    """Rise of the log level over ``late`` (steps, probes) by a straight-line fit, 0 where it is below its scatter."""
    size = len(late) // _BLOCKS
    blocks = late[len(late) - _BLOCKS * size:].reshape(_BLOCKS, size, -1)
    level = np.log(np.maximum(np.sqrt(np.mean(blocks ** 2, axis=1)), 1e-300))
    x = np.linspace(-0.5, 0.5, _BLOCKS)
    slope = x @ level / (x @ x)
    scatter = np.std(level - level.mean(axis=0) - np.outer(x, slope), axis=0)
    return np.where((slope > _LEAST_RISE) & (slope > 2.0 * scatter), slope, 0.0)


class _Band(NamedTuple):
    """A record around one frequency: thinned samples, the step of each and the steps between them."""
    samples: np.ndarray
    steps: np.ndarray
    every: int
    centre: float


def _band(record, centre, dt):
    """``record`` with ``centre`` moved to zero frequency, on about 300 samples whatever its length."""
    every = max(1, len(record) // _BAND_SAMPLES)
    reach = 5 * every if every > 1 else 0
    steps = np.arange(len(record))
    taps = np.arange(-reach, reach + 1)
    weight = np.sinc(taps / every) * np.blackman(len(taps))
    shifted = record * np.exp(-2j * np.pi * centre * dt * steps)
    samples = np.lib.stride_tricks.sliding_window_view(shifted, len(taps))[::every] @ (weight / weight.sum())
    return _Band(samples, steps[reach:len(record) - reach:every], every, centre)


def _growing_lines(band, low, high, dt):
    """Frequency (Hz), growth per step and samples of the growing poles of the band between two steps."""
    from rfx.measurement.matrix_pencil import _pencil

    window = band.samples[(band.steps >= low) & (band.steps < high)]
    kept, _, growing, _, _ = _pencil(window[:, None], 1e-4, 1e-6, pencil_parameter=0.33)
    poles = np.concatenate([kept, growing])
    index = np.arange(len(window))[:, None]
    terms = np.exp(np.log(poles) * (index - np.where(np.abs(poles) > 1.0, len(window) - 1, 0)))
    size = np.linalg.lstsq(terms, window, rcond=None)[0]
    inside = len(kept) + np.flatnonzero(np.abs(np.angle(growing)) < 0.8 * np.pi)
    turn = np.angle(poles[inside]) / (2 * np.pi * band.every * dt)
    return band.centre + turn, np.log(np.abs(poles[inside])) / band.every, terms[:, inside] * size[inside]


def _may_grow(record, half, source_end, dt, frequency, rise):
    """False where a fit around the late line already shows that no pole of ``record`` will be named.

    A growing field has one growth in the last half and in the longer window that ends with it. A line that is only
    a small part of the late spectrum must also grow in the last quarter. The settling identification names the pole.
    """
    count, start = len(record), len(record) - half
    band = _band(record, frequency, dt)

    def shares(lines, at):
        turns = np.exp(-2j * np.pi * (at - frequency) * band.every * dt * np.arange(len(lines[2])))
        whole = np.abs(np.exp(-2j * np.pi * at * dt * np.arange(count)) @ record)
        return band.every * np.abs(turns @ lines[2]) / whole

    def near(lines, line, steps, cells):
        return np.abs(lines[0] - line) * steps * dt <= cells

    longer = (start // 2, count) if start // 2 >= source_end else (start, start + round(0.9 * half))
    last = half // 2
    try:
        halves = [_growing_lines(band, low, high, dt) for low, high in ((start, count), longer)]
        steady = [(line, share) for lines in halves
                  for line, rate, share in zip(lines[0], lines[1], shares(lines, frequency))
                  if share > _FIRST_SHARE and rate * half >= 0.9 * _LEAST_POLE_SHARE * rise and all(
                      np.any(near(other, line, half, 0.4) & (np.abs(rate / other[1] - 1.0) <= _FIRST_SPREAD))
                      for other in halves)]
        if not steady or any(share > _MAIN_SHARE for _, share in steady):
            return bool(steady)
        quarter = [_growing_lines(band, count - last, stop, dt) for stop in (count, count - last // 10)]
        return any(np.any(near(lines, line, last, 1.0) & (shares(lines, line) > _FIRST_SHARE))
                   for lines in quarter for line, _ in steady)
    except (ValueError, np.linalg.LinAlgError, FloatingPointError):
        return True


def growing_probe_poles(series, dt, source_end, freq_max):
    """Growing poles of probe records ``series`` (steps, probes), largest growth first.

    ``source_end`` is called only for a record whose level rises over its last half; it returns the step after the
    last drive, or None. A drive inside the last half leaves the record unjudged.
    """
    from rfx.measurement.ringdown_resolution import merge_growing_poles
    from rfx.measurement.settling import settling_db_from_named_records

    def growing(record, start, frequency):
        _, detail = settling_db_from_named_records(
            [("probe record", record)], dt=dt, freqs=np.array([frequency]), freq_max=max(freq_max, frequency),
            source_end_index=int(start), record_noun="probe records", return_detail=True)
        return detail.get("growing_poles", ())

    def repeats(record, pole):
        middle = len(record) - half // 2
        return all(any(
            abs(other["frequency_hz"] - pole["frequency_hz"]) * (stop - start) * dt <= _LINE_SPREAD
            and abs(other["e_folding_steps"] / pole["e_folding_steps"] - 1.0) <= _RATE_SPREAD
            for other in growing(record[:stop], start, pole["frequency_hz"]))
            for start, stop in ((len(record) - half, middle), (middle, len(record))))

    series = np.asarray(series, dtype=np.float64).reshape(len(series), -1)
    half = len(series) // 2
    if half < 2 * _FEWEST_SAMPLES or not np.all(np.isfinite(series)):
        return ()
    late = series[-half:]
    rise = level_rise(late)
    audible = np.max(np.abs(late), axis=0) > _LEVEL_FLOOR * np.max(np.abs(series), axis=0)
    suspect = np.flatnonzero((rise > 0.0) & audible)
    suspect = suspect[np.argsort(-rise[suspect])][:_CHANNELS]
    source_end = source_end() if suspect.size else None
    if source_end is None or source_end > len(series) - half:
        return ()
    found = []
    for channel in suspect:
        frequency = late_frequency(series[:, channel], dt)
        if frequency is None:
            continue
        record = series[:, channel]
        if len(record) >= _LONG_RECORD and not _may_grow(record / np.max(np.abs(record)), half, source_end, dt,
                                                         frequency, rise[channel]):
            continue
        found.append(tuple(pole for pole in growing(record, source_end, frequency)
                           if half / pole["e_folding_steps"] >= _LEAST_POLE_SHARE * rise[channel]
                           and repeats(record, pole)))
    return merge_growing_poles(*found) if found else ()
