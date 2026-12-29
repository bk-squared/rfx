"""Name a probe record that keeps growing after the drive has ended.

Only a record whose level rises over its last half is judged, at its own late
frequency, by the settling identification that S records use. The rise decides
whether that identification, which takes seconds, is run. A pole is named only
where its own growth makes up at least half of the rise, and where the third and
the last quarter of the record each hold it on their own, at one frequency and
one growth rate. Modes that beat, a late echo and a resonator that still fills
through a small opening all rise without such a pole.
"""
from __future__ import annotations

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


def growing_probe_poles(series, dt, source_end, freq_max):
    """Growing poles of probe records ``series`` (steps, probes), largest growth first.

    ``source_end`` is called only for a record whose level rises over its last half; it returns the step after the
    last drive, or None. A drive inside the last half leaves the record unjudged.
    """
    from rfx.measurement.ringdown_resolution import merge_growing_poles
    from rfx.measurement.settling import settling_db_from_named_records

    def growing(record, start, frequency):
        _, detail = settling_db_from_named_records(
            [("probe record", record)], dt=dt, freqs=np.array([frequency]), freq_max=freq_max,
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
        if frequency is None or frequency > freq_max:
            continue
        record = series[:, channel]
        found.append(tuple(pole for pole in growing(record, source_end, frequency)
                           if half / pole["e_folding_steps"] >= _LEAST_POLE_SHARE * rise[channel]
                           and repeats(record, pole)))
    return merge_growing_poles(*found) if found else ()
