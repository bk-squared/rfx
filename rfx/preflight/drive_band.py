"""Requested frequencies that lie far below the peak of the drive's own spectrum.

S is a ratio, so a weak drive at a bin is not an error by itself. The strong
part of the pulse still has to leave the structure before the record ends, and
what remains of it leaks into the weakly driven bins. A longer record then
helps slowly; another pulse helps at once.
"""
from __future__ import annotations

import math

import numpy as np

from rfx.core.jax_utils import is_tracer
from rfx.preflight._common import PreflightWarning, _fmt_freq
from rfx.preflight._not_judged import not_judged
from rfx.preflight._subjects import finding_subjects

DRIVE_LEVEL_LIMIT_DB = -40.0
"""Lowest drive level, against the pulse's own peak, that is read without a message.

rfx's automatic pulse is 39 dB below its peak at freq_max, so it is silent over
its whole declared band.
"""
_NAME = "preflight_drive_band"


def drive_spectrum(waveform):
    """``(peak frequency, level in dB at f)`` of a pulse with a closed-form spectrum, else None."""
    from rfx.sources.sources import GaussianPulse, ModulatedGaussian

    if not isinstance(waveform, (GaussianPulse, ModulatedGaussian)):
        return None
    if is_tracer(waveform.f0) or is_tracer(waveform.bandwidth):
        not_judged(None, _NAME)
        return None
    f0, width = float(waveform.f0), float(waveform.f0) * float(waveform.bandwidth)
    if not (math.isfinite(f0) and math.isfinite(width) and f0 > 0.0 and width > 0.0):
        return None
    to_db = 20.0 / math.log(10.0)
    if isinstance(waveform, ModulatedGaussian):
        return f0, lambda f: -to_db * ((f - f0) / width) ** 2
    peak = width / math.sqrt(2.0)

    def level(f):
        with np.errstate(divide="ignore"):
            return to_db * (np.log(f / peak) + 0.5 - (f / width) ** 2)
    return peak, level


def _named(values):
    """The positive concrete frequencies the user named; a traced set is not judged."""
    named = []
    for value in values:
        if value is None:
            continue
        if is_tracer(value):
            not_judged(None, _NAME)
            continue
        named.append(np.asarray(value, dtype=np.float64).reshape(-1))
    bins = np.unique(np.concatenate(named)) if named else np.zeros(0)
    return bins[np.isfinite(bins) & (bins > 0.0)]


def _message(where, waveform, peak, bins, levels, read):
    worst = int(np.argmin(levels))
    weak = bins[levels < DRIVE_LEVEL_LIMIT_DB]
    centre = 0.5 * (bins[0] + bins[-1])
    return (
        f"{where}: {len(weak)} of {len(bins)} requested {read} frequencies lie more than "
        f"{-DRIVE_LEVEL_LIMIT_DB:.0f} dB below the peak of the drive's spectrum. "
        f"{type(waveform).__name__}(f0={float(waveform.f0):.4g}, bandwidth={float(waveform.bandwidth):.4g}) "
        f"peaks at {_fmt_freq(peak)} and is {-levels[worst]:.0f} dB down at {_fmt_freq(bins[worst])}. "
        "What the strong part of the pulse leaves ringing or draining at the record end leaks into these "
        "frequencies, and a longer record removes it only slowly; result.settling_witness says whether this record "
        "was long enough. Better drive the band you read: "
        f"ModulatedGaussian(f0={centre:.4g}), or a GaussianPulse with f0*bandwidth = sqrt(2) times the band "
        f"centre ({math.sqrt(2.0) * centre:.4g} Hz)."
    )


def preflight_drive_band(sim, warn, read_freqs=None) -> None:
    """Name each drive that is weak at a frequency the user asked for.

    S frequencies are judged for each driven port on its own pulse. A plane,
    flux or far-field frequency is judged on the strongest drive at it. The
    default frequency grids are not requests and are not judged, and neither
    is a waveform other than the two Gaussian pulses.
    """
    from rfx.preflight.sources import drive_pulses

    ntff, moments = getattr(sim, "_ntff", None), getattr(sim, "_current_moments", None)
    monitor_bins = _named([
        *(entry.freqs for name in ("_dft_planes", "_flux_monitors") for entry in getattr(sim, name, ())),
        None if ntff is None else ntff[2], None if moments is None else moments[3]])
    s_bins = _named([read_freqs])
    if not (s_bins.size or monitor_bins.size):
        return
    rows = [(kind, entry, waveform, drive_spectrum(waveform))
            for kind, entry, waveform in drive_pulses(sim)]

    def report(row, bins, levels, read):
        kind, entry, waveform, (peak, _) = row
        where = getattr(entry, "name", None) or getattr(entry, "position", None) or getattr(entry, "x_position", None)
        loc = kind if where is None else f"{kind} {where}"
        warn.warn(PreflightWarning(
            _message(loc, waveform, peak, bins, levels, read),
            **finding_subjects(sim, objects=(entry,)),
            code="drive_far_below_peak", loc=loc, source=_NAME), stacklevel=3)

    reported = set()
    if s_bins.size:
        for row in rows:
            kind, entry, _, spectrum = row
            if spectrum is None or kind in ("source/port", "TF/SF source") and not getattr(entry, "is_port", False):
                continue
            levels = spectrum[1](s_bins)
            if levels.min() < DRIVE_LEVEL_LIMIT_DB:
                report(row, s_bins, levels, "S")
                reported.add(id(entry))
    if monitor_bins.size and rows and all(row[3] is not None for row in rows):
        table = np.stack([row[3][1](monitor_bins) for row in rows])
        strongest = table.max(axis=0)
        if strongest.min() < DRIVE_LEVEL_LIMIT_DB:
            row = rows[int(np.argmax(table[:, int(np.argmin(strongest))]))]
            if id(row[1]) not in reported:
                report(row, monitor_bins, strongest, "field")
