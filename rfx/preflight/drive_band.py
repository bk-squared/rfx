"""Requested frequencies that lie far below the peak of the drive's own spectrum.

S is a ratio, so a weak drive at a bin is not an error by itself. The strong
part of the pulse still has to leave the structure before the record ends, and
what remains of it leaks into the weakly driven bins. A longer record then
helps slowly; another pulse helps at once.
"""
from __future__ import annotations

import math
from dataclasses import replace

import numpy as np

from rfx.core.jax_utils import is_tracer
from rfx.preflight._common import PreflightWarning, _fmt_freq
from rfx.preflight._not_judged import _has_tracer, not_judged
from rfx.preflight._subjects import finding_subjects

DRIVE_LEVEL_LIMIT_DB = -40.0
"""Lowest drive level, against the pulse's own peak, that is read without a message.

rfx's automatic pulse is 39 dB below its peak at freq_max, so it is silent over
its whole declared band.
"""
_NAME = "preflight_drive_band"


def drive_spectrum(waveform):
    """``(peak frequency, level(bins) in dB)`` of a Gaussian pulse as it is played from t = 0, else None.

    The level is the transform of the pulse's own samples: its turn-on at a finite cutoff sets a floor
    that the spectrum of the endless pulse does not have.
    """
    from rfx.measurement.ringdown_tail import plain_dft
    from rfx.sources.sources import GaussianPulse, ModulatedGaussian

    if type(waveform) not in (GaussianPulse, ModulatedGaussian):
        return None
    if any(is_tracer(getattr(waveform, name)) for name in ("f0", "bandwidth", "cutoff")):
        not_judged(None, _NAME)
        return None
    f0, width = float(waveform.f0), float(waveform.f0) * float(waveform.bandwidth)
    if not (math.isfinite(f0) and math.isfinite(width) and f0 > 0.0 and width > 0.0):
        return None
    modulated = type(waveform) is ModulatedGaussian
    peak = f0 if modulated else width / math.sqrt(2.0)
    unit = replace(waveform, amplitude=1.0)
    tau = float(unit.tau)

    def level(bins):
        per_tau = min(max(40, math.ceil(20.0 * tau * max(peak, float(np.max(bins))))), 4000)
        dt = tau / per_tau
        t = dt * np.arange(math.ceil((float(unit.cutoff) + 6.0) * per_tau))
        samples = np.asarray(unit(t), dtype=np.float64)
        read = np.minimum(np.append(bins, peak), 0.4 / dt)
        size = np.abs(plain_dft(samples[:, None], dt, read)[:, 0])
        return 20.0 * np.log10(np.maximum(size[:-1] / size[-1], 1e-30))
    return peak, level


def _named(values):
    """The positive concrete frequencies the user named; a traced set is not judged."""
    named = []
    for value in values:
        if value is None:
            continue
        if _has_tracer(value):
            not_judged(None, _NAME)
            continue
        named.append(np.asarray(value, dtype=np.float64).reshape(-1))
    bins = np.unique(np.concatenate(named)) if named else np.zeros(0)
    return bins[np.isfinite(bins) & (bins > 0.0)]


def _down(level):
    return "more than 100" if level < -100.0 else f"{-level:.0f}"


def _far_field_bins(sim):
    """The far-field frequencies, unless they are the grid ``add_ntff_box`` fills in when none are given.

    The box keeps no note of who chose them, so the grid is recognised by its values, from three points on.
    """
    from rfx.measurement import default_frequency_grid

    box = getattr(sim, "_ntff", None)
    if box is None or _has_tracer(box[2]):
        return None if box is None else box[2]
    bins = np.asarray(box[2], dtype=np.float64).reshape(-1)
    default = bins.size > 2 and np.allclose(
        bins, default_frequency_grid(sim._freq_max, bins.size, host=True), rtol=1e-6, atol=0.0)
    return None if default else bins


def _where(kind, entry):
    for name in ("name", "position", "x_position"):
        value = getattr(entry, name, None)
        if value is not None:
            return f"{kind} {value}"
    return kind


def _message(where, waveform, peak, bins, levels, read, soft):
    worst = int(np.argmin(levels))
    weak = bins[levels < DRIVE_LEVEL_LIMIT_DB]
    centre = 0.5 * (bins[0] + bins[-1])
    return (
        f"{where}: {len(weak)} of {len(bins)} requested {read} frequencies lie more than "
        f"{-DRIVE_LEVEL_LIMIT_DB:.0f} dB below the peak of the drive's spectrum. "
        f"{type(waveform).__name__}(f0={float(waveform.f0):.4g}, bandwidth={float(waveform.bandwidth):.4g}) "
        f"peaks at {_fmt_freq(peak)} and is {_down(levels[worst])} dB down at {_fmt_freq(bins[worst])}. "
        "What the strong part of the pulse leaves ringing or draining at the record end leaks into these "
        "frequencies, and a longer record removes it only slowly; result.settling_witness says whether this record "
        "was long enough. Better drive the band you read: "
        f"{'' if soft else f'ModulatedGaussian(f0={centre:.4g}), or '}a GaussianPulse with f0*bandwidth = sqrt(2) "
        f"times the band centre ({math.sqrt(2.0) * centre:.4g} Hz)."
        + (" On a soft source a ModulatedGaussian wider than bandwidth=0.35 leaves a static field in these spectra."
           if soft else "")
    )


def preflight_drive_band(sim, warn, read_freqs=None) -> None:
    """Name each drive that is weak at a frequency the user asked for.

    S frequencies are judged for each driven port on its own pulse: the ones
    named in the call, or a waveguide port's own. No S is formed for a
    Floquet port, so its frequencies are not read. A plane, flux, far-field
    or current-moment frequency is judged on the drive that is strongest there against its own peak; amplitudes of different drives are
    not compared. The default frequency grids are not requests and are not
    judged, and neither is a waveform of another class than the two Gaussian
    pulses, a class derived from them included.
    """
    from rfx.preflight.sources import drive_pulses

    moments = getattr(sim, "_current_moments", None)
    monitor_bins = _named([
        *(entry.freqs for name in ("_dft_planes", "_flux_monitors") for entry in getattr(sim, name, ())),
        _far_field_bins(sim), None if moments is None else moments[3]])
    s_bins = _named([read_freqs])
    rows = [row for row in drive_pulses(sim) if getattr(row[2], "amplitude", None) is None
            or is_tracer(row[2].amplitude) or row[2].amplitude != 0]
    port_bins = [
        _named([entry.freqs]) if kind == "waveguide port" else _named([]) if kind == "Floquet port" else s_bins
        for kind, entry, _ in rows]
    if not (monitor_bins.size or any(bins.size for bins in port_bins)):
        return
    spectra = [drive_spectrum(waveform) for _, _, waveform in rows]

    def is_soft(kind, entry):
        return kind in ("source/port", "TF/SF source") and not getattr(entry, "is_port", False)

    def report(row, peak, bins, levels, read):
        kind, entry, waveform = row
        loc = _where(kind, entry)
        warn.warn(PreflightWarning(
            _message(loc, waveform, peak, bins, levels, read, is_soft(kind, entry) and kind == "source/port"),
            **finding_subjects(sim, objects=(entry,)),
            code="drive_far_below_peak", loc=loc, source=_NAME), stacklevel=3)

    reported = set()
    for row, bins, spectrum in zip(rows, port_bins, spectra):
        if spectrum is None or is_soft(*row[:2]) or not bins.size:
            continue
        levels = spectrum[1](bins)
        if levels.min() < DRIVE_LEVEL_LIMIT_DB:
            report(row, spectrum[0], bins, levels, "S")
            reported.add(id(row[1]))
    if monitor_bins.size and rows and all(spectrum is not None for spectrum in spectra):
        table = np.stack([spectrum[1](monitor_bins) for spectrum in spectra])
        strongest = table.max(axis=0)
        if strongest.min() < DRIVE_LEVEL_LIMIT_DB:
            best = int(np.argmax(table[:, int(np.argmin(strongest))]))
            if id(rows[best][1]) not in reported:
                report(rows[best], spectra[best][0], monitor_bins, strongest, "field")
