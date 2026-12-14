"""Screen the undecimated response for missing late content in a settling fit."""

from __future__ import annotations

import numpy as np


class ResidualScreen:
    """Use the raw joint fit, including the end-referenced growing columns.

    A short FFT is a reason to widen identification, never a tail estimate
    to report. Its frequencies need not coincide with the actual poles.
    The second fit must explain the suspect part of the *original* band.
    """

    def __init__(self, edges=None):
        self.edges: dict[tuple[int, int], float] = {} if edges is None else edges
        self.amount: dict[str, float] = {}
        self.peak: dict[str, float] = {}
        self.retry_hz = 0.

    def observe(self, model, window, bins, names, scale):
        key = (model.n_ref, model.n_window)
        if model.D == 1 and key not in self.edges:
            return
        dt = model.dt
        edge = (model.guard or 1.) / (2 * model.D * dt)
        edge = min(edge, self.edges.setdefault(key, edge))
        record = model.coefficient_record
        if record is None:
            raise ValueError("missing full-rate fit for the decimated record")
        count = (len(window) + 9) // 10
        times = np.arange(len(window) - count, len(window)) * dt
        freq = np.abs(np.fft.fftfreq(count, dt))
        high = freq >= edge
        if not np.any(high):
            return
        frequencies = freq[high]
        gap = np.maximum(0., frequencies - np.max(np.abs(bins)))
        distance = np.sin(2 * np.pi * np.minimum(.25, dt * gap))
        poles = np.concatenate((model.s, model.s_growing))
        for col, name in enumerate(names):
            residual = window[-count:, col].astype(np.complex128, copy=True)
            for pole, ref, coefficient in zip(poles, record.reference, record.raw[:, col]):
                residual -= coefficient * np.exp(pole * (times - ref))
            spectrum = np.abs(np.fft.fft(residual)[high]) / count
            if not np.isfinite(spectrum).all():
                raise ValueError("non-finite full-rate ring-down residual")
            if not np.any(spectrum):
                continue
            high_power = spectrum > 0
            with np.errstate(divide="ignore"):
                value = dt * scale[col] * np.sum(spectrum[high_power] / distance[high_power])
            if value > self.amount.get(name, 0.):
                self.amount[name] = float(value)
                self.peak[name] = float(frequencies[spectrum.argmax()] + 1 / (count * dt))

    def request(self, names):
        for name in names:
            self.retry_hz = max(self.retry_hz, self.peak.get(name, 0.))

    def check_channels(self, names, dropped, drive_share, raw_dft, tail, alt, scale, bar):
        for col, name in enumerate(names):
            if name not in self.amount:
                continue
            remaining = ((bar - drive_share) * raw_dft[:, col]
                         - np.maximum(abs(tail[:, col]), abs(alt[:, col])) * scale[col])
            if np.any(~dropped[:, col] & (self.amount[name] > remaining)):
                self.request((name,))


def check_residual(attempt, freq_max, record_results, records):
    """Run at most one wider fit. A failed check must survive quantity readers."""
    screen = ResidualScreen()
    result = attempt(freq_max, screen)
    if not screen.retry_hz or (result.status != 'pass' and
                               'pass' not in (result.status_per_entry or {}).values()):
        return result
    limit = max(freq_max, screen.retry_hz)
    screen = ResidualScreen(screen.edges)
    result = attempt(limit, screen)
    if result.status == 'undetermined' or (screen.retry_hz and (
            result.status == 'pass' or 'pass' in (result.status_per_entry or {}).values())):
        reason = f"cannot judge: full-rate residual after ring-down identification up to {limit:.12g} Hz"
        entries = result.status_per_entry
        if entries:
            entries = {key: 'undetermined' if status == 'pass' else status for key, status in entries.items()}
        if record_results is not None:
            record_results.update((name, float('nan')) for name, _ in records)
        return result._replace(status='undetermined', db=float('nan'), status_per_entry=entries,
                               reason='; '.join(filter(None, (reason, result.reason))))
    return result
