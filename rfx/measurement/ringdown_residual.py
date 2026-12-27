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
        self.refused = False
        self.entries: set[str] = set()
        self.owners: dict[str, str] = {}
        self.suspect_records: set[str] = set()

    def refuse(self, reason):
        self.refused = True
        return reason

    def observe(self, model, window, bins, names, scale, fit_residues):
        key = (model.n_ref, model.n_window)
        if model.D == 1 and key not in self.edges:
            return
        dt = model.dt
        edge = (model.guard or 1.) / (2 * model.D * dt)
        edge = min(edge, self.edges.setdefault(key, edge))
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
        record = model.coefficient_record
        if record is None:
            raw = fit_residues(window, poles, dt, column_reference=True)
            reference = np.where(poles.real > 0, (len(window) - 1) * dt, 0.)
        else:
            raw, reference = record.raw, record.reference
        for col, name in enumerate(names):
            residual = window[-count:, col].astype(np.complex128, copy=True)
            for pole, ref, coefficient in zip(poles, reference, raw[:, col]):
                residual -= coefficient * np.exp(pole * (times - ref))
            spectrum = np.abs(np.fft.fft(residual)[high]) / count
            if not np.isfinite(spectrum).all():
                raise ValueError("non-finite full-rate ring-down residual")
            if not np.any(spectrum):
                continue
            with np.errstate(divide="ignore"):
                weighted = np.divide(spectrum, distance, out=np.zeros_like(spectrum), where=spectrum > 0)
            value = dt * scale[col] * np.sum(weighted)
            if value > self.amount.get(name, 0.):
                self.amount[name] = float(value)
                self.peak[name] = float(frequencies[weighted.argmax()] + 1 / (count * dt))

    def request(self, name):
        self.retry_hz = max(self.retry_hz, self.peak[name])
        self.suspect_records.add(self.owners[name])

    def check_entry(self, entry, terms, share, bar):
        """Only contributors at a threatened bin can set the retry frequency."""
        if not terms:
            return
        crossing = share + sum(terms.values()) > bar
        if not np.any(crossing):
            return
        count = sum(term > 0 for term in terms.values())
        budget = (bar - share) / np.maximum(count, 1)
        for name, term in terms.items():
            if np.any(crossing & (term > budget)):
                self.entries.add(entry)
                self.request(name)

    def check_channels(self, names, dropped, drive_share, raw_dft, tail, alt, scale, bar):
        for col, name in enumerate(names):
            if name not in self.amount:
                continue
            remaining = ((bar - drive_share) * raw_dft[:, col]
                         - np.maximum(abs(tail[:, col]), abs(alt[:, col])) * scale[col])
            if np.any(~dropped[:, col] & (self.amount[name] > remaining)):
                self.request(name)


def check_residual(attempt, freq_max, record_results):
    """Run at most one wider fit. A failed check must survive quantity readers.

    A wider fit that cannot be formed says nothing new: the first judgement stands, without the entries
    that needed the wider one.
    """
    screen = ResidualScreen()
    result = attempt(freq_max, screen)
    if not screen.retry_hz or (result.status != 'pass' and
                               'pass' not in (result.status_per_entry or {}).values()):
        return result
    first, limit = (result, screen, dict(record_results or {})), max(freq_max, screen.retry_hz)
    screen = ResidualScreen(screen.edges)
    result = attempt(limit, screen)
    if screen.refused:
        refusal, (result, screen, rows) = result.reason, first
        result = result._replace(reason='; '.join(filter(None, (
            f"no wider identification up to {limit:.12g} Hz: {refusal}", result.reason))))
        limit = freq_max
        if record_results is not None:
            record_results.update(rows)
    if not screen.retry_hz or (not screen.entries and result.status != 'pass'):
        return result
    entries = result.status_per_entry
    if screen.entries:
        entries = {key: 'undetermined' if key in screen.entries else status
                   for key, status in entries.items()}
    if record_results is not None:
        record_results.update((name, float('nan')) for name in screen.suspect_records)
    reason = f"cannot judge: full-rate residual after ring-down identification up to {limit:.12g} Hz"
    if screen.entries:
        reason += " for " + ", ".join(sorted(map(str, screen.entries)))
    return result._replace(status='undetermined', db=float('nan'), status_per_entry=entries,
                           reason='; '.join(filter(None, (reason, result.reason))))
