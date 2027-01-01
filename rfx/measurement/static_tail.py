"""The part of a spectrum that a field left standing after the source keeps out of a finite record.

A constant ``a`` that stays when the record ends adds ``dt * a * z**n / (1 - z)``, ``z = exp(-2j*pi*f*dt)``, to the
transform of an endless record. A longer record does not make it smaller, so it has its own line in the verdict.
"""
from __future__ import annotations

import numpy as np

BAR = 1e-2


def missing_transform(freqs, dt, n):
    """``dt * z**n / (1 - z)`` per read frequency; zero at 0 Hz, where a standing field has no transform."""
    freqs = np.asarray(freqs, dtype=float).reshape(-1)
    turn = -2j * np.pi * freqs * dt
    gap = -np.expm1(turn)
    return np.divide(dt * np.exp(turn * n), gap, out=np.zeros(freqs.size, complex), where=(np.abs(gap) > 0) & (freqs != 0))


def drive_static_sentence(sim, dt, n, freqs, outputs):
    """What the drives leave standing near themselves, for outputs that no verdict covers; empty below 1 %.

    A soft source leaves the charge that its pulse sums to. Close to it the field at ``f`` is that of the same charge
    moved at ``f``, so the static part there is the net integral of the pulse over its transform. A drive that is still on
    when the record ends has no net integral yet and is left out.
    """
    from rfx.api._port_kind import is_soft_source
    from rfx.core.jax_utils import is_tracer
    from rfx.measurement.record_end import _drive_samples, source_end_step
    from rfx.measurement.ringdown_tail import plain_dft

    if dt is None or n is None or is_tracer(dt) or is_tracer(freqs):
        return ""
    freqs = np.asarray(freqs, dtype=float).reshape(-1)
    freqs = freqs[freqs > 0]
    worst, at, freq = BAR, None, None
    for entry in sim._ports if freqs.size else ():
        if not (is_soft_source(entry) and getattr(entry, "excite", True)):
            continue
        try:
            samples = np.asarray(_drive_samples(entry.waveform, int(n), dt), dtype=float).reshape(-1)
        except (TypeError, ValueError, AttributeError):
            continue
        if source_end_step([(samples, 0.)], int(n), dt) is None:
            continue
        size = np.abs(plain_dft(samples[:, None], dt, freqs))[:, 0]
        share = np.divide(abs(samples.sum()) * dt, size, out=np.zeros(freqs.size), where=size > 0)
        if np.isfinite(share).all() and share.max() > worst:
            worst, at, freq = float(share.max()), entry, float(freqs[share.argmax()])
    if at is None:
        return ""
    return (f"the pulse of the {at.component} source at {tuple(float(x) for x in at.position)} has a net time integral and leaves "
            f"a static field. Close to it a record of any length misses, at {freq:.6g} Hz, about {worst:.3g} of what it holds of this "
            f"source alone. Farther away it is usually less, but a resonant structure can hold more; where a loss drains the charge it "
            f"goes away in time. The settling check counts this at probes, "
            f"not for {outputs}. Use a pulse whose time integral is zero, such as GaussianPulse")


def static_sentence(where, share, freq):
    return (f"a static field left after the source keeps {share:.3g} of the spectrum of {where} at {freq:.6g} Hz out of "
            "the record. A longer record does not add it in a lossless model: drive with a pulse whose time integral is zero, such as "
            "GaussianPulse")


def with_static(detail, total, static, where, freqs, second):
    """Raise a row's share per frequency to ``total``, of which ``static`` stands; ``second`` is ``total`` by the other window."""
    before = np.asarray(detail["share_per_bin"], dtype=float)
    total = np.maximum(before, total)
    second = np.maximum(before, second)
    row = {**detail, "static_share_per_bin": np.minimum(static, total)}
    tips = (np.maximum(total, second) > BAR) & ((static > BAR) | (before <= BAR))
    if not np.any(tips):
        return row
    worst = int(np.argmax(np.where(tips, static, -1.)))
    peak = int(np.argmax(total))
    sentence = static_sentence(where[worst], static[worst], freqs[worst])
    row.update(share_per_bin=total, worst_freq_hz=float(freqs[peak]), static_reason=sentence, static_where=where[worst],
               reason="; ".join(filter(None, (detail.get("reason"), sentence))))
    if detail["status"] in ("pass", "fail"):
        agree = np.array_equal(total > BAR, second > BAR)
        row.update(status="fail" if agree else "undetermined", db=float(20 * np.log10(total[peak])) if agree else float("nan"))
    return row
