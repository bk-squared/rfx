"""The part of a spectrum that a field left standing after the source keeps out of a finite record.

A constant ``a`` that stays when the record ends adds ``dt * a * z**n / (1 - z)``, ``z = exp(-2j*pi*f*dt)``, to the
transform of an endless record. A longer record does not make it smaller, so it has its own line in the verdict.
"""
from __future__ import annotations

import numpy as np

BAR = 1e-2
STEADY = 2e-2


def missing_factor(freqs, dt):
    """Magnitude of ``dt / (1 - z)`` per read frequency; zero at 0 Hz, where a standing field has no transform."""
    freqs = np.asarray(freqs, dtype=float).reshape(-1)
    gap = np.abs(np.expm1(-2j * np.pi * freqs * dt))
    return np.divide(dt, gap, out=np.zeros(freqs.size), where=(gap > 0) & (freqs != 0))


def standing_level(series, start):
    """The constant left in ``series`` from ``start`` on. The weight falls to zero at both ends, so a ring averages out."""
    window = np.asarray(series)[start:]
    weight = np.hanning(len(window) + 2)[1:-1]
    return np.tensordot(weight / weight.sum(), window, axes=(0, 0))


def standing_shares(series, dt, freqs, starts):
    """Missing static part over the recorded transform, ``(start, frequency, column)``, and that transform's magnitude."""
    from rfx.measurement.ringdown_tail import plain_dft

    spectrum = np.abs(plain_dft(series, dt, np.asarray(freqs, dtype=float).reshape(-1)))
    factor = missing_factor(freqs, dt)
    missing = np.stack([factor[:, None] * np.abs(standing_level(series, start))[None] for start in starts])
    return np.divide(missing, spectrum, out=np.zeros(missing.shape), where=missing > 0), spectrum


def without_falling(shares, counted):
    """Leave out a level that still falls from the first window to the second where the verdict counts it already.

    That is the slow end of a decay: a longer record makes it smaller, and the poles of the record hold it.
    ``counted`` is the share per frequency that the verdict has without a static part.
    """
    first, second = shares
    falling = np.abs(first - second) > STEADY * first
    return np.where(falling & (np.asarray(counted, dtype=float)[:, None] > BAR), 0., shares)


def _sheet_samples(result):
    """``((what, name), kind, freqs, transforms, last samples)`` of each DFT plane and flux monitor with its last fields."""
    from rfx.measurement.accumulators import flux_samples, plane_sample
    from rfx.measurement.flux_weights import flux_regions
    from rfx.probes.probes import _FLUX_COMPONENTS

    state = result.state
    for name, plane in (getattr(result, "dft_planes", None) or {}).items():
        if not plane.tilt:
            yield (("DFT plane", name), plane.component[0], plane.freqs, (plane.accumulator,),
                   (plane_sample(state, plane.component, plane.axis, plane.index, plane.region),))
    for name, monitor in (getattr(result, "flux_monitors", None) or {}).items():
        if getattr(monitor, "window", "rect") != "rect":
            continue
        components = _FLUX_COMPONENTS[monitor.axis]
        last = flux_samples(state, monitor.axis, monitor.index, components, flux_regions(monitor), monitor.normal_h_zero,
                            monitor.normal_h_weights, monitor.normal_periodic)
        for kind in "eh":
            own = [i for i, c in enumerate(components) if c[0] == kind]
            yield (("flux monitor", name), kind, monitor.freqs, tuple(monitor[i] for i in own),
                   tuple(last[i] for i in own))


def sheet_shares(result, dt, coverage=None):
    """Missing static part of each recorded plane: rows of name, frequencies and share, by the fields of the last step.

    A share is the root sum of squares over the plane, tangential components of one kind together. A plane that holds
    less than 1 % of the strongest plane of its kind and frequency is left out, as a null among probes is. So is a
    plane that the drive has not passed when the record ends: its last field is the drive, not a standing one.
    """
    from rfx.core.jax_utils import is_tracer

    if getattr(result, "state", None) is None or dt is None or is_tracer(dt):
        return []
    rows: list[tuple] = []
    largest: dict[tuple, float] = {}
    passing = {row["name"] for row in coverage.rows() if row["verdict"] != "covered"} if coverage is not None else set()
    for (what, name), kind, freqs, transforms, last in _sheet_samples(result):
        if f"{what} {name}" in passing or any(is_tracer(a) for a in (freqs, *transforms, *last)):
            continue
        freqs = np.asarray(freqs, dtype=float).reshape(-1)
        power = sum(np.sum(np.abs(np.asarray(t, dtype=complex))**2, axis=tuple(range(1, np.ndim(t)))) for t in transforms)
        standing = np.sqrt(sum(float(np.sum(np.abs(np.asarray(f, dtype=complex))**2)) for f in last))
        rows.append((f"{what} {name!r}", kind, freqs, np.sqrt(power), missing_factor(freqs, dt) * standing))
        for f, a in zip(freqs, np.sqrt(power)):
            largest[kind, f] = max(largest.get((kind, f), 0.), float(a))
    shares = []
    for name, kind, freqs, size, missing in rows:
        read = np.array([a > BAR * largest[kind, f] for f, a in zip(freqs, size)], dtype=bool)
        shares.append(dict(name=name, freqs=freqs,
                           share=np.divide(missing, size, out=np.zeros(freqs.size), where=read & (size > 0))))
    return shares


def with_sheet_shares(detail, result, dt, bins, coverage=None):
    """Judge the recorded planes of a run whose probes are settled: there the last field on a plane is the standing one."""
    if detail.get("status") != "pass" and "static_reason" not in detail:
        return detail
    bins = np.asarray(bins, dtype=float).reshape(-1)
    share, where = np.zeros(bins.size), [""] * bins.size
    for row in sheet_shares(result, dt, coverage):
        for f, value in zip(row["freqs"], row["share"]):
            for k in np.flatnonzero(bins == f):
                if value > share[k]:
                    share[k], where[k] = value, row["name"]
    probes = np.asarray(detail.get("static_share_per_bin", np.zeros(bins.size)))
    if not np.any(share > np.maximum(probes, BAR)):
        return detail
    base = {**detail, "share_per_bin": np.asarray(detail["share_per_bin"], dtype=float) - ("static_reason" in detail) * probes,
            "reason": "" if "static_reason" in detail else detail.get("reason", "")}
    return with_static_share(base, share, share, where, bins)


def static_sentence(where, share, freq):
    return (f"a static field left after the source keeps {share:.3g} of the spectrum of {where} at {freq:.6g} Hz out of "
            "the record. A longer record does not add it: drive with a pulse whose time integral is zero, such as "
            "GaussianPulse")


def with_static_share(detail, share, second, where, freqs):
    """Add a static share per frequency to a verdict row; ``second`` is its value from the later window."""
    if not np.size(share) or detail.get("status") == "absent":
        return detail
    worst = int(np.argmax(share))
    row = {**detail, "static_share_per_bin": share}
    if max(share[worst], np.max(second)) <= BAR:
        return row
    total = np.asarray(detail["share_per_bin"], dtype=float) + share
    peak = int(np.argmax(total))
    sentence = static_sentence(where[worst], share[worst], freqs[worst])
    row.update(share_per_bin=total, worst_freq_hz=float(freqs[peak]), static_reason=sentence, static_where=where[worst],
               reason="; ".join(filter(None, (detail.get("reason"), sentence))))
    if np.any((share > BAR) != (second > BAR)):
        row.update(status="undetermined", db=float("nan"))
    elif detail["status"] in ("pass", "fail") or "static_reason" in detail:
        row.update(status="fail", db=float(20 * np.log10(total[peak])))
    return row
