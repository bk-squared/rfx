"""The part of a spectrum that a field left standing after the source keeps out of a finite record.

A constant ``a`` that stays when the record ends adds ``dt * a * z**n / (1 - z)``, ``z = exp(-2j*pi*f*dt)``, to the
transform of an endless record. A longer record does not make it smaller, so it has its own line in the verdict.
"""
from __future__ import annotations

import numpy as np

BAR = 1e-2
DRIVE_MARGIN = 2.


def missing_transform(freqs, dt, n):
    """``dt * z**n / (1 - z)`` per read frequency; zero at 0 Hz, where a standing field has no transform."""
    freqs = np.asarray(freqs, dtype=float).reshape(-1)
    turn = -2j * np.pi * freqs * dt
    gap = -np.expm1(turn)
    return np.divide(dt * np.exp(turn * n), gap, out=np.zeros(freqs.size, complex), where=(np.abs(gap) > 0) & (freqs != 0))


def drive_ratios(sim, dt, n, freqs):
    """Net time integral of the drives over their transform, per field kind and read frequency; None if it is unknown.

    A soft source leaves the charge that its pulse sums to. Near it the field at ``f`` is that of the same charge moved
    at ``f``, and farther out the wave falls off more slowly, so a static field is about this share of a spectrum at
    most. Electric sources leave an electric field, magnetic ones a magnetic field.
    """
    from rfx.api._port_kind import is_soft_source
    from rfx.measurement.record_end import _drive_samples
    from rfx.measurement.ringdown_tail import plain_dft

    freqs = np.asarray(freqs, dtype=float).reshape(-1)
    ratios = {kind: np.zeros(freqs.size) for kind in "eh"}
    drives = [(entry, entry.component[0]) for entry in sim._ports if is_soft_source(entry)]
    drives += [(entry, "e") for entry in getattr(sim, "_msl_ports", ())]
    for entry, kind in drives:
        if not getattr(entry, "excite", True):
            continue
        try:
            samples = np.asarray(_drive_samples(entry.waveform, n, dt), dtype=float).reshape(-1)
        except (TypeError, ValueError, AttributeError):
            return None
        if len(samples) < 2 or not np.isfinite(samples).all():
            return None
        size = np.abs(plain_dft(samples[:, None], dt, freqs))[:, 0]
        net = abs(float(samples.sum())) * dt
        ratios[kind] = np.maximum(ratios[kind], np.divide(net, size, out=np.full(freqs.size, np.inf), where=size > 0))
    return ratios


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


def sheet_shares(result, dt, coverage=None, ratios=None, probes=None):
    """Missing static part of each recorded plane: rows of name, frequencies and share, by the fields of the last step.

    A share is the root sum of squares over the plane, tangential components of one kind together. It is at most
    ``DRIVE_MARGIN`` times what the net integral of the drives can leave (``ratios``). A plane that holds less than 1 %
    of the strongest plane of its kind and frequency is left out, as a null among probes is, and so is one at the
    rounding level of the strongest probe of its kind (``probes``: transform per kind). So is a plane that the drive
    has not passed when the record ends: its last field is the drive, not a standing one.
    """
    from rfx.core.jax_utils import is_tracer
    from rfx.measurement.record_end import _ROUNDING_TAIL_EPS_MULTIPLE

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
        size = np.sqrt(power)
        margin = _ROUNDING_TAIL_EPS_MULTIPLE * np.finfo(np.asarray(transforms[0]).dtype).eps
        cells = sum(np.size(f) for f in last)
        floor = np.array([margin * np.sqrt(cells) * (probes or {}).get((kind, f), 0.) for f in freqs])
        rows.append((f"{what} {name!r}", kind, freqs, size, floor, np.abs(missing_transform(freqs, dt, 0)) * standing))
        for f, a in zip(freqs, size):
            largest[kind, f] = max(largest.get((kind, f), 0.), float(a))
    shares = []
    for name, kind, freqs, size, floor, missing in rows:
        read = np.array([a > BAR * largest[kind, f] for f, a in zip(freqs, size)], dtype=bool) & (size > floor)
        share = np.divide(missing, size, out=np.zeros(freqs.size), where=read & (size > 0))
        if ratios is not None:
            share = np.minimum(share, DRIVE_MARGIN * np.array([ratios[kind].get(f, np.inf) for f in freqs]))
        shares.append(dict(name=name, kind=kind, freqs=freqs, share=share, left_out=not read.any()))
    return shares


def with_sheet_shares(detail, result, dt, bins, coverage=None, ratios=None):
    """Judge the recorded planes of a run whose probes pass or fail by a static field alone.

    One step of a plane is kept, and it holds what still rings or relaxes besides the standing field. ``moving_per_bin``
    says how much that is at the probes: a plane fails if the rest is above 1 %, and withdraws a pass if only both are.
    """
    if detail.get("status") != "pass" and "static_reason" not in detail:
        return detail
    bins = np.asarray(bins, dtype=float).reshape(-1)
    if ratios is not None:
        ratios = {kind: dict(zip(bins, row)) for kind, row in ratios.items()}
    moving = {kind: np.asarray(row) for kind, row in (detail.get("moving_per_bin") or {}).items()}
    share, sure, where = np.zeros(bins.size), np.zeros(bins.size), [""] * bins.size
    rows = sheet_shares(result, dt, coverage, ratios, detail.get("probe_transforms"))
    for row in rows:
        rest = moving.get(row["kind"], np.zeros(bins.size))
        for f, value in zip(row["freqs"], row["share"]):
            for k in np.flatnonzero(bins == f):
                if value > share[k]:
                    share[k], sure[k], where[k] = value, max(value - rest[k], 0.), row["name"]
    left_out = [row["name"] for row in rows if row["left_out"]]
    detail = {**detail, **({"left_out_planes": left_out} if left_out else {})}
    before = np.asarray(detail["share_per_bin"], dtype=float)
    if not np.any(share > np.maximum(before, BAR)):
        return detail
    if np.any(sure > BAR):
        return with_static(detail, np.maximum(before, share), sure, where, bins)
    if "static_reason" in detail:
        return detail
    worst = int(np.argmax(share))
    return {**detail, "status": "undetermined", "db": float("nan"), "static_where": where[worst],
            "static_reason": (reason := f"the last field on {where[worst]} leaves up to {share[worst]:.3g} of its spectrum "
                              f"at {bins[worst]:.6g} Hz out of the record, and part of it still rings or decays, so the "
                              "static part is not known: use a longer record, or a pulse whose time integral is zero, "
                              "such as GaussianPulse"),
            "reason": "; ".join(filter(None, (detail.get("reason"), reason)))}


def static_sentence(where, share, freq):
    return (f"a static field left after the source keeps {share:.3g} of the spectrum of {where} at {freq:.6g} Hz out of "
            "the record. A longer record does not add it in a lossless model: drive with a pulse whose time integral is zero, such as "
            "GaussianPulse")


def with_static(detail, total, static, where, freqs, second=None):
    """Raise a row's share per frequency to ``total``, of which ``static`` stands; ``second`` is ``total`` by the other window."""
    before = np.asarray(detail["share_per_bin"], dtype=float)
    total = np.maximum(before, total)
    second = total if second is None else np.maximum(before, second)
    row = {**detail, "static_share_per_bin": np.maximum(static, detail.get("static_share_per_bin", 0.))}
    tips = (np.maximum(total, second) > BAR) & ((static > BAR) | (before <= BAR))
    if not np.any(tips):
        return row
    worst = int(np.argmax(np.where(tips, static, -1.)))
    peak = int(np.argmax(total))
    sentence = static_sentence(where[worst], static[worst], freqs[worst])
    reason = "" if "static_reason" in detail else detail.get("reason")
    row.update(share_per_bin=total, worst_freq_hz=float(freqs[peak]), static_reason=sentence, static_where=where[worst],
               reason="; ".join(filter(None, (reason, sentence))))
    if detail["status"] in ("pass", "fail"):
        agree = np.array_equal(total > BAR, second > BAR)
        row.update(status="fail" if agree else "undetermined", db=float(20 * np.log10(total[peak])) if agree else float("nan"))
    return row
