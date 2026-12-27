"""Pole classes and in-window shares at the identification's rate resolution."""

from __future__ import annotations

import numpy as np

from rfx.measurement.ringdown_model import RingdownPole
from rfx.measurement.ringdown_tail import plain_dft


def _zero_frequency(f_hz: float, record_s: float) -> bool:
    """``|f| < 1 / record``: the record cannot tell this pole's frequency from DC.

    The one definition the growing-pole exemption (:func:`growing_poles`) and
    the early stop's floor (:func:`_floor_pole`) share.
    """
    return abs(float(f_hz)) < 1.0 / float(record_s)


def _static_pole(p: RingdownPole, record_s: float, unit_tol: float) -> bool:
    """A static field: ``|f| < 1 / record`` and ``|1 - |lambda|| < unit_tol``.

    A field left behind in a closed box identifies as a pole the record cannot
    tell from DC (:func:`_zero_frequency`) on the unit circle to rounding
    (the Q 533 cavity). The one definition the growing-pole
    exemption (:func:`growing_poles`) and the early stop's floor
    (:func:`_floor_pole`) share; a decaying low-frequency mode is not one.
    """
    return (_zero_frequency(p.f_hz, record_s)
            and abs(p.abs_lambda - 1.0) < float(unit_tol))


def pole_classes(model, unit_tol=1e-6):
    """Return -1 (decaying), 0 (unresolved), +1 (growing), per original step.

    The symmetric edge is log(1 + unit_tol) / D, including equality in the
    resolved classes. Static exemptions remain the caller's responsibility.
    """
    edge = np.log1p(unit_tol) / model.D
    rate = model.s.real * model.dt
    return np.where(rate <= -edge, -1, np.where(rate >= edge, 1, 0))


def in_window_shares(model, indices, bins, denominator):
    """Absolute fitted-term DFT / caller denominator, shaped (bins, poles, C)."""
    time = np.arange(model.n_window) * model.dt
    values = np.zeros((len(bins), len(indices), model.c.shape[1]))
    for j, k in enumerate(indices):
        samples = np.exp(time * model.s[k])[:, None] * model.c[k]
        with np.errstate(divide='ignore', invalid='ignore'):
            values[:, j, :] = np.abs(plain_dft(samples, model.dt, bins)) / denominator
    return values


def completion_poles(model, n_record, unit_tol=1e-6):
    """Poles and a completion mask; unresolved non-static tails are omitted."""
    classes = pole_classes(model, unit_tol)
    keep = np.array([classes[k] != 0 or _static_pole(
        model.pole(k), n_record * model.dt, unit_tol)
        for k in range(len(model.s))], dtype=bool)
    return model.s, keep


def undamped_rows(model, record_s, channel_names, tail_bound, static_pole):
    """One row per non-static pole inside the resolution edge, labelled only."""
    rows = []
    for k in np.flatnonzero(pole_classes(model) == 0):
        if static_pole(model.pole(k), record_s, 1e-6):
            continue
        s = model.s[k]
        rows.append(dict(
            frequency_hz=float(s.imag / (2 * np.pi)), decay_per_step=float(-s.real * model.dt),
            q=float(abs(s.imag) / (2 * abs(s.real))) if s.real else float('inf'),
            height_per_channel={name: float(abs(model.c[k, col])) for col, name in enumerate(channel_names)},
            tail_bound=(tail_bound or {}).get(int(k)), n_identified=1))
    return rows


def same_growing_pole(pole, member):
    """Frequencies within 1e-4 and growths within 1e-2 of the larger value."""
    f1, f2 = abs(pole['frequency_hz']), abs(member['frequency_hz'])
    g1, g2 = pole['growth_per_step'], member['growth_per_step']
    return (abs(f1 - f2) <= 1e-4 * max(f1, f2)
            and abs(g1 - g2) <= 1e-2 * max(g1, g2))


def _group_growing_poles(poles):
    """Group physical poles across windows, channels and conjugate members.

    Absolute frequencies must agree within 1e-4 of their larger value and
    growth per step within 1e-2 of its larger value. The largest-share
    member supplies the nonnegative frequency; the largest growth supplies
    growth and reciprocal e-folding time. Any discarded member makes the
    group's rule discarded growing. Groups are ordered by descending growth.
    """
    groups: list[list[dict]] = []
    for pole in poles:
        matches = []
        for index, group in enumerate(groups):
            for member in group:
                if same_growing_pole(pole, member):
                    matches.append(index)
                    break
        members = [pole]
        for index in reversed(matches):
            members.extend(groups.pop(index))
        groups.append(members)
    grouped = []
    for members in groups:
        largest_share = max(members, key=lambda row: row['max_share'])
        growth = max(row['growth_per_step'] for row in members)
        grouped.append(dict(
            frequency_hz=abs(largest_share['frequency_hz']),
            growth_per_step=growth, e_folding_steps=1 / growth,
            max_share=largest_share['max_share'],
            rule=('discarded growing' if any(row['rule'] == 'discarded growing' for row in members)
                  else 'kept non-static growing')))
    return tuple(sorted(grouped, key=lambda row: row['growth_per_step'], reverse=True))


def merge_growing_poles(*groups):
    """Merge the growing-pole records of several runs by the grouping one run uses."""
    return _group_growing_poles(tuple(pole for group in groups for pole in group))


def _group_undamped_poles(poles):
    """Group undamped-within-resolution poles whose |f| agree within 1e-4.

    A real record's conjugate pair is one tone, so ``frequency_hz`` is |f|.
    """
    groups: list[list[dict]] = []
    for pole in sorted(poles, key=lambda row: abs(row['frequency_hz'])):
        f = abs(pole['frequency_hz'])
        if groups and abs(f - abs(groups[-1][-1]['frequency_hz'])) <= 1e-4 * f:
            groups[-1].append(pole)
        else:
            groups.append([pole])
    grouped = []
    for members in groups:
        bounds = [row['tail_bound'] for row in members if row['tail_bound'] is not None]
        finite = [value for value in bounds if np.isfinite(value)]
        decay = [row['decay_per_step'] for row in members]
        heights: dict = {}
        for row in members:
            for name, value in row['height_per_channel'].items():
                heights[name] = max(heights.get(name, 0.), value)
        q = [row['q'] for row in members]
        grouped.append(dict(
            rule='undamped within resolution',
            frequency_hz=abs(max(members, key=lambda row: max(row['height_per_channel'].values(), default=0.))['frequency_hz']),
            decay_per_step=(min(decay), max(decay)), q=(min(q), max(q)),
            height_per_channel=heights,
            tail_bound=max(finite) if finite else (float('nan') if bounds else None),
            n_identified=sum(row['n_identified'] for row in members)))
    return tuple(grouped)


def merge_undamped_poles(*groups):
    """Merge the undamped-within-resolution records of several runs."""
    rows = []
    for group in groups:
        for row in group:
            low, high = row['decay_per_step']
            q_low, q_high = row['q']
            rows.append({**row, 'decay_per_step': low, 'q': q_high})
            rows.append({**row, 'decay_per_step': high, 'q': q_low, 'n_identified': 0})
    return _group_undamped_poles(rows)


def growth_log_bound(rate, edge, z, H, dt, offset, c, denominator):
    """Log tail share through 2H over the resolution intervals around zero and the fit.

    Bound the geometric sum both by summing magnitudes and by dividing
    the numerator bound by the distance from 1 to the ray of allowed radii.
    The magnitude sum stays finite at a frequency match. Round outward
    on the scale of the log terms before cancellation.
    """
    r_hi = np.maximum(rate + edge, edge)
    r_lo = np.minimum(rate - edge, -edge)
    theta = z.imag
    rho_lo = np.exp(r_lo)[None, :]
    divisor = np.where(np.cos(theta) < rho_lo,
                       np.hypot(np.cos(theta) - rho_lo, np.sin(theta)),
                       np.abs(np.sin(theta)))
    log_sum = np.minimum(
        np.logaddexp(0., 2.0 * H * r_hi)[None, :] - np.log(divisor),
        (2.0 * H * r_hi + np.log(-np.expm1(-2.0 * H * r_hi))
         - r_hi - np.log(-np.expm1(-r_hi)))[None, :])
    start = np.maximum(offset * r_hi, offset * r_lo)[None, :, None]
    log_dt = np.log(dt)
    log_c = np.log(np.abs(c))[None, :, :]
    log_den = np.log(denominator[:, None, :])
    log_sum = log_sum[:, :, None]
    bound = log_dt + start + log_sum + log_c - log_den
    scale = (abs(log_dt) + np.abs(start) + np.abs(log_sum) + np.abs(log_c) + np.abs(log_den))
    return bound + np.where(np.isfinite(scale), 4 * np.finfo(float).eps * scale, 0.)


def entries_with_ended_columns(reader, bins, dt, spectra, aligned_tails, sigma):
    """The reader's entries, after its ``sources`` have entered the three column tables.

    A source ended inside the record, so its column has a spectrum but no tail and no rounding floor.
    """
    from rfx.measurement.dft import host_stamp

    for name, raw in reader.get('sources', {}).items():
        kind, factor = reader['sampling'][name]
        spectra[name] = factor * host_stamp(bins, dt, (kind,))[:, 0] * plain_dft(np.asarray(raw), dt, bins)
        aligned_tails[name] = (np.zeros(bins.size, complex),) * 2
        sigma[name] = 0.
    entries = reader['entries']
    return entries(bins, dt) if callable(entries) else entries


def _pole_contributions(model, series, bins, denominator, record_s, *, identification, growth=None,
                        growing_poles=None, observe=None):
    """Return per-bin maxima and collect above-bar growing poles when requested."""
    judge_growing_poles = identification.judge_growing_poles
    _static_pole = identification._static_pole
    _fit_residues = identification._fit_residues
    RingdownPole = identification.RingdownPole

    window = series[model.n_ref:model.n_ref + model.n_window]
    indices: dict[str, list] = {'discarded growing': [], 'non-decaying sinusoidal': []}
    for k in range(len(model.s)):
        pole = model.pole(k)
        if _static_pole(pole, record_s, 1e-6):
            continue
        if abs(model.s[k].real * model.dt) < 1e-12:
            indices['non-decaying sinusoidal'].append(k)
    for k, pole_s in enumerate(model.s_growing):
        pole = RingdownPole(float(pole_s.imag / (2*np.pi)), 0.,
                            float(-pole_s.real), float(abs(np.exp(pole_s*model.dt))), 0.)
        if not _static_pole(pole, record_s, 1e-6):
            indices['discarded growing'].append(k)
    joint = None
    if indices['discarded growing']:
        joint_s = np.concatenate([model.s, model.s_growing])
        if model.coefficient_record is not None:
            joint = model.coefficient_record.raw[model.coefficient_record.role == 1]
        else:
            joint = _fit_residues(window, joint_s, model.dt,
                                  column_reference=True)[len(model.s):]
    time = np.arange(len(window)) * model.dt
    if growth is None:
        growth = judge_growing_poles(model, round(record_s / model.dt), bins, denominator)
    values = {"kept non-static growing": growth.growing_share_per_bin}

    def collect(pole_s, max_share, rule):
        if growing_poles is not None and max_share > 1e-2:
            rate = float(pole_s.real * model.dt)
            growing_poles.append(dict(
                frequency_hz=float(pole_s.imag / (2 * np.pi)),
                growth_per_step=rate, e_folding_steps=1 / rate,
                max_share=float(max_share), rule=rule))

    for rule, selected in indices.items():
        value = np.zeros(len(bins))
        if rule == 'non-decaying sinusoidal':
            if selected:
                value = np.max(in_window_shares(model, selected, bins, denominator), axis=(1, 2))
            values[rule] = value
            continue
        for k in selected:
            samples = np.exp((time - time[-1]) * model.s_growing[k])[:, None] * joint[k]
            with np.errstate(divide='ignore', invalid='ignore'):
                ratio = np.abs(plain_dft(samples, model.dt, bins)) / denominator
            if observe is not None:
                observe(model.s_growing[k], samples)
            collect(model.s_growing[k], np.max(ratio), rule)
            value = np.maximum(value, np.max(ratio, axis=1))
        values[rule] = value
    return values
