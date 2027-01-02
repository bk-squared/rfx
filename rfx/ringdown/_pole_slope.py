"""Slope of one fitted pole from the derivative's own record, on the host.

A resonance can be missing from a record and present in its derivative, as
where the source lies on its node and the parameter breaks that symmetry. The
completion's derivative fits only the record's poles, so that part of the
derivative lands on them.
"""
from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np

RESIDUAL_BAR = 1.0e-4
"""Largest share of the derivative's record that the fit of the main window may leave over."""

ROUNDING = 1.0e-12
"""Below this share of the derivative's record the rest is the rounding of the fit itself."""

BEND_SHARE, BEND_CHANCE = .05, 1.0e-8
"""A bend at the pole is real when it explains more than this share of the rest and white noise would do so more rarely."""

MOVED_CHANCE = 1.0e-4
"""It also exceeds the bend that the record's noise makes by displacing the fitted poles, which happens more rarely than this."""


class PoleSlope(NamedTuple):
    """Result of :func:`pole_slope`, all per unit of the tangent direction."""

    f: float
    inv_q: float
    df: float
    d_inv_q: float
    residual: float
    residual_retained: float
    bend: float
    added_poles: np.ndarray
    window_slopes: tuple
    witness: object


def _project(fit, dy):
    """Steps of the moving poles from ``dy``, and what the fit leaves of it."""
    left = dy - fit.fields @ (fit.fields.conj().T @ dy)
    ds = np.einsum("kjc,jc->k", fit.steps, fit.own.conj().T @ left)
    return ds, left - fit.own @ np.einsum("jkc,k->jc", fit.columns, ds)


def bend_share(fit, y, left, s, k, ds):
    """Share of the rest ``left (n, C)`` that bends at the pole ``s[k]`` (per sample), 0 where noise could do so.

    Beside ``exp(s_k m)`` a mode ``b exp((s_k + d) m)`` is ``b (1 + d m + (d m)**2/2 + ...) exp(s_k m)``. The fit
    takes the first term for a motion of the amplitude and the second for a step of the pole. The bend stays: what
    ``m**2 exp(s_k m)`` and its conjugate explain. The larger of two shares counts: of the whole rest, and of the
    rest without the bends of the record's other resonances, beside which modes can be missing too.

    Noise in the record ``y`` displaces the fitted poles, by ``fit.steps`` of it. A pole of amplitude ``a`` that is
    displaced by ``c`` and moves by ``ds`` leaves ``a c ds m**2 exp(s m)`` in the rest. The size of that is known from
    the noise that the fit leaves in each channel of ``y``, and a bend within it is not counted.

    The channels' noise differs, since each is scaled by its own strength. For the chance that white noise bends as
    much, a rest that lies mostly in one of them counts as one channel.
    """
    from scipy.special import betainc

    n = len(left)
    m = np.linspace(-(n - 1)/2, (n - 1)/2, n)[:, None]
    waves = np.exp(s*m)
    norm = np.linalg.norm(waves, axis=0)
    amplitude = np.linalg.lstsq(waves/norm, y, rcond=np.finfo(float).eps*n)[0]/norm[:, None]
    bends = (m/n)**2*waves
    noise = y - fit.fields @ (fit.fields.conj().T @ y)
    noise = np.linalg.norm(noise, axis=0)/math.sqrt(max(n - fit.fields.shape[1], 1))
    here = [k, int(np.argmin(np.abs(s - s[k].conj())))]
    found = 0.
    for others in (bends[:, :0], np.delete(bends, here, axis=1)):
        taken, _ = np.linalg.qr(np.concatenate([fit.fields, fit.own, others], axis=1))
        free, bend, rest = n - taken.shape[1], bends, left
        if free <= 2:
            continue
        for _ in range(2):
            bend, rest = bend - taken @ (taken.conj().T @ bend), rest - taken @ (taken.conj().T @ rest)
        basis, _ = np.linalg.qr(bend[:, here])
        size = np.sum(np.abs(basis.conj().T @ rest)**2)
        energy = np.sum(np.abs(rest)**2, axis=0)
        share, channels = float(min(size/np.sum(energy), 1.)), np.sum(energy)**2/np.sum(energy**2)
        moved = np.einsum("qj,jc,jid,d->qcid", n**2*(basis.conj().T @ bend)*ds, amplitude, fit.steps, noise)
        least = -2*math.log(MOVED_CHANCE)*np.sum(np.abs(moved)**2)
        if size > least and share > BEND_SHARE and betainc(channels*(free/2 - 1), channels, 1 - share) < BEND_CHANCE:
            found = max(found, share)
    return found


def refit(y, dy, s, k, *, sv_rel, unit_tol):
    """Steps of the poles ``s`` (per sample) from ``dy``, together with the poles only ``dy`` holds.

    Returns ``(step of k, whether k is resolved, residual, residual without the added poles, bend, added)``, with
    ``bend`` the :func:`bend_share` at pole ``k``.
    """
    from rfx.ringdown import _pencil
    from rfx.ringdown._growing_step import joint_factors

    scale = np.sqrt(np.mean(y**2, axis=0))
    scale = scale + np.sqrt(np.mean(dy**2, axis=0))*np.linalg.norm(y)/np.linalg.norm(dy)
    y, dy = y/scale, dy/scale
    moving = np.ones(len(s), bool)
    fit = joint_factors(y, s, moving)
    ds, left = _project(fit, dy)
    alone = float(np.linalg.norm(left)/np.linalg.norm(dy))
    lam, _rank, growing, *_ = _pencil(dy, sv_rel, unit_tol)
    found = np.concatenate((lam, growing)).astype(complex)
    found = np.log(found[np.isfinite(found) & (np.abs(found) > 0)])
    step = found[:, None] - s[None, :]
    apart = np.hypot(step.real, np.remainder(step.imag + np.pi, 2*np.pi) - np.pi).min(axis=1, initial=np.inf)
    added = found[apart*len(y) > np.pi]
    if 2*len(s) + len(added) >= len(y):
        added = added[:0]
    if len(added):
        moving = np.r_[moving, np.zeros(len(added), bool)]
        fit = joint_factors(y, np.concatenate((s, added)), moving)
        ds, left = _project(fit, dy)
    residual = float(np.linalg.norm(left)/np.linalg.norm(dy))
    bend = bend_share(fit, y, left, s, k, ds) if residual > ROUNDING else 0.
    return ds[k], bool(fit.resolved[k]), residual, alone, bend, added


def _window_slope(y, dy, dt, f_target, n_record, options):
    """The pole near ``f_target`` in one window, its step per second and the fit, or the reason why there is none."""
    from rfx import ringdown as rd
    from rfx.ringdown._pole_output import pole_selection_reason

    found = rd._identify_completion_poles(y, dt, 0, len(y), n_record=n_record, **options)
    s, complete = (np.asarray(part) for part in found)
    kept = np.asarray(found.role) == 0
    reason = pole_selection_reason(s, np.where(kept, np.where(complete, 1, 2), 0), f_target, len(y)*dt)
    if reason:
        return reason
    factors, _ = rd._identification_plan(len(y), dt, options["freq_max"], y.shape[1])
    step = dt*int(np.prod(factors)) if factors else dt
    if factors:
        y, dy = rd._decimate(y, factors), rd._decimate(dy, factors)
    usable = kept & complete & (s.imag > 0) & (s.real < 0)
    k = int(np.argmin(np.where(usable, np.abs(s.imag/(2*np.pi) - f_target), np.inf)))
    ds, resolved, residual, alone, bend, added = refit(
        np.asarray(y), np.asarray(dy), s*step, k, sv_rel=options["sv_rel"], unit_tol=options["unit_tol"])
    if not resolved:
        return "the fit cannot tell this pole from another"
    return s[k], ds/step, residual, alone, bend, added/step


def _slopes(pole, ds):
    return float(ds.imag/(2*np.pi)), float(-2*(ds.real/pole.imag - pole.real*ds.imag/pole.imag**2))


def pole_slope(result, tangent, f_target, *, bar=None):
    """Slope of the frequency and 1/Q of the pole near ``f_target``, fitted to the derivative's own record.

    ``result, tangent = jax.jvp(lambda p: sim.forward(..., ringdown=spec), (p,), (v,))``
    supplies both arguments; they must come from one call. The tangent of a
    separate run is refused. Two calls of one compiled function, or two elements
    of a batch, cannot be told apart, and a mixed pair of these is not refused.

    The derivative of ``result.ringdown.pole(f_target)`` moves only the poles
    that the record holds. A resonance with its node at the source, or at every
    recorded point, is missing from the record, and a parameter that breaks the
    symmetry can bring it into the derivative. The slope of another pole can then have the wrong sign, and
    :func:`gradient_witness` can pass it. Here the derivative's record is fitted
    with the record's poles, each of them times t, and the poles found in the
    derivative's record alone (``added_poles``).

    ``df`` (Hz) and ``d_inv_q`` come from the main window. ``window_slopes``
    holds the pairs of the main window and of two earlier ones of the same
    length, which end at 0.875 and 0.75 of the record at the default
    ``window_start``. ``witness.value`` is the larger of the two relative
    spreads. The witness fails above ``bar`` (default ``GRADIENT_WITNESS_BAR``).
    It also fails where the main fit leaves over more than 1e-4 of the
    derivative's record (``residual``), and where what is left bends at the
    pole: a missing mode less than half a resolution cell away does that. A cell
    is the inverse length of the main window. ``bend`` is then the share of the
    rest that t**2 times the pole's damped oscillation explains, with or without
    the bends of the other resonances taken out first, and else 0. A bend that
    the record's noise can make by displacing the fitted poles is not counted.

    A failed witness shows that the record does not support the slope; the slope
    can still be right. A passed one does not prove it. The bend of a mode very
    close to the pole, as in a nearly square cavity, can lie below the record's
    noise or rounding. The slope is then the one that the recorded points see of both
    together. A second identification probe where the two modes have another
    ratio shows the mismatch in ``residual``. Two structures can also agree up
    to the stop and differ after it. In a record with many weak modes the slope
    of 1/Q can be off by several percent.

    The fit needs the derivative's record in the direction of the parameter,
    so reverse mode has none. Cell widths that move with the parameter are
    refused.
    """
    from rfx import ringdown as rd
    from rfx.ringdown._identification_record import identification_record, tangent_series

    bar = float(rd.GRADIENT_WITNESS_BAR if bar is None else bar)
    dy, record = tangent_series(result, tangent), identification_record(result)
    rule = "max - min over max |slope| of df and of d(1/Q), each fitted in three windows of the derivative's record"

    def refuse(reason):
        nan = math.nan
        return PoleSlope(nan, nan, nan, nan, nan, nan, nan, np.zeros(0, complex), (),
                         rd.RingdownWitness("derivative_record", nan, bar, False, rule, f"cannot judge: {reason}", judged=False))

    calls = {call.window_name: call for call in record.identification_options}
    if "main" not in calls:
        return refuse("the main window was not identified")
    plan = result.ringdown._ctx.plan
    if not float(plan.source_ratio_long) <= float(plan.spec.source_off_tol):
        return refuse("a source is still on in the earlier windows; use a longer record")
    if not np.all(np.isfinite(dy)) or not np.any(dy):
        return refuse("the derivative's record is zero or not finite")
    options = {name: calls["main"].arguments[name] for name in ("freq_max", "guard", "sv_rel", "unit_tol")}
    n0, n1 = next((int(w.start or 0), int(w.stop or 0)) for w in record.windows if w.name == "main")
    fits = []
    for back in (0, n0//4, n0//2):
        span = slice(n0 - back, n1 - back)
        fit = _window_slope(record.series[span], dy[span], record.dt, f_target, record.n_record, options)
        if isinstance(fit, str):
            return refuse(f"samples {span.start} to {span.stop}: {fit}")
        fits.append(fit)
    pole, _, residual, retained, _, added = fits[0]
    slopes = tuple(_slopes(fit[0], fit[1]) for fit in fits)
    bend = max(fit[4] for fit in fits)
    pairs = np.array(slopes)
    spread = float(np.max(np.ptp(pairs, axis=0)/np.max(np.abs(pairs), axis=0)))
    ok = spread <= bar and residual <= RESIDUAL_BAR and not bend
    note = (f"the fit leaves {residual:.1e} of the derivative's record; "
            f"{retained:.1e} without the {len(added)} poles found in it alone")
    if bend:
        note += f"; the rest bends at this pole (share {bend:.2f}), as a missing mode too close to be fitted would do"
    return PoleSlope(float(pole.imag/(2*np.pi)), float(-2*pole.real/pole.imag), slopes[0][0], slopes[0][1],
                     residual, retained, bend, added, slopes,
                     rd.RingdownWitness("derivative_record", spread, bar, ok, rule, note))
