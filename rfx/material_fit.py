"""Frequency-dependent material import and Debye/Lorentz pole fitting.

Tools to load measured material data from CSV files and fit Debye or Lorentz
dispersion models for use in rfx FDTD simulations.

Debye model:
    eps(f) = eps_inf + sum_k delta_eps_k / (1 + j*2*pi*f*tau_k)

Lorentz model:
    eps(f) = eps_inf + sum_k delta_eps_k * omega_k^2 /
             (omega_k^2 - omega^2 + j*omega*gamma_k)

Free fits use L-BFGS-B with bounded least-squares retries for multi-pole Debye models.
"""

from __future__ import annotations

import itertools
from typing import NamedTuple
import warnings

import numpy as np

from rfx.errors import AccuracyWarning, RfxRefusal
from rfx.materials.debye import DebyePole
from rfx.materials.lorentz import LorentzPole


from rfx._plotting import _pyplot


_DISPLAY_HZ_PER_GHZ = 1e9
class DebyeFitResult(NamedTuple):
    """Result of a Debye pole fit.

    eps_inf : float
        High-frequency permittivity (dimensionless).
    poles : list[DebyePole]
        Fitted Debye poles.
    fit_error : float
        Relative RMS fit error.
    """
    eps_inf: float
    poles: list
    fit_error: float


class LorentzFitResult(NamedTuple):
    """Result of a Lorentz pole fit.

    eps_inf : float
        High-frequency permittivity (dimensionless).
    poles : list[LorentzPole]
        Fitted Lorentz poles.
    fit_error : float
        Relative RMS fit error.
    """
    eps_inf: float
    poles: list
    fit_error: float


def load_material_csv(
    path: str,
    *,
    freq_col: str = "freq_hz",
    eps_real_col: str = "eps_r",
    eps_imag_col: str = "eps_i",
    tan_delta_col: str | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Load measured material data from a CSV file.

    Supports two input formats:

    1. Complex permittivity: columns for frequency, real part, and imaginary
       part of permittivity.
    2. Loss tangent: columns for frequency, real part, and tan(delta).
       The imaginary part is computed as ``eps_r * tan_delta``.

    Parameters
    ----------
    path : str
        Path to the CSV file.
    freq_col : str
        Column name for frequency in Hz.
    eps_real_col : str
        Column name for the real part of permittivity.
    eps_imag_col : str
        Column name for the imaginary part of permittivity.
    tan_delta_col : str or None
        Column name for loss tangent. If provided, ``eps_imag_col`` is ignored
        and the imaginary part is derived from ``eps_r * tan_delta``.

    Returns
    -------
    freqs : ndarray, shape (N,)
        Frequencies in Hz.
    eps_complex : ndarray, shape (N,), dtype complex128
        Complex relative permittivity ``eps' - j*eps''``.
    Positive input ``eps_imag`` denotes loss. Each selected header must be unique."""
    import csv
    import io

    if hasattr(path, "read"):
        text = path.read()
        if isinstance(text, bytes):
            text = text.decode("utf-8")
        reader_input = io.StringIO(text)
    else:
        reader_input = open(path, newline="", encoding="utf-8")

    try:
        reader = csv.DictReader(reader_input)
        rows = list(reader)
    finally:
        reader_input.close()

    if not rows:
        raise ValueError("CSV file contains no data rows")

    headers = reader.fieldnames or []

    def column(name: str) -> np.ndarray:
        if headers.count(name) > 1:
            raise ValueError(f"Duplicate material CSV column {name!r}")
        return np.array([float(row[name]) for row in rows])

    freqs = column(freq_col)
    eps_real = column(eps_real_col)
    if tan_delta_col is not None:
        eps_imag = eps_real * column(tan_delta_col)
    else:
        eps_imag = column(eps_imag_col)

    eps_complex = eps_real - 1j * eps_imag

    return freqs, eps_complex


def _debye_model(freqs: np.ndarray, eps_inf: float,
                 poles: list[tuple[float, float]]) -> np.ndarray:
    """Evaluate Debye model at given frequencies.

    Parameters
    ----------
    freqs : (N,) array of frequencies in Hz
    eps_inf : high-frequency permittivity
    poles : list of (delta_eps, tau) tuples

    Returns
    -------
    eps_complex : (N,) complex array
    """
    omega = 2.0 * np.pi * freqs
    eps = np.full_like(omega, eps_inf, dtype=complex)
    for delta_eps, tau in poles:
        eps = eps + delta_eps / (1.0 + 1j * omega * tau)
    return eps


_EPS_INF_FLOOR = 1.0


def _fit_weights(eps_measured):
    """Scale each part by its table RMS, falling back for negligible loss."""
    w_re = float(np.sqrt(np.mean(eps_measured.real ** 2)))
    rms_im = float(np.sqrt(np.mean(eps_measured.imag ** 2)))
    w_im = rms_im if rms_im > 1e-6 * w_re else w_re
    return w_re, w_im


def _warn_fit_bounds(eps_inf, *, free_eps_inf=True, flags=(), suggest_placed=False,
                     stacklevel=3):
    """Report all active fit bounds once, sharing the permittivity floor."""
    messages = list(flags)
    if free_eps_inf and eps_inf - _EPS_INF_FLOOR <= 1e-6:
        messages.insert(0, f"eps_inf={eps_inf:g} is at the floor {_EPS_INF_FLOOR:g}")
    elif not free_eps_inf and eps_inf < _EPS_INF_FLOOR:
        messages.append(
            f"fixed eps_inf={eps_inf:g} is below {_EPS_INF_FLOOR:g}; this model needs "
            "a time step at most sqrt(eps_inf) of the vacuum Courant limit")
    if messages:
        if suggest_placed:
            messages.append('Consider tau="placed" for a fit with placed relaxation times')
        warnings.warn("; ".join(messages), AccuracyWarning, stacklevel=stacklevel)


def _debye_peak_start(freqs, eps_measured, eps_inf, x0, bounds):
    """Seed a single relaxation from loss and, when known, the real excess."""
    index = np.argmin(eps_measured.imag)
    f = freqs[index]
    loss = -eps_measured.imag[index]
    if not (np.isfinite(f) and f > 0 and np.isfinite(loss) and loss > 0):
        return None

    rate, strength = f, 2 * loss
    if eps_inf is not None:
        excess = eps_measured.real[index] - eps_inf
        estimate = f * excess / loss
        if max(freqs.min(), 1.0) <= estimate <= freqs.max():
            rate = estimate
            strength = loss * (rate / f + f / rate)

    start = x0.copy()
    if eps_inf is None:
        start[0] = max(start[0], _EPS_INF_FLOOR)
    start[-2] = np.clip(np.log10(strength), *bounds[-2])
    start[-1] = np.clip(-np.log10(2 * np.pi * rate), *bounds[-1])
    return start


def _debye_grid_starts(freqs, eps_measured, n_poles, eps_inf, weights, bounds):
    """Keep the best distinct sets of relaxation times with nonnegative strengths."""
    from scipy.optimize import nnls
    if not (np.all(np.isfinite(freqs)) and np.all(np.isfinite(eps_measured))):
        return []
    w_re, w_im = weights
    lo, hi = bounds[-1]
    log_taus = np.linspace(lo, hi, max(12, n_poles))
    taus = 10. ** log_taus
    columns = 1 / (1 + 2j * np.pi * freqs[:, None] * taus[None, :])
    target = eps_measured - (_EPS_INF_FLOOR if eps_inf is None else eps_inf)
    first = 0
    if eps_inf is None:
        columns = np.column_stack([np.ones(len(freqs)), columns])
        first = 1
    table = np.column_stack([columns, target])
    table = np.linalg.qr(np.vstack([table.real / w_re, table.imag / w_im]), mode="r")
    ranked = []
    for chosen in itertools.combinations(range(len(taus)), n_poles):
        picked = [*range(first), *(first + k for k in chosen)]
        try:
            solution, residual = nnls(table[:, picked], table[:, -1])
        except RuntimeError:
            continue
        ranked.append((residual, chosen, solution))
    starts = []
    for _, chosen, solution in sorted(ranked)[:4]:
        start = [_EPS_INF_FLOOR + solution[0]] if eps_inf is None else []
        for k, strength in zip(chosen, solution[first:]):
            start += [np.log10(np.clip(strength, 1e-6, 1e4)), log_taus[k]]
        starts.append(np.array(start))
    return starts


_DEBYE_POINTWISE_TOL = .01


def _debye_worst_point(measured, fitted):
    """Check the real part everywhere and loss above 0.1% of its peak."""
    loss = np.abs(measured.imag)
    resolved = loss > 1e-3 * loss.max()
    residual = fitted - measured
    real = np.abs(measured.real)
    with np.errstate(divide="ignore", invalid="ignore"):
        real_error = np.where(residual.real == 0, 0., np.abs(residual.real) / real)
        loss_error = np.where(resolved, np.abs(residual.imag) / loss, 0.)
    errors = np.stack((real_error, loss_error))
    errors[~np.isfinite(errors)] = np.inf
    part, index = np.unravel_index(np.argmax(errors), errors.shape)
    return errors[part, index], ("real", "loss")[part], index


def fit_debye(
    freqs: np.ndarray,
    eps_measured: np.ndarray,
    n_poles: int = 1,
    *,
    eps_inf: float | None = None,
    tau: str = "free",
) -> DebyeFitResult:
    """Fit Debye relaxation model to measured permittivity data.

    The real and imaginary residuals are each divided by their table RMS;
    loss below 1e-6 of the real RMS uses the real RMS instead.
    A free ``eps_inf`` is bounded below at 1. Relaxation times lie between
    1/(2*pi*f_hi) and 1/(2*pi*f_lo), with f_lo = max(min(freqs), 1 Hz)
    and f_hi = max(freqs).

    Model:
        eps(f) = eps_inf + sum_k delta_eps_k / (1 + j*2*pi*f*tau_k)

    Parameters
    ----------
    freqs : (N,) array
        Measurement frequencies in Hz.
    eps_measured : (N,) complex array
        Measured complex permittivity.
    n_poles : int
        Number of Debye poles to fit.
    eps_inf : float or None
        If provided, fix the high-frequency permittivity. If None, it is
        included as a free parameter (initialized from the highest-frequency
        measurement), with a lower bound of 1. A fixed value below 1 is
        retained with an AccuracyWarning about the required time step.
    tau : {"free", "placed"}
        "free" (default) optimizes relaxation times with L-BFGS-B.
        A one-pole fit also starts from the largest measured loss.
        Multi-pole fits retry missed points with bounded least squares
        from grid candidates and a pole at the largest loss residual.
        Free fits warn if the weighted RMS residual remains above 0.1.
        "placed" uses log-spaced times including both span ends (the
        geometric centre for one pole) and bounded linear least squares
        for eps_inf and nonnegative pole strengths. Both modes warn above
        1% pointwise error in the real part or in loss above 0.1% of peak loss.

    Returns
    -------
    DebyeFitResult
        Named tuple with ``eps_inf``, ``poles`` (list of DebyePole), and
        ``fit_error`` (RMS complex residual divided by RMS measured magnitude).

    Notes
    -----
    For constant eps' 1.1 and tan delta 0.1 over 1–40 GHz, neither mode
    fits within 10% over 2–20 GHz: at n_poles 3 and 4 the default's worst
    tan delta error is 13.1% and eps' error 15.6%, with eps_inf at 1;
    "placed" gives worst tan delta errors of 15.0% and 14.7%, respectively.
    """
    from scipy.optimize import lsq_linear, minimize
    if not isinstance(tau, str) or tau not in ("free", "placed"):
        raise ValueError('tau must be "free" or "placed"')
    freqs = np.asarray(freqs, dtype=np.float64)
    eps_measured = np.asarray(eps_measured, dtype=np.complex128)

    norm = np.sqrt(np.mean(np.abs(eps_measured) ** 2))
    if norm == 0:
        norm = 1.0

    fit_eps_inf = eps_inf is None

    def _finish(ei, poles, flags, score=None):
        fitted = eval_debye(freqs, ei, poles)
        worst, part, index = _debye_worst_point(eps_measured, fitted)
        if worst > _DEBYE_POINTWISE_TOL:
            flags.append(f"largest pointwise {part} error {100 * worst:.4g}% at "
                         f"{freqs[index]:.12g} Hz exceeds 1%")
        if score is not None and score > 0.1:
            flags.append(f"Debye weighted RMS residual {score:.3g} exceeds 0.1; "
                         "compare eval_debye with the measured permittivity and loss")
        _warn_fit_bounds(ei, free_eps_inf=fit_eps_inf, flags=flags, stacklevel=4,
                         suggest_placed=tau == "free" and n_poles > 0)
        error = float(np.sqrt(np.mean(np.abs(fitted - eps_measured) ** 2)) / norm)
        return DebyeFitResult(float(ei), poles, error)

    if n_poles < 0:
        raise ValueError("n_poles must be nonnegative")
    if n_poles == 0:
        ei = max(_EPS_INF_FLOOR, eps_measured.real.mean()) if fit_eps_inf else eps_inf
        return _finish(ei, [], [])

    w_re, w_im = _fit_weights(eps_measured)
    w_re, w_im = w_re or norm, w_im or norm
    tau_lo = 1.0 / (2 * np.pi * freqs.max())
    tau_hi = 1.0 / (2 * np.pi * max(freqs.min(), 1.0))

    if tau == "placed":
        taus = (np.geomspace(tau_lo, tau_hi, n_poles) if n_poles > 1
                else np.array([np.sqrt(tau_lo * tau_hi)]))
        design = 1 / (1 + 2j * np.pi * freqs[:, None] * taus[None, :])
        if eps_inf is None:
            design = np.column_stack([np.ones(len(freqs)), design])
            target = eps_measured
            lower = np.r_[_EPS_INF_FLOOR, np.zeros(n_poles)]
        else:
            target = eps_measured - eps_inf
            lower = np.zeros(n_poles)
        solution = lsq_linear(
            np.vstack([design.real / w_re, design.imag / w_im]),
            np.r_[target.real / w_re, target.imag / w_im],
            bounds=(lower, np.inf), method="bvls")
        ei = float(solution.x[0]) if eps_inf is None else float(eps_inf)
        strengths = solution.x[1:] if eps_inf is None else solution.x
        poles = [DebyePole(float(d), float(t)) for d, t in zip(strengths, taus)]
        flags = [f"pole {k + 1} delta_eps=0; fewer poles fit this table as well"
                 for k, d in enumerate(strengths) if d == 0]
        return _finish(ei, poles, flags)

    if eps_inf is None:
        idx_max = np.argmax(freqs)
        eps_inf_init = float(np.real(eps_measured[idx_max]))
    else:
        eps_inf_init = eps_inf

    idx_min = np.argmin(freqs)
    eps_static = float(np.real(eps_measured[idx_min]))
    delta_eps_total = max(eps_static - eps_inf_init, 0.1)

    f_min = max(freqs.min(), 1.0)
    f_max = max(freqs.max(), f_min * 10)
    tau_guesses = np.logspace(
        np.log10(1.0 / (2 * np.pi * f_max)),
        np.log10(1.0 / (2 * np.pi * f_min)),
        n_poles,
    )

    x0 = []
    bounds = []

    if fit_eps_inf:
        x0.append(eps_inf_init)
        bounds.append((_EPS_INF_FLOOR, None))

    for k in range(n_poles):
        de_init = delta_eps_total / n_poles
        x0.append(np.log10(max(de_init, 1e-6)))
        bounds.append((np.log10(1e-6), np.log10(1e4)))
        x0.append(np.log10(tau_guesses[k]))
        bounds.append((np.log10(tau_lo), np.log10(tau_hi)))

    x0 = np.array(x0)

    def _unpack(x):
        idx = 0
        if fit_eps_inf:
            ei = x[idx]
            idx += 1
        else:
            ei = eps_inf
        poles_list = []
        for _ in range(n_poles):
            de = 10.0 ** x[idx]
            idx += 1
            tau = 10.0 ** x[idx]
            idx += 1
            poles_list.append((de, tau))
        return ei, poles_list

    def _residual(x):
        return _debye_model(freqs, *_unpack(x)) - eps_measured

    def _objective(x):
        residual = _residual(x)
        return float(np.sqrt(np.mean((residual.real / w_re) ** 2
                                     + (residual.imag / w_im) ** 2)))

    def _fit(start):
        return minimize(_objective, start, method="L-BFGS-B", bounds=bounds,
                        options={"maxiter": 5000, "ftol": 1e-14}).x

    def _score(x):
        value = _objective(x) if np.all(np.isfinite(x)) else np.inf
        return value if np.isfinite(value) else np.inf

    def _search(start):
        found = _fit(start)
        return (start, found, _fit(found)) if np.all(np.isfinite(found)) else (start, found)

    starts = []
    if n_poles == 1:
        start = _debye_peak_start(freqs, eps_measured, eps_inf, x0, bounds)
    else:
        starts = _debye_grid_starts(freqs, eps_measured, n_poles, eps_inf, (w_re, w_im), bounds)
        start = starts[0] if starts else None
    candidates = [*_search(x0)[1:], *(() if start is None else _search(start))]
    best = min(candidates, key=_score)

    fitted = _debye_model(freqs, *_unpack(best))
    worst = _debye_worst_point(eps_measured, fitted)[0]
    if n_poles > 1 and tau_lo < tau_hi and worst > _DEBYE_POINTWISE_TOL:
        from scipy.optimize import least_squares

        def residuals(x):
            delta = _residual(x)
            return np.r_[delta.real / w_re, delta.imag / w_im]

        missing = fitted.imag - eps_measured.imag
        index = np.argmax(np.abs(missing))
        seed = best.copy()
        poles = seed[int(fit_eps_inf):].reshape(n_poles, 2)
        weakest = np.argmin(poles[:, 0])
        poles[weakest] = (np.log10(max(2 * abs(missing[index]), 1e-6)),
                          -np.log10(2 * np.pi * max(freqs[index], 1.)))
        lower, upper = np.array([(lo, hi if hi is not None else np.inf) for lo, hi in bounds]).T
        for initial in (seed, best, *starts):
            result = least_squares(residuals, np.clip(initial, lower, upper),
                                   bounds=(lower, upper), x_scale="jac")
            refined = np.where(result.active_mask < 0, lower, result.x)
            candidates.append(np.where(result.active_mask > 0, upper, refined))

        def rank(x):
            worst = _debye_worst_point(eps_measured, _debye_model(freqs, *_unpack(x)))[0]
            return worst > _DEBYE_POINTWISE_TOL, _score(x)

        best = min(candidates, key=rank)

    ei_opt, poles_opt = _unpack(best)
    debye_poles = [DebyePole(delta_eps=de, tau=tau) for de, tau in poles_opt]

    flags = [f"pole {k + 1} delta_eps={p.delta_eps:g} is at its floor; "
             "fewer poles fit this table as well"
             for k, p in enumerate(debye_poles) if p.delta_eps / 1e-6 - 1 <= 1e-6]
    return _finish(ei_opt, debye_poles, flags, _score(best))


_CONSTANT_LOSS_POLES_PER_DECADE = 2
_CONSTANT_LOSS_MARGIN_DECADES = 0.5
_CONSTANT_LOSS_FIT_POINTS = 400
_CONSTANT_LOSS_CHECK_POINTS = 1601
_CONSTANT_LOSS_TAN_DELTA_TOL = 1e-2
_CONSTANT_LOSS_EPS_REAL_TOL = 5e-3


def _constant_q_permittivity(freqs, eps_r, tan_delta, f_ref):
    """Exact constant-tan-delta permittivity, causal, with eps' = eps_r at f_ref."""
    gamma = np.arctan(tan_delta) / np.pi
    return eps_r * (freqs / f_ref) ** (-2.0 * gamma) * (1.0 - 1j * tan_delta)


def constant_loss_tangent(eps_r: float, tan_delta: float, *, f_ref: float,
                          band: tuple[float, float]) -> DebyeFitResult:
    """Debye poles for a dielectric with a constant loss tangent over a band.

    Use it to give a dielectric its datasheet permittivity and loss tangent
    over a band, in place of a constant ``sigma`` (whose loss tangent falls
    as 1/f)::

        m = constant_loss_tangent(4.04, 0.021, f_ref=2e9, band=(2e9, 5e9))
        sim.add_material("fr4", eps_r=m.eps_inf, debye_poles=m.poles)

    Target: the causal constant-Q model
    ``eps(f) = eps_r / cos(pi*g) * (f/f_ref)**(-2*g) * exp(-1j*pi*g)``
    with ``g = arctan(tan_delta)/pi``. Its loss tangent is ``tan_delta`` at
    every frequency, and ``eps'`` equals ``eps_r`` at ``f_ref``. By
    Kramers-Kronig ``eps'`` cannot then be constant: it falls by a factor
    ``10**(-2*g)``, about ``1 - 1.47*tan_delta``, per decade.

    Relaxation frequencies are log-spaced at 2 per decade from
    ``f_lo/sqrt(10)`` to ``f_hi*sqrt(10)``, so the fit holds at the band
    edges. ``eps_inf >= 1`` and nonnegative pole strengths are solved by
    bounded linear least squares, each part weighted by the target's own
    size (``fit_debye`` weights by the table's RMS instead). Poles of zero
    strength are dropped. A band of D decades takes ``ceil(2*(D+1)) + 1``
    poles.

    Limits. Each pole adds about ten full-grid arrays to a run. With cell
    occupancy traced under ``jax.jit`` or ``jax.vmap``, more than 255
    materials with different poles in one model are refused. A
    laminate drawn to an absorbing face continues through the absorber with
    its poles.

    Parameters
    ----------
    eps_r : float
        Real permittivity at ``f_ref``, at least 1.
    tan_delta : float
        Loss tangent, greater than 0.
    f_ref : float
        Frequency in Hz at which ``eps_r`` is given, greater than 0.
    band : (f_lo, f_hi)
        Band in Hz over which the fit must hold, with 0 < f_lo < f_hi.
        ``f_ref`` and ``band`` are keyword-only.

    Returns
    -------
    DebyeFitResult
        ``eps_inf``, ``poles`` (list of DebyePole) and ``fit_error``, the RMS
        complex residual divided by the RMS target magnitude on the check
        frequencies, as in ``fit_debye``. ``fit_error`` is not the tolerance
        measure: ``eps'`` dominates it, so a 1 % loss-tangent miss on a
        low-loss laminate adds only about 2e-4.

    Raises
    ------
    RfxRefusal
        For an argument outside the ranges above, for a traced argument
        (the fit runs on the host), and when the fit misses its tolerance at
        any of 1601 log-spaced frequencies over the band, a grid distinct
        from the 400 points it is fitted on: the loss tangent within 1 %
        (relative) and ``eps'`` within 0.5 % of the target's
        Kramers-Kronig ``eps'(f)``, not of the datasheet ``eps_r``. A target
        whose ``eps'`` nears 1 in or above the band, such as a large loss
        tangent over many decades, cannot be met.
    """
    from scipy.optimize import lsq_linear
    from rfx.core.jax_utils import is_tracer

    traced = [name for name, value in
              (("eps_r", eps_r), ("tan_delta", tan_delta), ("f_ref", f_ref))
              if is_tracer(value)]
    try:
        band_items: tuple = tuple(band)
    except TypeError:
        band_items = (band,)
    traced += ["band"] if is_tracer(band) or any(map(is_tracer, band_items)) else []
    if traced:
        raise RfxRefusal(
            f"constant_loss_tangent received a traced {', '.join(traced)}: the "
            "fit runs on the host with scipy and cannot be traced; call it with "
            "concrete numbers outside jax.jit, jax.grad or jax.vmap")
    try:
        eps_r = float(eps_r)
        tan_delta = float(tan_delta)
        f_ref = float(f_ref)
    except (TypeError, ValueError) as exc:
        raise RfxRefusal("eps_r, tan_delta and f_ref must be real numbers") from exc
    try:
        f_lo, f_hi = (float(f) for f in band)
    except (TypeError, ValueError) as exc:
        raise RfxRefusal("band must be a pair (f_lo, f_hi) in Hz") from exc
    if not (np.isfinite(eps_r) and eps_r >= _EPS_INF_FLOOR):
        raise RfxRefusal(f"eps_r={eps_r:g} must be at least {_EPS_INF_FLOOR:g}")
    if not (np.isfinite(tan_delta) and tan_delta > 0):
        raise RfxRefusal(f"tan_delta={tan_delta:g} must be greater than 0; "
                         "for a lossless dielectric use add_material(name, eps_r=...)")
    if not (np.isfinite(f_ref) and f_ref > 0):
        raise RfxRefusal(f"f_ref={f_ref:g} Hz must be greater than 0")
    if not (np.isfinite(f_lo) and np.isfinite(f_hi) and 0 < f_lo < f_hi):
        raise RfxRefusal(f"band=({f_lo:g}, {f_hi:g}) Hz must satisfy 0 < f_lo < f_hi")

    freqs = np.geomspace(f_lo, f_hi, _CONSTANT_LOSS_FIT_POINTS)
    target = _constant_q_permittivity(freqs, eps_r, tan_delta, f_ref)
    margin = 10.0 ** _CONSTANT_LOSS_MARGIN_DECADES
    p_lo, p_hi = f_lo / margin, f_hi * margin
    n_poles = int(np.ceil(np.log10(p_hi / p_lo) * _CONSTANT_LOSS_POLES_PER_DECADE)) + 1
    taus = 1.0 / (2.0 * np.pi * np.geomspace(p_lo, p_hi, n_poles))
    design = np.column_stack([np.ones(len(freqs)),
                              1.0 / (1.0 + 2j * np.pi * freqs[:, None] * taus[None, :])])
    w_re = target.real[:, None]
    w_im = np.abs(target.imag)[:, None]
    solution = lsq_linear(
        np.vstack([design.real / w_re, design.imag / w_im]),
        np.r_[np.ones(len(freqs)), -np.ones(len(freqs))],
        bounds=(np.r_[_EPS_INF_FLOOR, np.zeros(n_poles)], np.inf), method="bvls")
    eps_inf = float(solution.x[0])
    poles = [DebyePole(float(d), float(t))
             for d, t in zip(solution.x[1:], taus) if d > 0]

    freqs = np.geomspace(f_lo, f_hi, _CONSTANT_LOSS_CHECK_POINTS)
    target = _constant_q_permittivity(freqs, eps_r, tan_delta, f_ref)
    fitted = _debye_model(freqs, eps_inf, [(p.delta_eps, p.tau) for p in poles])
    tan_error = float(np.max(np.abs((fitted.imag / fitted.real)
                                    / (target.imag / target.real) - 1)))
    real_error = float(np.max(np.abs(fitted.real / target.real - 1)))
    if (tan_error > _CONSTANT_LOSS_TAN_DELTA_TOL
            or real_error > _CONSTANT_LOSS_EPS_REAL_TOL):
        raise RfxRefusal(
            f"constant_loss_tangent(eps_r={eps_r:g}, tan_delta={tan_delta:g}, "
            f"f_ref={f_ref:g}, band=({f_lo:g}, {f_hi:g})) misses its tolerance: "
            f"worst loss-tangent error {100 * tan_error:.3g} % (limit 1 %), worst "
            f"eps' error {100 * real_error:.3g} % (limit 0.5 %); the target's eps' "
            f"spans {target.real.min():.4g} to {target.real.max():.4g} and keeps "
            "falling above the band, while a Debye medium keeps eps' at or above "
            "eps_inf >= 1; narrow the band or give eps_r at a frequency inside it")
    norm = float(np.sqrt(np.mean(np.abs(target) ** 2)))
    error = float(np.sqrt(np.mean(np.abs(fitted - target) ** 2)) / norm)
    return DebyeFitResult(eps_inf, poles, error)


def _lorentz_model(freqs: np.ndarray, eps_inf: float,
                   poles: list[tuple[float, float, float]]) -> np.ndarray:
    """Evaluate Lorentz model at given frequencies.

    Parameters
    ----------
    freqs : (N,) array of frequencies in Hz
    eps_inf : high-frequency permittivity
    poles : list of (delta_eps, omega_0, gamma) tuples

    Returns
    -------
    eps_complex : (N,) complex array
    """
    omega = 2.0 * np.pi * freqs
    eps = np.full_like(omega, eps_inf, dtype=complex)
    for delta_eps, omega_0, gamma in poles:
        eps = eps + (delta_eps * omega_0 ** 2 /
                     (omega_0 ** 2 - omega ** 2 + 1j * omega * gamma))
    return eps


def _single_lorentz_estimate(freqs, susceptibility, f_max):
    """Solve χ(a − u² + i b u) = c with u = f/f_max and c = a Δε.

    The coefficients a = (f₀/f_max)² and b = γ/(2π f_max) are real.
    Return log10(Δε, ω₀, γ) only for an identifiable passive oscillator.
    """
    u = freqs / f_max
    chi = susceptibility
    design = np.column_stack((chi, 1j * u * chi, -np.ones_like(u)))
    rhs = u**2 * chi
    if not (np.isfinite(design).all() and np.isfinite(rhs).all()):
        return None
    try:
        coeffs, _, rank, _ = np.linalg.lstsq(
            np.vstack((design.real, design.imag)),
            np.concatenate((rhs.real, rhs.imag)), rcond=None)
    except np.linalg.LinAlgError:
        return None
    if rank != 3 or not np.all(np.isfinite(coeffs) & (coeffs > 0)):
        return None
    log_a, log_b, log_c = np.log10(coeffs)
    scale = np.log10(2 * np.pi * f_max)
    return np.array([log_c - log_a, scale + log_a / 2, scale + log_b])


def _lorentz_linear_start(freqs, eps_measured, n_poles, eps_inf, weights, bounds, passes=4):
    """Resonances from a ratio of two real polynomials in i f, then nonnegative strengths.

    A sum of oscillators is such a ratio, so an exact table gives its own
    resonances back. Each pass divides by the last denominator, so that the
    residual of a measured table counts as in the fit.
    """
    from scipy.optimize import nnls
    if not np.all(np.isfinite(eps_measured)):
        return None
    f_max = freqs.max()
    powers = (1j * freqs / f_max)[:, None] ** np.arange(2 * n_poles + 1)
    target = eps_measured if eps_inf is None else eps_measured - eps_inf
    numerator = powers if eps_inf is None else powers[:, :2 * n_poles - 1]
    w_re, w_im = weights
    scale = np.ones(len(freqs))
    try:
        for _ in range(passes):
            rows = np.column_stack((numerator, -target[:, None] * powers[:, :-1], target * powers[:, -1])) / scale[:, None]
            rows = np.vstack((rows.real / w_re, rows.imag / w_im))
            size = np.linalg.norm(rows[:, :-1], axis=0)
            size[size == 0] = 1.
            solved = np.linalg.lstsq(rows[:, :-1] / size, rows[:, -1], rcond=None)[0] / size
            denominator = np.append(solved[numerator.shape[1]:], 1.)
            scale = np.abs(powers @ denominator)
            if not np.all(np.isfinite(scale) & (scale > 0)):
                return None
        roots = np.roots(denominator[::-1])
        real = np.sort(-roots[roots.imag == 0].real)
        pairs = [(abs(r), -2 * r.real) for r in roots[roots.imag > 0]]
        pairs += [(np.sqrt(a * b), a + b) for a, b in zip(real[::2], real[1::2]) if a > 0]
        if len(pairs) != n_poles:
            return None
        lows, highs = np.asarray(bounds[-3:]).T
        resonances = [(np.clip(np.log10(2 * np.pi * f_max * w), lows[1], highs[1]),
                       np.clip(np.log10(2 * np.pi * f_max * max(g, 1e-12)), lows[2], highs[2])) for w, g in sorted(pairs)]
        columns = [_lorentz_model(freqs, 0., [(1., 10. ** w, 10. ** g)]) for w, g in resonances]
        if eps_inf is None:
            columns, target = [np.ones(len(freqs)), *columns], target - _EPS_INF_FLOOR
        table = np.column_stack((*columns, target))
        table = np.vstack((table.real / w_re, table.imag / w_im))
        strengths = nnls(table[:, :-1], table[:, -1])[0]
    except (np.linalg.LinAlgError, RuntimeError, ValueError):
        return None
    start = [] if eps_inf is not None else [_EPS_INF_FLOOR + strengths[0]]
    for strength, (w, g) in zip(strengths[len(start):], resonances):
        start += [np.log10(np.clip(strength, 1e-4, 1e4)), w, g]
    return np.array(start)


def fit_lorentz(
    freqs: np.ndarray,
    eps_measured: np.ndarray,
    n_poles: int = 1,
    *,
    eps_inf: float | None = None,
) -> LorentzFitResult:
    """Fit Lorentz oscillator model to measured permittivity data.

    Uses ``scipy.optimize.minimize`` (L-BFGS-B) to find optimal Lorentz
    pole parameters. Real and imaginary residuals are divided by their table
    RMS; loss below 1e-6 of the real RMS uses the real RMS instead.
    With f_lo = max(min(freqs), 1 Hz) and f_hi = max(freqs), resonances
    lie in [2*pi*f_lo, 2*pi*f_hi], damping in [0.001*2*pi*f_lo,
    10*2*pi*f_hi], and pole strengths in [1e-4, 1e4].
    A comb of log-spaced resonances covers the span with
    max(1, ceil(ln(f_hi/f_lo)/(2*ln(1.1)))) starts; the lowest objective
    wins, with relative ties within 1e-12 retaining the first start.
    The fit also tests an estimate from the full complex table before and
    after refinement: a table that is an exact sum of ``n_poles`` oscillators
    within the bounds, each with damping below twice its resonance, gives them
    back. Overdamped oscillators are not unique: two different sums can be the
    same table, and the fit returns one that follows it.
    An AccuracyWarning reports a fit whose weighted RMS residual exceeds
    0.1, and bounds that prevent recovery of an otherwise exact single pole.

    Model:
        eps(f) = eps_inf + sum_k delta_eps_k * omega_k^2 /
                 (omega_k^2 - omega^2 + j*omega*gamma_k)

    Parameters
    ----------
    freqs : (N,) array
        Measurement frequencies in Hz.
    eps_measured : (N,) complex array
        Measured complex permittivity.
    n_poles : int
        Number of Lorentz poles to fit.
    eps_inf : float or None
        If provided, fix the high-frequency permittivity. If None, it is
        included as a free parameter bounded below at 1. A fixed value
        below 1 is retained with an AccuracyWarning about the time step.

    Returns
    -------
    LorentzFitResult
        Named tuple with ``eps_inf``, ``poles`` (list of LorentzPole), and
        ``fit_error`` (RMS complex residual divided by RMS measured magnitude).

    Raises
    ------
    ValueError
        If the table has no frequency span after clipping f_lo to 1 Hz.

    Notes
    -----
    For constant eps' 1.1 and tan delta 0.1 over 1–40 GHz, the worst
    errors over 2–20 GHz at n_poles 2 and 3 are 13.6% and 14.6% in
    tan delta, and 12.8% and 11.6% in eps', with eps_inf at 1.
    A resonance above the table is held at its top frequency: on a
    1–10 GHz table of a 15 GHz resonance, the worst errors over the
    table are 25% in eps' and 46% in tan delta.
    """
    from scipy.optimize import minimize
    freqs = np.asarray(freqs, dtype=np.float64)
    eps_measured = np.asarray(eps_measured, dtype=np.complex128)

    norm = np.sqrt(np.mean(np.abs(eps_measured) ** 2))
    if norm == 0:
        norm = 1.0

    fit_eps_inf = eps_inf is None
    if eps_inf is None:
        idx_max = np.argmax(freqs)
        eps_inf_init = float(np.real(eps_measured[idx_max]))
    else:
        eps_inf_init = eps_inf

    f_min = max(freqs.min(), 1.0)
    f_max = freqs.max()
    if f_max <= f_min:
        raise ValueError("frequency span must have f_hi > f_lo after the 1 Hz clip")
    omega_min = 2 * np.pi * f_min
    omega_max = 2 * np.pi * f_max
    omega_guesses = np.logspace(
        np.log10(omega_min), np.log10(omega_max), n_poles
    )

    x0 = []
    bounds = []

    if fit_eps_inf:
        x0.append(eps_inf_init)
        bounds.append((_EPS_INF_FLOOR, None))

    for k in range(n_poles):
        x0.append(np.log10(1.0))
        bounds.append((np.log10(1e-4), np.log10(1e4)))
        x0.append(np.log10(omega_guesses[k]))
        bounds.append((np.log10(omega_min), np.log10(omega_max)))
        x0.append(np.log10(omega_guesses[k] * 0.1))
        bounds.append((np.log10(omega_min * 0.001), np.log10(omega_max * 10)))

    x0 = np.array(x0)

    def _unpack(x):
        idx = 0
        if fit_eps_inf:
            ei = x[idx]
            idx += 1
        else:
            ei = eps_inf
        poles_list = []
        for _ in range(n_poles):
            de = 10.0 ** x[idx]
            idx += 1
            w0 = 10.0 ** x[idx]
            idx += 1
            gam = 10.0 ** x[idx]
            idx += 1
            poles_list.append((de, w0, gam))
        return ei, poles_list

    w_re, w_im = _fit_weights(eps_measured)

    def _objective(x):
        ei, poles_list = _unpack(x)
        eps_model = _lorentz_model(freqs, ei, poles_list)
        residual = eps_model - eps_measured
        return float(np.sqrt(np.mean((residual.real / w_re) ** 2
                                     + (residual.imag / w_im) ** 2)))

    def _fit(start):
        return minimize(_objective, start, method="L-BFGS-B", bounds=bounds,
                        options={"maxiter": 5000, "ftol": 1e-14})

    starts = max(1, int(np.ceil(np.log(f_max / f_min) / (2 * np.log(1.1)))))
    results = []
    for k in range(starts):
        x_init = x0.copy()
        for j in range(n_poles):
            w0 = omega_min * (omega_max / omega_min) ** ((j + (k + 0.5) / starts) / n_poles)
            idx = int(fit_eps_inf) + 3 * j
            x_init[idx:idx + 3] = [np.log10(1.0), np.log10(w0), np.log10(w0 * 0.1)]
        results.append(_fit(x_init))

    estimate = None
    outside = None
    if n_poles == 1 and eps_inf is not None:
        estimate = _single_lorentz_estimate(freqs, eps_measured - eps_inf, f_max)
    if estimate is None:
        candidates = [(res.x, res.fun) for res in results]
        start = None
        if n_poles > 1 or eps_inf is None:
            start = _lorentz_linear_start(freqs, eps_measured, n_poles, eps_inf, (w_re, w_im), bounds)
        if start is not None:
            candidates += [(x, _objective(x)) for x in (start, _fit(start).x)]
    else:
        start = np.clip(estimate, *np.asarray(bounds).T)
        if not np.array_equal(start, estimate):
            outside = estimate
        points = [res.x for res in results] + [start, _fit(start).x]
        candidates = [(x, _objective(x)) for x in points]

    best_x, best_score = None, np.inf
    for x, score in candidates:
        if np.isfinite(score) and (best_x is None or score < best_score * (1 - 1e-12)):
            best_x, best_score = x, score
    if best_x is None:
        raise ValueError("Lorentz fit failed to find a finite residual")

    ei_opt, poles_opt = _unpack(best_x)

    lorentz_poles = [
        LorentzPole(omega_0=w0, delta=gam / 2.0, kappa=de * w0 ** 2)
        for de, w0, gam in poles_opt
    ]

    flags = [f"pole {k + 1} delta_eps={de:g} is at its floor. "
             "Check the fitted loss against the measured table"
             for k, (de, _, _) in enumerate(poles_opt) if de / 1e-4 - 1 <= 1e-6]
    if outside is not None and best_score > 1e-8 and _objective(outside) <= 1e-8:
        flags.append("Lorentz fit failed to recover the single pole within the fit bounds")
    if best_score > 0.1:
        flags.append(f"Lorentz weighted RMS residual {best_score:.3g} exceeds 0.1; "
                     "compare eval_lorentz with the measured permittivity and loss")
    _warn_fit_bounds(ei_opt, free_eps_inf=fit_eps_inf, flags=flags)

    eps_fitted = _lorentz_model(freqs, ei_opt, poles_opt)
    fit_err = float(np.sqrt(np.mean(np.abs(eps_fitted - eps_measured) ** 2)) / norm)

    return LorentzFitResult(eps_inf=float(ei_opt), poles=lorentz_poles,
                            fit_error=fit_err)


def eval_debye(freqs: np.ndarray, eps_inf: float,
               poles: list[DebyePole]) -> np.ndarray:
    """Evaluate a Debye model at given frequencies.

    Parameters
    ----------
    freqs : (N,) array in Hz
    eps_inf : high-frequency permittivity
    poles : list of DebyePole

    Returns
    -------
    eps_complex : (N,) complex array
    """
    return _debye_model(freqs, eps_inf,
                        [(p.delta_eps, p.tau) for p in poles])


def eval_lorentz(freqs: np.ndarray, eps_inf: float,
                 poles: list[LorentzPole]) -> np.ndarray:
    """Evaluate a Lorentz or Drude pole model at given frequencies.

    Parameters
    ----------
    freqs : (N,) array in Hz
    eps_inf : high-frequency permittivity
    poles : list of LorentzPole (``lorentz_pole`` or ``drude_pole``; a Drude
        pole has ``omega_0 == 0`` and gives eps_inf - omega_p^2 / (w^2 - j*gamma*w))

    Returns
    -------
    eps_complex : (N,) complex array
    """
    from rfx.materials.pole_map import refuse_maps
    refuse_maps(poles, "material_fit.eval_lorentz")
    omega = 2.0 * np.pi * np.asarray(freqs, dtype=float)
    eps = np.full(omega.shape, eps_inf, dtype=complex)
    for p in poles:
        from rfx.materials.relative_strength import RelativeStrength
        kappa = p.kappa.si if isinstance(p.kappa, RelativeStrength) else p.kappa
        eps = eps + kappa / (p.omega_0 ** 2 - omega ** 2 + 2j * p.delta * omega)
    return eps


def plot_material_fit(
    freqs: np.ndarray,
    eps_measured: np.ndarray,
    eps_fitted: np.ndarray,
    *,
    ax: object | None = None,
) -> object:
    """Plot measured vs fitted complex permittivity.

    Creates a two-panel plot showing real and imaginary parts of permittivity
    as a function of frequency.

    Parameters
    ----------
    freqs : (N,) array
        Frequencies in Hz.
    eps_measured : (N,) complex array
        Measured permittivity.
    eps_fitted : (N,) complex array
        Fitted permittivity from the model.
    ax : matplotlib Axes or None
        If None, a new figure with two subplots is created.

    Returns
    -------
    fig : matplotlib Figure
    """
    plt = _pyplot()

    freqs = np.asarray(freqs)
    eps_measured = np.asarray(eps_measured)
    eps_fitted = np.asarray(eps_fitted)

    f_ghz = freqs / _DISPLAY_HZ_PER_GHZ

    if ax is None:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    else:
        fig = ax.get_figure()
        ax1 = ax
        ax2 = None

    ax1.plot(f_ghz, np.real(eps_measured), "o", ms=4, label="Measured",
             alpha=0.7)
    ax1.plot(f_ghz, np.real(eps_fitted), "-", lw=2, label="Fitted")
    ax1.set_xlabel("Frequency (GHz)")
    ax1.set_ylabel(r"$\varepsilon'$ (real)")
    ax1.set_title("Real permittivity")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    if ax2 is not None:
        ax2.plot(f_ghz, -np.imag(eps_measured), "o", ms=4, label="Measured",
                 alpha=0.7)
        ax2.plot(f_ghz, -np.imag(eps_fitted), "-", lw=2, label="Fitted")
        ax2.set_xlabel("Frequency (GHz)")
        ax2.set_ylabel(r"$\varepsilon''$ (loss)")
        ax2.set_title("Imaginary permittivity")
        ax2.legend()
        ax2.grid(True, alpha=0.3)

    fig.tight_layout()
    return fig
