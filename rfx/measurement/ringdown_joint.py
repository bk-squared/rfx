"""Canonical joint extraction and the two role-specific residue objectives."""

from typing import NamedTuple

import numpy as np


class JointCoefficients(NamedTuple):
    """Bounded start/end residues conditional on the extracted joint poles.

    Filtered coefficients supply kept completion, amplitude and nondecaying
    content. Raw coefficients supply discarded-growing amplitude and content.
    Sigma and identified are conditional diagnostics, never admission inputs.
    Role 0 is kept, role 1 discarded-growing, role -1 padding.
    """

    filtered: object
    raw: object
    sigma: object
    identified: object
    role: object
    reference: object
    active: object
    completion: object
    n_ref: object = 0
    dt: object = 1.
    factors: tuple = ()

    @property
    def provenance(self):
        return ('filtered-joint-window', 'raw-joint-window')


class JointPoleExtraction(tuple):
    """Pole/mask pair with joint roles and separate derivative-only poles."""

    role: object
    s_guard: object

    def __new__(cls, poles, completion, role, *, s_guard=()):
        value = super().__new__(cls, (poles, completion))
        value.role = role
        value.s_guard = s_guard
        return value


def extracted_joint(found, guard, n_record, unit_tol, *, context):
    """One pencil's guarded K followed by every finite discarded-growing G."""
    rd = context
    from rfx.measurement.ringdown_resolution import completion_poles

    lam, _rank, growing, _invalid, _singular = found.extracted
    kept, dropped = rd._to_original_rate(lam, found.D, found.dt, guard)
    growing = np.asarray(growing, np.complex128)
    growing = growing[np.isfinite(growing) & (np.abs(growing) > 0)]
    s_growing = np.log(growing)/(found.D*found.dt)
    _, complete = completion_poles(rd._CompletionPoleView(kept, found.dt, found.D), n_record, unit_tol)
    s = np.concatenate((kept, s_growing))
    role = np.r_[np.zeros(len(kept), np.int32), np.ones(len(s_growing), np.int32)]
    return s, np.r_[complete, np.zeros(len(s_growing), bool)], role, dropped


def _check_joint_fit_memory(found, rank, *, context):
    """Balanced QR blocks can be larger on the shorter, filtered window."""
    rd = context
    n_win, shape = len(found.window), found.retained.shape
    bound = rd.IDENTIFY_MEMORY_BOUND_BYTES
    try:
        rd._check_identification_memory(n_win, shape, r=rank, bound=bound,
                                        pencil_parameter=rd.PENCIL_PARAMETER)
        if found.factors:
            rd._check_identification_memory(n_win, shape, r=rank, bound=bound,
                                            pencil_parameter=rd.PENCIL_PARAMETER,
                                            factors=found.factors)
    except rd.IdentificationMemoryRefused as exc:
        exc.args = (f'joint-pole-capacity: {exc}',)
        raise


def identify_completion_poles(series, dt, n_start, n_stop, *, n_record, freq_max,
                              guard=.9, sv_rel=1e-6, unit_tol=1e-6, context):
    """Return J, its tail mask and role without a reporting residue refit."""
    rd = context

    found = rd._extract_identification(series, dt, n_start, n_stop,
        freq_max=freq_max, guard=guard, sv_rel=sv_rel, unit_tol=unit_tol)
    s, complete, role, _ = extracted_joint(found, guard, n_record, unit_tol, context=rd)
    _check_joint_fit_memory(found, len(s), context=rd)
    s_guard = np.empty(0, np.complex128)
    if guard is not None and found.D > 1:
        lam = np.asarray(found.extracted[0], np.complex128)
        outside = np.abs(np.angle(lam)) > float(guard)*np.pi
        s_guard = np.log(lam[outside])/(found.D*found.dt)
    return JointPoleExtraction(s, complete, role, s_guard=s_guard)


def identify(series, dt, n_start, n_stop, *, freq_max, guard=.9,
             sv_rel=1e-6, unit_tol=1e-6, svd='full', thin=False, context):
    """Fit both objectives once on J; D1 keeps the old kept-only completion."""
    rd = context

    found = rd._extract_identification(series, dt, n_start, n_stop,
        freq_max=freq_max, guard=guard, sv_rel=sv_rel, unit_tol=unit_tol, svd=svd, **({'thin': True} if thin else {}))
    win, retained, factors, D, dt, freq_max, n_start, extracted = found
    s, complete, role, dropped = extracted_joint(found, guard, len(series), unit_tol, context=rd)
    nk = int(np.sum(role == 0))
    _check_joint_fit_memory(found, len(s), context=rd)
    record = fit_joint_coefficients(win, s, dt, factors, n_start, retained, role, complete,
        fit_host=rd._fit_host_residue_domain, memory_bound=rd.IDENTIFY_MEMORY_BOUND_BYTES)
    filtered, raw, reference = record.filtered, record.raw, record.reference
    c = filtered[:nk]*np.exp(-s[:nk]*reference[:nk])[:, None]
    if not factors:
        c = rd._fit_residues(win, s[:nk], dt)
    rms = np.sqrt(np.mean(np.abs(win)**2, axis=0))
    safe = np.where(rms > 0, rms, 1.)
    amplitude = np.max(np.abs(c)/safe, axis=1) if nk else np.zeros(0)
    growing_amplitude = np.max(np.abs(raw[nk:])/safe, axis=1) if len(s) > nk else np.zeros(0)
    _, rank, _, invalid, singular = extracted
    return rd.RingdownModel(s=s[:nk], c=c, n_ref=n_start, dt=dt, freq_max=freq_max,
        guard=None if guard is None else float(guard), factors=factors, D=D,
        rank=int(rank), n_window=len(win), n_decimated=len(retained),
        n_growing_discarded=len(s)-nk, n_invalid=int(invalid), n_guard_dropped=dropped,
        singular_values=singular, amplitude=amplitude, s_growing=s[nk:],
        growing_amplitude=growing_amplitude, window_rms=rms, coefficient_record=record)


def fit_joint_coefficients(win, s, dt, factors, n_start, retained, role, complete, *,
                           fit_host, memory_bound):
    """One bounded coefficient record for the supplied canonical joint set."""
    if factors:
        from rfx.measurement.residue_domain import _ResidueDomain
        try:
            filtered = fit_host(win, s, dt, factors=factors,
                n_ref=n_start, retained=retained, column_reference=True).coefficients
            _ResidueDomain(win, win, (), dt, n_start)._check_rank(s, np.ones(len(s)), 1)
        except ValueError as exc:
            if 'rank' in str(exc):
                exc.args = (f'joint-basis-rank-loss: {exc}',)
            raise
    else:
        from rfx.measurement.matrix_pencil import _fit_residues
        filtered = _fit_residues(win, s, dt, column_reference=True)
    from rfx.measurement.matrix_pencil import _fit_residues
    raw = _fit_residues(win, s, dt, column_reference=True) if factors else filtered
    sigma, identified = conditional_diagnostics(win, s, dt, factors, filtered, memory_bound=memory_bound)
    reference = np.where(s.real > 0, (len(win)-1)*dt, 0.)
    return JointCoefficients(filtered, raw, sigma, identified, role, reference,
                               np.ones(len(s), bool), complete, n_start, dt, tuple(factors))


def conditional_diagnostics(y, s, dt, factors, coefficients, *, memory_bound=4 * 2**30):
    """Full correlated conditional innovation covariance, with actual F F^H.

    The sparse finite-window FIR operator includes every trim. Diagnostics
    unavailable from exhausted noise degrees of freedom remain NaN for B.
    Factor 1 explicitly bypasses classification and uncertainty estimation.
    """
    from scipy import sparse
    from scipy.signal import firwin

    from rfx.measurement.residue_domain import _ResidueDomain

    if not factors:
        return np.zeros_like(coefficients.real), np.ones(coefficients.shape, bool)
    if not len(s):
        return np.zeros_like(coefficients.real), np.zeros(coefficients.shape, bool)
    if not (np.isfinite(y).all() and np.isfinite(s).all() and np.isfinite(coefficients).all()):
        return np.full(coefficients.shape, np.nan), np.zeros(coefficients.shape, bool)
    n = len(y)
    m = n
    for factor in factors:
        m = (m+factor-1)//factor-20
    estimate = 64*n*len(s)+128*m*len(s)+1024*n
    if m <= len(s) or estimate > memory_bound:
        return np.full(coefficients.shape, np.nan), np.zeros(coefficients.shape, bool)
    f = sparse.eye(n, format='csr')
    for q in factors:
        m = (n+q-1)//q-20
        taps = firwin(20*q+1, 1/q, window='hamming')
        rows = np.repeat(np.arange(m), len(taps))
        cols = (np.arange(m)[:, None]*q+np.arange(len(taps))).ravel()
        f = sparse.csr_matrix((np.tile(taps, m), (rows, cols)), shape=(m, n))@f
        n = m
    b = f@y
    gain, stride, _ = _ResidueDomain(y, b, factors, dt, 0)._gain(s)
    reference = np.where(s.real > 0, (n-1)*stride*dt, 0.)
    a = np.exp((np.arange(n)[:, None]*stride*dt-reference)*s)
    norms = np.linalg.norm(a, axis=0)
    q, r = np.linalg.qr(a/norms, mode='reduced')
    inverse = np.linalg.solve(r, q.conj().T)/norms[:, None]
    l = inverse/gain[:, None]
    qf = np.asarray(f.T@q.conj()).T
    energy = float(f.multiply(f).sum())
    tau = energy-np.sum(np.abs(qf)**2)
    if tau <= np.finfo(float).eps*energy:
        return np.full(coefficients.shape, np.nan), np.zeros(coefficients.shape, bool)
    residual = b-a@(gain[:, None]*coefficients)
    variance = np.maximum(np.sum(np.abs(residual)**2, axis=0)/tau,
        (np.finfo(float).eps*np.max(np.abs(y), axis=0))**2/3)
    lf = np.asarray(f.T@l.T).T
    sigma = np.sqrt(np.sum(np.abs(lf)**2, axis=1)[:, None]*variance)
    identified = np.abs(coefficients) > 3*sigma
    if np.isrealobj(y):
        for k, pole in enumerate(s):
            partners = np.flatnonzero(np.abs(s-pole.conjugate()) <= 32*np.finfo(float).eps*max(1., abs(pole)))
            for other in partners:
                identified[k] = identified[other] = identified[k] & identified[other]
    return sigma, identified


def expand_model_channels(model, active, channels):
    """Restore inactive witness channels in both tables without another fit."""
    from dataclasses import replace

    def expand(value):
        result = np.zeros((len(value), channels), value.dtype)
        result[:, active] = value
        return result

    record = model.coefficient_record
    if record is not None:
        record = record._replace(filtered=expand(record.filtered), raw=expand(record.raw),
                                 sigma=expand(record.sigma), identified=expand(record.identified))
    return replace(model, c=expand(model.c), coefficient_record=record)


def gradient_boundary(result):
    """Name a frozen classification or sign-reference boundary at the primal."""
    from rfx.core.jax_utils import is_tracer

    records = getattr(result, '_coefficient_records', None)
    if records is None:
        return None
    for poles, record in zip((result.poles, result.poles_long), records):
        if record is None or is_tracer(poles) or is_tracer(record.sigma):
            continue
        if np.any(np.asarray(record.active) & (np.asarray(poles).real == 0)):
            return 'rank-or-reference-boundary'
        equality = np.abs(np.asarray(record.filtered)) == 3*np.asarray(record.sigma)
        if record.factors and np.any(np.asarray(record.active)[:, None] & equality):
            return 'classification-boundary'
    return None
