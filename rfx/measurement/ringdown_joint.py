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
    """Backward-compatible pole/mask pair carrying the extracted J roles."""

    def __new__(cls, poles, completion, role):
        value = super().__new__(cls, (poles, completion))
        value.role = role
        return value


def extracted_joint(found, guard, n_record, unit_tol):
    """One pencil's guarded K followed by every finite discarded-growing G."""
    from rfx import ringdown as rd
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


def identify_completion_poles(series, dt, n_start, n_stop, *, n_record, freq_max,
                              guard=.9, sv_rel=1e-6, unit_tol=1e-6):
    """Return J, its tail mask and role without a reporting residue refit."""
    from rfx import ringdown as rd

    found = rd._extract_identification(series, dt, n_start, n_stop,
        freq_max=freq_max, guard=guard, sv_rel=sv_rel, unit_tol=unit_tol)
    s, complete, role, _ = extracted_joint(found, guard, n_record, unit_tol)
    try:
        rd._check_identification_memory(len(found.window), found.retained.shape, r=len(s),
            bound=rd.IDENTIFY_MEMORY_BOUND_BYTES, pencil_parameter=rd.PENCIL_PARAMETER)
    except rd.IdentificationMemoryRefused as exc:
        exc.args = (f'joint-pole-capacity: {exc}',)
        raise
    return JointPoleExtraction(s, complete, role)


def identify(series, dt, n_start, n_stop, *, freq_max, guard=.9,
             sv_rel=1e-6, unit_tol=1e-6, svd='full'):
    """Fit both objectives once on J; D1 keeps the old kept-only completion."""
    from rfx import ringdown as rd

    found = rd._extract_identification(series, dt, n_start, n_stop,
        freq_max=freq_max, guard=guard, sv_rel=sv_rel, unit_tol=unit_tol, svd=svd)
    win, retained, factors, D, dt, freq_max, n_start, extracted = found
    s, complete, role, dropped = extracted_joint(found, guard, len(series), unit_tol)
    nk = int(np.sum(role == 0))
    try:
        if factors:
            rd._check_identification_memory(len(win), retained.shape, r=len(s),
                bound=rd.IDENTIFY_MEMORY_BOUND_BYTES, pencil_parameter=rd.PENCIL_PARAMETER)
        rd._check_identification_memory(len(win), retained.shape, r=len(s),
            bound=rd.IDENTIFY_MEMORY_BOUND_BYTES, pencil_parameter=rd.PENCIL_PARAMETER,
            **({'factors': factors} if factors else {}))
    except rd.IdentificationMemoryRefused as exc:
        exc.args = (f'joint-pole-capacity: {exc}',)
        raise
    record = fit_joint_coefficients(win, s, dt, factors, n_start, retained, role, complete)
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


def fit_joint_coefficients(win, s, dt, factors, n_start, retained, role, complete):
    """One bounded coefficient record for the supplied canonical joint set."""
    from rfx import ringdown as rd

    if factors:
        from rfx.measurement.residue_domain import _ResidueDomain
        try:
            filtered = rd._fit_host_residue_domain(win, s, dt, factors=factors,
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
    sigma, identified = conditional_diagnostics(win, s, dt, factors, filtered)
    reference = np.where(s.real > 0, (len(win)-1)*dt, 0.)
    return JointCoefficients(filtered, raw, sigma, identified, role, reference,
                               np.ones(len(s), bool), complete, n_start, dt, tuple(factors))


def conditional_diagnostics(y, s, dt, factors, coefficients):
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
    from rfx import ringdown as rd
    estimate = 64*n*len(s)+128*m*len(s)+1024*n
    if m <= len(s) or estimate > rd.IDENTIFY_MEMORY_BOUND_BYTES:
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


def traced_raw(y, s, dt, mask):
    """Raw joint LS with both moving-basis terms and bounded references.

    The supplied pole tangent includes G's filtered implicit pencil step.
    The refit's reference term and final transport differentiate together.
    """
    import jax
    import jax.numpy as jnp

    from rfx.measurement import ringdown_blocked as b

    frozen = jax.lax.stop_gradient(s)
    geometry = b._filtered_geometry(frozen, dt, len(y), ())
    plan = b._block_plan(len(y), 2*s.size+y.shape[1], s.dtype)
    blocks, norms, _, finite = b._filtered_factor(jax.lax.stop_gradient(y), frozen, dt, mask, geometry, plan)
    blocks = jax.tree_util.tree_map(jax.lax.stop_gradient, blocks)
    r, _, rhs, _, _, nb, _ = blocks
    rank = b._filtered_rank(r, mask, len(y)) & jnp.all((mask == 0) | (norms > 0))
    safe_r = jnp.where(rank & finite, r, jnp.eye(s.size, dtype=s.dtype))
    blocks = (safe_r, *blocks[1:])
    c0 = jax.lax.stop_gradient(b._filtered_coefficients(safe_r, rhs, nb, mask))
    c = b._filtered_refit(y, s, frozen, dt, mask, geometry, blocks, c0, plan)
    from rfx.ringdown._jax import STATUS_JOINT_BASIS_RANK, STATUS_TRACED_FIT_NONFINITE
    status = jnp.where(~finite | ~jnp.all(jnp.isfinite(c)), STATUS_TRACED_FIT_NONFINITE,
                       jnp.where(~rank, STATUS_JOINT_BASIS_RANK, 0))
    return c, status.astype(jnp.int32)


def traced_diagnostics(y, s, dt, factors, coefficients, active):
    """Frozen diagnostic covariance in double precision, outside the AD graph.

    Words preserve x64 across callback threads. No poles are extracted and
    no coefficient table is refitted by this diagnostic operation.
    """
    import jax
    import jax.numpy as jnp

    real = np.dtype(coefficients.real.dtype)
    complex_dtype = np.dtype(coefficients.dtype)
    shape = coefficients.shape
    words_per_real = real.itemsize//4

    def encode(value):
        return jax.lax.stop_gradient(value).view(jnp.uint32)

    def decode(value, dtype, target):
        return np.ascontiguousarray(value).view(dtype).reshape(target)

    def host(yw, sw, cw, mask):
        window = decode(yw, np.dtype(y.dtype), y.shape)
        poles = decode(sw, complex_dtype, s.shape)
        values = decode(cw, complex_dtype, shape)
        used = np.asarray(mask, bool)
        sigma = np.zeros(shape, real)
        identified = np.zeros(shape, bool)
        if np.any(used):
            sigma[used], identified[used] = conditional_diagnostics(
                window, poles[used], dt, factors, values[used])
        result = np.ascontiguousarray(sigma).view(np.uint32)
        return result.reshape(shape+(() if words_per_real == 1 else (words_per_real,))), identified

    sizes = (jax.ShapeDtypeStruct(shape+(() if words_per_real == 1 else (words_per_real,)), jnp.uint32),
             jax.ShapeDtypeStruct(shape, jnp.bool_))
    from rfx.ringdown._jax import _callback_keywords
    words, identified = jax.pure_callback(host, sizes, encode(y), encode(s), encode(coefficients),
                                         jax.lax.stop_gradient(active), **_callback_keywords())
    return jax.lax.bitcast_convert_type(words, coefficients.real.dtype), identified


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
