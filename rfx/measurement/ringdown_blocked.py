"""Time-blocked QR and frozen first derivatives of a completion window."""

from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp

from rfx.measurement._block_plan import block_plan
from rfx._internal._precision import HIGHEST
from rfx.core.jax_utils import complex_solve_triangular

_BLOCK_TARGET_BYTES = 8 * 2**20


def _block_plan(length, width, dtype):
    """Balance the target's block count, capped at length // width (minimum one).

    Every real block has at least width rows when length permits; sizes differ
    by at most one. Shorter windows form one block. Read the target at call
    time; a jitted call keeps its traced plan.
    """
    return block_plan(length, width, _BLOCK_TARGET_BYTES, jnp.dtype(dtype).itemsize)


def _rows(s, dt, start, size, length, mask):
    """Reproduce _basis's window-relative working-precision times, including padding."""
    from rfx.ringdown._jax import working_dtypes

    rdt, _ = working_dtypes()
    indices = start + jnp.arange(size)
    t = indices.astype(rdt) * dt
    valid = indices < length
    basis = jnp.exp(t[:, None] * s[None, :]) * mask[None, :]
    basis = jnp.where(valid[:, None], basis, 0)
    return basis, t[:, None] * basis


def _tri(r, b, *, adjoint=False):
    return complex_solve_triangular(jnp.conj(r).T if adjoint else r, b, lower=adjoint)


def _norms(s, dt, mask, plan):
    size = max(stop - start for start, stop in plan)
    k = s.size

    def body(carry, window):
        start, stop = window
        b, tb = _rows(s, dt, start, size, stop, mask)
        return (carry[0] + jnp.sum(jnp.abs(b)**2, axis=0),
                carry[1] + jnp.sum(jnp.abs(tb)**2, axis=0)), None

    sums, _ = jax.lax.scan(body, (jnp.zeros(k, s.real.dtype), jnp.zeros(k, s.real.dtype)), jnp.asarray(plan).reshape(-1, 2))
    return tuple(jnp.where(mask > 0, jnp.sqrt(v), 1) for v in sums)


def _factor(y, s, dt, mask, plan):
    """Factor exactly the balanced real-row boundaries used by the products scan."""
    size = max(stop - start for start, stop in plan)
    length, channels = y.shape
    k = s.size
    width = 2 * k + channels
    nb, nt = _norms(s, dt, mask, plan)
    initial = jnp.zeros((width, width), s.dtype)
    unit = jnp.diag(1 - mask)
    initial = initial.at[:k, :k].set(unit)
    initial = initial.at[k:2*k, k:2*k].set(unit)
    padded = jnp.pad(y, ((0, max(start + size for start, stop in plan) - length), (0, 0)))

    def body(r, window):
        start, stop = window
        b, tb = _rows(s, dt, start, size, stop, mask)
        yw = jax.lax.dynamic_slice(padded, (start, 0), (size, channels))
        yw = jnp.where((start + jnp.arange(size) < stop)[:, None], yw, 0)
        rows = jnp.concatenate((b / nb, tb / nt, yw), axis=1)
        with jax.default_matmul_precision("highest"):
            r = jnp.linalg.qr(jnp.concatenate((r, rows)), mode="r")
        return r, None

    r, _ = jax.lax.scan(body, initial, jnp.asarray(plan).reshape(-1, 2))
    return r[:k, :k], r[:k, k:2*k], r[:k, 2*k:], r[k:2*k, k:2*k], r[k:2*k, 2*k:], nb, nt


def _products(y, s, dt, mask, nb, nt, plan):
    """Checkpoint each rebuilt basis block, including in transposed linear products."""
    length, channels = y.shape
    size = max(stop - start for start, stop in plan)
    padded = jnp.pad(y, ((0, max(start + size for start, stop in plan) - length), (0, 0)))

    @jax.checkpoint
    def body(carry, window):
        start, stop = window
        b, tb = _rows(s, dt, start, size, stop, mask)
        yw = jax.lax.dynamic_slice(padded, (start, 0), (size, channels))
        yw = jnp.where((start + jnp.arange(size) < stop)[:, None], yw, 0)
        return (carry[0] + jnp.matmul(jnp.conj(b / nb).T, yw, precision=HIGHEST),
                carry[1] + jnp.matmul(jnp.conj(tb / nt).T, yw, precision=HIGHEST)), None

    zero = jnp.zeros((s.size, channels), s.dtype)
    return jax.lax.scan(body, (zero, zero), jnp.asarray(plan).reshape(-1, 2))[0]


def _project(y, s, dt, mask, blocks, plan):
    r11, r12, _r13, r22, _r23, nb, nt = blocks
    bh, th = _products(y, s, dt, mask, nb, nt, plan)
    q1 = _tri(r11, bh, adjoint=True)
    q2 = _tri(r22, th - jnp.matmul(jnp.conj(r12).T, q1, precision=HIGHEST), adjoint=True)
    return q1, q2


@partial(jax.custom_jvp, nondiff_argnums=(7,))
def _refit(y, s, s0, dt, mask, blocks, c0, plan):
    """Refit at s == s0 in value, without differentiating QR or basis exponentials."""
    return c0


@_refit.defjvp
def _refit_jvp(plan, primals, tangents):
    y, s, s0, dt, mask, blocks, c0 = primals
    dy, ds = tangents[:2]
    r11, r12, _r13, r22, r23, nb, nt = blocks
    q1, _ = _project(dy, s0, dt, mask, blocks, plan)
    rhs = q1 - jnp.matmul(r12, (nt * ds)[:, None] * c0, precision=HIGHEST)
    residual = jnp.matmul(jnp.conj(r22).T, r23, precision=HIGHEST)
    correction = (jnp.conj(ds) * nt / nb)[:, None] * residual
    dc = (_tri(r11, rhs) + _tri(r11, _tri(r11, correction, adjoint=True))) / nb[:, None]
    return _refit(*primals, plan), dc * mask[:, None]


def fit_window(y, s0, dt, mask, *, pole_step, constant_poles=False, factors=(),
               return_bounded=False, guard=None):
    """Return poles, residues, initial residues and the zero pole step for one window.

    The private byte target is read while tracing; existing jitted functions
    retain their traced balanced plan. Every real block has at least 2K + C
    rows when the window permits, sizes differ by at most one, and a shorter
    window is one block. QR and products share that plan. No M by K basis survives a scan iteration.
    ``pole_step(q2, ghat, weights, mask)`` is the caller's frozen pole step,
    applied to the compressed window ``Q2^H Y`` and the frozen ``Ghat``.
    Opting into guard data for D>1 pairs the usual result with a separate
    derivative status.
    """
    if factors:
        return _filtered_fit(y, s0, dt, mask, factors, pole_step, constant_poles,
                             return_bounded=return_bounded, guard=guard)
    frozen_y, frozen_s = jax.lax.stop_gradient(y), jax.lax.stop_gradient(s0)
    plan = _block_plan(y.shape[0], 2 * s0.size + y.shape[1], s0.dtype)
    blocks = jax.tree_util.tree_map(jax.lax.stop_gradient, _factor(frozen_y, frozen_s, dt, mask, plan))
    r11, _r12, r13, r22, _r23, nb, nt = blocks
    c0 = jax.lax.stop_gradient(_tri(r11, r13) / nb[:, None] * mask[:, None])
    weights = jax.lax.stop_gradient(1 / jnp.sqrt(jnp.mean(jnp.abs(y)**2, axis=0))).astype(s0.dtype)
    ghat = (r22[:, None, :] * (c0.T * weights[:, None] * nt[None, :])[None, :, :]).reshape(-1, s0.size)
    ghat = jax.lax.stop_gradient(ghat)
    if constant_poles:
        ds = jnp.zeros_like(s0)
    else:
        _, q2 = _project(y, frozen_s, dt, mask, blocks, plan)
        ds = pole_step(q2, ghat, weights, mask)
    s = s0 + ds
    c = _refit(y, s, frozen_s, dt, mask, blocks, c0, plan)
    return s, c, c0, ds


def _filtered_data(y, factors):
    """Apply the frozen FIR cascade with inside-record support only.

    Symmetric firwin(20q+1,1/q) taps make VALID cross correlation equal
    to sum_l h[l]*x[(j+20)q-l]. Each stage has ceil(L/q)-20 rows.
    Complex filtering uses two real strided convolutions, with no full F
    matrix, upsampled record or original-length-by-K basis.
    """
    from scipy.signal import firwin

    for q in factors:
        taps = jnp.asarray(firwin(20*q+1, 1./q, window='hamming'), y.real.dtype)

        def convolve(v):
            return jax.lax.conv_general_dilated(
                v.T[:, None, :], taps[None, None, :], (q,), 'VALID',
                dimension_numbers=('NCH', 'OIH', 'NCH'),
                precision=HIGHEST)[:, 0, :].T

        y = (convolve(y.real)+1j*convolve(y.imag) if jnp.iscomplexobj(y)
             else convolve(y))
    return y


def _filtered_geometry(s, dt, length, factors):
    """Bounded analytic F(V) and original-clock F(tV) coordinates.

    Let D=product(q), delta=sum(10q*previous_D), m=retained rows.
    Decay uses product sum_l h[l] exp(s*(20q-l)*previous_D*dt).
    Growth uses product sum_l h[l] exp(-s*l*previous_D*dt), then
    exp(s*(2delta+(m-1)D-(length-1))*dt). Every real exponent is
    nonpositive. Differentiate the products and displacement, never divide
    by a gain. Rows use t=(jD-retained_reference)*dt. For growth only,
    original_reference=(length-1)*dt. B=F(V)*exp(-s*original_reference)
    and E=F(tV)*exp(-s*original_reference), so E's row factor includes
    original_reference as well as the derivative of the bounded gain.
    This retains small finite gains without a floor or reciprocal gain.
    """
    from scipy.signal import firwin

    growing = s.real > 0
    gain, derivative = jnp.ones_like(s), jnp.zeros_like(s)
    stride, delta, m = 1, 0, length
    for q in factors:
        taps = jnp.asarray(firwin(20*q+1, 1./q, window='hamming'), s.real.dtype)
        lag = jnp.arange(20*q+1, dtype=s.real.dtype)
        times = jnp.where(growing[None, :], -lag[:, None], (20*q-lag)[:, None])*(stride*dt)
        values = jnp.exp(times*s[None, :])*taps[:, None]
        stage = jnp.sum(values, axis=0)
        d_stage = jnp.sum(times*values, axis=0)
        gain, derivative = gain*stage, derivative*stage+gain*d_stage
        delta += 10*q*stride
        stride *= q
        m = (m+q-1)//q-20
    shift = jnp.where(growing, (2*delta+(m-1)*stride-(length-1))*dt, 0)
    displacement = jnp.exp(s*shift)
    derivative = (derivative+shift*gain)*displacement
    gain = gain*displacement
    retained_reference = jnp.where(growing, (m-1)*stride*dt, 0)
    original_reference = jnp.where(growing, (length-1)*dt, 0)
    return gain, derivative, stride, m, retained_reference, original_reference


def _filtered_rows(s, dt, mask, geometry, start, size, stop):
    """Recompute bounded B and original-clock E on the same real boundaries."""
    gain, derivative, stride, _m, retained_reference, original_reference = geometry
    index = start+jnp.arange(size)
    valid = (index < stop)[:, None] & (mask > 0)[None, :]
    time = index[:, None]*(stride*dt)-retained_reference[None, :]
    time = jnp.where(valid, time, 0)
    value = jnp.exp(time*s[None, :])
    return (jnp.where(valid, value*gain, 0),
            jnp.where(valid, value*(derivative+(time+original_reference)*gain), 0))


def _filtered_norm(a):
    """Scaled column norms avoid squaring a finite small FIR gain."""
    scale = jnp.max(jnp.abs(a), axis=0)
    divisor = jnp.where(scale > 0, scale, 1)
    return scale*jnp.sqrt(jnp.sum(jnp.abs(a/divisor)**2, axis=0))


def _filtered_safe(a):
    """Sanitize arithmetic separately from evidence predicates and statuses."""
    return jnp.where(jnp.isfinite(a), a, 0)


def _filtered_factor(b, s, dt, mask, geometry, plan):
    """Frozen bounded QR of [B/nb,E/nt,b], including inert padded units.

    Both scans return no row history. Zero active norms remain evidence of
    rank loss; finite positive placeholders make all normalization safe.
    Nonfinite rebuilt rows and QR results are recorded before sanitizing.
    """
    k, channels = s.size, b.shape[1]
    width = 2*k+channels
    size = max(stop-start for start, stop in plan)

    @jax.checkpoint
    def norms(carry, window):
        start, stop = window
        basis, derivative = _filtered_rows(s, dt, mask, geometry, start, size, stop)
        finite = jnp.all(jnp.isfinite(basis)) & jnp.all(jnp.isfinite(derivative))
        nb, nt, evidence = carry
        return (jnp.hypot(nb, _filtered_norm(_filtered_safe(basis))),
                jnp.hypot(nt, _filtered_norm(_filtered_safe(derivative))), evidence & finite), None

    zero = jnp.zeros(k, s.real.dtype)
    (nb0, nt0, row_finite), _ = jax.lax.scan(
        norms, (zero, zero, jnp.asarray(True)), jnp.asarray(plan).reshape(-1, 2))
    nb = jnp.where((mask > 0) & jnp.isfinite(nb0) & (nb0 > 0), nb0, 1)
    nt = jnp.where((mask > 0) & jnp.isfinite(nt0) & (nt0 > 0), nt0, 1)
    initial = jnp.zeros((width, width), s.dtype)
    units = jnp.diag(1-mask)
    initial = initial.at[:k, :k].set(units).at[k:2*k, k:2*k].set(units)
    padded = jnp.pad(b, ((0, max(start+size for start, stop in plan)-len(b)), (0, 0)))

    @jax.checkpoint
    def factor(carry, window):
        r, finite = carry
        start, stop = window
        basis, derivative = _filtered_rows(s, dt, mask, geometry, start, size, stop)
        v = jax.lax.dynamic_slice(padded, (start, 0), (size, channels))
        v = jnp.where((start+jnp.arange(size) < stop)[:, None], v, 0)
        rows = jnp.concatenate((_filtered_safe(basis)/nb, _filtered_safe(derivative)/nt, v), axis=1)
        with jax.default_matmul_precision('highest'):
            triangle = jnp.linalg.qr(jnp.concatenate((r, rows)), mode='r')
        return (_filtered_safe(triangle), finite & jnp.all(jnp.isfinite(triangle))), None

    (r, qr_finite), _ = jax.lax.scan(
        factor, (initial, row_finite), jnp.asarray(plan).reshape(-1, 2))
    blocks = (r[:k, :k], r[:k, k:2*k], r[:k, 2*k:],
              r[k:2*k, k:2*k], r[k:2*k, 2*k:], nb, nt)
    return blocks, nb0, nt0, qr_finite


def _filtered_products(v, s, dt, mask, geometry, blocks, plan):
    """Accumulate normalized B^H v and E^H v; checkpoint linear products."""
    nb, nt = blocks[-2:]
    size = max(stop-start for start, stop in plan)
    padded = jnp.pad(v, ((0, max(start+size for start, stop in plan)-len(v)), (0, 0)))

    @jax.checkpoint
    def body(carry, window):
        start, stop = window
        basis, derivative = _filtered_rows(s, dt, mask, geometry, start, size, stop)
        part = jax.lax.dynamic_slice(padded, (start, 0), (size, v.shape[1]))
        part = jnp.where((start+jnp.arange(size) < stop)[:, None], part, 0)
        return (carry[0]+jnp.matmul(jnp.conj(_filtered_safe(basis)/nb).T, part, precision=HIGHEST),
                carry[1]+jnp.matmul(jnp.conj(_filtered_safe(derivative)/nt).T, part, precision=HIGHEST)), None

    zero = jnp.zeros((s.size, v.shape[1]), s.dtype)
    return jax.lax.scan(body, (zero, zero), jnp.asarray(plan).reshape(-1, 2))[0]


def _filtered_rank(r, mask, physical_rows):
    """Column-normalized working-precision rank, excluding padded capacity.

    Masked zero columns contribute only zero singular values. The physical
    row count and count(mask>0), never padded K, set eps*max(rows,K_real).
    Callers check finite evidence and pass safe operands before this SVD.
    """
    active = (mask > 0).astype(r.real.dtype)
    singular = jnp.linalg.svd(_filtered_safe(r)*active[None, :], compute_uv=False)
    count = jnp.sum(active)
    cutoff = jnp.finfo(r.real.dtype).eps*jnp.maximum(physical_rows, count)
    return jnp.sum(singular > cutoff*singular[0]) == count


@partial(jax.custom_jvp, nondiff_argnums=(8,))
def _filtered_refit(b, s, s0, dt, mask, geometry, blocks, c0, plan):
    """Refit residues with the full moving-basis least-squares variation."""
    return c0


@_filtered_refit.defjvp
def _filtered_refit_jvp(plan, primals, tangents):
    b, s, s0, dt, mask, geometry, blocks, c0 = primals
    db, ds = tangents[:2]
    r11, r12, _r13, r22, r23, nb, nt = blocks
    bh, _th = _filtered_products(db, s0, dt, mask, geometry, blocks, plan)
    q1 = _tri(r11, bh, adjoint=True)
    rhs = q1-jnp.matmul(r12, (nt*ds)[:, None]*c0, precision=HIGHEST)
    residual = jnp.matmul(jnp.conj(r22).T, r23, precision=HIGHEST)
    correction = (jnp.conj(ds)*nt/nb)[:, None]*residual
    dc = (_tri(r11, rhs)+_tri(r11, _tri(r11, correction, adjoint=True)))/nb[:, None]
    dc += (geometry[5]*ds)[:, None]*c0
    return _filtered_refit(*primals, plan), dc*mask[:, None]


def _filtered_coefficients(r11, r13, nb, mask):
    """Solve normalized B, without an inverse or a reciprocal FIR gain."""
    return _tri(r11, r13)/nb[:, None]*mask[:, None]


def _filtered_stack(r22, nt, c0, weights, mask):
    """Build C*K*K stacked evidence and restore scaling on its QR factor."""
    k = len(mask)
    ahat = (r22[None, :, :]*(nt[:, None]*c0).T[:, None, :]
            * weights[:, None, None]).reshape(-1, k)
    norms = _filtered_norm(ahat)
    divisor = jnp.where((mask > 0) & jnp.isfinite(norms) & (norms > 0), norms, 1)
    with jax.default_matmul_precision('highest'):
        normalized = jnp.linalg.qr(jnp.concatenate(
            (_filtered_safe(ahat)/divisor, jnp.diag(1-mask))), mode='r')
    return ahat, norms, normalized, normalized*divisor[None, :]


def _filtered_compress(b, s, dt, mask, geometry, blocks, c0, weights, ra, plan):
    """E^H P_B^perp b uses no r22 inverse, including when m<2K.

    q1=solve(r11^H,bh), p=nt*(th-r12^H*q1),
    h=sum_channel conj(c0)*w^2*p, z=solve(R_A^H,h).
    Passing z and R_A to the shared pole_step gives its zero primal and
    the frozen stacked weighted least-squares tangent. Coefficients,
    norms, QR and weights are frozen here; b still differentiates via F.
    """
    r11, r12, _r13, _r22, _r23, _nb, nt = blocks
    bh, th = _filtered_products(b, s, dt, mask, geometry, blocks, plan)
    q1 = _tri(r11, bh, adjoint=True)
    perpendicular = nt[:, None]*(th-jnp.matmul(jnp.conj(r12).T, q1, precision=HIGHEST))
    h = jnp.sum(jnp.conj(c0)*weights[None, :]**2*perpendicular, axis=1)*mask
    return _tri(ra, h[:, None], adjoint=True)


def _filtered_step(b, s0, dt, mask, geometry, pole_step, constant_poles):
    """Frozen retained-space solve, with separate basis and stacked ranks.

    Safe placeholders prevent zero active columns from manufacturing
    nonfinite evidence. Status precedence is nonfinite, basis rank, stacked
    rank. The full E uses original time even for end-referenced growth;
    refit adds reference*ds*c_end before the final differentiable transport.
    No QR, rank, norm, weight or pole-identification derivative is taken.
    """
    from rfx.ringdown._jax import (
        STATUS_TRACED_FIT_RANK, STATUS_TRACED_POLE_STEP_RANK,
        STATUS_TRACED_FIT_NONFINITE,
    )

    freeze = jax.lax.stop_gradient
    s = freeze(s0)
    plan = _block_plan(len(b), 2*s.size+b.shape[1], s.dtype)
    blocks0, nb0, nt0, qr_finite = _filtered_factor(freeze(b), s, dt, mask, geometry, plan)
    rms = _filtered_norm(freeze(b))/jnp.sqrt(jnp.asarray(len(b), s.real.dtype))
    weights0 = 1/rms
    normalization_finite = jnp.all(jnp.isfinite(nb0)) & jnp.all(jnp.isfinite(nt0)) & jnp.all(jnp.isfinite(weights0))
    factor_finite = qr_finite & jnp.all(jnp.stack([jnp.all(jnp.isfinite(v)) for v in blocks0]))
    blocks = jax.tree_util.tree_map(lambda a: freeze(_filtered_safe(a)), blocks0)
    r11, r12, r13, r22, r23, nb, nt = blocks
    nb = jnp.where(nb > 0, nb, 1)
    nt = jnp.where(nt > 0, nt, 1)
    basis_ok = jnp.all((mask == 0) | (nb0 > 0)) & _filtered_rank(r11, mask, len(b))
    r11 = jnp.where(basis_ok & factor_finite, r11, jnp.eye(s.size, dtype=s.dtype))
    blocks = (r11, r12, r13, r22, r23, nb, nt)
    weights = freeze(jnp.where(jnp.isfinite(weights0), weights0, 1)).astype(s.dtype)
    raw_c0 = _filtered_coefficients(r11, jnp.where(basis_ok, r13, 0), nb, mask)
    coefficient_finite = jnp.all(jnp.isfinite(raw_c0))
    c0 = freeze(_filtered_safe(raw_c0))
    ahat, an0, normalized, raw_ra = _filtered_stack(r22, nt, c0, weights, mask)
    stacked_finite = jnp.all(jnp.isfinite(ahat)) & jnp.all(jnp.isfinite(an0)) & jnp.all(jnp.isfinite(normalized)) & jnp.all(jnp.isfinite(raw_ra))
    stacked_ok = jnp.all((mask == 0) | (an0 > 0)) & _filtered_rank(normalized, mask, len(b)*b.shape[1])
    ra = freeze(jnp.where(stacked_ok & stacked_finite, raw_ra, jnp.eye(s.size, dtype=s.dtype)))
    raw_z = _filtered_compress(b, s, dt, mask, geometry, blocks, c0, weights, ra, plan)
    compression_finite = jnp.all(jnp.isfinite(freeze(raw_z)))
    z = _filtered_safe(raw_z)
    ds = jnp.zeros_like(s0) if constant_poles else pole_step(z, ra, jnp.ones(1, s.dtype), mask)
    finite = normalization_finite & factor_finite & coefficient_finite & stacked_finite & compression_finite
    status = jnp.where(~finite, STATUS_TRACED_FIT_NONFINITE,
                      jnp.where(~basis_ok, STATUS_TRACED_FIT_RANK,
                                jnp.where(~stacked_ok, STATUS_TRACED_POLE_STEP_RANK, 0)))
    return ds, blocks, c0, plan, status.astype(jnp.int32)


@jax.custom_jvp
def _guarded_step(original, selected, refused):
    """Keep the original zero step in value, even on a derivative refusal."""
    return original


@_guarded_step.defjvp
def _guarded_step_jvp(primals, tangents):
    original, selected, refused = primals
    factor = jnp.where(refused, jnp.nan, 1.).astype(original.real.dtype)
    return _guarded_step(original, selected, refused), tangents[1]*factor


def _filtered_solve(b, s0, dt, mask, geometry, pole_step, constant_poles=False, *,
                    guard=None, length=None, factors=()):
    """Refit with the original blocks, moving only the original joint poles."""
    from rfx.ringdown._jax import (
        STATUS_GUARD_CAPACITY, STATUS_GUARD_NONFINITE, STATUS_GUARD_RANK,
        STATUS_OK, STATUS_TRACED_FIT_NONFINITE,
    )

    s = jax.lax.stop_gradient(s0)
    ds, blocks, c0, plan, status = _filtered_step(b, s0, dt, mask, geometry, pole_step, constant_poles)
    if guard is not None:
        s_guard, guard_mask, guard_count, overflow = guard

        def augmented():
            poles = jax.lax.stop_gradient(jnp.where(guard_mask > 0, s_guard, s))
            active = ((mask > 0) | (guard_mask > 0)).astype(mask.dtype)
            safe = _filtered_safe(poles)
            raw = _filtered_geometry(safe, dt, length, factors)
            finite = (jnp.all(jnp.isfinite(poles)) & jnp.all(jnp.isfinite(raw[0]))
                      & jnp.all(jnp.isfinite(raw[1])))
            geom = (_filtered_safe(raw[0]), _filtered_safe(raw[1]), *raw[2:])
            step, _, _, _, code = _filtered_step(b, safe, dt, active, geom, pole_step, constant_poles)
            bad = ~finite | ~jnp.all(jnp.isfinite(step)) | (code == STATUS_TRACED_FIT_NONFINITE)
            reason = jnp.where(code != STATUS_OK, STATUS_GUARD_RANK, STATUS_OK)
            reason = jnp.where(bad, STATUS_GUARD_NONFINITE, reason)
            reason = jnp.where(overflow, STATUS_GUARD_CAPACITY, reason)
            return jnp.where(mask > 0, step, 0), reason.astype(jnp.int32)

        selected, derivative_status = jax.lax.cond(
            guard_count > 0, augmented, lambda: (ds, jnp.int32(STATUS_OK)))
        ds = _guarded_step(ds, selected, derivative_status != STATUS_OK)
    moved = s0+ds
    c = _filtered_refit(b, moved, s, dt, mask, geometry, blocks, c0, plan)
    result = moved, c, c0, ds, status
    return result if guard is None else (result, derivative_status)


def _filtered_fit(y, s0, dt, mask, factors, pole_step, constant_poles, *,
                  return_bounded=False, guard=None):
    """Common F(y), F(V), F(tV) objective at the original window reference.

    The pole step is zero in value. Its first derivative is the frozen
    variable-projection Gauss-Newton surrogate, with squared inverse-RMS
    filtered channel weights. The coefficient derivative retains both
    B^H(db-dB*c) and dB^H(b-B*c), implemented with triangular solves.
    Only the bounded growth coordinates are transported back, once, with
    the moving poles. No tail clock, mask, D1 arithmetic or memory law moves.
    """
    from rfx.ringdown._jax import STATUS_TRACED_FIT_NONFINITE

    freeze = jax.lax.stop_gradient
    input_finite = jnp.all(jnp.isfinite(freeze(y))) & jnp.all(jnp.isfinite(freeze(s0)))
    safe_s = _filtered_safe(freeze(s0))
    raw_b = _filtered_data(_filtered_safe(y), factors)
    filtered_finite = jnp.all(jnp.isfinite(freeze(raw_b)))
    b = _filtered_safe(raw_b)
    raw_geometry = _filtered_geometry(safe_s, dt, len(y), factors)
    gain_finite = jnp.all(jnp.isfinite(raw_geometry[0])) & jnp.all(jnp.isfinite(raw_geometry[1]))
    geometry = (_filtered_safe(raw_geometry[0]), _filtered_safe(raw_geometry[1]), *raw_geometry[2:])
    options = {} if guard is None else dict(guard=guard, length=len(y), factors=factors)
    result = _filtered_solve(b, safe_s, dt, mask, geometry, pole_step, constant_poles, **options)
    if guard is not None:
        result, derivative_status = result
    moved, c, c0, ds, status = result
    bounded = c
    reference = geometry[5]
    c, c0 = c*jnp.exp(-moved*reference)[:, None], c0*jnp.exp(-safe_s*reference)[:, None]
    transport_finite = jnp.all(jnp.isfinite(c)) & jnp.all(jnp.isfinite(c0))
    finite = input_finite & filtered_finite & gain_finite & transport_finite
    status = jnp.where(finite, status, STATUS_TRACED_FIT_NONFINITE).astype(jnp.int32)
    values = tuple(jnp.where(status == 0, v, jnp.asarray(jnp.nan, v.dtype)) for v in (moved, c, c0, ds))
    result = (*values, status, jnp.where(status == 0, bounded, jnp.nan)) if return_bounded else (*values, status)
    return result if guard is None else (result, derivative_status)
