"""Pole derivative of an undecimated window that also holds discarded growing poles.

The completed value fits the kept poles alone. The growing part of the record
still moves with the design; fitted without columns of its own, that motion
lands on the kept poles. The derivative therefore fits all poles. That fit is
ill-conditioned where poles are close, so the host solves it in float64, and
the device applies two constant matrices to the record's tangent.
"""

import jax
import jax.numpy as jnp
import numpy as np

from rfx.ringdown import _jax as rj

NOISE_BAR, NOISE_FLOOR = 1e-4, 1e-9
"""A pole takes the joint step while its amplification times the record's noise stays below the bar.

The noise is the record's rounding unit, and at least the floor: a pole search in float64 leaves about that much.
On random records the damping slope is then right to 1 % in single and to 1e-4 in double precision.
"""


def solve(y, exponent, kept, growing, dt, unit):
    """Factors of the joint Gauss-Newton step, ``ds = sum_c M[:, :, c] Q^H dy[:, c]``, and the poles it serves.

    ``y (n, C)`` is the window, ``exponent (K,)`` the poles times ``dt``. With
    ``e_k = exp(exponent_k m)`` and its amplitudes ``a_k``, a pole's own column is
    ``a_k m e_k``. Its amplification is the norm of that column over the norm of
    the part that no other column can stand in for. A pole that coincides with
    another, or whose amplification is too large for the rounding ``unit``, is not served.
    """
    (n, channels), k = y.shape, len(exponent)
    q, m, served = np.zeros((n, k), complex), np.zeros((k, k, channels), complex), np.zeros(k, bool)
    active = np.flatnonzero(kept | growing)
    rms = np.sqrt(np.mean(np.abs(y)**2, axis=0))
    if not growing.any() or not np.all(np.isfinite(rms) & (rms > 0)):
        return q, m, served
    s = exponent[active]
    step = np.arange(n)[:, None]
    e = np.exp(s*step - np.maximum(s.real, 0)*(n-1))
    d = step*e
    e_norm, d_norm = np.linalg.norm(e, axis=0), np.linalg.norm(d, axis=0)
    cut = np.finfo(float).eps*max(n, len(s))

    u, size, vh = np.linalg.svd(e/e_norm, full_matrices=False)
    rank = np.count_nonzero(size > cut*size[0])
    u, back = u[:, :rank], vh[:rank].conj().T/size[:rank]
    amplitude = back @ (u.conj().T @ y)
    rest = d/d_norm
    for _ in range(2):
        rest = rest - u @ (u.conj().T @ rest)
    own, r = np.linalg.qr(rest)

    column = amplitude*(d_norm/e_norm)[:, None]/rms
    length = np.linalg.norm(column, axis=1)
    length[length == 0] = np.inf
    jacobian = np.concatenate([r*(column[:, c]/length) for c in range(channels)])
    left, size, vh = np.linalg.svd(jacobian, full_matrices=False)
    rank = np.count_nonzero(size > cut*size[0])
    inverse = (vh[:rank].conj().T/size[:rank]) @ left[:, :rank].conj().T
    resolved = np.sum(np.abs(vh[:rank])**2, axis=0) > 1 - 1e-6

    q[:, active] = own
    m[np.ix_(active, active)] = np.moveaxis(inverse.reshape(len(s), channels, len(s)), 1, 2)/length[:, None, None]/rms/dt
    served[active] = resolved & (np.linalg.norm(inverse, axis=1)*max(unit, NOISE_FLOOR) < NOISE_BAR)
    return q, m, served


@jax.custom_jvp
def _joint_step(y, q, m):
    """Zero in value; ``ds`` of :func:`solve` in the first derivative, NaN in a second one."""
    return jnp.zeros(m.shape[0], m.dtype)


@_joint_step.defjvp
def _joint_step_jvp(primals, tangents):
    y, q, m = primals
    dy = tangents[0]*rj._first_order_only(y, jnp.ones(y.shape[1], y.dtype))
    z = jnp.matmul(jnp.conj(q).T, dy, precision="highest")
    return _joint_step(y, q, m), jnp.sum(jnp.einsum("kjc,jc->kc", m, z, precision="highest"), axis=1)


@jax.custom_jvp
def _value_and_step(value, step):
    """``value``, with the derivative of ``step``."""
    return value


@_value_and_step.defjvp
def _value_and_step_jvp(primals, tangents):
    return _value_and_step(*primals), tangents[1]


def with_growing(y, ds, s0, dt, kept, growing, turns):
    """The kept poles' zero step ``ds`` with the joint derivative, and the zero step of the growing poles.

    A pole that :func:`solve` does not serve keeps the derivative it has in ``ds``; a growing one has none.
    """
    freeze = jax.lax.stop_gradient
    real, unit = y.real.dtype, float(jnp.finfo(y.real.dtype).eps)
    n, channels = y.shape
    k = len(s0)

    def host(re, im, s_re, s_im, kept, growing, *turns):
        re, im, s_re, s_im = (np.asarray(v, np.float64) for v in (re, im, s_re, s_im))
        phase = s_im*dt
        if turns:
            high, low = np.asarray(turns[0], np.float64)[:2]
            phase = -2*np.pi*(high/2**32 + low/2**64)
        try:
            q, m, served = solve(re + 1j*im, s_re*dt + 1j*phase, np.asarray(kept), np.asarray(growing), dt, unit)
        except np.linalg.LinAlgError:
            q, m, served = np.zeros((n, k), complex), np.zeros((k, k, channels), complex), np.zeros(k, bool)
        return *(part.astype(real) for a in (q, m) for part in (a.real, a.imag)), served

    def joint():
        shapes = tuple(jax.ShapeDtypeStruct(s, real) for s in 2*((n, k),) + 2*((k, k, channels),))
        q_re, q_im, m_re, m_im, served = rj._window_callback(
            y, host, (*shapes, jax.ShapeDtypeStruct((k,), bool)), freeze(y.real), freeze(y.imag),
            freeze(s0.real), freeze(s0.imag), kept, growing, *(() if turns is None else (turns,)))
        step = _joint_step(y, jax.lax.complex(q_re, q_im), jax.lax.complex(m_re, m_im))
        return jnp.where(served & kept, step, ds), jnp.where(served & growing, step, 0)

    own, others = jax.lax.cond(jnp.any(growing), joint, lambda: (ds, jnp.zeros_like(ds)))
    return _value_and_step(ds, own), _value_and_step(jnp.zeros_like(ds), others)
