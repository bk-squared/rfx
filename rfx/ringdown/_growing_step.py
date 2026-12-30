"""Pole derivative of an undecimated window that also holds discarded growing poles.

The completed value fits the kept poles alone. The growing part of the record
still moves with the design; fitted without columns of its own, that motion
lands on the kept poles. The derivative therefore fits all poles. That fit is
ill-conditioned where poles are close, so the host solves it in float64, and
the device applies two constant matrices to the record's tangent.
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from rfx.measurement.dft import compensated_product
from rfx.ringdown import _jax as rj

NOISE_FLOOR = 1e-9
"""Least relative noise assumed of a record: a pole search in float64 leaves about that much."""

MARGIN = 100.
"""The joint step is taken when it can gain this many times the record's rounding that it magnifies.

The amplitudes often move tens of times as much as the poles. The rounding of that motion is magnified too, in the
step and in the caller's own sum over the record. In single precision a bar of 30 made the slope worse more often than
better where the growing part was weak. A bar of 300 left out the growing pole of a small one-port box at some record
lengths, and its gradient was up to 5 % off instead of 0.1 %.
"""


class JointFactors(NamedTuple):
    """The joint Gauss-Newton fit of a window's poles: bases, map to the steps, and how far it magnifies noise."""

    fields: np.ndarray
    own: np.ndarray
    steps: np.ndarray
    columns: np.ndarray
    amplification: np.ndarray
    resolved: np.ndarray
    share: np.ndarray


def joint_factors(y, s, moving, noise=0.):
    """Factors for a window ``y (n, C)`` with poles ``s`` (times ``dt``), of which ``moving`` may shift.

    With ``e_k = exp(s_k m)`` and its amplitudes ``a_k``, a moving pole has the
    column ``a_k m e_k`` too. ``ds = sum_c steps[:, :, c] own^H dy[:, c]``, per
    step. Directions of the unit columns that fall below ``noise`` (at least the
    rounding of this fit) are left out, and a pole that has part in one is not
    ``resolved``. The amplification is the norm of a pole's own column over the
    norm of the part that no other column can stand in for. ``share`` is each pole's part of the window.
    """
    n, channels = y.shape
    rms = np.sqrt(np.mean(np.abs(y)**2, axis=0))
    step = np.arange(n)[:, None]
    e = np.exp(s*step - np.maximum(s.real, 0)*(n-1))
    d = np.ascontiguousarray((step*e)[:, moving])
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

    column = amplitude[moving]*(d_norm/e_norm[moving])[:, None]/rms
    length = np.linalg.norm(column, axis=1)
    length[length == 0] = np.inf
    jacobian = np.concatenate([r*(column[:, c]/length) for c in range(channels)])
    left, size, vh = np.linalg.svd(jacobian, full_matrices=False)
    rank = np.count_nonzero(size > max(cut, noise)*size[0])
    inverse = (vh[:rank].conj().T/size[:rank]) @ left[:, :rank].conj().T
    k = len(length)
    steps = np.moveaxis(inverse.reshape(k, channels, k), 1, 2)/length[:, None, None]
    return JointFactors(u, own, steps/rms, r[:, :, None]*(column*rms)[None], np.linalg.norm(inverse, axis=1),
                        np.sum(np.abs(vh[:rank])**2, axis=0) > 1 - 1e-6, np.linalg.norm(amplitude/rms, axis=1))


def solve(y, exponent, kept, growing, dt, unit):
    """Factors of the joint Gauss-Newton step, ``ds = sum_c M[:, :, c] Q^H dy[:, c]``, and whether to take it.

    Returns ``(Q, M, joint)``. ``Q`` spans what the poles' own columns hold
    outside the space of their exponentials. The motion of the amplitudes lies
    in that space and is often much larger than what the poles' motion leaves
    in ``Q``, so the space is taken out of ``Q`` here, in float64: neither the
    derivative nor its transpose subtracts it in the record's own precision.

    ``y (n, C)`` is the window, ``exponent (K,)`` the poles times ``dt``; the
    columns are those of :func:`joint_factors`. Directions in which poles cannot
    be told apart above the noise are left out: the record determines neither the
    motion of such a pole nor the part of a completed value that rests on it.

    ``joint`` compares two errors, each summed over its poles with their share of
    the record. The joint step magnifies the record's noise, its rounding ``unit``.
    Without it, the motion of the growing poles is missed; their rates say how
    large that is, up to :data:`MARGIN`. All poles take the step or none: a
    completed value depends on the motion of all of them together, and two rules
    in one record do not add up.
    """
    (n, channels), k = y.shape, len(exponent)
    q, m = np.zeros((n, k), complex), np.zeros((k, k, channels), complex)
    active = np.flatnonzero(kept | growing)
    rms = np.sqrt(np.mean(np.abs(y)**2, axis=0))
    if not growing.any() or not np.all(np.isfinite(rms) & (rms > 0)):
        return q, m, False
    noise, late = max(unit, NOISE_FLOOR), growing[active]
    fit = joint_factors(y, exponent[active], np.ones(len(active), bool), noise)
    q[:, active] = fit.own - fit.fields @ (fit.fields.conj().T @ fit.own)
    m[np.ix_(active, active)] = fit.steps/dt
    magnified = np.sum((fit.share*fit.amplification)[~late])
    missed = np.sum((fit.share*np.abs(exponent[active].real)*n)[late])
    return q, m, bool(max(MARGIN*(magnified*unit), 3*(magnified*NOISE_FLOOR)) < missed)


@jax.custom_jvp
def _joint_step(y, q, m):
    """Zero in value; ``ds`` of :func:`solve` in the first derivative, NaN in a second one."""
    return jnp.zeros(m.shape[0], m.dtype)


@_joint_step.defjvp
def _joint_step_jvp(primals, tangents):
    y, q, m = primals
    dy = tangents[0]*rj._first_order_only(y, jnp.ones(y.shape[1], y.dtype))
    step = jnp.einsum("kjc,jc->kc", m, compensated_product(jnp.conj(q), dy), precision="highest")
    return _joint_step(y, q, m), jnp.sum(step, axis=1)


@jax.custom_jvp
def _value_and_step(value, step):
    """``value``, with the derivative of ``step``."""
    return value


@_value_and_step.defjvp
def _value_and_step_jvp(primals, tangents):
    return _value_and_step(*primals), tangents[1]


def with_growing(y, ds, s0, dt, kept, growing, turns):
    """The kept poles' zero step ``ds`` with the joint derivative, and the zero step of the growing poles.

    Where :func:`solve` advises against the joint step, the kept poles keep the derivative of ``ds`` and the
    growing ones have none.

    The numbers cross to the host and back as 32-bit words. JAX may run the call in a thread of its own, where
    ``jax.enable_x64()`` of the caller is off and float64 would be cut to float32.
    """
    freeze = jax.lax.stop_gradient
    real, unit = y.real.dtype, float(jnp.finfo(y.real.dtype).eps)
    n, channels = y.shape
    k = len(s0)
    shapes = (n, k), (k, k, channels)
    width = np.dtype(real).itemsize//4

    def words(v):
        return jax.lax.bitcast_convert_type(freeze(v), jnp.uint32)

    def numbers(v, shape):
        return np.ascontiguousarray(v, np.uint32).view(real).reshape(shape).astype(np.float64)

    def host(re, im, s_re, s_im, kept, growing, *turns):
        re, im = numbers(re, y.shape), numbers(im, y.shape)
        s_re, s_im = numbers(s_re, (k,)), numbers(s_im, (k,))
        phase = s_im*dt
        if turns:
            high, low = np.asarray(turns[0], np.float64)[:2]
            phase = -2*np.pi*(high/2**32 + low/2**64)
        try:
            own, steps, joint = solve(
                re + 1j*im, s_re*dt + 1j*phase, np.asarray(kept), np.asarray(growing), dt, unit)
        except np.linalg.LinAlgError:
            own, steps = (np.zeros(shape, complex) for shape in shapes)
            joint = False
        return *(np.ascontiguousarray(part.astype(real)).view(np.uint32).reshape(*part.shape, width)
                 for a in (own, steps) for part in (a.real, a.imag)), np.bool_(joint)

    def fitted():
        parts = tuple(jax.ShapeDtypeStruct((*shape, width), jnp.uint32) for shape in shapes for _ in range(2))
        *sent, joint = rj._window_callback(
            y, host, (*parts, jax.ShapeDtypeStruct((), bool)), words(y.real), words(y.imag),
            words(s0.real), words(s0.imag), kept, growing, *(() if turns is None else (turns,)))
        got = [jax.lax.bitcast_convert_type(p[..., 0] if width == 1 else p, real) for p in sent]
        step = _joint_step(y, *(jax.lax.complex(re, im) for re, im in zip(got[::2], got[1::2])))
        return jnp.where(joint & kept, step, ds), jnp.where(joint & growing, step, 0)

    own, others = jax.lax.cond(jnp.any(growing), fitted, lambda: (ds, jnp.zeros_like(ds)))
    return _value_and_step(ds, own), _value_and_step(jnp.zeros_like(ds), others)
