"""JAX record DFT and ringdown tail spectra."""

from __future__ import annotations

import numpy as np
from rfx.ringdown._jax import DFT_BLOCK, working_dtypes


def plain_dft(y, dt, freqs, block=DFT_BLOCK):
    """``dt * sum_n y_n exp(-j 2 pi f n dt)``, ``y (n, C)`` -> ``(nf, C)``.

    :func:`rfx.ringdown.plain_dft`'s convention. Blocked so no ``nf x n``
    kernel is formed: ``exp(-j w (b B + m)) = exp(-j w b B) exp(-j w m)``,
    both factors built on the host in float64 and cast to the working dtype.
    """
    import jax.numpy as jnp
    from rfx._internal._precision import HIGHEST
    rdt, cdt = working_dtypes()
    n, C = int(y.shape[0]), int(y.shape[1])
    freqs = np.asarray(freqs, dtype=np.float64)
    B = int(min(block, n))
    nb = -(-n // B)
    w = -2.0 * np.pi * freqs * float(dt)
    k_blk = np.exp(1j * np.outer(w, np.arange(B, dtype=np.float64)))
    z_off = np.exp(1j * np.outer(np.arange(nb, dtype=np.float64) * B, w))
    yp = jnp.zeros((nb * B, C), dtype=rdt).at[:n].set(y.astype(rdt))
    yb = yp.reshape(nb, B, C).astype(cdt)
    inner = jnp.einsum("fm,bmc->bfc", jnp.asarray(k_blk, dtype=cdt), yb, precision=HIGHEST)
    return float(dt) * jnp.einsum("bf,bfc->fc", jnp.asarray(z_off, dtype=cdt), inner,
                                      precision=HIGHEST)


def tail_dft(s, c, n_ref, n_last, dt, freqs, tail_arg=None, *, mask=None, turns=None):
    """:func:`rfx.ringdown.tail_dft` in JAX.

    ``dt sum_k c_k lambda_k**(N+1-n_ref) z**(N+1) / (1 - lambda_k z)`` with
    ``1 - lambda z = -expm1(s dt - j 2 pi f dt)``. ``c (K, C)``; returns ``(nf, C)``.
    ``tail_arg (nf, K)`` is ``s0 dt + log z`` from :func:`host_poles`, formed in
    float64; the device adds ``(s - stop_gradient(s)) dt`` to it, zero in value.
    ``None`` forms the sum on the device in the working precision.
    ``turns`` holds the host's phase words of ``s0``; ``lambda**(N+1-n_ref)``
    then takes its phase from the whole step count, and the moving part of
    ``s`` enters as ``(s - stop_gradient(s)) dt``, zero in value.
    """
    import jax
    import jax.numpy as jnp
    from rfx._internal._precision import HIGHEST
    _rdt, cdt = working_dtypes()
    freqs = np.asarray(freqs, dtype=np.float64)
    dt = float(dt)
    zN1 = jnp.asarray(np.exp(-2j * np.pi * freqs * dt * (int(n_last) + 1)), dtype=cdt)
    if mask is not None:
        s = jnp.where(mask, s, 0)
        c = jnp.where(mask[:, None], c, 0)
        if tail_arg is not None:
            tail_arg = jnp.where(mask[None, :], tail_arg, 1)
    sdt = s * dt
    if tail_arg is None:
        logz = jnp.asarray(-2j * np.pi * freqs * dt, dtype=cdt)
        one_minus_lz = -jnp.expm1(sdt[None, :] + logz[:, None])
    else:
        dsdt = (s - jax.lax.stop_gradient(s)) * dt
        one_minus_lz = -jnp.expm1(tail_arg + dsdt[None, :])
    count = int(n_last) + 1 - int(n_ref)
    if turns is None:
        power = jnp.exp(sdt * float(count))
    else:
        from rfx.measurement.ringdown_blocked import step_exponential
        held = jax.lax.stop_gradient(s)
        power = step_exponential(held, count * dt, jnp.asarray(count), turns) * jnp.exp((s - held) * (count * dt))
    amp = power[:, None] * c
    if mask is not None:
        one_minus_lz = jnp.where(mask[None, :], one_minus_lz, 1)
        amp = jnp.where(mask[:, None], amp, 0)
    return dt * jnp.matmul(zN1[:, None] / one_minus_lz, amp, precision=HIGHEST)
