"""Compact wavelets for adjoint spectral targets."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
from rfx._internal._precision import HIGHEST
from rfx._traced_check import traced_check
from rfx.core.jax_utils import complex_solve
from rfx.errors import RfxRefusal
from rfx.measurement.dft import accumulate, phase


def _wavelet_basis(freqs, dt, length, n, dtype=None):
    """Compact discrete derivative: telescoping sum has no deposited DC.

    ``n`` is a whole step. The carrier is the DFT's own fixed-point phase, so
    the pulse and the spectra read from it keep one clock at every step.
    ``dtype`` is the real working precision, by default that of ``freqs``.
    """
    real = jnp.dtype(dtype or freqs.dtype)
    cdtype = jnp.result_type(real, jnp.complex64)
    n = jnp.asarray(n, jnp.int32)

    def primitive(k):
        envelope = jnp.where((k >= 0) & (k < length - 1),
                             jnp.sin(jnp.pi * (k + 1).astype(real) / length)**4, 0.)
        return envelope[..., None] * jnp.conj(phase(k, freqs, dt, dtype=cdtype)) / dt
    return primitive(n) - primitive(n - 1)


def _wavelet_coefficients(freqs, dt, length, target, dtype=None):
    """Solve for a real compact wavelet, preserving silent spatial columns."""
    real = jnp.dtype(dtype or freqs.dtype)
    steps = jnp.arange(length, dtype=jnp.int32)
    basis = _wavelet_basis(freqs, dt, length, steps, real)
    transform = phase(steps, freqs, dt, dtype=jnp.result_type(real, jnp.complex64)).T
    a = jnp.matmul(transform, basis, precision=HIGHEST)
    b = jnp.matmul(transform, jnp.conj(basis), precision=HIGHEST)
    flat = target.reshape((len(freqs), -1))
    cross = complex_solve(jnp.conj(a), jnp.conj(b))
    rhs = flat - jnp.matmul(b, complex_solve(jnp.conj(a), jnp.conj(flat)), precision=HIGHEST)
    weights = complex_solve(a - jnp.matmul(b, cross, precision=HIGHEST), rhs).reshape(target.shape)
    return jnp.where(jnp.any(target != 0, axis=0), weights, 0)


def _wavelet_sample(basis, weights):
    return 2 * jnp.real(jnp.einsum('f,f...->...', basis, weights, precision=HIGHEST))


def _wavelet_matches(target, actual, tolerance):
    """Each spatial column has its own scale, including a silent column's zero."""
    peak = jnp.max(jnp.abs(target), axis=0)
    error = jnp.max(jnp.abs(actual - target), axis=0)
    return (jnp.all(jnp.isfinite(target)) & jnp.all(jnp.isfinite(actual))
            & jnp.all(jnp.isfinite(peak)) & jnp.all(jnp.isfinite(error))
            & jnp.all(error <= tolerance * peak))


def _checked_wavelet_coefficients(freqs, dt, length, targets, dtype=None):
    """Solve the injected real pulses and check their spectra at all bins, including zero targets.

    Close bins make the solve lose digits, and how many depends on the processor. The spectrum that the pulses
    really have shows the loss; the same solve of the difference gives it back.
    Magnetic targets already include their half-step phase. Stream both
    kinds at the E stamp, retaining only two spectra per source.
    """
    real = jnp.dtype(dtype or freqs.dtype)
    weights = tuple(_wavelet_coefficients(freqs, dt, length, t, real) for t in targets)
    double = real == jnp.float64
    cdtype = jnp.complex128 if double else jnp.complex64
    tolerance = 1e-12 if double else 1e-4
    zeros = tuple(jnp.zeros(t.shape, cdtype) for t in targets)

    def realized(weights):
        def sample(n, accumulators):
            basis = _wavelet_basis(freqs, dt, length, n, real)
            return tuple(accumulate(acc, _wavelet_sample(basis, w).astype(real),
                                    n, freqs, dt, kind="E")
                         for acc, w in zip(accumulators, weights))
        return tuple(total for total, _ in jax.lax.fori_loop(0, length, sample, tuple((z, z) for z in zeros)))

    weights = tuple(w + _wavelet_coefficients(freqs, dt, length, target - actual, real)
                    for w, target, actual in zip(weights, targets, realized(weights)))
    valid = jnp.asarray(True)
    for target, w, actual in zip(targets, weights, realized(weights)):
        valid &= jnp.all(jnp.isfinite(w)) & _wavelet_matches(target, actual, tolerance)

    def require_reliable(ok):
        if not bool(ok):
            raise RfxRefusal(
                f"gradient='adjoint' cannot reproduce the target spectrum with a "
                f"{length}-step real wavelet at {tolerance:g} relative tolerance. "
                "Increase n_steps, space the monitor frequencies farther apart, "
                "or use gradient='autodiff'.")
        return np.bool_(True)

    accepted = traced_check("gradient='adjoint'", "wavelet spectrum", require_reliable,
                            jax.lax.stop_gradient(valid), ordered=False,
                            result_shape=jax.ShapeDtypeStruct((), jnp.bool_))
    return tuple(jnp.where(accepted, w, 0) for w in weights)
