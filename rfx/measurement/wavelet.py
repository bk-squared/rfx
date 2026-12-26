"""Compact wavelets for adjoint spectral targets."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
from rfx._internal._precision import HIGHEST
from rfx._traced_check import traced_check
from rfx.core.jax_utils import complex_solve
from rfx.errors import RfxRefusal
from rfx.measurement.dft import accumulate


def _wavelet_basis(freqs, dt, length, n):
    """Compact discrete derivative: telescoping sum has no deposited DC."""
    def primitive(k):
        envelope = jnp.where((k >= 0) & (k < length - 1),
                            jnp.sin(jnp.pi * (k + 1) / length)**4, 0.)
        return envelope[..., None] * jnp.exp(
            2j * jnp.pi * ((k + 1) * dt)[..., None] * freqs)
    return primitive(n) - primitive(n - 1)


def _wavelet_coefficients(freqs, dt, length, target):
    """Solve for a real compact wavelet, preserving silent spatial columns."""
    t = (jnp.arange(length, dtype=freqs.dtype) + 1) * dt
    carrier = jnp.exp(2j * jnp.pi * t[:, None] * freqs)
    basis = _wavelet_basis(freqs, dt, length, jnp.arange(length, dtype=freqs.dtype))
    transform = jnp.conj(carrier).T * dt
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


def _checked_wavelet_coefficients(freqs, dt, length, targets):
    """Check the injected real pulses at all bins, including zero targets.

    Magnetic targets already include their half-step phase. Stream both
    kinds at the E stamp, retaining only two spectra per source.
    """
    weights = tuple(_wavelet_coefficients(freqs, dt, length, t) for t in targets)
    double = freqs.dtype == jnp.float64
    cdtype = jnp.complex128 if double else jnp.complex64
    tolerance = 1e-12 if double else 1e-4
    zeros = tuple(jnp.zeros(t.shape, cdtype) for t in targets)

    def sample(n, accumulators):
        basis = _wavelet_basis(freqs, dt, length, jnp.asarray(n, freqs.dtype))
        return tuple(accumulate(acc, _wavelet_sample(basis, w).astype(freqs.dtype),
                                n, freqs, dt, kind="E")
                     for acc, w in zip(accumulators, weights))

    spectra = jax.lax.fori_loop(0, length, sample, tuple((z, z) for z in zeros))
    valid = jnp.asarray(True)
    for target, w, (actual, _) in zip(targets, weights, spectra):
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
