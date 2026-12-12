"""Mixed MSL operands retain their widest precision with x64 enabled."""
import jax.numpy as jnp
import numpy as np
import pytest

from rfx.measurement.msl_waves import _lstsq_alpha_gamma
from rfx.probes.msl_wave_decomp import _estimate_beta, _solve_q, extract_msl_nprobe
from tests._x64_compat import enable_x64


def _inputs():
    x = jnp.asarray([0., .003123456789, .006234567891, .009345678912, .012456789123], dtype=jnp.float64)
    beta = jnp.asarray(100.123456789 + 0j, dtype=jnp.complex128)
    v = (1.123456789 * jnp.exp(-1j * beta * x)
         + (.123456789 + .076543219j) * jnp.exp(1j * beta * x)).astype(jnp.complex64)
    return v, x, beta


def _assert_double(actual, expected):
    for a, e in zip(actual, expected):
        assert a.dtype == e.dtype
        assert a.dtype in (jnp.dtype('complex128'), jnp.dtype('float64'))
        np.testing.assert_allclose(a, e, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize('wide', [1, 2])
def test_solve_q_mixed_precision(wide):
    with enable_x64():
        v, _, _ = _inputs()
        args = [v[k] for k in range(3)]
        args[wide] = jnp.asarray(complex(args[wide]) + 1.23456789e-9j, dtype=jnp.complex128)
        ref = _solve_q(*(a.astype(jnp.complex128) for a in args))
        _assert_double([_solve_q(*args)], [ref])


@pytest.mark.parametrize('wide', ['x', 'beta0'])
def test_estimate_beta_mixed_precision(wide):
    with enable_x64():
        v, x, beta = _inputs()
        if wide == 'x':
            beta = beta.astype(jnp.complex64)
        else:
            x = x.astype(jnp.float32)
        actual, railed = _estimate_beta(v, x, beta)
        ref, ref_railed = _estimate_beta(v.astype(jnp.complex128), x.astype(jnp.float64), beta.astype(jnp.complex128))
        _assert_double([actual], [ref])
        assert railed == ref_railed


@pytest.mark.parametrize('wide', ['x', 'beta'])
def test_lstsq_mixed_precision(wide):
    with enable_x64():
        v, x, beta = _inputs()
        if wide == 'x':
            beta = beta.astype(jnp.complex64)
        else:
            x = x.astype(jnp.float32)
        actual = _lstsq_alpha_gamma(v, x, beta)
        ref = _lstsq_alpha_gamma(v.astype(jnp.complex128), x.astype(jnp.float64), beta.astype(jnp.complex128))
        _assert_double(actual, ref)


@pytest.mark.parametrize('wide', ['i1', 'x', 'beta0'])
def test_nprobe_mixed_precision(wide):
    with enable_x64():
        v, x, beta = _inputs()
        i1 = jnp.asarray(.017123456789 + .003456789123j, dtype=jnp.complex128)
        x = x if wide == 'x' else x.astype(jnp.float32)
        beta0 = jnp.real(beta).astype(jnp.float64 if wide == 'beta0' else jnp.float32)
        i1 = i1 if wide == 'i1' else i1.astype(jnp.complex64)
        actual = extract_msl_nprobe(v, x, i1, beta0)
        ref = extract_msl_nprobe(v.astype(jnp.complex128), x.astype(jnp.float64), i1.astype(jnp.complex128), beta0.astype(jnp.float64))
        keys = ['s11', 'z0', 'alpha', 'gamma', 'beta', 'q', 'residual', 'fit_span_phase', 'fit_amplification']
        _assert_double([actual[k] for k in keys], [ref[k] for k in keys])
        np.testing.assert_array_equal(actual['beta_railed'], ref['beta_railed'])
