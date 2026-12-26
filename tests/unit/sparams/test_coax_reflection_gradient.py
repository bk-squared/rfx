"""Branch-sensitive gradients of the three-plane coax voltage fit."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx.measurement import coax_records
from rfx.sources.coaxial_port import coaxial_line_reflection_from_plane_voltages
from tests._x64_compat import enable_x64

_SPACING = 0.001
_PLANES = np.arange(3) * _SPACING
_CASES = (
    (-0.1, -11.5, -14.0),
    (0.0, -11.5, -14.0),
    (0.1, -11.5, -14.0),
    (-1e-7, -11.5, -14.0),
    (-0.1, 11.5, 14.0),
    (-0.1, -11.500034, 11.5),
)


def _fit(v):
    return coaxial_line_reflection_from_plane_voltages(_PLANES, v, reference_plane_m=0.0)


def _voltages(x, left, right):
    return jnp.array([x + 1j * left, 17.0, 1j * right])


def _loss(x, left, right):
    r = _fit(_voltages(x, left, right)).reflection
    return r.real + r.imag


def _analytic(v):
    """Differentiate the normal equations, including the nonzero fit residual."""
    a = np.arccosh((v[0] + v[2]) / 34.0)
    da = 1.0 / (34.0 * np.sinh(a))
    if a.imag < 0:
        a, da = a.conjugate(), da.conjugate()
    k = np.array([[-1.0, 1.0], [0.0, 0.0], [1.0, -1.0]])
    phi = np.exp(k * a)
    dphi = k * da * phi
    ab = np.linalg.lstsq(phi, v, rcond=None)[0]
    rhs = phi.conj().T @ (np.array([1.0, 0.0, 0.0]) - dphi @ ab)
    rhs += dphi.conj().T @ (v - phi @ ab)
    dA, dB = np.linalg.solve(phi.conj().T @ phi, rhs)
    A, B = ab
    dr = np.exp(2 * a) * (dB + 2 * da * B - B * dA / A) / A
    return da / _SPACING, dr


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_coax_fit_keeps_original_primal_bytes(monkeypatch, dtype):
    with enable_x64():
        inputs = [np.asarray(_voltages(*args), dtype=dtype) for args in _CASES]
        with monkeypatch.context() as original:
            original.setattr(coax_records, "_coax_acosh", jnp.arccosh)
            old_fit = jax.jit(lambda v: _fit(v))
            baseline = [old_fit(v) for v in inputs]
        fit = jax.jit(_fit)
        for v, expected in zip(inputs, baseline, strict=True):
            for got, want in zip(fit(v), expected, strict=True):
                assert got.dtype == want.dtype
                assert got.shape == want.shape
                assert np.asarray(got).tobytes() == np.asarray(want).tobytes()


def test_coax_fit_derivative_follows_selected_branch():
    with enable_x64():
        loss = jax.jit(_loss)
        grad = jax.jit(jax.grad(_loss))
        fit = jax.jit(_fit)
        for args in _CASES:
            x, left, right = args
            v = _voltages(*args)
            dg, dr = _analytic(np.asarray(v))
            _, tangent = jax.jvp(fit, (v,), (jnp.array([1.0 + 0j, 0j, 0j]),))
            np.testing.assert_allclose(tangent.gamma, dg, rtol=1e-9, atol=1e-10)
            np.testing.assert_allclose(tangent.reflection, dr, rtol=1e-9, atol=1e-10)
            ad = grad(*args)
            np.testing.assert_allclose(ad, dr.real + dr.imag, rtol=1e-9, atol=1e-10)
            for step in (1e-4, 1e-5, 1e-6):
                fd = (loss(x + step, left, right) - loss(x - step, left, right)) / (2 * step)
                np.testing.assert_allclose(ad, fd, rtol=1e-6, atol=1e-7)
