"""The reciprocity overlap must retain small late contributions on every edge."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx.measurement.dft import phase
from rfx.stepping.adjoint_scan import _add_design_terms


def test_small_late_terms_survive_in_each_design_spectrum():
    scale = np.array([[1+2j, -2+1j], [4-1j, -1-4j], [-2-4j, 4-2j]], np.complex64)
    terms = np.broadcast_to(scale, (4097, 3, 2)).copy()
    terms[1:] *= 2**-25

    def accumulate(data):
        zeros = tuple((jnp.zeros_like(x), jnp.zeros_like(x)) for x in data[0])

        def step(pairs, row):
            return _add_design_terms(pairs, row), None

        result, _ = jax.lax.scan(step, zeros, data)
        return jnp.stack([total for total, _ in result])

    actual = jax.jit(accumulate)(terms)
    reference = terms.sum(axis=0, dtype=np.complex128)
    np.testing.assert_allclose(actual, reference, rtol=2**-22, atol=0)


def test_adjoint_scan_carries_compensation_only_for_active_spectra(monkeypatch):
    import rfx.stepping as stepping
    from tests.unit.autodiff.test_reciprocity_adjoint import fixture, objective

    sim, eps = fixture("float32", True)
    loss = objective(sim, steps=48, mode="adjoint")
    recorded_scan = stepping.recorded_scan
    carries = []

    def observe(step, initial, *args, **kwargs):
        state, electric, curl, *_ = initial
        for group in (electric, curl):
            for total, correction in group:
                assert total.shape == correction.shape
                assert total.dtype == correction.dtype == jnp.complex64
        carries.append(("dft_planes" in state, len(electric), len(curl)))
        return recorded_scan(step, initial, *args, **kwargs)

    monkeypatch.setattr(stepping, "recorded_scan", observe)
    jax.eval_shape(loss, eps, None)
    assert carries == [(True, 0, 0)]
    carries.clear()
    jax.eval_shape(jax.grad(loss), eps, None)
    assert carries == [(True, 3, 3), (False, 3, 0)]


@pytest.mark.parametrize("steps", [36500, 146000])
def test_design_spectrum_does_not_drift_with_the_record(steps):
    """A decaying signal of three tones against a double-precision sum of the same samples."""
    dt, tau = 1.9066e-12, 40.3e-9
    freqs = np.linspace(.45e9, 4.5e9, 41)
    t = np.arange(steps) * dt
    samples = (.1 * np.exp(-t / tau) * sum(
        np.sin(2 * np.pi * f * t + 1) for f in (1.4625e9, 2.98125e9, 4.39875e9))).astype(np.float32)
    reference = np.array([np.exp(-2j * np.pi * f * (np.arange(steps) + 1) * dt) @ samples.astype(float)
                          for f in freqs]) * dt

    def step(pairs, row):
        return _add_design_terms(pairs, (phase(row[0], freqs, dt, dtype=np.complex64) * row[1],)), None

    zero = jnp.zeros(len(freqs), jnp.complex64)
    ((total, _),), _ = jax.jit(lambda: jax.lax.scan(
        step, ((zero, zero),), (jnp.arange(steps), jnp.asarray(samples))))()
    error = np.max(np.abs(np.asarray(total) - reference)) / np.max(np.abs(reference))
    print(f"{steps} steps: {error:.2e} of the peak")
    assert error <= 1e-6
