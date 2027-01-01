"""A traced frequency reads the phase of its own number at every step."""

from fractions import Fraction

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx.measurement.dft import phase, transform
from rfx.measurement.port_waves import source_spectrum

BINS = np.array([3.137e9, 7.211e9, 1.4517e10], np.float32)
DT = 1.9066e-12


@pytest.mark.parametrize("step", [1000, 100000, 10000000])
@pytest.mark.parametrize("sign", [1, -1])
def test_a_traced_phase_does_not_drift_with_the_step(step, sign):
    weight = jax.jit(lambda f: phase(step, f, DT, "H"))(jnp.asarray(sign * BINS))
    turns = [float(Fraction(float(f)) * Fraction(DT) * (step + Fraction(1, 2)) % 1) for f in sign * BINS]
    error = np.abs(np.asarray(weight) / np.float32(DT) - np.exp(-2j * np.pi * np.array(turns)))
    assert error.max() < 3e-7


def test_a_drive_that_cancels_has_no_spectrum_under_jit():
    dt = 2.0 ** -39
    drive = np.zeros(480, np.float32)
    drive[[384, 448]] = 1
    freqs = jnp.asarray(np.array([1, 3, 5, 7, 9, 11, 13]) * 2.0 ** 32, jnp.float32)
    spectrum = jax.jit(lambda f: source_spectrum(jnp.asarray(drive), f, dt, jnp.complex64))(freqs)
    np.testing.assert_array_equal(np.asarray(spectrum), 0)


def test_the_derivative_in_a_traced_frequency_and_step_is_the_analytic_one():
    n = np.arange(40000)
    record = (np.random.default_rng(0).normal(size=len(n)) * np.exp(-n / 15000)).astype(np.float32)

    def power(freqs, dt):
        return jnp.sum(jnp.abs(transform(jnp.asarray(record), freqs, dt) / DT) ** 2)

    slopes = jax.jit(jax.grad(power, (0, 1)))(jnp.asarray(BINS), jnp.float32(DT))
    dt = float(np.float32(DT))
    freqs = BINS.astype(float)
    kernel = np.exp(-2j * np.pi * np.outer(freqs, n + 1) * dt)
    spectrum = kernel @ record * dt
    by_time = kernel @ (record * (n + 1))
    in_freqs = 2 * np.real(spectrum.conj() * -2j * np.pi * dt * dt * by_time) / DT ** 2
    in_dt = 2 * np.sum(np.real(spectrum.conj() * (spectrum / dt - 2j * np.pi * freqs * dt * by_time))) / DT ** 2
    assert np.max(np.abs(np.asarray(slopes[0]) - in_freqs)) <= 1e-5 * np.max(np.abs(in_freqs))
    assert abs(float(slopes[1]) - in_dt) <= 1e-5 * abs(in_dt)


@pytest.mark.parametrize("trace_dt", [False, True])
@pytest.mark.parametrize("trace_bins", [False, True])
def test_last_impulse_uses_the_original_precision_of_each_operand(trace_dt, trace_bins):
    step = 100000
    x = jnp.zeros(step + 1, jnp.float32).at[-1].set(1.)
    bins = np.array([3.137e9, -7.211e9, 14.517e9], np.float64)
    dt = np.float32(DT) if trace_dt else DT
    frequencies = bins.astype(np.float32) if trace_bins else bins

    @jax.jit
    def read(f, t):
        f = f if trace_bins else frequencies
        t = t if trace_dt else dt
        return phase(step, f, t), transform(x, f, t)

    reference = np.exp(-2j * np.pi * frequencies.astype(float) * float(dt) * (step + 1))
    for value in read(frequencies, dt):
        np.testing.assert_allclose(np.asarray(value) / float(dt), reference, atol=3e-7, rtol=0)
