"""Single-precision phases and sums must not drift with the length of a record."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx.measurement import ringdown_blocked
from rfx.measurement.wavelet import _wavelet_basis, _wavelet_coefficients, _wavelet_sample
from rfx.ringdown import _jax as rj
from tests._x64_compat import enable_x64

DT = 3.8e-12


@pytest.mark.parametrize("length", [9000, 36500])
def test_adjoint_source_keeps_its_spectrum_on_a_long_pulse(length):
    freqs = np.array([4.1e9, 5.3e9, 6.7e9])
    target = np.array([[1 + 2j, 0], [-2 + .3j, 0], [.5 - 1j, 0]], np.complex64)

    @jax.jit
    def pulse(t):
        weights = _wavelet_coefficients(freqs, DT, length, t, jnp.float32)
        return jax.lax.map(lambda n: _wavelet_sample(
            _wavelet_basis(freqs, DT, length, n, jnp.float32), weights), jnp.arange(length))

    wave = np.asarray(pulse(jnp.asarray(target)), np.float64)
    turns = np.outer(freqs, np.arange(length) + 1) * DT
    actual = np.exp(-2j * np.pi * (turns % 1)) @ wave * DT
    error = np.max(np.abs(actual - target)) / np.max(np.abs(target))
    print(f"pulse of {length} steps: spectrum error {error:.2e} of the peak")
    assert error <= 5e-6
    np.testing.assert_array_equal(actual[:, 1], 0)


def _ringing(length):
    poles = np.array([-1.1e7 + 2j * np.pi * 3.31e9, -.7e7 + 2j * np.pi * 4.87e9,
                      -1.6e7 + 2j * np.pi * 5.02e9, -.9e7 + 2j * np.pi * 6.93e9])
    residues = np.array([[.4 + .2j, .2 - .1j], [.1 - .3j, .3 + .2j],
                         [-.2 + .1j, .1 + .4j], [.3 - .1j, -.2 + .2j]])
    moved = np.array([.2e6 + 3e7j, -.1e6 - 2e7j, .3e6 + 1e7j, -.2e6 + 4e7j])
    t = np.arange(length) * DT
    waves = np.exp(t[:, None] * poles)
    y = 2 * (waves @ residues).real
    dy = 2 * ((t[:, None] * waves * moved) @ residues).real
    return y, dy, np.concatenate([poles, poles.conj()])


@pytest.mark.parametrize("factors", [(), (2,)], ids=["every-sample", "decimated"])
@pytest.mark.parametrize("length", [16384, 65536])
def test_completed_ring_down_agrees_with_double_precision(length, factors):
    y, dy, poles = _ringing(length)
    freqs = np.linspace(3e9, 7e9, 81)

    def run(dtype):
        def complete(a):
            s, mask, status, arg, _ = rj.host_poles(lambda w: poles, a, 12, DT, freqs)
            spectra, aux = rj.completion(a, DT, freqs, 0, s, mask, arg, return_aux=True, factors=factors)
            return spectra, aux["s"], aux["c"], jnp.maximum(status, aux["fit_status"])

        (spectra, _, c, status), (dspectra, ds, _, _) = jax.jit(lambda a, b: jax.jvp(complete, (a,), (b,)))(
            jnp.asarray(y, dtype), jnp.asarray(dy, dtype))
        assert int(status) == rj.STATUS_OK
        return [np.asarray(v) for v in (spectra, c, dspectra, ds)]

    y, dy = y.astype(np.float32), dy.astype(np.float32)
    single = run(jnp.float32)
    with enable_x64():
        double = run(jnp.float64)
    errors = [np.max(np.abs(a - b)) / np.max(np.abs(b)) for a, b in zip(single, double)]
    print(f"{length} samples {factors}: spectrum {errors[0]:.2e}, amplitudes {errors[1]:.2e}, "
          f"spectrum tangent {errors[2]:.2e}, pole tangent {errors[3]:.2e}")
    assert errors[0] <= 2e-5
    assert errors[3] <= 1e-2


def test_host_phase_words_only_in_single_precision():
    window = np.ones((64, 1))
    poles = np.array([-1e8 + 2j * np.pi * 5e9])

    def phases(dtype):
        return rj.host_poles(lambda w: poles, jnp.asarray(window, dtype), 2, DT, np.array([5e9]))[3]

    words = np.asarray(phases(jnp.float32).turns, np.float64)
    turns = words[0] * 2.0 ** -32 + words[1] * 2.0 ** -64
    np.testing.assert_allclose(turns, [1 - 5e9 * DT, 0], rtol=0, atol=1e-15)
    with enable_x64():
        assert not isinstance(phases(jnp.float64), rj.HostPhases)


def test_the_blocks_of_a_long_record_factor_to_working_precision():
    """The joined float32 factor reproduces the Gram matrix of its own rows."""
    samples, dt, count = 200000, 1e-3, 12
    rate = np.linspace(1, count, count) / (samples * dt)
    poles = -rate + 1j * np.linspace(40, 900, count)
    poles = np.concatenate([poles, poles.conj()]).astype(np.complex64)
    record = np.random.default_rng(3).normal(size=(samples, 2)).astype(np.float32)
    mask = jnp.ones(len(poles), jnp.float32)
    size = 1310
    starts = range(0, samples, size)
    plan = tuple((a, min(a + size, samples)) for a in starts)
    r11, r12, r13, r22, r23, nb, nt = (
        np.asarray(q, complex) for q in ringdown_blocked._factor(
            jnp.asarray(record), jnp.asarray(poles), dt, mask, plan))
    factor = np.block([[r11, r12, r13], [np.zeros_like(r11), r22, r23]])
    gram = 0
    for start, stop in plan:
        b, tb = ringdown_blocked._rows(jnp.asarray(poles), dt, start, stop - start, stop, mask)
        rows = np.hstack([np.asarray(b, complex) / nb, np.asarray(tb, complex) / nt, record[start:stop]])
        gram = gram + rows.conj().T @ rows
    scale = np.sqrt(np.diag(gram).real)
    error = np.abs(gram - factor.conj().T @ factor) / np.outer(scale, scale)
    assert error[:2 * len(poles)].max() < 1e-5
