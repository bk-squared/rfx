"""A settled field does not guarantee an accurate reciprocal source."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx import Box, CustomWaveform, GaussianPulse, RfxRefusal, Simulation
from rfx.measurement.wavelet import (
    _checked_wavelet_coefficients, _wavelet_basis, _wavelet_coefficients,
    _wavelet_matches, _wavelet_sample,
)
from tests._x64_compat import enable_x64


def _dft(samples, freqs, dt):
    times = (np.arange(len(samples)) + 1) * dt
    return np.exp(-2j * np.pi * np.asarray(freqs, np.float64)[:, None] * times) @ samples * dt


def _spectrum(freqs, dt, length, weights):
    def sample(n):
        return _wavelet_sample(_wavelet_basis(freqs, dt, length, n), weights)

    wave = jax.lax.map(sample, jnp.arange(length, dtype=freqs.dtype))
    return _dft(np.asarray(wave), freqs, dt)


@pytest.mark.parametrize("dtype,tol", [(jnp.float32, 1e-4), (jnp.float64, 1e-12)])
def test_real_source_spectrum_including_unused_bins(dtype, tol):
    with enable_x64(dtype == jnp.float64):
        dt = 2.8598623043e-12
        freqs = jnp.asarray(4e9 + 250e6 * np.arange(19), dtype)
        target = jnp.zeros((19, 2), jnp.result_type(dtype, jnp.complex64)).at[0, 0].set(1 + 2j)
        shifted = target * jnp.exp(-1j * jnp.pi * freqs[:, None] * dt)
        for t in (target, shifted):
            w = _wavelet_coefficients(freqs, dt, 600, t)
            actual = _spectrum(freqs, dt, 600, w)
            peak = np.max(np.abs(t[:, 0]))
            error = np.max(np.abs(actual[:, 0] - np.asarray(t[:, 0])))
            assert not np.isfinite(error) or error > tol * peak
            with pytest.raises(RfxRefusal, match="target spectrum"):
                _checked_wavelet_coefficients(freqs, dt, 600, (t,))

        weights = _checked_wavelet_coefficients(freqs, dt, 2400, (target, shifted))
        for t, w in zip((target, shifted), weights):
            actual = _spectrum(freqs, dt, 2400, w)
            assert np.max(np.abs(actual - np.asarray(t))) <= tol * np.max(np.abs(t))
            np.testing.assert_array_equal(actual[:, 1], 0)


def test_close_bins_keep_a_margin_to_the_tolerance_on_every_processor():
    """Two bins a quarter of a cycle apart over the pulse: without the second solve the error is 0.76 to 1.0 of it."""
    freqs, dt = jnp.asarray([6.4e9, 8.4e9], jnp.float32), 3.8131497390620115e-12
    rng = np.random.default_rng(0)
    target = jnp.asarray(rng.normal(size=(2, 40)) + 1j * rng.normal(size=(2, 40)), jnp.complex64)
    (weights,) = _checked_wavelet_coefficients(freqs, dt, 32, (target,))
    error = np.abs(_spectrum(freqs, dt, 32, weights) - np.asarray(target)).max(axis=0)
    assert (error <= 5e-5 * np.abs(np.asarray(target)).max(axis=0)).all()


def test_bright_neighbour_cannot_mask_leakage_into_a_zero_bin():
    target = jnp.array([[1e6j, 1j], [0j, 0j]], jnp.complex64)
    actual = jnp.array([[1e6j, 1j], [1j, .001j]], jnp.complex64)
    assert _wavelet_matches(target[:, :1], actual[:, :1], 1e-4)
    assert not _wavelet_matches(target, actual, 1e-4)


def test_silent_source_survives_singular_solve_but_nonfinite_target_is_refused():
    freqs = jnp.array([0.06, 0.08], jnp.float32)
    silent = jnp.zeros((2, 3), jnp.complex64)
    (weights,) = _checked_wavelet_coefficients(freqs, 1., 1, (silent,))
    np.testing.assert_array_equal(weights, 0)
    with pytest.raises(RfxRefusal, match="target spectrum"):
        _checked_wavelet_coefficients(freqs, 1., 128, (silent, silent.at[0, 1].set(jnp.nan)))


def _ez_response(freqs):
    domain = (.018, .012, .012)
    sim = Simulation(domain=domain, freq_max=9e9, dx=.0015, boundary="pec", precision="float64")
    sim.add_material("loss", eps_r=2., sigma=.6)
    sim.add(Box((0.,) * 3, domain), material="loss")
    sim.add_source((.003, .006, .006), "ez", amplitude_kind="field",
                   waveform=GaussianPulse(f0=5e9, bandwidth=.9, cutoff=5))
    sim.add_probe((.015, .006, .006), "ez")
    sim.add_dft_plane_probe(axis="x", coordinate=.015, component="ez", name="read",
                            region=(4, 5, 4, 5), freqs=freqs)

    def response(p, steps=2400, mode="adjoint"):
        return sim.forward(design_box=((.006, .003, .003), (.009, .006, .006)),
                           design_eps_override=jnp.full((3, 3, 3), p), n_steps=steps,
                           gradient=mode, checkpoint_segments=8, skip_preflight=True)

    return response


def _power(result):
    return jnp.abs(result.dft_planes["read"].accumulator[0, 0, 0] / result.dt) ** 2


@pytest.mark.parametrize("compiled", [False, True])
def test_unused_bins_cannot_silently_reverse_a_gradient(compiled):
    with enable_x64():
        response = _ez_response(4e9 + 250e6 * np.arange(19))
        grad = jax.grad(lambda p: _power(response(p)))
        if compiled:
            grad = jax.jit(grad)
        expected = jax.errors.JaxRuntimeError if compiled else RfxRefusal
        with pytest.raises(expected, match="target spectrum.*n_steps.*autodiff"):
            jax.block_until_ready(grad(2.5))


def test_well_resolved_gradients_match_direct_probe_differences():
    with enable_x64():
        dense = _ez_response(4e9 + 250e6 * np.arange(19))
        p = 2.5

        @jax.jit
        def record(x):
            r = dense(x, mode="autodiff")
            return r.time_series[:, 0], r.dt

        def direct(x):
            field, dt = record(x)
            z = _dft(np.asarray(field), [4e9], float(dt))[0]
            return abs(z / float(dt)) ** 2

        differences = [(direct(p + h) - direct(p - h)) / (2 * h) for h in (.0004, .00008)]
        reference = differences[-1]
        assert reference > 0
        np.testing.assert_allclose(differences[0], reference, rtol=.01)
        reverse = jax.jit(jax.grad(lambda x: _power(dense(x, mode="autodiff"))))(p)
        np.testing.assert_allclose(reverse, reference, rtol=.01)
        value = _power(dense(p))

        def compare(bins):
            response = _ez_response(jnp.asarray(bins))
            grad = jax.jit(jax.value_and_grad(lambda x, n: _power(response(x, n))), static_argnums=1)
            short_value, short = grad(p, 2400)
            _, long = grad(p, 3600)
            np.testing.assert_allclose(short_value, value, rtol=1e-10)
            np.testing.assert_allclose(short, long, rtol=.01)
            np.testing.assert_allclose(short, reference, rtol=.01)

        compare([4e9])
        compare([4e9, 6e9])


@pytest.mark.parametrize("component", ["ey", "hz"])
def test_default_mean_power_and_magnetic_point_refuse_bad_sources(component):
    with enable_x64():
        domain = (.020, .016, .012)
        sim = Simulation(domain=domain, dx=.002, freq_max=6.3e9, boundary="pec", precision="float64")
        sim.add_material("loss", eps_r=2., sigma=.5)
        sim.add(Box((0.,) * 3, domain), material="loss")
        sim.add_source((.004, .006, .006), "ey", amplitude_kind="field",
                       waveform=CustomWaveform(lambda t: jnp.where(t < 1.e-13, 1., 0.)))
        sim.add_probe((.016, .010, .006), component)
        default = component == "ey"
        sim.add_dft_plane_probe(axis="x", coordinate=.016, component=component,
                                region=(5, 6, 3, 4), name="read",
                                freqs=None if default else 2.5e9 + 200e6 * np.arange(19))

        def loss(eps):
            r = sim.forward(design_box=((.008, .006, .004), (.010, .008, .006)),
                            design_eps_override=eps, n_steps=3200 if default else 2000,
                            gradient="adjoint", checkpoint_segments=40, skip_preflight=True)
            if default:
                power = jnp.abs(r.dft_planes["read"].accumulator[:, 0, 0] / r.dt) ** 2
                assert power.shape == (50,)
                return jnp.mean(power)
            return _power(r)

        with pytest.raises(jax.errors.JaxRuntimeError, match="target spectrum.*autodiff"):
            jax.block_until_ready(jax.jit(jax.grad(loss))(jnp.full((2, 2, 2), 2.75)))
