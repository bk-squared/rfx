"""Exact time records for the three Fresnel reflection readers."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx.probes import (
    fresnel_reflection_coefficient,
    oblique_reflection_coefficient,
    oblique_reflection_magnitude,
)

F0 = 5e9
DT = 1/(32*F0)


def test_long_record_phase_and_slope_at_one_tenth_turn_per_sample():
    n = 131072
    unit = np.exp(-2j * np.pi * ((n - 1) % 10) / 10)

    def read(series, amplitude):
        total = series.at[-1, 0].set(amplitude)
        return fresnel_reflection_coefficient(
            total, series, f0=F0, dt=1/(10*F0), probe_distances=[0.],
        )

    with jax.enable_x64(False):
        series = jnp.zeros((n, 1), jnp.float32).at[0, 0].set(1.)
        for run in (read, jax.jit(read), jax.checkpoint(read)):
            value = run(series, .5)
            primal, slope = jax.jvp(lambda x: run(series, x), (.5,), (1.,))
            grad = jax.grad(lambda x: run(series, x).real)(.5)
            np.testing.assert_allclose([value, primal, slope, grad],
                                       [.5*unit, .5*unit, unit, unit.real], rtol=1e-4)


@pytest.mark.parametrize("mode", ["normal", "oblique", "magnitude"])
@pytest.mark.parametrize("cycles", [6, 12, 24])
def test_glass_value_and_derivatives(mode, cycles):
    with jax.enable_x64():
        x = np.arange(8, 24)
        sin2 = 0. if mode == "normal" else .25
        a = np.sqrt(1-sin2)
        b = np.sqrt(2.25-sin2)
        sign = -1 if mode == "magnitude" else 1
        expected = sign*(a-b)/(a+b)
        slope = -sign*a/(b*(a+b)**2)
        ns = 32*cycles
        t = 2*np.pi*np.arange(ns+5)[:, None]/32
        p = 2*np.pi*(25-x)*a/32
        incident = jnp.asarray(np.cos(t+p))
        returning = jnp.asarray(np.cos(t-p))
        d = (25-x)*299792458./(32*F0)

        def read(er, level, dt):
            z = jnp.sqrt(er-sin2)
            u = level*incident
            v = level*(incident + (a-z)/(a+z)*returning)
            v = v.at[ns:].set(1.)
            opts = dict(f0=F0, dt=dt, n_gate=ns)
            if mode == "normal":
                return fresnel_reflection_coefficient(v, u, probe_distances=d, **opts)
            if mode == "oblique":
                return oblique_reflection_coefficient(
                    v, u, probe_index=x, interface_index=25., **opts,
                )
            return oblique_reflection_magnitude(v, u, **opts)

        levels = jnp.array([1., 1e-10, 3e-27, 2e-27])
        for stamp in (DT, jnp.float64(DT)):
            value = read(2.25, levels[-1], stamp)
            assert value.dtype == (jnp.float64 if mode == "magnitude" else jnp.complex128)
            np.testing.assert_allclose(value, expected, rtol=0., atol=1e-11)

        def derivatives(level):
            def response(er, gain):
                return read(er, level*gain, DT)

            value, tangent = jax.jvp(response, (2.25, 1.), (1., 0.))
            grad = jax.grad(lambda er, gain: response(er, gain).real, argnums=(0, 1))
            material, common = grad(2.25, 1.)
            return value, tangent, material, common

        batch = jax.jit(jax.vmap(jax.checkpoint(derivatives)))(levels)
        for actual, target in zip(batch, (expected, slope, slope, 0.)):
            np.testing.assert_allclose(actual, target, rtol=0., atol=1e-11)


def test_binary_weak_return_and_mixed_histories():
    with jax.enable_x64():
        u = jnp.array([1., 0., -1., 0.])[:, None]
        weak = 2.**-30
        for total, incident, expected in (
            ((1-weak)*u, u, -weak),
            ((1-weak)*u, u.astype(jnp.float32), -weak),
            (u.astype(jnp.float32), (1+weak)*u, -weak/(1+weak)),
        ):
            result = fresnel_reflection_coefficient(
                total, incident, f0=F0, dt=1/(4*F0), probe_distances=[0.],
            )
            np.testing.assert_allclose(result, expected, rtol=1e-10, atol=0.)


@pytest.mark.parametrize("dtype,tol", [(jnp.complex64, 1e-5), (jnp.complex128, 1e-11)])
def test_banked_bloch_wave_and_magnitude_weights(dtype, tol):
    with jax.enable_x64():
        x = np.arange(16).reshape(2, 8).T.ravel()
        t = 2*np.pi*np.arange(192)[:, None]/32
        phase = np.pi*(x-19)/4
        inc = jnp.asarray(2e-27*np.exp(-1j*t + 1j*phase), dtype)
        back = jnp.asarray(2e-27*np.exp(-1j*t - 1j*phase), dtype)
        total = inc + (.3+.4j)*back
        result = oblique_reflection_coefficient(
            total, inc, f0=F0, dt=DT, probe_index=x, interface_index=19.,
        )
        np.testing.assert_allclose(result, .3-.4j, rtol=0., atol=tol)
        def magnitude(real):
            return oblique_reflection_magnitude(inc + (real+.4j)*back, inc, f0=F0, dt=DT)

        derivative = jax.grad(magnitude)(jnp.asarray(.3, inc.real.dtype))
        np.testing.assert_allclose(derivative, .6, rtol=0., atol=tol)
        weights = jnp.array([1., 3.], dtype=dtype)
        u = inc[:, :2]*weights
        v = u + back[:, :2]*weights*jnp.array([.125, .625], dtype=dtype)
        value = oblique_reflection_magnitude(v, u, f0=F0, dt=DT)
        np.testing.assert_allclose(value, .5, rtol=0., atol=tol)


def test_unlit_record_has_no_finite_reflection():
    dark = jnp.zeros((64, 2))
    opts = dict(f0=F0, dt=DT)
    results = (
        fresnel_reflection_coefficient(dark, dark, probe_distances=[0., .001], **opts),
        oblique_reflection_coefficient(dark, dark, probe_index=[0, 1], interface_index=3., **opts),
        oblique_reflection_magnitude(dark, dark, **opts),
    )
    assert all(not np.isfinite(value) for value in results)
    for gate in (0, 65):
        with pytest.raises(ValueError, match="n_gate"):
            oblique_reflection_magnitude(dark, dark, n_gate=gate, **opts)
