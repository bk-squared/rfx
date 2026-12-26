"""Coax wave amplitudes and derivatives at weak and strong plane voltages."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx.sources.coaxial_port import coaxial_line_reflection_from_plane_voltages as fit
from tests._x64_compat import enable_x64


PITCH = 0.0015
N = np.arange(3, 22)
Z = 43.0
R = 55.0
X = 38.0
LOAD = R + 1j * X
RHO = (LOAD - Z) / (LOAD + Z)
DRHO = 2 * Z * R / (LOAD + Z)**2
SLOPE = 2 * (RHO.conjugate() * DRHO).real
WAVES = np.array([LOAD + Z, LOAD - Z]) / (2 * Z)


@pytest.mark.parametrize("alpha,side,phase", [
    (0.008, 1, 0.81), (0.0, 1, 0.81), (0.001, -1, 0.81), (0.02, -1, 0.81),
    (0.008, 1, 5 * np.pi / len(N)),
])
def test_scale_and_tangent_at_fixed_propagation(alpha, side, phase):
    step = alpha + 1j * phase
    indices = N[::side]
    positions = side * PITCH * indices
    c = jnp.asarray(np.cosh(step * indices), jnp.complex64)
    s = jnp.asarray(np.sinh(step * indices), jnp.complex64)
    scales = np.array([1, 1e-9, 1e-10, 1e-11, (0.6 + 0.8j) * 1e-12], np.complex64)

    def check(scale, t):
        def observe(x):
            v = scale * (((R * x + 1j * X) / Z) * c + s)
            out = fit(positions, v, reference_plane_m=0.0, lossy=alpha > 0)
            rho = out.reflection
            return (jnp.abs(rho)**2, rho, out.gamma * PITCH,
                    jnp.stack([out.forward_amp, out.backward_amp]),
                    jnp.stack([out.recurrence_residual, out.fit_residual]))

        x = jnp.float32(1)
        val, deriv = jax.jvp(observe, (x,), (t,))
        rev = jax.grad(lambda u: observe(u)[0])(x)
        return val, deriv[:4], rev

    batch = jax.vmap(check, in_axes=(0, None))
    with enable_x64(False):
        for evaluate in (batch, jax.jit(batch)):
            for t in (1., 1 / 55, -0.125):
                val, deriv, rev = evaluate(jnp.asarray(scales), jnp.float32(t))
                power, rho, fitted_step, waves, residuals = map(np.asarray, val)
                dp, drho, dstep, dwaves = (np.asarray(y) / t for y in deriv)
                unit = scales.astype(complex)[:, None]
                np.testing.assert_allclose(power, abs(RHO)**2, rtol=0, atol=5e-6)
                np.testing.assert_allclose(rho, RHO, rtol=0, atol=5e-5)
                np.testing.assert_allclose(fitted_step, step, rtol=0, atol=5e-5)
                np.testing.assert_allclose(residuals, 0., rtol=0, atol=5e-5)
                np.testing.assert_allclose(dp, SLOPE, rtol=0, atol=5e-5)
                np.testing.assert_allclose(rev, SLOPE, rtol=0, atol=5e-5)
                np.testing.assert_allclose(drho, DRHO, rtol=0, atol=5e-5)
                np.testing.assert_allclose(dstep, 0., rtol=0, atol=5e-5)
                np.testing.assert_allclose(waves / unit, np.broadcast_to(WAVES, waves.shape),
                                           rtol=0, atol=5e-5)
                np.testing.assert_allclose(dwaves / unit, R / (2 * Z), rtol=0, atol=5e-5)


@pytest.mark.parametrize("double", [False, True])
def test_fixed_incident_wave_and_reflected_wave_derivatives(double):
    positions = 0.002 * np.arange(1, 13)
    g = 5 + 2j * np.pi * 11e9 * np.sqrt(2.1) / 299792458.
    rho = (10 + 40j) / (110 + 40j)
    drho = 6000 / (110 + 40j)**2
    scales = [1e-6, 1e-9, 4e-10, 1.6e-10, 1e-10, 7.9e-11, 2e-11, 1.2e-11 + 1.6e-11j]

    def observe(x, a):
        load = 60 * x + 40j
        gamma = (load - 50) / (load + 50)
        v = a * (jnp.exp(g * positions) + gamma * jnp.exp(-g * positions))
        out = fit(positions, v, reference_plane_m=0., lossy=True)
        values = jnp.stack([jnp.abs(out.reflection)**2, out.reflection,
                            out.forward_amp, out.backward_amp])
        return jnp.stack([values.real, values.imag], axis=-1)

    def check(a):
        x = jnp.ones((), dtype=a.real.dtype)
        val, tangent = jax.jvp(lambda t: observe(t, a), (x,), (x,))
        return val, tangent, jax.jacrev(observe, argnums=0)(x, a)

    with enable_x64(double):
        amplitudes = jnp.asarray(scales, dtype=jnp.complex128 if double else jnp.complex64)
        value, forward, reverse = jax.jit(jax.vmap(check))(amplitudes)

    units = np.asarray(amplitudes, dtype=complex)[:, None]
    for packed, target in (
        (value, [abs(rho)**2, rho, 1, rho]),
        (forward, [2 * (rho.conjugate() * drho).real, drho, 0, drho]),
        (reverse, [2 * (rho.conjugate() * drho).real, drho, 0, drho]),
    ):
        parts = np.asarray(packed, dtype=np.float64)
        actual = parts[..., 0] + 1j * parts[..., 1]
        actual[:, 2:] /= units
        np.testing.assert_allclose(actual, np.broadcast_to(target, actual.shape), rtol=0, atol=5e-5)
    np.testing.assert_allclose(np.asarray(value)[:, 0, 0], abs(rho)**2, rtol=0, atol=5e-6)


def test_weak_spectrum_next_to_missing_bin():
    from rfx.measurement.coax_records import STATUS_NOT_PROPAGATING, STATUS_OK

    v = np.cosh(0.81j * N) + 0.7 * np.sinh(0.81j * N)
    samples = jnp.asarray(np.stack([v, 0 * v, 1e-11 * v]), jnp.complex64)

    def read(x):
        out = fit(PITCH * N, x, reference_plane_m=0.0)
        return out.status_code, out.reflection

    with enable_x64(False):
        status, rho = jax.jit(jax.vmap(read))(samples)
    np.testing.assert_array_equal(status, [STATUS_OK, STATUS_NOT_PROPAGATING, STATUS_OK])
    assert np.isnan(rho[1])
    np.testing.assert_allclose(np.asarray(rho)[[0, 2]], 0.3 / 1.7, rtol=0, atol=5e-5)


def test_missing_bin_leaves_both_valid_power_derivatives():
    from rfx.measurement.coax_records import STATUS_NOT_PROPAGATING, STATUS_OK

    def read(x):
        out = fit(PITCH * N, x, reference_plane_m=0.0)
        return out.status_code, out.reflection

    def spectrum(x):
        v = ((R * x + 1j * X) / Z * jnp.asarray(np.cosh(0.81j * N))
             + jnp.asarray(np.sinh(0.81j * N)))
        samples = jnp.stack([v, 0 * v, 1e-11 * v])
        return jax.vmap(read)(samples)

    def power(x):
        _, rho = spectrum(x)
        return jnp.sum(jnp.abs(rho[jnp.array([0, 2])])**2)

    with enable_x64(False):
        x = jnp.float32(1)
        status, rho = jax.jit(spectrum)(x)
        _, slope = jax.jvp(power, (x,), (x,))
        reverse = jax.jit(jax.grad(power))(x)
    np.testing.assert_array_equal(status, [STATUS_OK, STATUS_NOT_PROPAGATING, STATUS_OK])
    assert np.isnan(rho[1])
    np.testing.assert_allclose(np.asarray(rho)[[0, 2]], RHO, rtol=0, atol=5e-5)
    np.testing.assert_allclose([slope, reverse], 2 * SLOPE, rtol=0, atol=5e-5)


def test_reciprocal_two_port_with_different_drive_spectra():
    from rfx.measurement.sparam_assembly import _assemble_coaxial_two_port_from_voltages
    from tests.unit.sparams.test_coax_two_port_smatrix import (
        _plant_ab, _plant_two_port_voltages, _Z_PLANES_BOT_M, _Z_PLANES_TOP_M,
        _REF_BOT_M, _REF_TOP_M,
    )

    t = np.array([0.75 - 0.2j, 0.6 + 0.3j, 0.55 - 0.4j])
    r1 = np.array([0.15 + 0.05j, 0.2 - 0.03j, -0.05 + 0.1j])
    r2 = np.array([-0.1 + 0.08j, 0.05 - 0.12j, 0.15 + 0.02j])
    a, b = _plant_ab((r1, t, t, r2), 0.05, 3)
    drive = np.array([[1., 1e-10, 2e-11], [2j, -3e-11j, 1e-11j]])
    gamma = 1j * np.array([40., 50., 65.])
    top, bot = _plant_two_port_voltages(a * drive, b * drive, gamma=gamma)
    dtop, dbot = _plant_two_port_voltages(np.zeros_like(a), a[::-1] * drive, gamma=gamma)

    def read(v_top, v_bot):
        return _assemble_coaxial_two_port_from_voltages(
            z_planes_bot_m=_Z_PLANES_BOT_M, z_planes_top_m=_Z_PLANES_TOP_M,
            ref_bot_m=_REF_BOT_M, ref_top_m=_REF_TOP_M,
            v_top_by_drive=v_top, v_bot_by_drive=v_bot, _prefer_jnp=True,
        )[0]

    with enable_x64(False):
        primals = (jnp.asarray(top), jnp.asarray(bot))
        tangents = (jnp.asarray(dtop), jnp.asarray(dbot))
        got, slope = jax.jvp(jax.jit(read), primals, tangents)
    np.testing.assert_allclose(got, np.array([[r1, t], [t, r2]]), rtol=0, atol=5e-5)
    expected = np.broadcast_to(np.array([[0., 1.], [1., 0.]])[:, :, None], (2, 2, 3))
    np.testing.assert_allclose(slope, expected, rtol=0, atol=5e-5)


def test_scaling_changes_no_bit_of_the_reported_waves(monkeypatch):
    from rfx.measurement import two_wave_fit

    v = jnp.asarray(1e-4 * (np.cosh(0.81j * N) + 0.7 * np.sinh(0.81j * N)), jnp.complex64)
    def read():
        return jax.jit(lambda x: fit(PITCH * N, x, reference_plane_m=0.0))(v)

    scaled = read()
    monkeypatch.setattr(two_wave_fit, "power_of_two_scale", lambda values: jnp.float32(1))
    for got, want in zip(scaled, read(), strict=True):
        np.testing.assert_array_equal(np.asarray(got), np.asarray(want))
