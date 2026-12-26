"""Full-rank TEM voltage fit at equal singular values, both load directions."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx.sources.coaxial_port import coaxial_line_reflection_from_plane_voltages as extract
from tests._x64_compat import enable_x64

D = 0.002


def samples(xp, e, step, count, skew):
    n = xp.arange(2, count + 2)
    a = step * xp.sqrt(e) * n
    v = 75 * xp.cosh(a) + (50 / xp.sqrt(e)) * xp.sinh(a)
    if skew:
        v = xp.concatenate((v[:1] + skew * xp.conj(v[-2:-1]), v[1:-1],
                            v[-1:] - skew * xp.conj(v[1:2])))
    return v


def measured(e, q, count, attenuation, side, shift, skew=0.0):
    z = D * np.arange(2, count + 2)
    v = samples(jnp, e, attenuation + 1j * q, count, skew)
    if side < 0:
        z, v = -z[::-1], v[::-1]
    result = extract(z, v, reference_plane_m=side * shift * D, lossy=attenuation > 0)
    rho = result.reflection
    return jnp.stack((rho.real, rho.imag, jnp.abs(rho)**2))


def exact(q, attenuation, shift):
    s = (attenuation + 1j * q) * shift
    factor = np.exp(-2 * s)
    rho = 0.2 * factor
    drho = (0.24 - 0.2 * s) * factor
    return (np.stack((rho.real, rho.imag, abs(rho)**2), axis=-1),
            np.stack((drho.real, drho.imag, 2 * (np.conj(rho) * drho).real), axis=-1))


@pytest.mark.parametrize("wide", [False, True])
@pytest.mark.parametrize("count,attenuation,side,shift", [
    (12, 0.0, 1, 0.0), (12, 0.001, 1, 0.0),
    (8, 0.025, -1, 0.75), (16, 0.001, 1, 0.75),
])
def test_public_complex_and_power_derivatives(wide, count, attenuation, side, shift):
    ks = np.arange(1, count // 2)
    offsets = np.array([0.0, -1e-7, 1e-7, -0.001, 0.001])
    angles = (ks[:, None] * np.pi / count * (1 + offsets)).ravel()
    tol = 1e-10 if wide else 5e-5
    with enable_x64(wide):
        e = jnp.asarray(1.0)
        def at(q):
            def read(t):
                return measured(t, q, count, attenuation, side, shift)
            value, tangent = jax.jvp(read, (e,), (jnp.ones_like(e),))
            return value, tangent, jax.jacrev(read)(e)
        q = jnp.asarray(angles)
        ref, slope = exact(np.asarray(q, dtype=float), attenuation, shift)
        batch = jax.vmap(at)
        for evaluate in (batch, jax.jit(batch)):
            power_and_wave, forward, reverse = evaluate(q)
            for got, want in ((power_and_wave, ref), (forward, slope), (reverse, slope)):
                np.testing.assert_allclose(got, want, rtol=0, atol=tol)


def test_nonzero_fit_residual_at_orthogonality():
    count = 12
    angle = np.pi / 4
    alpha = 0.025
    step = alpha + 1j * angle
    skew = 0.02 + 0.015j
    shift = 0.75

    def reference(e):
        v = samples(np, e, step, count, skew)
        phase = step * np.sqrt(e) * (np.arange(2, count + 2) - shift)
        design = np.column_stack((np.exp(phase), np.exp(-phase)))
        a, b = np.linalg.solve(design.conj().T @ design, design.conj().T @ v)
        assert np.linalg.norm(v - design @ [a, b]) > 1e-4 * np.linalg.norm(v)
        rho = b / a
        return np.array([rho.real, rho.imag, abs(rho)**2])

    def observe(e):
        return measured(e, angle, count, alpha, 1, shift, skew)

    h = 1e-4
    expected = reference(1.0)
    derivative = (reference(1 - 2*h) - 8*reference(1 - h)
                  + 8*reference(1 + h) - reference(1 + 2*h)) / (12*h)
    with enable_x64(True):
        primal, tangent = jax.jvp(observe, (1.0,), (1.0,))
        np.testing.assert_allclose(primal, expected, rtol=0, atol=1e-10)
        for actual in (tangent, jax.jacrev(observe)(1.0)):
            np.testing.assert_allclose(actual, derivative, rtol=0, atol=1e-8)


@pytest.mark.parametrize("sign", [1., -1.])
def test_a_row_without_two_waves_is_named_and_leaves_the_others(sign):
    """Equal voltages, or voltages of alternating sign: the two directions look the same at every plane."""
    z = .002 * np.arange(1, 7)
    beta = 125.75

    def rows(load):
        g = (load - 50) / (load + 50)
        good = jnp.exp(1j * beta * z) + g * jnp.exp(-1j * beta * z)
        flat = sign ** jnp.arange(6) + 0j * load
        return jax.vmap(lambda v: extract(z, v, reference_plane_m=0.))(
            jnp.stack([good, flat]).astype(jnp.complex64))

    out = rows(jnp.float32(75.))
    assert int(out.status_code[0]) == 0 and int(out.status_code[1]) != 0
    assert np.isnan(out.reflection[1])
    concrete = extract(
        z, (sign ** np.arange(6)).astype(np.complex64), reference_plane_m=0.)
    assert concrete.status_code != 0 and np.isnan(concrete.reflection)
    slope = jax.jit(jax.grad(lambda load: jnp.abs(rows(load).reflection[0]) ** 2))(jnp.float32(75.))
    np.testing.assert_allclose(slope, 2 * .2 * 100 / 125 ** 2, rtol=2e-3)


def test_coax_rank_agrees_near_zero_and_half_wave():
    for count in (3, 6):
        n = np.arange(count)

        def fit(v):
            return extract(n * .001, v, reference_plane_m=0.)

        compiled = jax.jit(fit)
        for delta in (.0008, .001, .0012):
            for phase in (delta, np.pi - delta):
                v = (np.exp(1j * phase * n) + .2 * np.exp(-1j * phase * n)).astype(np.complex64)
                eager, traced = fit(v), compiled(v)
                assert eager.status_code == traced.status_code
                assert np.isfinite(eager.reflection) == np.isfinite(traced.reflection)
                assert bool(eager.propagating_ok) == (delta >= .001)
                if count == 6 and delta == .001:
                    np.testing.assert_allclose([eager.reflection, traced.reflection], .198414, atol=1e-4)


def test_empty_coax_record_leaves_residual_gradients_finite():
    n = np.arange(6)
    v = (np.exp(.4j * n) + .2 * np.exp(-.4j * n)).astype(np.complex64)

    def fit(row):
        return extract(.001 * n, row, reference_plane_m=0.)

    def read(t):
        return jax.vmap(fit)(t * jnp.stack([v, 0*v]))

    for name in ("fit_residual", "recurrence_residual", "reflection"):
        slope = jax.grad(lambda t: getattr(read(t), name)[0].real)
        for evaluate in (slope, jax.jit(slope)):
            np.testing.assert_allclose(evaluate(1.), 0., atol=2e-6)
        assert np.isnan(getattr(read(1.), name)[1])


def test_singular_coax_drives_leave_other_slopes_alone():
    from rfx.measurement.coax_records import solve_two_port_from_wave_amplitudes

    for bad in (jnp.ones((2, 2)), jnp.array([[1., 0.], [1., 0.]])):
        a = jnp.stack([jnp.eye(2), bad], axis=-1).astype(jnp.complex64)

        def read(t):
            return solve_two_port_from_wave_amplitudes(t*a, a/4).s_params

        slope = jax.grad(lambda t: read(t)[0, 0, 0].real)
        for evaluate in (slope, jax.jit(slope)):
            assert float(evaluate(1.)) == pytest.approx(-.25)
        s = jax.jit(read)(1.)
        np.testing.assert_allclose(s[..., 0], np.eye(2)/4)
        assert np.isnan(s[..., 1]).all()
