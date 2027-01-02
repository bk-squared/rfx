"""Realized-edge implicit derivatives and sequential public material batches."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx.errors import RfxUnsupported
from rfx.measurement import msl_section_reference as reference
from tests.contracts._msl_section_independent import solve
from tests.unit.sparams._section_fixture import referee_section
from tests.unit.autodiff.test_msl_ad_fd_converged import _build_msl_sim


@pytest.fixture(scope='module')
def section():
    with jax.enable_x64():
        return referee_section()


def _direction(section, operand='eps'):
    rng = np.random.default_rng(20261212)
    value = section.ratios[('re', 'rh').index(operand)] if operand in ('re', 'rh') else getattr(section, operand)
    return np.asarray(value, dtype=float) * rng.normal(size=value.shape)


def _fd(section, direction, operand='eps'):
    values = np.stack((section.eps, section.sigma, section.mu, *section.ratios)).astype(np.float64)
    def independent(value, **kwargs):
        return solve(section, 2e9, value[0], sigma=value[1], mu=value[2], ratios=(value[3], value[4]), **kwargs)
    baseline, base_mode = independent(values, capture=True)
    values_plus, values_minus = values.copy(), values.copy()
    index = ('eps', 'sigma', 'mu', 're', 'rh').index(operand)
    values_plus[index] += 1e-7 * direction
    values_minus[index] -= 1e-7 * direction
    plus, plus_mode = independent(values_plus, centre=baseline)
    minus, minus_mode = independent(values_minus, centre=baseline)
    for candidate in (plus_mode, minus_mode):
        assert np.argmin(abs(candidate[0] - base_mode[0][base_mode[1]])) == candidate[1]
    return (plus - minus) / 2e-7


def _observable(section, value, operand='eps'):
    if operand in ('re', 'rh'):
        ratios = (value, section.ratios[1]) if operand == 're' else (section.ratios[0], value)
        options = dict(ratios=ratios)
    else:
        options = {operand: value}
    z, q, _ = reference.section_reference(section, [2e9], **options, dtype=np.complex128)
    result = jnp.stack((z, q))[:, 0]
    return jnp.stack((result.real, result.imag))


@pytest.mark.parametrize('operand', ['eps', 'mu', 'sigma', 'first loss', 're', 'rh'])
def test_a6_real_section_jvp_vjp(section, operand):
    with jax.enable_x64():
        if operand == 'first loss':
            operand = 'sigma'
            assert not np.any(section.sigma)
            direction = .0073 * _direction(section)
        else:
            if operand == 'sigma':
                section = referee_section(conductivity=.0073)
            direction = _direction(section, operand)
        expected_complex = _fd(section, direction, operand)
        expected = np.stack((expected_complex.real, expected_complex.imag))
        def fun(value):
            return _observable(section, value, operand)
        value = section.ratios[('re', 'rh').index(operand)] if operand in ('re', 'rh') else getattr(section, operand)
        value = jnp.asarray(value, dtype=jnp.float64)
        _, tangent = jax.jvp(fun, (value,), (jnp.asarray(direction),))
        assert np.linalg.norm(tangent - expected) / np.linalg.norm(expected) < 1e-6
        weights = jnp.array([[1., .3], [-.2, .7]])
        _, pullback = jax.vjp(fun, value)
        gradient, = pullback(weights)
        actual, target = np.sum(gradient * direction), np.sum(expected * weights)
        assert abs(actual - target) / abs(target) < 1e-6


@pytest.mark.parametrize('x64', [True, False])
def test_many_directions_at_once_equal_one_at_a_time(section, x64):
    with jax.enable_x64(x64):
        value, step = jnp.asarray(section.eps, float), jnp.asarray(np.stack([_direction(section)] * 2), float)
        def read(q):
            z, gamma, _ = reference.section_reference(section, [2e9], eps=value + q[0] * step[0] + q[1]**2 * step[1])
            return jnp.concatenate((z.real, z.imag, gamma.real, gamma.imag))
        q = jnp.array([.01, .1])
        single = np.stack([jax.jvp(read, (q,), (unit,))[1] for unit in jnp.eye(2)], axis=1)
        assert np.all(np.linalg.norm(single, axis=0) > 0)
        for jacobian in (jax.jacfwd(read), jax.jacrev(read), jax.jit(jax.jacrev(read))):
            np.testing.assert_allclose(jacobian(q), single, rtol=1e-9 if x64 else 1e-3, atol=1e-9 if x64 else 1e-6)


def test_second_derivative_is_refused(section):
    with jax.enable_x64():
        value = jnp.asarray(section.eps)
        def read(scale):
            return _observable(section, scale * value)[0, 0]
        for second in (jax.grad(jax.grad(read)), jax.jit(jax.jacfwd(jax.grad(read)))):
            with pytest.raises(RfxUnsupported, match='msl_section_second_derivative'):
                second(1.)


def test_a6_frozen_section_defect_is_detected(section, monkeypatch):
    with jax.enable_x64():
        direction = _direction(section)
        expected = _fd(section, direction)
        original = reference.section_reference
        def frozen(*args, **kwargs):
            return jax.tree_util.tree_map(jax.lax.stop_gradient, original(*args, **kwargs))
        monkeypatch.setattr(reference, 'section_reference', frozen)
        _, tangent = jax.jvp(lambda eps: _observable(section, eps),
                             (jnp.asarray(section.eps, dtype=jnp.float64),), (jnp.asarray(direction),))
        actual = np.asarray(tangent)[0] + 1j * np.asarray(tangent)[1]
        assert np.linalg.norm(actual - expected) / np.linalg.norm(expected) > 1e-6


def test_port_matched_load_stamp_is_not_section_loss(section):
    np.testing.assert_array_equal(section.sigma, np.zeros_like(section.sigma))


def test_vmap_public_eps_override_matches_separate_calls():
    with jax.enable_x64():
        sim = _build_msl_sim(precision='float64')
        grid = sim._build_realized_grid()
        eps = sim._assemble_materials(grid, sheet_specs=[], pec_sheets=[], pec_wires=[])[0].eps_r
        values = jnp.stack((eps, eps * 1.01))
        def fun(value):
            return sim.compute_msl_s_matrix(n_steps=150, freqs=np.array([2e9]), eps_override=value).S
        actual = jax.vmap(fun)(values)
        expected = jnp.stack([fun(value) for value in values])
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=0)
