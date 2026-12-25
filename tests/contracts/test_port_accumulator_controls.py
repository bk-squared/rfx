"""A, fixed-term G and H: exact sums, transpose and tangent carry controls."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx.measurement import dft
from tests.contracts import port_accumulator_assertions as judge


def stream():
    dtype = jnp.complex128 if jax.config.x64_enabled else jnp.complex64
    large = 2 ** (53 if jax.config.x64_enabled else 24)
    return jnp.asarray([large * (1+1j), 1+1j, 1+1j, -large * (1+1j)], dtype)


def scan(terms, initial=None):
    zero = jnp.zeros(terms.shape[1:], terms.dtype)
    initial = (zero, zero) if initial is None else initial
    def body(pair, term):
        pair = dft.compensated_add(*pair, term)
        return pair, pair
    return jax.lax.scan(body, initial, terms)


def check_a():
    terms = stream()
    dtype = np.asarray(terms).dtype
    for blocks in (1, 2, 3):
        (total, comp), history = scan(jnp.tile(terms, blocks))
        judge.exact(total, np.asarray(2 * blocks * (1+1j), dtype))
        judge.exact(comp, np.asarray(0j, dtype))
        judge.exact(history[0][1], np.asarray(terms[0], dtype))
        judge.exact(history[1][1], np.asarray(-1-1j, dtype))
    middle, _ = scan(terms[:2])
    chunked, _ = scan(terms[2:], middle)
    whole, _ = scan(terms)
    for a, b in zip(chunked, whole, strict=True):
        judge.exact(a, b)


def test_a32():
    assert not jax.config.x64_enabled
    check_a()


def test_separate_x64_controls():
    judge.precision_process(__name__, 'check_precision_controls')


def check_precision_controls():
    assert jax.config.x64_enabled
    check_a()
    check_fixed_vjp()
    check_helper_vjp()
    check_h()
    with pytest.MonkeyPatch.context() as patch:
        test_companion_input_detachment_is_detected(patch)
    for check in (check_a, check_h):
        with pytest.MonkeyPatch.context() as patch:
            test_direct_restoration_is_detected(patch, check)
    for mutation in ('direct', 'reset'):
        with pytest.MonkeyPatch.context() as patch:
            test_direct_tangent_and_tangent_reset_are_detected(patch, mutation)


def check_fixed_vjp():
    terms = stream()
    pairs = jnp.stack((terms.real, terms.imag), axis=-1)
    for part, component in ((0, 0), (0, 1), (1, 0), (1, 1)):
        def loss(x):
            output = scan(x[:, 0] + 1j*x[:, 1])[0][part]
            return output.real if component == 0 else output.imag
        got = np.asarray(jax.grad(loss)(pairs))
        expected = np.zeros_like(got)
        if part == 0:
            expected[:, component] = 1
        assert got.shape == expected.shape and got.dtype == expected.dtype
        np.testing.assert_array_equal(got, expected)


def test_fixed_vjp():
    check_fixed_vjp()


def helper_real_pair(*x):
    total, comp = dft.compensated_add(x[0]+1j*x[1], x[2]+1j*x[3], x[4]+1j*x[5])
    return total.real, total.imag, comp.real, comp.imag


def check_helper_vjp():
    real = jnp.float64 if jax.config.x64_enabled else jnp.float32
    x = tuple(jnp.asarray(value, real) for value in (1, 2, 1/8, -1/4, 1/2, 1/8))
    actual, pullback = jax.vjp(helper_real_pair, *x)
    for got, expected in zip(actual, (11/8, 19/8, 0, 0), strict=True):
        want = np.asarray(expected, np.dtype(real))
        assert got.shape == want.shape and got.dtype == want.dtype
        np.testing.assert_array_equal(got, want)
    for seed in ((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1)):
        cotangents = pullback(tuple(jnp.asarray(value, real) for value in seed))
        a, b = seed[:2]
        for got, value in zip(cotangents, (a, b, -a, -b, a, b), strict=True):
            expected = np.asarray(value, np.dtype(real))
            assert got.shape == expected.shape and got.dtype == expected.dtype
            np.testing.assert_array_equal(got, expected)


def test_helper_vjp():
    check_helper_vjp()


def check_h():
    tangent = stream()
    zero = jnp.zeros_like(tangent)
    _, derivative = jax.jvp(scan, (zero,), (tangent,))
    final, history = derivative
    dtype = np.asarray(tangent).dtype
    judge.exact(final[0], np.asarray(2+2j, dtype))
    judge.exact(final[1], np.asarray(0j, dtype))
    judge.exact(history[1][1], np.asarray(-1-1j, dtype))


def test_h():
    check_h()


@pytest.mark.parametrize('check', [check_a, check_h])
def test_direct_restoration_is_detected(monkeypatch, check):
    monkeypatch.setattr(dft, 'compensated_add', lambda t, c, x: (t+x, c))
    judge.rejects(check)


def test_single_companion_reset_is_one_not_zero():
    terms = stream()
    middle, _ = scan(terms[:2])
    final, _ = scan(terms[2:], (middle[0], jnp.zeros_like(middle[1])))
    judge.exact(final[0], np.asarray(1+1j, np.asarray(terms).dtype))
    judge.exact(final[1], np.asarray(0j, np.asarray(terms).dtype))
    judge.rejects(lambda: judge.exact(final[0], np.asarray(2+2j, np.asarray(terms).dtype)))


def test_companion_input_detachment_is_detected(monkeypatch):
    original = dft.compensated_add
    monkeypatch.setattr(dft, 'compensated_add', lambda t, c, x: original(t, jax.lax.stop_gradient(c), x))
    judge.rejects(check_helper_vjp)


@pytest.mark.parametrize('mutation', ['direct', 'reset'])
def test_direct_tangent_and_tangent_reset_are_detected(monkeypatch, mutation):
    original = dft.compensated_add
    @jax.custom_jvp
    def changed(t, c, x):
        return original(t, c, x)
    @changed.defjvp
    def changed_jvp(primals, tangents):
        dt, dc, dx = tangents
        if mutation == 'direct':
            tangent = (dt+dx, jnp.zeros_like(dc))
        else:
            reset = jnp.where((dx == 1+1j) & (dc == -1-1j), jnp.zeros_like(dc), dc)
            tangent = original(dt, reset, dx)
        return original(*primals), tangent
    monkeypatch.setattr(dft, 'compensated_add', changed)
    judge.rejects(check_h)


@pytest.mark.parametrize('check', [check_a, check_h])
def test_two_mutation_meta_check(monkeypatch, check):
    monkeypatch.setattr(dft, 'compensated_add', lambda t, c, x: (t+x, c))
    judge.rejects(check)
    monkeypatch.setattr(judge, 'exact', lambda *a: None)
    with pytest.raises(pytest.fail.Exception):
        judge.rejects(check)


def test_helper_vjp_assertion_disabled_meta_check(monkeypatch):
    original = dft.compensated_add
    monkeypatch.setattr(dft, 'compensated_add', lambda t, c, x: original(t, jax.lax.stop_gradient(c), x))
    judge.rejects(check_helper_vjp)
    monkeypatch.setattr(np.testing, 'assert_array_equal', lambda *a, **k: None)
    with pytest.raises(pytest.fail.Exception):
        judge.rejects(check_helper_vjp)
