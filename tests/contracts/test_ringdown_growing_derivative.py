"""Damping derivatives on an undecimated record whose identification discards a growing pole.

The value leaves the growing component out of its fit. Its motion with the
design must not land on the pole that is kept.
"""
from concurrent.futures import ThreadPoolExecutor

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx import ringdown as rd
from rfx.measurement.ringdown_joint import JointPoleExtraction
from rfx.ringdown import _jax as rj

DT, N, START, K = 1e-12, 2000, 1000, 8
TARGET, Q, FREQ_MAX = 100e9, 78.1336846, 150e9
GROWING, GROWING_Q = 60e9, -2000.
BINS = np.array([TARGET])
PATTERNS = (np.array([.79, .35*np.exp(.3j), np.exp(-.2j)]), np.array([.8*np.exp(-1j), .9*np.exp(.5j), np.exp(2.2j)]))


def _record(ratio, p=0.):
    """The growing part has ``ratio`` times the target's amplitude at the window start; ``p`` scales both rates."""
    t = np.arange(N)*DT
    y, tangent = np.zeros((N, 3)), np.zeros((N, 3))
    at_start = np.exp(-np.pi*TARGET/Q*START*DT)
    for f, q, amplitude, pattern in ((TARGET, Q, 1., PATTERNS[0]), (GROWING, GROWING_Q, ratio, PATTERNS[1])):
        rate = np.pi*f/q
        scale = 1. if q > 0 else amplitude*at_start*np.exp(rate*START*DT)
        mode = scale*pattern[None, :]*np.exp((-rate*(1+p)+2j*np.pi*f)*t)[:, None]
        if amplitude:
            y += 2*mode.real
            tangent += 2*(-rate*t[:, None]*mode).real
    return y, tangent


def _identify(window):
    return rd._identify_completion_poles(window, DT, 0, len(window), n_record=N,
                                         freq_max=FREQ_MAX, guard=.9, sv_rel=1e-9, unit_tol=1e-6)


def _evaluate(y):
    factors, _ = rd._identification_plan(N-START, DT, FREQ_MAX, 3)
    assert factors == ()
    s0, mask, status, arg, _, *guard = rj.host_poles(_identify, y[START:], K, DT, BINS, guard=True)
    bins, aux = rj.completion(y, DT, BINS, START, s0, mask.astype(jnp.float64), arg,
                              factors=factors, return_aux=True, guard=guard)
    inv_q = rd.select_pole(aux["s"], jnp.where(mask == 3, 0, mask), TARGET, (N-START)*DT)[1]
    return (inv_q, bins[0]), (status, jnp.sum(mask == 3))


@jax.jit
def _value(y):
    return _evaluate(y)[0]


def _richardson(ratio):
    def central(h):
        plus, minus = (_value(_record(ratio, p)[0]) for p in (h, -h))
        return [(np.asarray(a)-np.asarray(b))/(2*h) for a, b in zip(plus, minus)]

    return [(4*fine-coarse)/3 for fine, coarse in zip(central(.005), central(.01))]


@pytest.mark.parametrize("ratio", [0., .01, .1, 1.])
def test_damping_derivative_beside_a_discarded_growing_pole(ratio):
    with jax.enable_x64():
        y, tangent = _record(ratio)
        _, ad, (status, growing) = jax.jit(
            lambda a, v: jax.jvp(_evaluate, (a,), (v,), has_aux=True))(y, tangent)
        assert int(status) == rj.STATUS_OK
        assert int(growing) == (2 if ratio else 0)
        slope = jax.jit(jax.grad(lambda p: _evaluate(y+p*tangent)[0][0]))(jnp.float64(0.))
        fd_q, fd_bin = _richardson(ratio)
        for actual, expected in ((ad[0], fd_q), (slope, fd_q), (ad[1], fd_bin)):
            np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=0, equal_nan=False)


def test_the_host_call_keeps_double_precision_in_another_thread(monkeypatch):
    """JAX may run a host call in a thread of its own, where the caller's ``enable_x64()`` is off."""
    call = jax.pure_callback

    def in_a_thread(work, *args):
        with ThreadPoolExecutor(1) as pool:
            return pool.submit(work, *args).result()

    def moved(host, shapes, *inputs, vmap_method=None):
        def cut(tree):
            return jax.tree.map(lambda v: np.asarray(jnp.asarray(v)), tree)
        return call(lambda *given: in_a_thread(lambda: cut(host(*cut(given)))), shapes, *inputs, vmap_method=vmap_method)

    monkeypatch.setattr(jax, "pure_callback", moved)
    test_damping_derivative_beside_a_discarded_growing_pole(1.)


def _damping(target, K, unit_tol, sv_rel, identify=None, completed=False):
    """A record's 1/Q at ``target``, or Re S of its completed bin, with the number of growing poles found."""
    start, n = 23, 215

    def found(window):
        return rd._identify_completion_poles(window, DT, 0, len(window), n_record=n, freq_max=FREQ_MAX,
                                             guard=.9, sv_rel=sv_rel, unit_tol=unit_tol)

    def damping(y):
        s0, mask, _, arg, _, *guard = rj.host_poles(identify or found, y[start:], K, DT, np.array([target]), guard=True)
        spectrum, aux = rj.completion(y, DT, np.array([target]), start, s0, mask.astype(rj.working_dtypes()[0]), arg,
                               factors=(), return_aux=True, guard=guard)
        inverse_q = rd.select_pole(aux["s"], jnp.where(mask == 3, 0, mask), target, (n-start)*DT)[1]
        return 1e9*spectrum[0, 0].real if completed else inverse_q, jnp.sum(mask == 3)

    return damping


def _slopes(record, dtype, *identification, **options):
    """The derivative of :func:`_damping`, forward and reverse mode over the central difference.

    The last entry is the number of growing poles found.
    """
    damping = _damping(*identification, **options)
    y = jnp.asarray(record(0.), dtype)
    tangent = jnp.asarray((record(1e-6)-record(-1e-6))/2e-6, dtype)
    _, forward, growing = jax.jvp(damping, (y,), (tangent,), has_aux=True)
    reverse = jax.grad(lambda p: damping(y+p*tangent)[0])(dtype(0.))
    h = .05 if dtype is jnp.float32 else .005
    central = (float(damping(jnp.asarray(record(h), dtype))[0])-float(damping(jnp.asarray(record(-h), dtype))[0]))/(2*h)
    return float(forward)/central, float(reverse)/central, int(growing)


U = np.arange(215)-23.


def _pair(rate, ratio, spacing, moves):
    """A decaying line at 100 GHz and ``ratio`` times as much of a growing one ``spacing``/(2 pi) cycles per window away."""
    return lambda p: (np.exp(-rate*(1+p)*U)*np.cos(.2*np.pi*U+.3) + ratio*np.exp(rate*(1+moves*p)*U)
                      * np.cos((.2*np.pi+spacing/191)*U+.8))[:, None]


@pytest.mark.parametrize("dtype, spacing, tolerance", [(jnp.float64, 10., 1e-6), (jnp.float64, .3, 1e-6),
                                                       (jnp.float32, 10., 1e-3), (jnp.float32, .3, 1e-3)])
def test_a_strong_growing_neighbour_leaves_the_damping_slope_right(dtype, spacing, tolerance):
    """Fitted without the growing line's own column, the slope is wrong by 60 to 140 % here."""
    with jax.enable_x64(dtype is jnp.float64):
        *ratios, growing = _slopes(_pair(.002, 1., spacing, 1.), dtype, 100e9, 16, 1e-6, 1e-10 if dtype is jnp.float64 else 1e-6)
    assert growing == 2
    np.testing.assert_allclose(ratios, 1., rtol=tolerance)


def _slow_neighbours(p):
    """The line at 100 GHz in one channel; a decaying and a growing pole a few 1e-7 per step apart in two others."""
    slow = 2.5e-7*U
    return np.stack((np.exp(-.004*(1+p)*U)*np.cos(.2*np.pi*U+.3), np.exp(-slow), np.sinh(slow)/(192*2.5e-7)), axis=1)


@pytest.mark.parametrize("record, dtype, K, unit_tol, sv_rel", [
    (_pair(1e-5, .001, 2*np.pi*5e-6*191, 0.), jnp.float64, 63, 1e-6, 1e-10),
    (_pair(.0005, .0005, 2*np.pi*3e-4*191, 0.), jnp.float32, 63, 1e-6, 1e-7),
    (_slow_neighbours, jnp.float32, 129, 1e-8, 1e-6)])
def test_a_growing_pole_right_beside_another_leaves_the_slope_right(record, dtype, K, unit_tol, sv_rel):
    """A fit of the two in the working precision changes the sign of the slope or is not finite."""
    with jax.enable_x64(dtype is jnp.float64):
        *ratios, growing = _slopes(record, dtype, 100e9, K, unit_tol, sv_rel)
    assert growing
    np.testing.assert_allclose(ratios, 1., rtol=2e-3)


def _line(rate, cells, phase, moves=1.):
    return lambda p: np.exp(rate*(1+moves*p)*U)*np.cos((.2*np.pi+2*np.pi*cells/192)*U+phase)


def _together(*parts):
    return lambda p: sum(size*line(p) for size, line in parts)[:, None]


@pytest.mark.parametrize("record, dtype, completed, tolerance", [
    (_together((1., _line(-.003, 0, .3)), (.8, _line(-.002, 1.3, 1.3)), (.1, _line(.002, 1.32, .8))), jnp.float32, True, 2e-3),
    (_together((1., _line(-.003, 0, .3)), (.8, _line(-.00025, .7, 1.3)), (.1, _line(.00025, .705, .8))), jnp.float64, True, 1e-4),
    (_together((1., _line(-.0005, 0, .3)), (.001, _line(.0005, .1, .8, moves=20.))), jnp.float64, False, 1e-6)],
    ids=["one of two kept lines beside it", "the same, closer, in double precision", "weak, but moving 20 times as fast"])
def test_all_poles_take_the_step_of_the_wider_fit(record, dtype, completed, tolerance):
    """Two rules in one record, one for each kept line, put the completed bin off by 5 and 14 %."""
    with jax.enable_x64(dtype is jnp.float64):
        *ratios, growing = _slopes(record, dtype, 100e9, 16, 1e-6, 1e-10 if dtype is jnp.float64 else 1e-6,
                                   completed=completed)
    assert growing == 2
    np.testing.assert_allclose(ratios, 1., rtol=tolerance)


def test_kept_poles_that_coincide_do_not_cost_the_derivative_of_another():
    """A slow mode found twice makes the wider fit rank deficient; the line beside a growing one keeps its slope."""
    with jax.enable_x64():
        def found(window):
            slow, line = -1e8*np.ones(2), 1e12*np.array([-.004+.2j*np.pi, -.004-.2j*np.pi])
            growing = 1e12*np.array([.002+1j*(.2*np.pi+.02), .002-1j*(.2*np.pi+.02)])
            return JointPoleExtraction(np.concatenate((line, slow, growing)), np.r_[np.ones(4, bool), np.zeros(2, bool)],
                                       np.r_[np.zeros(4, np.int32), np.ones(2, np.int32)])

        def record(p):
            return (_line(-.004, 0, .3)(p) + .5*np.exp(-1e-4*U)*(1+p) + .3*np.exp(.002*(1+p)*U)*np.cos((.2*np.pi+.02)*U+.8))[:, None]

        start = 23
        y, tangent = jnp.asarray(record(0.)), jnp.asarray((record(1e-6)-record(-1e-6))/2e-6)

        def damping(y):
            s0, mask, _, arg, _, *guard = rj.host_poles(found, y[start:], 8, DT, BINS, guard=True)
            _, aux = rj.completion(y, DT, BINS, start, s0, mask.astype(jnp.float64), arg, factors=(), return_aux=True, guard=guard)
            return -2*jnp.sum(jnp.where(jnp.abs(s0.imag-.2e12*np.pi) < 1., aux["s"].real, 0.))/(.2e12*np.pi)

        slopes = jax.jvp(damping, (y,), (tangent,))[1], jax.grad(lambda p: damping(y+p*tangent))(0.)
    np.testing.assert_allclose(slopes, .008/(.2*np.pi), rtol=1e-6)


def test_magnified_rounding_does_not_replace_a_right_slope():
    """Q 31,000 and an amplitude that moves ten times as much as the damping, beside a weak growing line."""
    def record(p):
        return ((1+10*p)*_line(-1e-5, 0, .3)(p) + .02*_line(1e-5, .075, .8, moves=0.)(p))[:, None]

    *ratios, growing = _slopes(record, jnp.float32, 100e9, 16, 1e-6, 1e-6)
    assert growing == 2
    np.testing.assert_allclose(ratios, 1., rtol=.05)


@pytest.mark.parametrize("amplitude, size", [(10, .02), (20, .1), (20, .005)])
def test_the_gradient_does_not_carry_the_rounding_of_a_fast_amplitude(amplitude, size):
    """The amplitude's motion does not change 1/Q, but it is by far the largest part of the record's motion."""
    rate = 2e-4

    def record(p):
        return ((1+amplitude*p)*_line(-rate, 0, .3)(p) + size*_line(1e-3, .075, .8, moves=0.)(p))[:, None]

    gradient, growing = jax.grad(_damping(100e9, 16, 1e-6, 1e-6), has_aux=True)(jnp.asarray(record(0.), jnp.float32))
    assert growing == 2
    slope = np.sum(np.asarray(gradient, float)*(record(1e-6)-record(-1e-6))/2e-6)
    np.testing.assert_allclose(slope, rate/(.1*np.pi), rtol=5e-3)


def test_a_growing_pole_that_moves_less_than_the_rounding_is_left_out():
    """The step fits the growing pole while its motion in the window exceeds the rounding that the fit magnifies."""
    from rfx.ringdown import _growing_step

    def taken(size, dtype, spacing=1.):
        exponent = np.array([-.002+.2j*np.pi, .002+1j*(.2*np.pi+spacing/191)])
        window = np.exp(exponent*np.arange(192)[:, None]) @ np.array([[1.], [size]])
        kept = np.array([True, False])
        *factors, joint = _growing_step.solve(window, exponent, kept, ~kept, DT, float(np.finfo(dtype).eps))
        assert all(np.isfinite(part).all() for part in factors)
        return joint

    assert taken(1., np.float32) and taken(1., np.float64)
    assert not taken(1e-6, np.float32) and taken(1e-6, np.float64)
    assert not taken(0., np.float64)
