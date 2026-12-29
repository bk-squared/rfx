"""Damping derivatives on an undecimated record whose identification discards a growing pole.

The value leaves the growing component out of its fit. Its motion with the
design must not land on the pole that is kept.
"""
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


def _slopes(record, dtype, target, K, unit_tol, sv_rel, identify=None):
    """d(1/Q) at ``target`` by forward and reverse mode over the central difference, and the growing poles found."""
    start, n = 23, 215

    def found(window):
        return rd._identify_completion_poles(window, DT, 0, len(window), n_record=n, freq_max=FREQ_MAX,
                                             guard=.9, sv_rel=sv_rel, unit_tol=unit_tol)

    def damping(y):
        s0, mask, _, arg, _, *guard = rj.host_poles(identify or found, y[start:], K, DT, np.array([target]), guard=True)
        _, aux = rj.completion(y, DT, np.array([target]), start, s0, mask.astype(rj.working_dtypes()[0]), arg,
                               factors=(), return_aux=True, guard=guard)
        return rd.select_pole(aux["s"], jnp.where(mask == 3, 0, mask), target, (n-start)*DT)[1], jnp.sum(mask == 3)

    y = jnp.asarray(record(0.), dtype)
    tangent = jnp.asarray((record(1e-6)-record(-1e-6))/2e-6, dtype)
    _, forward, growing = jax.jvp(damping, (y,), (tangent,), has_aux=True)
    reverse = jax.grad(lambda p: damping(y+p*tangent)[0])(dtype(0.))
    central = (float(damping(jnp.asarray(record(.05), dtype))[0])-float(damping(jnp.asarray(record(-.05), dtype))[0]))/.1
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


def test_kept_poles_that_coincide_do_not_cost_the_derivative_of_another():
    """Two equal kept poles make the wider fit rank deficient; the others still take their step from it."""
    with jax.enable_x64():
        def found(window):
            slow = -1e8*np.ones(2)
            line = 1e12*np.array([-.004+.2j*np.pi, -.004-.2j*np.pi])
            growing = 1e12*np.array([.002+.6j*np.pi, .002-.6j*np.pi])
            poles = np.concatenate((line, slow, growing))
            return JointPoleExtraction(poles, np.r_[np.ones(4, bool), np.zeros(2, bool)], np.r_[np.zeros(4, np.int32), np.ones(2, np.int32)])

        def record(p):
            return (np.exp(-.004*(1+p)*U)*np.cos(.2*np.pi*U+.3))[:, None]

        start = 23
        y, tangent = jnp.asarray(record(0.)), jnp.asarray((record(1e-6)-record(-1e-6))/2e-6)

        def damping(y):
            s0, mask, _, arg, _, *guard = rj.host_poles(found, y[start:], 8, DT, BINS, guard=True)
            _, aux = rj.completion(y, DT, BINS, start, s0, mask.astype(jnp.float64), arg, factors=(), return_aux=True, guard=guard)
            return -2*jnp.sum(jnp.where(jnp.abs(s0.imag-.2e12*np.pi) < 1., aux["s"].real, 0.))/(.2e12*np.pi)

        slopes = jax.jvp(damping, (y,), (tangent,))[1], jax.grad(lambda p: damping(y+p*tangent))(0.)
    np.testing.assert_allclose(slopes, .008/(.2*np.pi), rtol=1e-3)


def test_a_pole_whose_fit_would_magnify_the_rounding_is_not_served():
    """The same poles: apart, both precisions fit them; close, only double does; equal, neither."""
    from rfx.ringdown import _growing_step

    def served(spacing, dtype):
        exponent = np.array([-.002+.2j*np.pi, .002+1j*(.2*np.pi+spacing/191), -.003+1j*(.2*np.pi-spacing/191)])
        window = np.exp(exponent*np.arange(192)[:, None]) @ np.ones((3, 1))
        kept = np.array([True, False, True])
        return _growing_step.solve(window, exponent, kept, ~kept, DT, float(np.finfo(dtype).eps))[-1]

    assert served(10., np.float32).all() and served(10., np.float64).all()
    assert not served(1., np.float32).any() and served(1., np.float64).all()
    equal = np.array([-.002+.2j*np.pi]*2)
    *factors, ok = _growing_step.solve(np.exp(equal[:1]*np.arange(192)[:, None]), equal, np.array([True, False]),
                                      np.array([False, True]), DT, float(np.finfo(np.float64).eps))
    assert not ok.any() and all(np.isfinite(part).all() for part in factors)
