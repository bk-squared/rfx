"""Damping derivatives on an undecimated record whose identification discards a growing pole.

The value leaves the growing component out of its fit. Its motion with the
design must not land on the pole that is kept.
"""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx import ringdown as rd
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


def _evaluate(y, identify=_identify):
    factors, _ = rd._identification_plan(N-START, DT, FREQ_MAX, 3)
    assert factors == ()
    s0, mask, status, arg, _, *guard = rj.host_poles(identify, y[START:], K, DT, BINS, guard=True)
    bins, aux = rj.completion(y, DT, BINS, START, s0, mask.astype(jnp.float64), arg,
                              factors=factors, return_aux=True, guard=guard)
    inv_q = rd.select_pole(aux["s"], jnp.where(mask == 3, 0, mask), TARGET, (N-START)*DT)[1]
    return (inv_q, bins[0]), (status, jnp.sum(mask == 3), aux.get("derivative_status", 0))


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
        _, ad, (status, growing, refused) = jax.jit(
            lambda a, v: jax.jvp(_evaluate, (a,), (v,), has_aux=True))(y, tangent)
        assert int(status) == int(refused) == rj.STATUS_OK
        assert int(growing) == (2 if ratio else 0)
        slope = jax.jit(jax.grad(lambda p: _evaluate(y+p*tangent)[0][0]))(jnp.float64(0.))
        fd_q, fd_bin = _richardson(ratio)
        for actual, expected in ((ad[0], fd_q), (slope, fd_q), (ad[1], fd_bin)):
            np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=0, equal_nan=False)


def test_a_growing_pole_that_cannot_be_told_apart_refuses_the_derivative_only():
    """The growing pole is moved onto the kept one, so no fit separates their motions."""
    def coincident(window):
        found = _identify(window)
        poles = np.array(found[0])
        poles[found.role == 1] = poles[found.role != 1]
        return poles, found[1], found.role

    with jax.enable_x64():
        y, tangent = _record(.1)
        values, ad, (status, growing, refused) = jax.jvp(
            lambda a: _evaluate(a, coincident), (y,), (tangent,), has_aux=True)
        assert int(status) == rj.STATUS_OK and int(growing) == 2
        assert all(np.isfinite(v).all() for v in values)
        assert int(refused) == rj.STATUS_GROWING_RANK
        assert all(np.isnan(d).all() for d in ad)
    assert "growing poles" in rd._status_reason(int(refused), kept_count=-1, pole_budget=-1)
