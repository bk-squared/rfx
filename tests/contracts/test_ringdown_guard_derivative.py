"""Damping derivatives of the host-identified pole and its completed target bin.

The host eigenvalues independently pin which scenes exercise the guard.
Eight slots cover the six synthetic poles and padding.
"""

from functools import partial
import sys
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx import ringdown as rd
from rfx.errors import RingdownSecondDerivativeWarning
from rfx.ringdown import _jax as rj
from rfx.ringdown._probe_channels import traced_probe_completion

DT = 8.79957632091e-15
N = 71824
TARGET = 266.625877534e9
BINS = np.array([TARGET])
STARTS = (N//2, rd._long_window_start(N, .5))
WINDOW = (N-STARTS[0])*DT
NYQUIST = .5/(105*DT)
OPTIONS = dict(freq_max=TARGET, guard=.9, sv_rel=1e-9, unit_tol=1e-6)
K = 8
PATTERNS = (
    np.array([.79, .35*np.exp(.3j), np.exp(-.2j)]),
    np.array([.88*np.exp(.9j), .09*np.exp(-.4j), np.exp(1.7j)]),
    np.array([.8*np.exp(-1j), .9*np.exp(.5j), np.exp(2.2j)]),
)
BASE = (0, TARGET, 78.1336846, 1.)
NEAR = (1, 261.561354154e9, 72.3508624, .32)
ABOVE = (2, 561e9, 78., 1.)
SCENES = {
    "above": (BASE, ABOVE),
    "strong": (BASE, (2, 561e9, 78., 132.)),
    "near_above": (BASE, NEAR, ABOVE),
    "inside": (BASE, (2, .95*NYQUIST, 78., 1.)),
    "alone": (BASE,),
    "near": (BASE, NEAR),
}


def _record(scene, p=0.):
    t = np.arange(N)*DT
    y, tangent = np.zeros((N, 3)), np.zeros((N, 3))
    for index, frequency, q, amplitude in SCENES[scene]:
        omega = 2*np.pi*frequency
        alpha = omega/(2*q)
        mode = np.exp((-alpha*(1+p)+1j*omega)*t)[:, None]
        residues = amplitude*PATTERNS[index][None, :]
        y += 2*np.real(residues*mode)
        tangent += 2*np.real(residues*(-alpha*t[:, None])*mode)
    return y, tangent


def _dropped(y, start):
    found = rd._extract_identification(y, DT, start, N, **OPTIONS)
    assert found.D == 105
    lam = np.asarray(found.extracted[0], np.complex128)
    return np.log(lam[np.abs(np.angle(lam)) > .9*np.pi])/(found.D*DT)


def _evaluate(y, start, guarded):
    def identify(window):
        return rd._identify_completion_poles(window, DT, 0, len(window), n_record=N, **OPTIONS)

    callback = identify if start == STARTS[0] else rd._witness_identification(identify)
    factors, _ = rd._identification_plan(N-start, DT, TARGET, 3)
    s0, mask, status, arg, count, *extra = rj.host_poles(callback, y[start:], K, DT, BINS, guard=guarded)
    bins, aux = rj.completion(y, DT, BINS, start, s0, mask.astype(jnp.float64), arg,
                              factors=factors, return_aux=True,
                              guard=extra if guarded else None)
    status = jnp.where(status == rj.STATUS_OK, aux["fit_status"], status)
    factor = jnp.where(status == rj.STATUS_OK, 1., jnp.nan)
    public = jnp.where(mask == 3, 0, mask)
    poles = aux["s"]*factor
    inv_q = rd.select_pole(poles, public, TARGET, WINDOW)[1]
    values = (inv_q, bins[0]*factor, poles, aux["c"])
    evidence = (status, aux["fit_status"], count, s0, arg, mask, public, aux["mask"])
    return values, (evidence, tuple(extra), aux.get("derivative_status", 0))


@partial(jax.jit, static_argnums=(1,))
def _value(y, start):
    return _evaluate(y, start, True)[0][:2]


def _direction(y, tangent, start, guarded=True):
    return jax.jvp(lambda a: _evaluate(a, start, guarded), (y,), (tangent,), has_aux=True)


_direction_jit = jax.jit(_direction, static_argnums=(2, 3))


def _scalar(inv_q, bins):
    return inv_q + 1e8*bins[0].real


@partial(jax.jit, static_argnums=(2,))
def _reverse(y, tangent, start):
    def loss(p):
        return _scalar(*_evaluate(y+p*tangent, start, True)[0][:2])

    return jax.grad(loss)(jnp.float64(0.))


def _richardson(scene, start):
    def central(h):
        plus, minus = (_value(_record(scene, p)[0], start) for p in (h, -h))
        return [(np.asarray(a)-np.asarray(b))/(2*h) for a, b in zip(plus, minus)]

    return [(4*fine-coarse)/3 for fine, coarse in zip(central(.005), central(.01))]


def _same_bits(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes()


def _check_host(evidence, extra, expected):
    status, fit_status, count, _, _, mask, *_ = evidence
    assert int(status) == int(fit_status) == rj.STATUS_OK
    poles, guard_mask, dropped, overflow = extra
    assert int(dropped) == len(expected) and not bool(overflow)
    slots = np.arange(int(count), int(count)+len(expected))
    expected_mask = np.zeros(K, np.int32)
    expected_mask[slots] = 1
    np.testing.assert_array_equal(guard_mask, expected_mask)
    assert not np.any(np.asarray(mask)[slots])
    observed = np.asarray(poles)[slots]
    np.testing.assert_allclose(observed[np.argsort(observed.imag)],
                               expected[np.argsort(expected.imag)], rtol=1e-12, atol=0)


@pytest.mark.parametrize("start", STARTS, ids=("main", "long"))
@pytest.mark.parametrize("scene", tuple(SCENES))
def test_damping_derivative(scene, start):
    """Host count, unchanged values, and forward and reverse damping slopes."""
    with jax.enable_x64():
        y, tangent = _record(scene)
        dropped = _dropped(y, start)
        if scene in ("alone", "near"):
            assert len(dropped) == 0
        else:
            assert len(dropped) >= 1
        values, ad, (evidence, extra, code) = _direction_jit(y, tangent, start, True)
        _check_host(evidence, extra, dropped)
        assert int(code) == rj.STATUS_OK
        assert all(np.isfinite(v).all() for v in values)
        old, baseline, (old_evidence, _, _) = _direction_jit(y, tangent, start, False)
        for a, b in zip(values+evidence, old+old_evidence):
            assert _same_bits(a, b)
        if not len(dropped):
            print(scene, start, "JVP bit identity across jit programs",
                  [_same_bits(a, b) for a, b in zip(ad, baseline)], file=sys.stderr)
            for a, b in zip(ad, baseline):
                np.testing.assert_allclose(a, b, rtol=1e-13, atol=0, equal_nan=False)
        fd_q, fd_bins = _richardson(scene, start)
        grad = _reverse(y, tangent, start)
        print(scene, start, "G", len(dropped), "1/Q relative", float((ad[0]-fd_q)/fd_q),
              "bin relative", np.abs((np.asarray(ad[1])-fd_bins)/fd_bins),
              "grad relative", float(grad/_scalar(fd_q, fd_bins)-1), file=sys.stderr)
        np.testing.assert_allclose(ad[0], fd_q, rtol=1e-6, atol=0, equal_nan=False)
        np.testing.assert_allclose(ad[1], fd_bins, rtol=1e-6, atol=0, equal_nan=False)
        np.testing.assert_allclose(grad, _scalar(fd_q, fd_bins), rtol=1e-6, atol=0, equal_nan=False)


def test_mixed_guard_vmap():
    """A batched guard predicate selects each record's own forward and reverse step."""
    with jax.enable_x64():
        start = STARTS[0]
        records = [_record(scene) for scene in ("above", "alone")]
        assert len(_dropped(records[0][0], start)) >= 1
        assert len(_dropped(records[1][0], start)) == 0

        def one(y, tangent):
            values, ad, _ = _direction(y, tangent, start)
            return values, ad, _reverse(y, tangent, start)

        batch = jax.jit(jax.vmap(one))(*(np.stack(pair) for pair in zip(*records)))
        for i, (y, tangent) in enumerate(records):
            values, ad, _ = _direction_jit(y, tangent, start, True)
            expected = values, ad, _reverse(y, tangent, start)
            for got, ref in zip(jax.tree_util.tree_leaves(batch), jax.tree_util.tree_leaves(expected)):
                np.testing.assert_allclose(got[i], ref, rtol=1e-11, atol=0, equal_nan=False)


def test_guard_second_derivative():
    """The augmented pole step still signals the first-order limit."""
    with jax.enable_x64():
        y, tangent = _record("above")
        start = STARTS[0]
        assert len(_dropped(y, start)) >= 1

        def loss(p, y, tangent):
            return _scalar(*_evaluate(y+p*tangent, start, True)[0][:2])

        with pytest.warns(RingdownSecondDerivativeWarning):
            second = jax.jit(jax.grad(jax.grad(loss)))(jnp.float64(0.), y, tangent)
        assert np.isnan(second)


def _probe_result(y):
    """Production probe completion with three electric channels and no drive."""
    grid = SimpleNamespace(dt=DT)
    spec = SimpleNamespace(guard=.9, sv_rel=1e-9, unit_tol=1e-6, identification_probes=(),
                           source_off_tol=1e-4, window_start=.5, witness_tol=1e-4)
    plan = SimpleNamespace(
        probe_mode=True, lane="uniform", dt=DT, bins=BINS, freq_max=TARGET, n_steps=N,
        n_start=STARTS[0], n_long=STARTS[1], n_long_stop=N - STARTS[0] + STARTS[1],
        source_ratio_long=0., spec=spec,
        identification_keys=tuple((c, (0, 0, 0)) for c in ("ex", "ey", "ez")),
        _identification_columns=lambda: (0, 1, 2), _check_solver_step=lambda result: None)
    result = SimpleNamespace(grid=grid, dt=DT, wire_port_sparams=(), settling_echo_bound={"tau_max": 0.})
    return traced_probe_completion(plan, result, y)


def _probe_outputs(y):
    result = _probe_result(y)
    return (result.pole(TARGET)[1], result.probe_spectra,
            result.pole(TARGET, "long")[1], result.probe_spectra_long), result


@pytest.mark.parametrize("cause,phrase", [
    ("overflow", "available pole slots"),
    ("duplicate", "rank deficient"),
    ("nonfinite", "non-finite"),
])
def test_guard_refusal(monkeypatch, cause, phrase):
    """A duplicate is injected only to test mechanics. The angle sets are disjoint."""
    with jax.enable_x64():
        y, tangent = _record("above")
        drops = [len(_dropped(y, start)) for start in STARTS]
        assert min(drops) >= 1
        monkeypatch.setattr(rd, "TRACED_POLE_BUDGET", 2 if cause == "overflow" else K)
        identify = rd._identify_completion_poles

        def injected(*args, **kwargs):
            pair = identify(*args, **kwargs)
            if cause == "duplicate":
                pair.s_guard = pair[0][:1]
            elif cause == "nonfinite":
                pair.s_guard = np.array([complex(np.nan, 0.)])
            return pair

        monkeypatch.setattr(rd, "_identify_completion_poles", injected)
        if cause == "overflow":
            def callback(window):
                return injected(window, DT, 0, len(window), n_record=N, **OPTIONS)

            host = rj.host_poles(callback, jnp.asarray(y[STARTS[0]:]), 2, DT, BINS, guard=True)
            assert int(host[2]) == rj.STATUS_OK and int(host[4]) == 2
            assert not np.any(host[6]) and int(host[7]) == drops[0] and bool(host[8])

        def differentiate(a, v):
            return jax.jvp(_probe_outputs, (a,), (v,), has_aux=True)

        with monkeypatch.context() as baseline:
            completion = rj.completion

            def original(*args, **kwargs):
                kwargs.pop("guard", None)
                return completion(*args, **kwargs)

            baseline.setattr(rj, "completion", original)
            reference, old_ad, old_result = jax.jit(lambda a, v: differentiate(a, v))(y, tangent)
        values, ad, result = jax.jit(differentiate)(y, tangent)
        np.testing.assert_array_equal(result._status, [rj.STATUS_OK, rj.STATUS_OK])
        np.testing.assert_array_equal(result._pole_counts, [2, 2])
        for a, b in zip(values + (result.poles, result.poles_long, result.pole_mask, result.pole_mask_long),
                        reference + (old_result.poles, old_result.poles_long,
                                     old_result.pole_mask, old_result.pole_mask_long)):
            assert np.isfinite(a).all() and _same_bits(a, b)
        assert all(np.isfinite(d).all() for d in old_ad)
        assert all(np.isnan(d).all() for d in ad)

        def host_report(*args):
            report = rd.RingdownReport(N, DT, (STARTS[0], N), (STARTS[0]*DT, N*DT),
                                       (STARTS[0], int(.9*N)), TARGET, ())
            return np.asarray(reference[1]), report, None

        result._ctx.plan._host_report = host_report
        traced = result.report.witness("traced")
        assert traced.ok and traced.judged
        assert "derivative refused: guard poles" in traced.note and phrase in traced.note
        for witness in (
            rd.gradient_witness(ad[0], ad[2], ringdown=result, pole_target=TARGET),
            rd.gradient_witness(ad[0], old_ad[0], against="longer_record", ringdown=(result, old_result)),
        ):
            assert not witness.ok and not witness.judged and np.isnan(witness.value)
            assert "cannot judge" in witness.note and phrase in witness.note
