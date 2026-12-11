"""Option B's raw stopband content and role-preserving cross-trace tables."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx import ringdown as rd
from rfx.measurement.ringdown_joint import fit_joint_coefficients
from rfx.measurement.ringdown_tail import plain_dft
from rfx.ringdown import _jax as rj
from tests._x64_compat import enable_x64


@pytest.mark.parametrize('level,noise', [(1e-9, 0.), (1e-2, 0.), (1e-9, 1e-8), (1e-2, 1e-8)])
def test_stopband_content_accuracy(level, noise):
    """The diagnostic's fixed truth; identification flags cannot bypass accuracy."""
    n, dt, factors = 4096, 1., (10,)
    s = np.array([-.0001+2j*np.pi*.007, .00001+2j*np.pi*.072504])
    time = np.arange(n)
    reference = np.where(s.real > 0, n-1, 0)
    v = np.exp((time[:, None]-reference)*s)
    rng = np.random.default_rng(20261211)
    y = v@np.array([[1.], [level]])+noise/np.sqrt(2)*(
        rng.normal(size=(n, 1))+1j*rng.normal(size=(n, 1)))
    record = fit_joint_coefficients(y, s, dt, factors, 0, rd._decimate(y, factors),
                                   np.array([0, 1]), np.array([True, False]),
                                   fit_host=rd._fit_host_residue_domain,
                                   memory_bound=rd.IDENTIFY_MEMORY_BOUND_BYTES)
    bins = np.array([.007, .072504])
    z = s[1]-2j*np.pi*bins
    truth = np.exp(-s[1]*(n-1))*np.expm1(n*z)/np.expm1(z)*level
    actual = plain_dft(v[:, 1:]*record.raw[1], dt, bins)[:, 0]
    assert np.max(np.abs(actual-truth)/np.abs(truth)) < .1
    assert record.provenance == ('filtered-joint-window', 'raw-joint-window')
    assert np.isfinite(record.sigma).all()


def test_callback_joint_roles_and_capacity():
    """G consumes capacity and stays active, without entering the tail mask."""
    with enable_x64():
        s = np.array([-.01+1j, .001+2j])
        identify = lambda y: (s, np.array([True, False]), np.array([0, 1]))
        actual = rj.host_poles(identify, jnp.ones((100, 1)), 3, 1., np.array([.1]))
        assert np.array_equal(actual[1], [1, 3, 0])
        refused = rj.host_poles(identify, jnp.ones((100, 1)), 1, 1., np.array([.1]))
        assert int(refused[2]) == rj.STATUS_JOINT_CAPACITY and int(refused[4]) == 2
        assert not np.any(refused[1])
        assert 'joint-pole-capacity' in rd._status_reason(int(refused[2]), kept_count=2, pole_budget=1)


def test_joint_tables_and_moving_raw_derivative():
    """Both signs share J; independent raw LS tangents include residual motion."""
    from rfx.ringdown._jax import traced_raw

    n, dt = 1200, .01
    s = np.array([-.11+2j*np.pi, .03+1.3j*np.pi])
    reference = np.where(s.real > 0, (n-1)*dt, 0.)
    t = np.arange(n)*dt
    v = np.exp((t[:, None]-reference)*s)
    c = np.array([[.4+.2j], [.1-.3j]])
    y = v@c+.03*np.exp(3j*t[:, None])
    ds = np.array([.03+.8j, -.02-.3j])
    dy = .2*v@c
    dv = (t[:, None]-reference)*v*ds
    inverse = np.linalg.inv(v.conj().T@v)
    cr = np.linalg.lstsq(v, y, rcond=None)[0]
    expected = inverse@(v.conj().T@(dy-dv@cr)+dv.conj().T@(y-v@cr))
    with enable_x64():
        raw = lambda a, b: traced_raw(a, b, dt, jnp.ones(2, complex))[0]
        actual, derivative = jax.jvp(raw, (jnp.asarray(y), jnp.asarray(s)), (jnp.asarray(dy), jnp.asarray(ds)))
        np.testing.assert_allclose(actual, cr, rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(derivative, expected, rtol=1e-9, atol=1e-11)


def test_run_forward_tables_plain_jit_vmap_and_gradient(monkeypatch):
    """Use both entries on a lossy PEC cavity, including its early-start gradient."""
    from tests.unit.sparams.test_ringdown_probe_channels import box, channel_error, spec
    from tests.unit.sparams.test_ringdown_probe_channels_traced import losses

    tables = []
    original_identify, original_complete = rd._identify, rj.completion

    def complete(*args, **kwargs):
        value, aux = original_complete(*args, **kwargs)
        record = aux['coefficient_record']
        def observe(y, poles, filtered, raw, active):
            host = original_identify(np.asarray(y), args[1], aux['n_start'], aux['n_record'],
                                     freq_max=20e9, sv_rel=1e-3)
            tables.append((host, np.asarray(poles)[np.asarray(active)],
                           np.asarray(filtered)[np.asarray(active)], np.asarray(raw)[np.asarray(active)]))
        jax.debug.callback(observe, args[0], aux['s_pencil'], record.filtered, record.raw, record.active)
        return value, aux

    monkeypatch.setattr(rj, 'completion', complete)
    sim, n = box(), 3000
    run = sim.run(n_steps=n, skip_preflight=True, ringdown=spec(sv_rel=1e-3))
    eps = jnp.full(tuple(sim._build_grid().shape), 2.2, jnp.float32)

    def evaluate(p):
        return sim.forward(n_steps=n, skip_preflight=True, ringdown=spec(sv_rel=1e-3), eps_override=eps*p).ringdown

    outputs = [evaluate(jnp.float32(1.)), jax.jit(evaluate)(jnp.float32(1.))]
    batch = jax.jit(jax.vmap(evaluate))(jnp.ones(2, jnp.float32))
    jax.block_until_ready(batch.probe_spectra)
    for output in outputs:
        assert np.all(channel_error(output.probe_spectra, np.asarray(run.ringdown.probe_spectra)) <= 1e-4)
    for output in batch.probe_spectra:
        assert np.all(channel_error(output, np.asarray(run.ringdown.probe_spectra)) <= 1e-4)
    assert len(tables) == 8
    for model, poles, filtered, raw in tables:
        record = model.coefficient_record
        assert model.factors
        np.testing.assert_allclose(poles, np.r_[model.s, model.s_growing], rtol=1e-6, atol=0.)
        for actual, truth in ((filtered, record.filtered), (raw, record.raw)):
            assert np.max(np.abs(actual-truth)) <= 1e-4*np.max(np.abs(truth))
    tables.clear()
    def objective(p):
        result = evaluate(p)
        return losses(result), result
    _, tangent, result = jax.jit(lambda p: jax.jvp(objective, (p,), (jnp.ones_like(p),), has_aux=True))(jnp.float32(1.))
    witness = rd.gradient_witness(tangent[0], tangent[1], ringdown=result, bin_axis=0)
    assert witness.judged and witness.value <= 1e-2, witness
    jax.clear_caches()


def test_joint_record_drives_content_without_reporting_refit(monkeypatch):
    """Known K/G truth, with a raw fitter that would fail if reporting used it."""
    from types import SimpleNamespace
    from unittest.mock import Mock

    from rfx.measurement.record_end import IdentificationOps, _pole_contributions
    from rfx.measurement.ringdown_joint import expand_model_channels

    n, dt, factors = 4096, .001, (5,)
    s = np.array([-.15+2j*np.pi*4, 1.+2j*np.pi*3])
    time = np.arange(n)*dt
    y = (np.exp(time*s[0])+.4*np.exp((time-time[-1])*s[1]))[:, None]
    monkeypatch.setattr(rd, '_identification_plan', lambda *a: (factors, 800))
    pencil = Mock(return_value=(np.exp(s[:1]*5*dt), 2, np.exp(s[1:]*5*dt), 0, np.ones(2)))
    monkeypatch.setattr(rd, '_pencil', pencil)
    model = rd.identify(y, dt, 0, n, freq_max=10.)
    assert pencil.call_count == 1
    np.testing.assert_allclose(model.c, [[1.]], rtol=1e-9, atol=1e-11)
    np.testing.assert_allclose(model.coefficient_record.raw, [[1.], [.4]], rtol=1e-9, atol=1e-11)
    assert model.coefficient_record.factors == factors and model.coefficient_record.dt == dt
    forbidden = Mock(side_effect=AssertionError('reporting repeated the fit'))
    ops = IdentificationOps(rd.identify, rd.judge_growing_poles, rd._static_pole,
                            forbidden, rd.RingdownPole, forbidden)
    active = np.array([False, True])
    model = expand_model_channels(model, active, 2)
    bins = np.array([3., 4.])
    values = _pole_contributions(model, np.c_[np.zeros(n), y[:, 0]], bins, np.ones((2, 2)), n*dt,
        identification=ops, growth=SimpleNamespace(growing_share_per_bin=np.zeros(2)))
    truth = np.abs(plain_dft(.4*np.exp((time-time[-1])*s[1])[:, None], dt, bins))[:, 0]
    np.testing.assert_allclose(values['discarded growing'], truth, rtol=1e-9, atol=1e-11)
    forbidden.assert_not_called()


@pytest.mark.parametrize('factors', [(), (2,)])
def test_discarded_growing_reference_never_exponentiates_over_window(factors):
    """A finite bounded G coefficient must not make a kept tail or its AD NaN."""
    n, dt = 1200, .01
    s = np.array([-.11+0j, 100.+0j])
    time = np.arange(n)*dt
    y = (np.exp(s[0]*time)+np.exp(s[1]*(time-time[-1]))).real[:, None]
    bins = np.array([.03])
    arg = (s[None, :]-2j*np.pi*bins[:, None])*dt
    with enable_x64():
        def complete(p):
            return rj.completion(jnp.asarray(y)*p, dt, bins, 0, jnp.asarray(s),
                jnp.array([1, 3]), jnp.asarray(arg), factors=factors,
                mutation='poles_constant', return_aux=True)
        (value, aux), tangent = jax.jvp(complete, (jnp.float64(1.),), (jnp.float64(1.),))
        assert int(aux['fit_status']) == 0
        assert np.isfinite(value).all() and np.isfinite(tangent[0]).all()
        np.testing.assert_allclose(aux['coefficient_record'].raw, [[1.], [1.]], rtol=1e-9, atol=1e-11)


@pytest.mark.parametrize('factors,expected', [((), None), ((2,), 'classification-boundary')])
def test_factor_one_bypasses_classification_boundary(factors, expected):
    """Diagnostic equality is bypassed with the factor-one estimator."""
    from types import SimpleNamespace

    from rfx.measurement.ringdown_joint import JointCoefficients, gradient_boundary

    record = JointCoefficients(np.array([[1., 0.]]), np.array([[1., 0.]]),
        np.array([[.1, 0.]]), np.array([[True, False]]), np.array([0]), np.array([0.]),
        np.array([True]), np.array([True]), factors=factors)
    result = SimpleNamespace(poles=np.array([-1.+1j]), poles_long=np.array([-1.+1j]),
                             _coefficient_records=(record, record))
    assert gradient_boundary(result) == expected
