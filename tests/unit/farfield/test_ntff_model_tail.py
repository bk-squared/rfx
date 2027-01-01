"""Revision 15 user bounds and clamp/refusal contracts."""
from rfx.runners.ntff_identification import identification_settings

import numpy as np
import pytest

from rfx.measurement.ntff_model_tail import _window, model_tail, verdict
from rfx.measurement.ringdown_model import RingdownModel
from rfx.measurement.ringdown_tail import plain_dft


def _model(s, c, n, dt=.01):
    return RingdownModel(np.asarray(s, complex), np.asarray(c, complex), 0, dt,
                         10., .9, (), 1, len(s), n, n, 0, 0, 0, np.ones(len(s)))


def _read(model, frequency=3.):
    y = model.predict(np.arange(model.n_window))
    scale = np.maximum(np.max(abs(y), axis=0), np.finfo(float).tiny)
    amplitude = abs(plain_dft(y, model.dt, [frequency])[0])
    result = _window(model, np.zeros(y.shape[1]), scale, y,
                     len(y), frequency, amplitude)
    return result, y


@pytest.mark.parametrize('dtype', [np.complex64, np.complex128])
def test_identified_decaying_record_covers_exact_continuation(dtype):
    n, dt, f = 256, .01, 3.
    s = np.array([-3+2j*np.pi*3, -5+2j*np.pi*6])
    c = np.array([[1., .7j], [.2j, .3]])
    y = (np.exp(np.arange(n)[:, None]*dt*s)@c).astype(dtype)
    amplitude = abs(plain_dft(y, dt, [f])[0])
    result = model_tail(y, dt, 0, f, freq_max=10., denominator=amplitude, **identification_settings())
    z = np.exp((s-2j*np.pi*f)*dt)
    exact = abs(dt*np.sum(c*z[:, None]**n/(1-z[:, None]), axis=0))
    assert not result['reasons'], result
    assert np.all(result['bound'] >= exact)
    assert np.linalg.norm(result['bound']) < .01*np.linalg.norm(amplitude)


def test_needed_growth_is_refused():
    result, _ = _read(_model([.3+2j*np.pi*5], [[1., .7j]], 256))
    assert 'growth required by fit' in result['reasons']


def test_negligible_growing_residue_is_clamped():
    model = _model([-3+2j*np.pi*5, .3+2j*np.pi*8], [[1., .7j], [1e-9, 1e-9j]], 256)
    result, _ = _read(model)
    assert not result['reasons'], result
    assert result['n_clamped'] == 1
    detail = dict(edge_hz=45., filter='identity', n_clamped=1)
    text = verdict(float(np.linalg.norm(result['bound'])), 1., detail)
    assert '1 growing poles clamped' in text
    assert 'assuming the structure is passive once the source is off' in text
    assert text.endswith('full-bin convergence is not certified')


def test_unrelated_large_channel_does_not_hide_needed_growth():
    model = _model([2j*np.pi*5, .3+2j*np.pi*8], [[1e9, 0], [0, 1]], 256)
    result, _ = _read(model)
    assert 'growth required by fit' in result['reasons']


def test_exact_resonance_is_infinite_and_refused():
    result, _ = _read(_model([2j*np.pi*3], [[1., .7j]], 256))
    assert np.isinf(result['bound']).all()
    assert 'ntff:witness-nonfinite-tail' in result['reasons']
    assert verdict(np.inf, 1., {}, 'ntff:witness-nonfinite-tail') == 'cannot judge: ntff:witness-nonfinite-tail'


def test_joint_clamp_cannot_merge_distinct_poles():
    model = _model([2j*np.pi*5, .3+2j*np.pi*5], [[1., .7j], [1e-9, 1e-9j]], 256)
    result, _ = _read(model)
    assert 'edge content not separable' in result['reasons']


def test_clamped_verdict_reaches_far_field_reader(monkeypatch):
    from dataclasses import replace
    from types import SimpleNamespace
    from rfx.measurement import ntff_model_tail as tail
    from rfx.measurement.ntff_witness import NTFFWitness, ProjectionPlan, judge_far_field
    from rfx.measurement.farfield import FarFieldResult

    model = _model([-3+2j*np.pi*5, .3+2j*np.pi*8], [[1., .7j], [1e-9, 1e-9j]], 256)
    y = model.predict(np.arange(model.n_window))

    def identify(samples, dt, lo, hi, freq_max, **kwargs):
        fitted = replace(model, n_ref=lo, n_window=hi-lo,
                         c=model.c*np.exp(model.s[:, None]*lo*dt))
        return fitted, np.zeros(2), np.max(abs(samples), axis=0), 45.

    monkeypatch.setattr(tail, '_identify', identify)
    E = plain_dft(y, model.dt, [3.])[0]
    ff = FarFieldResult(E[:1].reshape(1, 1, 1), E[1:].reshape(1, 1, 1),
                        np.array([.7]), np.array([.2]), np.array([3.]))
    plan = ProjectionPlan(NTFFWitness((0,), ((.7, .2),)), model.dt, len(y), 10., 0,
                          dict(tau_max=.01, reason=''), (), **identification_settings())
    report = judge_far_field(ff, SimpleNamespace(witness_channels=y.reshape(len(y), 1, 1, 2)), plan)
    entry = report['bins'][0]['E'][0]
    assert entry['status'] == 'witnessed', entry
    assert entry['n_clamped'] == 2
    assert '2 growing poles clamped' in entry['verdict']
    assert 'full-bin convergence is not certified' in entry['verdict']


def test_decimated_identification_matches_independent_closed_form_bound():
    import math
    from rfx.measurement.ntff_model_tail import _identify

    n, dt, frequency = 2048, .001, 17.
    y = np.exp(np.arange(n)[:, None]*dt*(-2+2j*np.pi*31)) * np.array([[1., .7j]])
    model, mean, scale, edge = _identify(y, dt, 256, n, 50., **identification_settings())
    assert model.D > 1
    assert edge == pytest.approx(.9/(2*model.D*dt))
    result = _window(model, mean, scale, y, n, frequency, np.ones(2))
    expected = []
    for channel in range(2):
        total = dt*abs(mean[channel])/abs(math.sin(math.pi*frequency*dt))
        for pole, residue in zip(model.s, model.c[:, channel]):
            z = complex(np.exp(pole*dt))
            abel = 1/abs(math.sin(math.pi*(frequency-pole.imag/(2*math.pi))*dt))
            direct = 1/(1-abs(z)) if abs(z) < 1 else math.inf
            total += dt*abs(residue)*abs(z)**(n-model.n_ref)*min(abel, direct)
        expected.append(total)
    np.testing.assert_allclose(result['bound'], expected, rtol=2e-11, atol=0)


@pytest.mark.parametrize('n', [256, 4096])
def test_bound_of_one_mode_is_its_tail_to_within_a_factor_of_root_five(n):
    dt, frequency = .01, 3.
    for loss in np.logspace(-6, 1, 29):
        for offset in (.01, .1, 1., 5., 20.):
            model = _model([-loss+2j*np.pi*(frequency+offset)], [[1., .7j]], n)
            y = model.predict(np.arange(n))
            result = _window(model, np.zeros(2), np.ones(2), y, n, frequency, np.ones(2))
            z = np.exp((model.s[0]-2j*np.pi*frequency)*dt)
            tail = dt*np.array([1., .7])*abs(z)**n/abs(1-z)
            assert np.all(result['bound'] >= tail*(1-1e-9)), (loss, offset)
            assert np.all(result['bound'] <= tail*np.sqrt(5)*(1+1e-9)), (loss, offset)


def test_nonzero_window_mean_contributes_to_bound():
    mean = np.array([2+3j, -.7j])
    model = _model([], np.empty((0, 2)), 128)
    y = np.tile(mean, (128, 1))
    result = _window(model, y.mean(axis=0), np.ones(2), y, len(y), 3., np.ones(2))
    expected = .01*np.array([np.sqrt(13), .7])/np.sin(.03*np.pi)
    np.testing.assert_allclose(result['bound'], expected, rtol=1e-14)
    assert not result['reasons']


def test_accepted_clamp_keeps_original_first_unrecorded_amplitude():
    from dataclasses import replace

    model = replace(_model([-20+2j*np.pi*5, .3+2j*np.pi*8],
                           [[1., .7j], [1e-9, 2e-9j]], 256), n_ref=37)
    y = model.predict(np.arange(256))
    result = _window(model, np.zeros(2), np.ones(2), y, len(y), 3., np.full(2, 1e-10))
    amplitude = np.array([1e-9, 2e-9])*np.exp(.3*.01)**(256-37)
    expected = .01*amplitude/abs(np.sin(np.pi*(3-8)*.01))
    expected += (.01*np.array([1., .7])*np.exp(-20*.01*(256-37))
                 *min(1/abs(np.sin(np.pi*(3-5)*.01)), 1/(1-np.exp(-.2))))
    assert result['clamp_tests']
    assert not result['reasons'], result
    np.testing.assert_allclose(result['bound'], expected, rtol=1e-13)


def test_unequal_windows_take_componentwise_maximum(monkeypatch):
    from rfx.measurement import ntff_model_tail as tail

    def identify(y, dt, lo, hi, freq_max, **kwargs):
        model = _model([], np.empty((0, 2)), hi-lo, dt)
        mean = np.array([1., 4.]) if lo == 64 else np.array([3., 2.])
        return model, mean, np.ones(2), 45.

    monkeypatch.setattr(tail, '_identify', identify)
    result = model_tail(np.ones((128, 2)), .01, 0, 3., freq_max=10., denominator=np.ones(2), **identification_settings())
    factor = .01/np.sin(.03*np.pi)
    np.testing.assert_allclose(result['windows'][0]['bound'], factor*np.array([1., 4.]))
    np.testing.assert_allclose(result['windows'][1]['bound'], factor*np.array([3., 2.]))
    np.testing.assert_allclose(result['bound'], factor*np.array([3., 4.]))


def test_rank_and_unresolved_tail_refusals_are_both_reported():
    model = _model([-1e-5+2j*np.pi*5]*2, [[1., .7j], [.5, .3j]], 256)
    result, _ = _read(model)
    assert 'edge content not separable' in result['reasons']
    assert any('tail share' in reason and 'unresolved pole' in reason for reason in result['reasons'])


@pytest.mark.parametrize('tail_fraction, status', [(.001, 'witnessed'), (.03, 'cannot judge')])
def test_model_bound_reaches_power_and_directivity_verdicts(monkeypatch, tail_fraction, status):
    from types import SimpleNamespace
    from rfx.measurement import ntff_model_tail as tail
    from rfx.measurement.ntff_witness import NTFFWitness, ProjectionPlan, judge_far_field
    from rfx.measurement.farfield import FarFieldResult, ETA_0

    theta = np.array([0., np.pi/2, np.pi])
    phi = np.array([0.])
    directions = tuple((t, 0.) for t in theta)
    n, dt, frequency = 128, .01, 3.
    y = np.exp(2j*np.pi*frequency*dt*np.arange(n))[:, None]*np.array([[1., .5j]*3])
    E = plain_dft(y, dt, [frequency])[0].reshape(3, 2)
    component_bound = tail_fraction*abs(E)

    def model_bound(*args, **kwargs):
        return dict(bound=component_bound.reshape(-1), reasons=[], windows=[],
                    edge_hz=45., filter='identity', n_clamped=0,
                    window_starts={str(n): [n//2, n//4]})

    monkeypatch.setattr(tail, 'model_tail', model_bound)
    ff = FarFieldResult(E[:, 0].reshape(1, 3, 1), E[:, 1].reshape(1, 3, 1),
                        theta, phi, np.array([frequency]))
    plan = ProjectionPlan(NTFFWitness((0,), directions), dt, n, 10., 0,
                          dict(tau_max=.01, reason=''), (), **identification_settings())
    report = judge_far_field(ff, SimpleNamespace(witness_channels=y.reshape(n, 1, 3, 2)), plan)
    row = report['bins'][0]
    norm = np.sqrt(abs(E[:, 0])**2+abs(E[:, 1])**2)
    weights = np.array([0., np.pi**2, np.pi**2*np.sin(np.pi)])/(2*ETA_0)
    power = np.sum(weights*norm**2)
    expected_power_bound = power*(2*tail_fraction+tail_fraction**2)
    np.testing.assert_allclose(row['power']['bound'], expected_power_bound, rtol=1e-14)
    ratio = expected_power_bound/power
    nominal = 10*np.log10(4*np.pi*max(norm)**2/(2*ETA_0*power))
    expected_interval = nominal+10*np.log10(np.array([
        (1-tail_fraction)**2/(1+ratio), (1+tail_fraction)**2/(1-ratio)]))
    np.testing.assert_allclose(row['directivity']['interval_dbi'], expected_interval, atol=1e-13)
    for output in ('power', 'directivity'):
        assert row[output]['status'] == status, row[output]
        assert row[output]['verdict'].startswith('witnessed (model tail)' if status == 'witnessed' else 'cannot judge:')


@pytest.mark.parametrize('polarization', [0, 1])
@pytest.mark.parametrize('miss, refused', [(3e-6, False), (3e-5, True)])
def test_record_must_reproduce_the_field_vector_also_beside_an_empty_polarization(polarization, miss, refused):
    from types import SimpleNamespace
    from rfx.measurement.farfield import FarFieldResult
    from rfx.measurement.ntff_witness import NTFFWitness, ProjectionPlan, judge_far_field

    n, dt, frequency = 256, .01, 3.
    y = (np.exp(np.arange(n)[:, None]*dt*(-4+2j*np.pi*frequency))*np.array([[1., 1e-9]])).astype(np.complex64)
    E = plain_dft(y, dt, [frequency])[0]
    E[polarization] += miss*np.linalg.norm(E)
    ff = FarFieldResult(E[:1].reshape(1, 1, 1), E[1:].reshape(1, 1, 1),
                        np.array([.7]), np.array([.2]), np.array([frequency]))
    plan = ProjectionPlan(NTFFWitness((0,), ((.7, .2),)), dt, n, 10., 0,
                          dict(tau_max=.01, reason=''), (), **identification_settings())
    entry = judge_far_field(ff, SimpleNamespace(witness_channels=y.reshape(n, 1, 1, 2)), plan)['bins'][0]['E'][0]
    assert (entry['reason'] == 'ntff:witness-reproduction') == refused


def test_trials_without_memory_for_one_factorization_decide_the_same():
    from rfx.measurement import matrix_pencil as mp
    from rfx.measurement.ntff_model_tail import _ClampTrials
    rng = np.random.default_rng(3)
    n, dt = 400, .01
    s = np.array([-.4+18j, .02+25j, .3-31j, -.1-7j, .05+44j])
    y = np.exp(np.outer(np.arange(n)*dt, s))@(rng.normal(size=(5, 2))+1j*rng.normal(size=(5, 2)))
    y = y+1e-3*(rng.normal(size=y.shape)+1j*rng.normal(size=y.shape))
    plain = mp._residue_memory_bytes(n, len(s), 2)
    shared, single = (_ClampTrials(y, s, dt, np.ones(2), memory_bound=b) for b in (np.inf, plain))
    assert shared.shared and not single.shared
    for clamped in ((), (1,), (2,), np.array([1, 2, 4])):
        np.testing.assert_allclose(single.error(clamped), shared.error(clamped), rtol=1e-9, atol=1e-13)
        assert single.full_rank(clamped) == shared.full_rank(clamped)


def test_a_record_near_the_memory_limit_is_admitted_at_the_rank_of_its_fit():
    from rfx.grid import Grid
    from rfx.measurement.farfield import make_ntff_box
    from rfx.measurement.ntff_witness import NTFFWitness, prepare_projection
    grid = Grid(freq_max=10e9, domain=(.03,)*3, dx=.003, cpml_layers=3)
    box = make_ntff_box(grid, (.006,)*3, (.024,)*3, np.array([3e9]))
    plan = prepare_projection(box, grid, NTFFWitness((0,), ((.7, .2),)), 17000, freq_max=10e9, source_end=100,
                              **identification_settings()).witness
    assert plan.memory["peak_bytes"] < 1.4e9


def _plan(n, *, bins=1, directions=1, records=1, source_end=100, **settings):
    from rfx.grid import Grid
    from rfx.measurement.farfield import make_ntff_box
    from rfx.measurement.ntff_witness import NTFFWitness, prepare_projection
    grid = Grid(freq_max=10e9, domain=(.03,)*3, dx=.003, cpml_layers=3)
    freqs = np.array([3e9, 5e9, 7e9])[:bins]
    box = make_ntff_box(grid, (.006,)*3, (.024,)*3, freqs)
    declared = NTFFWitness(tuple(range(bins)), tuple((np.pi/2, .2*(k+1)) for k in range(directions)))
    return freqs, prepare_projection(
        box, grid, declared, n, freq_max=10e9, source_end=source_end, echo_bound=dict(tau_max=1e-12),
        known_drives=(np.zeros(2*n, dtype=np.float32),), records=records, **{**identification_settings(), **settings}).witness


@pytest.mark.parametrize("n,bins,directions,records,source_end", [
    (4096, 1, 1, 1, 4091), (4096, 1, 3, 2, 4091), (40000, 1, 1, 2, 39850), (1500, 3, 2, 2, 300)])
def test_judging_holds_no_more_memory_than_was_admitted(n, bins, directions, records, source_end):
    import tracemalloc
    from types import SimpleNamespace
    from rfx.measurement.ntff_witness import judge_far_field
    freqs, plan = _plan(n, bins=bins, directions=directions, records=records, source_end=source_end)
    rng = np.random.default_rng(1)
    ring = np.exp((2j*np.pi*2.3e9*plan.dt-6/n)*np.arange(n))[:, None, None, None]
    runs = [SimpleNamespace(witness_channels=((k == 0)*ring + 1e-7*rng.normal(size=(n, bins, directions, 2)))
                            .astype(np.complex64)) for k in range(records)]
    y = runs[0].witness_channels - (runs[1].witness_channels if records > 1 else 0)
    field = np.stack([plain_dft(y[:, k].reshape(n, -1), plan.dt, [f])[0].reshape(-1, 2) for k, f in enumerate(freqs)])
    ff = SimpleNamespace(freqs=freqs, theta=np.array([np.pi/2]), E_theta=field[:, None, :, 0], E_phi=field[:, None, :, 1],
                         phi=np.array([phi for _, phi in plan.declaration.directions]))
    tracemalloc.start()
    judge_far_field(ff, runs[0], plan, reference=runs[1] if records > 1 else None)
    traced = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    before = sum(run.witness_channels.nbytes for run in runs) + plan.memory["projection_bytes"]
    assert before + traced <= plan.memory["peak_bytes"]


def test_a_memory_refusal_survives_pickling():
    import pickle
    from rfx.measurement.ntff_witness import WitnessMemoryRefused
    with pytest.raises(WitnessMemoryRefused) as caught:
        _plan(17000, identify_memory_bound_bytes=1e6)
    back = pickle.loads(pickle.dumps(caught.value))
    assert type(back) is WitnessMemoryRefused and str(back) == str(caught.value)
    assert (back.needed_bytes, back.fewer_outputs_help) == (caught.value.needed_bytes, False)
