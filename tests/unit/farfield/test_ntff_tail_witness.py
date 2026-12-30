"""Fixed check 1: actual face sampling and time accumulation reproduce E."""
from types import SimpleNamespace

import jax
import jax.numpy as jnp
from rfx.runners.ntff_identification import identification_settings

import numpy as np
import pytest

from rfx.measurement.farfield import accumulate_ntff, compute_far_field, init_ntff_data, NTFFBox
from rfx.measurement.ntff_witness import NTFFWitness, prepare_projection
from rfx.measurement.ringdown_tail import plain_dft
from rfx.sources.sources import SinSquaredPulse
from tests.unit.farfield.test_farfield_phase_origin import _grid


@pytest.mark.parametrize('graded', [False, True])
@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_projection_reproduction(graded, dtype):
    with jax.enable_x64():
        grid = _grid(graded)
        box = NTFFBox.from_grid(grid, i_lo=10, i_hi=13, j_lo=11, j_hi=14,
                               k_lo=12, k_hi=15, freqs=np.array([4e9, 8e9]))
        th, ph = np.array([.4, 1.3]), np.array([.3, 2.1])
        spec = NTFFWitness((0, 1), tuple((t, p) for t in th for p in ph))
        box = prepare_projection(box, grid, spec, 32, freq_max=10e9, field_dtype=dtype, **identification_settings())
        data = init_ntff_data(box, field_dtype=dtype)
        rng = np.random.default_rng(14)
        states = [SimpleNamespace(**{name: jnp.asarray(rng.normal(size=grid.shape), dtype=dtype)
                    for name in ('ex','ey','ez','hx','hy','hz')}) for _ in range(32)]
        for n, state in enumerate(states):
            data = accumulate_ntff(data, state, box, grid.dt, n)
        ff = compute_far_field(data, box, grid, th, ph)
        actual = np.stack((ff.E_theta, ff.E_phi), axis=-1).reshape(2, 4, 2)
        replay = np.stack([plain_dft(np.asarray(data.witness_channels)[:, k].reshape(32,-1),
                                    grid.dt, [float(box.freqs[k])])[0].reshape(4,2) for k in range(2)])
        rel, floor = (1e-10,1e-12) if dtype == np.float64 else (1e-5,1e-7)
        limit = rel*abs(actual) + floor*np.max(abs(actual), axis=(1,2), keepdims=True)
        ratio = np.max(abs(replay-actual)/limit)
        assert ratio <= 1, {'check': '1', 'graded': graded, 'dtype': str(dtype),
                            'max_error': float(np.max(abs(replay-actual))), 'max_error_over_limit': float(ratio)}


def test_synthetic_exact_tail():
    """Check 2a: a decaying two-pole record against its infinite sum."""
    from rfx.measurement.ntff_witness import ProjectionPlan, judge_far_field
    from rfx.measurement.farfield import FarFieldResult
    with jax.enable_x64():
        n, dt, frequency = 256, .01, 3.
        poles = np.exp(np.array([-3.+2j*np.pi*3, -5.+2j*np.pi*6])*dt)
        residues = np.array([[1., .7j], [.2j, .3]])
        y = np.einsum('nk,kc->nc', poles[None,:]**np.arange(n)[:,None], residues)
        z = np.exp(-2j*np.pi*frequency*dt)
        spectrum = dt*np.sum(y*z**np.arange(n)[:,None], axis=0)
        truth = dt*np.sum(residues*(poles*z)[:,None]**n/(1-poles*z)[:,None], axis=0)
        ff = FarFieldResult(spectrum[:1].reshape(1,1,1), spectrum[1:].reshape(1,1,1),
                            np.array([.7]), np.array([.2]), np.array([frequency]))
        plan = ProjectionPlan(NTFFWitness((0,), ((.7,.2),)), dt, n, 10., 0,
                              dict(tau_max=.01, reason=''), (), **identification_settings())
        report = judge_far_field(ff, SimpleNamespace(witness_channels=y.reshape(n,1,1,2)), plan)
        result = report['bins'][0]['E'][0]
        exact = float(np.linalg.norm(truth))
        relative = exact/float(np.linalg.norm(spectrum))
        assert result['status'] == 'witnessed' and relative <= .01 and exact <= result['bound'], {
            'check': '2a', 'true_tail': exact, 'true_relative_tail': relative, 'result': result}


@pytest.mark.parametrize('case', ['close-pair', 'growing-pole', 'late-echo'])
def test_synthetic_refusals(case):
    """Check 2b: unresolved beat, growing continuation and unseen echo."""
    from rfx.measurement.ntff_witness import ProjectionPlan, judge_far_field
    from rfx.measurement.farfield import FarFieldResult
    with jax.enable_x64():
        n, dt, frequency = 256, .01, 3.
        exponents = {'close-pair': [-.0001+2j*np.pi*3, -.0001+2j*np.pi*3.001],
                     'growing-pole': [.5+2j*np.pi*3],
                     'late-echo': [-3.+2j*np.pi*3]}[case]
        poles = np.exp(np.array(exponents)*dt)
        residues = np.array([1., -1.] if case == 'close-pair' else [1.])
        scalar = np.sum(poles[None,:]**np.arange(n)[:,None]*residues, axis=1)
        y = scalar[:,None]*np.array([[1., .7j]])
        spectrum = plain_dft(y, dt, [frequency])[0]
        ff = FarFieldResult(spectrum[:1].reshape(1,1,1), spectrum[1:].reshape(1,1,1),
                            np.array([.7]), np.array([.2]), np.array([frequency]))
        echo = dict(tau_max=10. if case == 'late-echo' else .01, reason='')
        plan = ProjectionPlan(NTFFWitness((0,), ((.7,.2),)), dt, n, 10., 0, echo, (), **identification_settings())
        report = judge_far_field(ff, SimpleNamespace(witness_channels=y.reshape(n,1,1,2)), plan)
        result = report['bins'][0]['E'][0]
        assert result['status'] == 'cannot judge' and result['reason'], {'check': '2b', 'case': case, 'result': result}
        if case == 'close-pair':
            z = np.exp(-2j*np.pi*frequency*dt)
            tail = dt*np.sum(residues*(poles*z)**n/(1-poles*z))
            relative = abs(tail)/abs(spectrum[0])
            assert relative > .01, {'check': '2b', 'case': case, 'true_relative_tail': float(relative)}
        if case == 'late-echo':
            assert 'echo' in result['reason'], result


@pytest.mark.parametrize('graded', [False, True])
def test_compact_dipole_runner_projection(graded):
    import rfx
    from rfx.measurement.farfield import compute_far_field_jax

    with jax.enable_x64():
        options = dict(dz_profile=np.array([.0025]*4+[.0035]*4+[.003]*2)) if graded else {}
        sim = rfx.Simulation(domain=(.03,.03,.03), freq_max=10e9, dx=.003,
                             cpml_layers=3, precision='float64', **options)
        sim.add_source((.015,.015,.015), 'ez', waveform=rfx.SinSquaredPulse(3e9,1e-11),
                       amplitude_kind='current')
        sim.add_ntff_box((.006,.006,.006), (.024,.024,.024), [3e9],
                         witness=NTFFWitness((0,), ((.7,.2),)))
        result = sim.run(n_steps=32, compute_s_params=False, skip_preflight=True)
        ff = compute_far_field(result.ntff_data, result.ntff_box, result.grid, [.7], [.2])
        assert ff.witness['bins'][0]['E'][0]['status'] == 'cannot judge'
        traced = compute_far_field_jax(result.ntff_data, result.ntff_box, result.grid,
                                       np.array([.7]), np.array([.2]))
        assert traced.witness is None
        y = np.asarray(result.ntff_data.witness_channels)[:,0].reshape(32,2)
        replay = plain_dft(y, result.grid.dt, [3e9])[0]
        actual = np.array([ff.E_theta.item(), ff.E_phi.item()])
        limit = 1e-10*abs(actual)+1e-12*np.max(abs(actual))
        assert np.all(abs(replay-actual) <= limit)


@pytest.mark.parametrize('n_steps,admitted', [(1200, True), (300, False)])
def test_gaussian_drive_admitted_once_it_ends_inside_the_record(n_steps, admitted):
    import rfx

    with jax.enable_x64():
        sim = rfx.Simulation(domain=(.03,.03,.03), freq_max=10e9, dx=.003,
                             cpml_layers=3, precision='float64')
        sim.add_source((.015,.015,.015), 'ez', waveform=rfx.GaussianPulse(3e9),
                       amplitude_kind='current')
        sim.add_ntff_box((.006,.006,.006), (.024,.024,.024), [3e9],
                         witness=NTFFWitness((0,), ((.7,.2),)))
        result = sim.run(n_steps=n_steps, compute_s_params=False, skip_preflight=True)
        ff = compute_far_field(result.ntff_data, result.ntff_box, result.grid, [.7], [.2])
    reason = ff.witness['bins'][0]['E'][0].get('reason') or ''
    assert not reason.startswith('ntff:witness-compact-support')
    if admitted:
        assert not reason.startswith(('ntff:witness-source-end', 'ntff:witness-drive-tail-share')), reason
    else:
        assert reason == 'ntff:witness-source-end: drive ends outside record', reason


@pytest.fixture
def prepare_source_witness(monkeypatch):
    from rfx.measurement.ntff_witness import prepare_for_run
    from rfx.measurement import echo_bound

    grid = _grid(False)
    box = NTFFBox.from_grid(grid, i_lo=10, i_hi=13, j_lo=11, j_hi=14,
                           k_lo=12, k_hi=15, freqs=np.array([4e9]))
    monkeypatch.setattr(echo_bound, 'runner_echo_bound', lambda *args, **kwargs: None)

    def prepare(waveform, n_steps=2048):
        sim = SimpleNamespace(_ntff_witness=NTFFWitness((0,), ((.7, .2),)),
                              _ports=(SimpleNamespace(waveform=waveform),),
                              _tfsf=None, _waveguide_ports=(), _msl_ports=(),
                              _coaxial_ports=(), _freq_max=10e9)
        prepared = prepare_for_run(sim, box, grid, n_steps, materials=None,
            debye=None, lorentz=None, smoothing=False, field_dtype=jnp.float32,
            **identification_settings())
        return prepared.witness, float(grid.dt)

    return prepare


def test_callable_waveform_without_analytic_end_refused(prepare_source_witness):
    def waveform(t):
        return jnp.where((t < 1e-11) | (t > 1.), 1., 0.)

    plan, _ = prepare_source_witness(waveform)
    assert plan.reason == 'ntff:witness-compact-support: waveform without an analytic end'


@pytest.mark.parametrize('cutoff', [2.5, 3., 6.])
@pytest.mark.parametrize('amplitude', [-2., 1.])
def test_gaussian_bound_dominates_and_decreases(cutoff, amplitude):
    from rfx.sources.sources import GaussianPulse
    from rfx.measurement.ntff_witness import _gaussian_bound

    pulse = GaussianPulse(3e9, cutoff=cutoff, amplitude=amplitude)
    with jax.enable_x64():
        t = np.linspace(pulse.t0 + 2*pulse.tau, pulse.t0 + 20*pulse.tau, 4096)
        bound = _gaussian_bound(pulse, t)
        assert np.all(abs(np.asarray(pulse(jnp.asarray(t)))) <= bound*(1+1e-13))
        assert np.all(np.diff(bound) <= 0)
        x, u, c = (t-pulse.t0)/pulse.tau, t/pulse.tau, pulse.cutoff
        first = 2*abs(x)*np.exp(-x*x)
        correction = np.exp(-c*c-u*u)*(2*c+abs(4*c*c-2)*u+4*c*u*u+4*c*c*u**3)
        assert np.all(np.diff(first) <= 0)
        assert np.all(np.diff(correction) <= 0)


def test_gaussian_source_end_covers_analytic_crossing(monkeypatch, prepare_source_witness):
    from rfx.sources.sources import GaussianPulse
    from rfx.measurement import record_end

    pulse = GaussianPulse(3e9)
    monkeypatch.setattr(record_end, 'injection_end', lambda *args, **kwargs: 7)
    plan, dt = prepare_source_witness(pulse)
    c = pulse.cutoff

    def normalized_bound(t):
        u, x = t/pulse.tau, (t-pulse.t0)/pulse.tau
        return 2*abs(x)*np.exp(-x*x) + np.exp(-c*c-u*u)*(2*c+abs(4*c*c-2)*u+4*c*u*u+4*c*c*u**3)

    from scipy.optimize import brentq
    crossing = brentq(lambda u: normalized_bound(u*pulse.tau)-1e-16*.858,
                     c+2, c+20, xtol=1e-13)*pulse.tau
    assert plan.reason == ''
    assert plan.source_end == int(np.ceil(crossing/dt))+7
    assert plan.source_end*dt >= crossing
    assert len(plan.known_drives[0]) == 2*plan.n_steps


@pytest.mark.parametrize("name", ["f0", "duration"])
def test_a_traced_pulse_shape_is_refused_by_name(name):
    """The end of the drive decides which records are admitted, so it cannot be a traced value."""
    values = {"f0": 3e9, "duration": 1e-9}
    with pytest.raises(ValueError, match="SinSquaredPulse needs concrete f0 and duration"):
        jax.jit(lambda v: SinSquaredPulse(**{**values, name: v})(2e-10))(values[name])
    gradient = jax.grad(lambda a: SinSquaredPulse(**values, amplitude=a)(2e-10))(2.)
    np.testing.assert_allclose(gradient, SinSquaredPulse(**values)(2e-10), rtol=1e-6)


def test_source_end_unavailable_refused(monkeypatch, prepare_source_witness):
    from rfx.measurement import record_end

    monkeypatch.setattr(record_end, 'injection_end', lambda *args, **kwargs: None)
    plan, _ = prepare_source_witness(SinSquaredPulse(3e9, 1e-11))
    assert plan.reason == 'ntff:witness-source-end unavailable'


def test_source_end_outside_record_refused(monkeypatch, prepare_source_witness):
    from rfx.measurement import record_end

    monkeypatch.setattr(record_end, 'injection_end', lambda n_steps, *args, **kwargs: n_steps)
    plan, _ = prepare_source_witness(SinSquaredPulse(3e9, 1e-11))
    assert plan.reason == 'ntff:witness-source-end: drive ends outside record'


def test_runtime_ringdown_memory_bound_refuses_ntff(monkeypatch, prepare_source_witness):
    from rfx import ringdown
    from rfx.errors import RfxRefusal
    from rfx.measurement import record_end

    monkeypatch.setattr(record_end, 'injection_end', lambda *args, **kwargs: 1)
    monkeypatch.setattr(ringdown, 'IDENTIFY_MEMORY_BOUND_BYTES', 1)
    with pytest.raises(RfxRefusal, match='ntff:witness-memory'):
        prepare_source_witness(SinSquaredPulse(3e9, 1e-11))


def test_plan_keeps_runtime_identification_settings(monkeypatch, prepare_source_witness):
    from rfx import ringdown
    from rfx.measurement import record_end, matrix_pencil
    from rfx.measurement.ntff_model_tail import _identify

    monkeypatch.setattr(record_end, 'injection_end', lambda *args, **kwargs: 1)
    monkeypatch.setattr(ringdown, 'IDENTIFY_MEMORY_BOUND_BYTES', 2**30)
    monkeypatch.setattr(ringdown, 'PENCIL_PARAMETER', .25)
    plan, _ = prepare_source_witness(SinSquaredPulse(3e9, 1e-11))
    assert plan.identify_memory_bound_bytes == ringdown.IDENTIFY_MEMORY_BOUND_BYTES
    assert plan.pencil_parameter == ringdown.PENCIL_PARAMETER
    monkeypatch.setattr(ringdown, 'IDENTIFY_MEMORY_BOUND_BYTES', 1)
    monkeypatch.setattr(ringdown, 'PENCIL_PARAMETER', .45)
    observed = []
    import importlib
    _pencil = importlib.import_module("rfx.ringdown._pencil")

    check_memory = _pencil._check_identification_memory
    pencil = matrix_pencil._pencil

    def check(*args, **kwargs):
        observed.append((kwargs['bound'], kwargs['pencil_parameter']))
        return check_memory(*args, **kwargs)

    def identify_pencil(*args, **kwargs):
        assert kwargs['pencil_parameter'] == .25
        return pencil(*args, **kwargs)

    monkeypatch.setattr(_pencil, '_check_identification_memory', check)
    monkeypatch.setattr(matrix_pencil, '_pencil', identify_pencil)
    y = np.exp(np.arange(128)[:, None]*.01*(-3+2j*np.pi*3))*np.array([[1., .7j]])
    _identify(y, .01, 0, len(y), 10.,
              identify_memory_bound_bytes=plan.identify_memory_bound_bytes,
              pencil_parameter=plan.pencil_parameter)
    assert observed == [(2**30, .25), (2**30, .25)]


@pytest.mark.parametrize("graded", [False, True])
def test_sparse_projections_replay_paired_fields_in_declared_order(graded):
    with jax.enable_x64():
        grid = _grid(graded)
        box = NTFFBox.from_grid(grid, i_lo=10, i_hi=13, j_lo=11, j_hi=15,
                               k_lo=12, k_hi=17, freqs=np.array([4e9, 6e9, 8e9]))
        theta, phi = np.array([.3, .8, 1.1]), np.array([.2, .5, 1.9])
        pairs = ((2, 0), (0, 2), (1, 2), (2, 1))
        spec = NTFFWitness((2, 0), tuple((theta[i], phi[j]) for i, j in pairs))
        prepared = prepare_projection(box, grid, spec, 8, freq_max=10e9,
                                      field_dtype=np.float64, **identification_settings())
        data = init_ntff_data(prepared, field_dtype=np.float64)
        rng = np.random.default_rng(28)
        for step in range(8):
            state = SimpleNamespace(**{name: jnp.asarray(rng.normal(size=grid.shape))
                                       for name in ('ex', 'ey', 'ez', 'hx', 'hy', 'hz')})
            data = accumulate_ntff(data, state, prepared, grid.dt, step)
        ff = compute_far_field(data, box, grid, theta, phi)
        for index, b in enumerate(spec.bins):
            target = np.array([[ff.E_theta[b, i, j], ff.E_phi[b, i, j]] for i, j in pairs])
            trace = np.asarray(data.witness_channels)[:, index].reshape(8, -1)
            replay = plain_dft(trace, grid.dt, [box.freqs[b]])[0].reshape(-1, 2)
            np.testing.assert_allclose(replay, target, rtol=1e-10, atol=1e-12*np.max(abs(target)))


def test_projection_setup_refused_before_weights_when_only_resident_arrays_fit(monkeypatch):
    from rfx.errors import RfxRefusal
    from rfx.measurement import _ntff_projection

    with jax.enable_x64():
        grid = _grid(False)
        box = NTFFBox.from_grid(grid, i_lo=10, i_hi=13, j_lo=11, j_hi=14,
                               k_lo=12, k_hi=15, freqs=np.array([4e9, 8e9]))
        spec = NTFFWitness((1,), tuple((v, v) for v in np.linspace(.2, 1.4, 16)))
        settings = identification_settings()
        settings['identify_memory_bound_bytes'] = 524288
        plan = prepare_projection(box, grid, spec, 8, freq_max=10e9,
                                  field_dtype=np.float64, **settings).witness
        assert sum(w.nbytes for w in plan.weights) == 6 * 9 * 16 * 4 * 2 * 16
        settings['identify_memory_bound_bytes'] = 131072
        monkeypatch.setattr(_ntff_projection, 'projection_weights',
                            lambda *args: pytest.fail("allocated before admission"))
        with pytest.raises(RfxRefusal, match="ntff:witness-memory: .*setup_workspace="):
            prepare_projection(box, grid, spec, 8, freq_max=10e9,
                               field_dtype=np.float64, **settings)


def test_rounding_near_a_null_of_a_large_box_is_not_taken_for_a_fault():
    import rfx

    directions = ((np.pi/2, 0.), (.001, .2))
    sim = rfx.Simulation(freq_max=80e9/3, domain=(.2,)*3, dx=4e-3, boundary='cpml', cpml_layers=8)
    sim.add_source((.1,)*3, 'ez', waveform=rfx.GaussianPulse(f0=16e9, bandwidth=.5), amplitude_kind='current')
    sim.add_ntff_box((.045,)*3, (.155,)*3, np.array([16e9]), witness=rfx.NTFFWitness((0,), directions))
    result = sim.run(n_steps=300, compute_s_params=False, skip_preflight=True)

    def reasons(data):
        far = rfx.compute_far_field(data, result.ntff_box, result.grid, np.array([.001, np.pi/2]), np.array([0., .2]))
        return [entry['reason'] for entry in far.witness['bins'][0]['E']]

    record = np.asarray(result.ntff_data.witness_channels)
    late = np.concatenate([np.zeros_like(record[:1]), record[:-1]])
    assert 'ntff:witness-reproduction' not in reasons(result.ntff_data)
    assert reasons(result.ntff_data._replace(witness_channels=late)) == ['ntff:witness-reproduction']*2


def test_rounding_at_the_poles_of_a_pattern_grid_leaves_the_other_directions_judged(monkeypatch):
    import rfx
    from rfx.measurement import ntff_model_tail

    fit = ntff_model_tail.model_tail
    monkeypatch.setattr(ntff_model_tail, 'model_tail', lambda *args, denominator, **kwargs: {
        **fit(*args, denominator=denominator, **kwargs), 'bound': 1e-3*denominator, 'reasons': []})

    theta, phi = np.linspace(0, np.pi, 5), np.arange(4)*np.pi/2
    sim = rfx.Simulation(freq_max=20e9, domain=(.2,)*3, dx=4e-3, boundary='cpml', cpml_layers=8)
    sim.add_source((.1,)*3, 'ez', waveform=rfx.GaussianPulse(f0=12e9, bandwidth=.5), amplitude_kind='current')
    sim.add_ntff_box((.045,)*3, (.155,)*3, np.array([14e9]),
                     witness=rfx.NTFFWitness((0,), tuple((t, p) for t in theta for p in phi)))
    result = sim.run(n_steps=1500, compute_s_params=False, skip_preflight=True)
    judged = rfx.compute_far_field(result.ntff_data, result.ntff_box, result.grid, theta, phi).witness['bins'][0]
    status = np.array([entry['status'] for entry in judged['E']]).reshape(5, 4)
    assert np.all(status[1:-1] == 'witnessed') and np.all(status[[0, -1]] == 'cannot judge')
    assert judged['power']['status'] == judged['directivity']['status'] == 'witnessed'
