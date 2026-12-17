"""Two-stage refusal before allocation, with independent byte estimates.
Two FIR q=10 passes over the first witness window's 20,000 original samples leave ceil(ceil(20000/10)-20)/10 - 20 = 178 samples in one channel."""



import json
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import Mock

import numpy as np
import pytest

import rfx.measurement.ringdown_tail as ringdown_tail
from rfx import ringdown as rd
from rfx.sparams._tail_witness import tail_share_witness


def record(n=40000):
    return np.exp((-1 + 2j*np.pi*.4) * (np.arange(n) * .0001))


def witness(y):
    return tail_share_witness([('mode', y)], .0001, 0, [.4], freq_max=.5)


def detail(value):
    """Preserve every float bit and array byte in the complete witness detail."""
    if hasattr(value, '_asdict'):
        return detail(value._asdict())
    if isinstance(value, dict):
        return {key: detail(item) for key, item in value.items()}
    if isinstance(value, np.ndarray):
        return [value.dtype.str, list(value.shape), value.tobytes().hex()]
    if isinstance(value, (float, np.floating)):
        return float(value).hex()
    return value


STAGE1 = 1.87 * 16 * (3*120*58 + 120*58 + 2*58*58 + 4*58**2)
STAGE2 = 1.71 * 16 * 5 * (20000 * 3 + 3**2)
FACTOR1_STAGE1 = 1.87 * 16 * (3*41*19 + 41*19 + 2*19*19 + 4*19**2)
FACTOR1_STAGE2 = 1.71 * 16 * 5 * (60*20 + 20**2)
FACTOR1_BOUND = (FACTOR1_STAGE1 + FACTOR1_STAGE2)/2


def stage2_record(n_win=60):
    """Half-shift roots fill the unchanged factor-1 pencil capacity."""
    k = int(.33*n_win)
    return np.sum(np.exp(2j*np.pi*(np.arange(k)+.5)[None, :]
                         * np.arange(2*n_win)[:, None]/k), axis=1)


def test_witness_refuses_its_record_copies_before_allocation(monkeypatch):
    """Five complex128 copies of 40,000 samples x 1 channel exceed a 1-byte bound before any pencil."""
    pencil = Mock(wraps=rd._pencil)
    fit = Mock(wraps=rd._fit_residues)
    monkeypatch.setattr(rd, '_pencil', pencil)
    monkeypatch.setattr(rd, '_fit_residues', fit)
    monkeypatch.setattr(rd, 'IDENTIFY_MEMORY_BOUND_BYTES', 1)
    result = witness(record())
    pencil.assert_not_called()
    fit.assert_not_called()
    assert result.status == 'undetermined'
    assert '0.00 GiB (3200000 bytes) at stage 0 (record copies, samples=40000, C=1)' in result.reason
    assert 'raise rfx.ringdown.IDENTIFY_MEMORY_BOUND_BYTES' in result.reason


@pytest.mark.parametrize('stage,bound,needed', [
    (2, FACTOR1_BOUND, FACTOR1_STAGE2),
], ids=['stage2'])
def test_witness_refuses_before_stage_allocation(monkeypatch, stage, bound, needed):
    """Stage1 uses Nd178/C1/L58/M120/k58; factor1 stage2 uses Nd60/C1/L19/M41/r19."""
    assert STAGE1 < (STAGE1 + STAGE2)/2 < STAGE2
    pencil = Mock(wraps=rd._pencil)
    fit = Mock(wraps=rd._fit_residues)
    monkeypatch.setattr(rd, '_pencil', pencil)
    monkeypatch.setattr(rd, '_fit_residues', fit)
    monkeypatch.setattr(rd, 'IDENTIFY_MEMORY_BOUND_BYTES', bound)
    result = (witness(record()) if stage == 1 else
              tail_share_witness([('mode', stage2_record())], 1., 0, [.4], freq_max=.5))
    fit.assert_not_called()
    assert pencil.call_count == stage - 1
    assert result.status == 'undetermined'
    assert f'{needed / 2**30:.2f} GiB at stage {stage}' in result.reason
    assert f'above the {bound / 2**30:.2f} GiB bound' in result.reason
    assert ('n_win=20000, Nd=178, C=1, L=58' if stage == 1 else
            'n_win=60, Nd=60, C=1, L=19') in result.reason
    assert ('k=58' if stage == 1 else 'rank=19') in result.reason
    assert 'shorten the identification window, identify on fewer channels' in result.reason
    assert 'raise rfx.ringdown.IDENTIFY_MEMORY_BOUND_BYTES' in result.reason


@pytest.mark.parametrize('stage,bound,needed', [
    (1, 1, STAGE1), (2, FACTOR1_BOUND, FACTOR1_STAGE2),
], ids=['stage1', 'stage2'])
def test_refusal_carries_dimensions(monkeypatch, stage, bound, needed):
    """Stage1 uses Nd178/C1/L58/M120/k58; factor1 stage2 uses Nd60/C1/L19/M41/r19."""
    monkeypatch.setattr(rd, 'IDENTIFY_MEMORY_BOUND_BYTES', bound)
    y = record() if stage == 1 else stage2_record()
    with pytest.raises(rd.IdentificationMemoryRefused) as caught:
        if stage == 1:
            rd.identify(y - y[20000:].mean(), .0001, 20000, 40000, freq_max=.5)
        else:
            rd.identify(y - y[60:].mean(), 1., 60, 120, freq_max=.5)
    exc = caught.value
    assert isinstance(exc, ValueError)
    assert (exc.stage, exc.needed_bytes, exc.bound_bytes) == (stage, needed, bound)
    assert (exc.n_win, exc.Nd, exc.C, exc.L, exc.M, exc.k, exc.r) == (
        (20000, 178, 1, 58, 120, 58, None) if stage == 1 else
        (60, 60, 1, 19, 41, 19, 19))


def test_default_verdict_is_bit_identical_with_check_disabled(monkeypatch):
    assert rd.IDENTIFY_MEMORY_BOUND_BYTES == 4 * 2**30
    y = record()
    bounded = detail(witness(y))
    monkeypatch.setattr(rd, 'IDENTIFY_MEMORY_BOUND_BYTES', 2**80)
    assert detail(witness(y)) == bounded


@pytest.mark.parametrize('stage', [1, 2], ids=['stage1', 'stage2'])
def test_refusing_rss_is_flat_in_fresh_processes(tmp_path, stage):
    """Stage 1 would allocate about 194/395/601 MiB, all below 1 GiB."""
    lengths = (2100, 3000, 3700) if stage == 1 else (120, 240, 360)
    if stage == 1:
        for n in lengths:
            L = int(.33 * n)
            M, k = n - L, L
            expected = 1.87 * 16 * (3*M*L + M*k + 2*k*L + 4*k*k)
            assert 180 * 2**20 < expected < 2**30
    worker = r"""
import json, resource, sys
from pathlib import Path
from tests.contracts.test_identification_memory_bound import rd, record, witness, np, stage2_record, tail_share_witness
n, stage = int(sys.argv[1]), int(sys.argv[3])
if stage == 1:
    y = np.exp((-.001 + 2j*np.pi*.1) * np.arange(n))
    rd.IDENTIFY_MEMORY_BOUND_BYTES = 64 * 2**20
else:
    n_win = n // 2
    y = stage2_record(n_win)
    nd = n_win
    L = int(.33 * nd)
    M, k = nd - L, L
    pencil = 1.87 * 16 * (3*M*L + M*k + 2*k*L + 4*k*k)
    residue = 1.71 * 16 * 5 * (n_win*(k+1) + (k+1)**2)
    assert pencil < residue
    rd.IDENTIFY_MEMORY_BOUND_BYTES = (pencil + residue)/2
before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
reason = ''
if stage == 1:
    try:
        rd.identify(y, 1., 0, n, freq_max=.4)
    except rd.IdentificationMemoryRefused as exc:
        reason = str(exc)
else:
    result = tail_share_witness([('mode', y)], 1., 0, [.4], freq_max=.5)
    reason = result.reason if result.status == 'undetermined' else ''
after = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
increment = (after - before) * (1 if sys.platform == 'darwin' else 1024)
Path(sys.argv[2]).write_text(json.dumps({'stage': stage, 'n': n, 'increment_bytes': increment, 'reason': reason}))
"""
    measurements = []
    for n in lengths:
        path = tmp_path / f'rss-{n}.json'
        subprocess.run([sys.executable, '-c', worker, str(n), str(path), str(stage)],
                       env={**os.environ, 'JAX_PLATFORMS': 'cpu'},
                       check=True, capture_output=True, timeout=240)
        measurements.append(json.loads(path.read_text()))
    increments = [row['increment_bytes'] for row in measurements]
    assert max(increments) - min(increments) <= 10 * 2**20, increments
    assert max(increments) <= 10 * 2**20, increments
    assert all(f'stage {stage}' in row['reason'] for row in measurements)


def test_completion_refuses_with_identical_message(monkeypatch):
    y = record()
    monkeypatch.setattr(rd, 'IDENTIFY_MEMORY_BOUND_BYTES', 1)
    with pytest.raises(rd.IdentificationMemoryRefused) as direct:
        rd.identify(y, .0001, 20000, 40000, freq_max=.5)
    with pytest.raises(rd.IdentificationMemoryRefused) as completion:
        rd._judge_record(y, .0001, [.4], 40000, 20000, rd.RingdownSpec(),
                         ref_hz=.5, observable=lambda value: value)
    assert str(completion.value) == str(direct.value)
    with pytest.raises(rd.IdentificationMemoryRefused) as two_window:
        rd.two_window_witness(y, .0001, [.4], 40000, 20000, freq_max=.5)
    assert str(two_window.value) == str(direct.value)


def test_run_completion_does_not_swallow_refusal(monkeypatch):
    from tests.unit.sparams.test_ringdown_run import _box, _run

    monkeypatch.setattr(rd, 'IDENTIFY_MEMORY_BOUND_BYTES', 1)
    with pytest.raises(rd.IdentificationMemoryRefused) as caught:
        _run(_box('uniform'), 600, ringdown=rd.RingdownSpec())
    exc = caught.value
    assert exc.stage == 1
    assert str(exc).startswith('identification would need ')
    assert str(exc).endswith('raise rfx.ringdown.IDENTIFY_MEMORY_BOUND_BYTES')


def test_forward_callback_does_not_swallow_refusal(monkeypatch):
    import jax
    import jax.numpy as jnp
    from rfx.ringdown import _jax as rj

    monkeypatch.setattr(rd, 'IDENTIFY_MEMORY_BOUND_BYTES', 1)
    y = record(200).real
    with pytest.raises(rd.IdentificationMemoryRefused) as direct:
        rd.identify(y, .0001, 0, len(y), freq_max=.5)

    def identify_window(window):
        return rd.identify(window, .0001, 0, len(window), freq_max=.5).s

    with pytest.raises(Exception) as caught:
        jax.block_until_ready(rj.host_poles(identify_window, jnp.asarray(y), 8, .0001, [.4]))
    assert str(direct.value) in str(caught.value)


def test_we_refusal_preserves_synthetic_completion(monkeypatch):
    main_pencil = 1.87 * 16 * (3*104*51 + 104*51 + 2*51*51 + 4*51**2)
    main_fit = 1.71 * 16 * 5 * 1750
    long_pencil = 1.87 * 16 * (3*163*80 + 163*80 + 2*80*80 + 4*80**2)
    smallest_long_pencil = 1.87 * 16 * (3*106*52 + 106*52 + 2*52*52 + 4*52**2)
    bound = (main_pencil + smallest_long_pencil) / 2
    assert max(main_pencil, main_fit) < bound < long_pencil
    y, spec = record(3500), rd.RingdownSpec()
    w2 = rd.two_window_witness(y, .0001, [.4], 3500, 1750, freq_max=.5)
    assert w2.model.rank == 1
    expected = w2.spectra.tobytes()
    monkeypatch.setattr(rd, 'IDENTIFY_MEMORY_BOUND_BYTES', bound)
    completed = []
    original = rd.early_start_witness

    def capture(*args, **kwargs):
        completed.append(kwargs['spectra'].tobytes())
        return original(*args, **kwargs)

    monkeypatch.setattr(rd, 'early_start_witness', capture)
    judge = rd._judge_record(y, .0001, [.4], 3500, 1750, spec,
                             ref_hz=.5, observable=lambda value: value)
    assert np.isnan(judge['we']) and not judge['we_ok']
    assert completed == [expected]
    plan = object.__new__(rd.RingdownRun)
    plan.spec, plan.n_steps, plan.source_ratio_long = spec, 3500, 0.
    witnesses = plan._error_witnesses(y, .0001, [.4], .5, lambda value: value,
                                     ringdown_tail.plain_dft(y, .0001, [.4]), w2, {})
    we = witnesses[0]
    assert we.name == 'WE' and np.isnan(we.value) and not we.ok
    assert w2.spectra.tobytes() == expected
    for note in (judge['note'], we.note):
        assert f'{long_pencil / 2**30:.2f} GiB at stage 1' in note
        assert f'above the {bound / 2**30:.2f} GiB bound' in note


@pytest.mark.parametrize('entry', ['run', 'forward'])
def test_we_refusal_keeps_cavity_main_s(monkeypatch, entry):
    from tests.unit.sparams.test_ringdown_run import _box, FREQS
    from rfx.ringdown import _jax as rj

    main = 1.87 * 16 * (3*322*158*2 + 322*316 + 2*316*158*2 + 4*316**2)
    long = 1.87 * 16 * (3*490*240*2 + 490*480 + 2*480*240*2 + 4*480**2)
    bound = (main + long) / 2
    assert 1.71 * 16 * 5 * 600 * 396 < bound

    def call():
        sim = _box('uniform')
        kw = dict(n_steps=6000, skip_preflight=True, ringdown=rd.RingdownSpec())
        return (sim.run(compute_s_params=True, s_param_freqs=FREQS, **kw) if entry == 'run'
                else sim.forward(port_s11_freqs=FREQS, **kw)).ringdown

    reference = np.asarray(call().s_params)
    assert np.isfinite(reference).all()
    monkeypatch.setattr(rd, 'IDENTIFY_MEMORY_BOUND_BYTES', bound)
    result = call()
    assert np.asarray(result.s_params).tobytes() == reference.tobytes()
    if entry == 'forward':
        assert np.isnan(np.asarray(result.s_params_long)).all()
        assert np.array_equal(np.asarray(result._status), [rj.STATUS_OK, rj.STATUS_FAILED])
    we = next(w for w in result.report.witnesses if w.name == 'WE')
    assert np.isnan(we.value) and not we.ok
    assert f'{long / 2**30:.2f} GiB at stage 1' in we.note
    assert f'above the {bound / 2**30:.2f} GiB bound' in we.note


@pytest.mark.parametrize('entry', ['run', 'forward'])
def test_prerun_refuses_before_any_step_with_same_estimate(monkeypatch, entry):
    """With dt=1.9065748695310057e-12 and bin max 18 GHz overriding the spec's 1 GHz, q=7 gives Nd=ceil(2000/7)-20=266, L=87, M=179 and k=min(179,261)=179."""
    from importlib import import_module
    from tests.unit.sparams.test_ringdown_run import _box, FREQS, MM

    sim = _box('uniform')
    step = Mock(side_effect=AssertionError('runner took a step'))
    if entry == 'run':
        monkeypatch.setattr(import_module('rfx.runners.uniform'), 'run_uniform', step)
    else:
        monkeypatch.setattr(sim, '_forward_from_materials', step)
    spec = rd.RingdownSpec(freq_max=1e9, identification_probes=(((8*MM, 7*MM, 2*MM), 'ez'),))
    monkeypatch.setattr(rd, 'IDENTIFY_MEMORY_BOUND_BYTES', 1)
    kw = dict(n_steps=4000, skip_preflight=True, ringdown=spec)
    with pytest.raises(rd.IdentificationMemoryRefused) as before:
        if entry == 'run':
            sim.run(compute_s_params=True, s_param_freqs=FREQS, **kw)
        else:
            sim.forward(port_s11_freqs=FREQS, **kw)
    step.assert_not_called()
    with pytest.raises(rd.IdentificationMemoryRefused) as after:
        rd.identify(np.ones((4000, 3)), float(sim._build_grid().dt), 2000, 4000,
                    freq_max=18e9)
    needed = 1.87 * 16 * (3*179*87*3 + 179*179 + 2*179*87*3 + 4*179**2)
    for exc in (before.value, after.value):
        assert (exc.n_win, exc.Nd, exc.C, exc.L, exc.needed_bytes) == (2000, 266, 3, 87, needed)
    assert str(before.value) == str(after.value)


def test_stop_keeps_in_run_memory_checks(monkeypatch):
    from tests.unit.sparams.test_ringdown_run import _box

    sim = _box('uniform')
    check = Mock(side_effect=AssertionError('fixed-run precheck reached'))
    monkeypatch.setattr(rd, '_check_run_identification_memory', check)
    monkeypatch.setattr(rd, 'IDENTIFY_MEMORY_BOUND_BYTES', 1)
    plan = rd.RingdownStop(sim, rd.RingdownSpec(), lane='uniform', n_max=4000, grid=sim._build_grid())
    step = Mock(side_effect=RuntimeError('in-run sentinel'))
    with pytest.raises(RuntimeError, match='in-run sentinel'):
        plan.run(step)
    step.assert_called_once()
    check.assert_not_called()


@pytest.mark.parametrize('stage,bound', [(1, 1), (2, FACTOR1_BOUND)])
def test_refusal_pickle_round_trip(monkeypatch, stage, bound):
    import pickle

    monkeypatch.setattr(rd, 'IDENTIFY_MEMORY_BOUND_BYTES', bound)
    y = record() if stage == 1 else stage2_record()
    with pytest.raises(rd.IdentificationMemoryRefused) as caught:
        if stage == 1:
            rd.identify(y-y[20000:].mean(), .0001, 20000, 40000, freq_max=.5)
        else:
            rd.identify(y-y[60:].mean(), 1., 60, 120, freq_max=.5)
    exc = pickle.loads(pickle.dumps(caught.value))
    assert type(exc) is rd.IdentificationMemoryRefused
    assert type(exc).__module__ == 'rfx.ringdown'
    assert exc.__dict__ == caught.value.__dict__ and str(exc) == str(caught.value)
    prefix = 'joint-pole-capacity: ' if stage == 2 else ''
    assert exc.stage == stage and str(exc).startswith(prefix + 'identification would need ')
    if stage == 2:
        assert (exc.n_win, exc.Nd, exc.C, exc.L, exc.M, exc.k, exc.r) == (60, 60, 1, 19, 41, 19, 19)
        assert (exc.needed_bytes, exc.bound_bytes) == (FACTOR1_STAGE2, FACTOR1_BOUND)


@pytest.mark.parametrize('bound', [None, '4 GiB', 'inf', 0, -1, -np.inf, np.nan,
                                  True, False, 1+0j, np.complex128(1), [], np.array([1])])
def test_invalid_bound_is_an_undetermined_value_error(monkeypatch, bound):
    monkeypatch.setattr(rd, 'IDENTIFY_MEMORY_BOUND_BYTES', bound)
    pencil = Mock(side_effect=AssertionError('pencil allocated'))
    monkeypatch.setattr(rd, '_pencil', pencil)
    result = witness(record())
    assert result.status == 'undetermined'
    assert 'rfx.ringdown.IDENTIFY_MEMORY_BOUND_BYTES must be a positive finite number or math.inf' in result.reason
    with pytest.raises(ValueError, match='rfx.ringdown.IDENTIFY_MEMORY_BOUND_BYTES'):
        rd.identify(record(), .0001, 20000, 40000, freq_max=.5)
    pencil.assert_not_called()


@pytest.mark.parametrize('entry', ['run', 'forward'])
def test_invalid_bound_is_rejected_before_runner(monkeypatch, entry):
    from tests.unit.sparams.test_ringdown_run import _box

    sim = _box('uniform')
    cls = rd.RingdownRun if entry == 'run' else rd.RingdownForward
    plan = cls(sim, rd.RingdownSpec(), lane='uniform', n_steps=1200, grid=sim._build_grid())
    monkeypatch.setattr(rd, 'IDENTIFY_MEMORY_BOUND_BYTES', 'bad')
    step = Mock(side_effect=AssertionError('runner took a step'))
    with pytest.raises(ValueError, match='rfx.ringdown.IDENTIFY_MEMORY_BOUND_BYTES'):
        plan.run(step)
    step.assert_not_called()


@pytest.mark.parametrize('bound', [4 * 2**30, float(4 * 2**30), np.float64(4 * 2**30), np.inf])
def test_valid_bound_keeps_verdict(monkeypatch, bound):
    baseline = detail(witness(record()))
    monkeypatch.setattr(rd, 'IDENTIFY_MEMORY_BOUND_BYTES', bound)
    assert detail(witness(record())) == baseline


def test_run_settling_warning_retains_memory_remedies(monkeypatch):
    from tests.unit.sparams.test_ringdown_run import _box, FREQS

    monkeypatch.setattr(rd, 'IDENTIFY_MEMORY_BOUND_BYTES', 1)
    with pytest.warns(UserWarning) as caught:
        result = _box('uniform').run(n_steps=600, compute_s_params=True,
                                     s_param_freqs=FREQS, skip_preflight=True)
    assert result.settling_witness['status'] == 'undetermined'
    messages = [str(w.message) for w in caught if 'ring-down settling witness cannot judge (identification refused by the memory bound)' in str(w.message)]
    assert len(messages) == 1
    message = messages[0]
    assert 'truncation is suspect' not in message
    for row in result.settling_witness['runs']:
        if 'S-parameters' in row.get('reads', ()) and row['status'] != 'pass':
            assert row['reason'] in message
    assert 'bytes) at stage 0 (record copies' in message and 'GiB bound' in message
    assert 'record fewer steps or channels, or raise rfx.ringdown.IDENTIFY_MEMORY_BOUND_BYTES' in message
    assert 'increase n_steps' not in message.lower()
