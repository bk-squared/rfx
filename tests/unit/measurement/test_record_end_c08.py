"""One host record-end judgement across the four admitted synthetic scenes.

The waveguide uses its own NaN withholding decision. Coax arrival, field-output
coverage, cap reporting, host ring-down status, optimization and gradient
record checks retain their separate public contracts on the same scene records.
"""

from __future__ import annotations

import copy
import re
import sys
import warnings
from dataclasses import dataclass, field

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx import Box, Simulation
from rfx.api._gradient_witness import gradient_record_length_witness
from rfx.errors import AccuracyWarning
from rfx.optimize import DesignRegion, optimize
from rfx.ringdown import RingdownSpec
from rfx.sparams._record_selection import forward_settling_witness
from tests.contracts.test_msl_one_reference_plane import (
    _FREQS as MSL_FREQS, _PERIODS as MSL_PERIODS, _thru as _msl_scene,
)
from tests.unit.measurement.test_record_end_predeclared import (
    DECAY_THRESHOLD, _capture, _t_scene,
)
from tests.unit.runners.test_vector_pad_paths import _coax_scene
from tests.unit.sparams.test_ringdown_run import FREQS as R_FREQS, _box

W_STEPS = 32832
NTFF_OUTPUT = 'NTFF far fields'
ARRIVAL_REASON = 'cannot judge: the wave has not reached '
R_RESONANCE_HZ = 12.4e9
R_BIN = int(np.argmin(np.abs(R_FREQS - R_RESONANCE_HZ)))
GRAD_TOL = 1e-2
R_REGION = DesignRegion((.002, .002, .001), (.002, .002, .002), (1., 4.))


@dataclass
class _Observed:
    result: object
    warnings: tuple


def _observe(call):
    """Capture warnings from one public user-facing operation."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        result = call()
    return _Observed(result, tuple(caught))


def _record_end(result):
    """Require the proposed public value and its builder after running main."""
    import rfx.measurement.record_end as module

    assert hasattr(result, 'record_end'), f'missing API: {type(result).__name__}.record_end'
    assert hasattr(module, 'RecordEnd'), 'missing API: RecordEnd'
    assert callable(getattr(module, 'judge_record_end', None)), 'missing API: judge_record_end'
    judgement = result.record_end
    assert isinstance(judgement, module.RecordEnd)
    return judgement


def _prefixed(observed, reader=None):
    """Only AccuracyWarnings scoped to the proposed record-end reader."""
    prefix = 'rfx record end [' if reader is None else f'rfx record end [{reader}]: '
    return [str(w.message) for w in observed.warnings
            if issubclass(w.category, AccuracyWarning) and str(w.message).startswith(prefix)]


def _w_scene(with_probe=False):
    """The empty WR-90 reproduction, with the optional source-plane Ez record."""
    sim = Simulation(freq_max=15e9, domain=(.100, .02286, .01016), dx=.000508,
                     boundary={'x': 'cpml', 'y': 'pec', 'z': 'pec'}, cpml_layers=8)
    sim.add_waveguide_port(.010, direction='+x', mode=(1, 0), mode_type='TE',
                          f0=10e9, bandwidth=.5, amplitude=1., n_freqs=50,
                          probe_offset=10, ref_offset=3, name='port1')
    if with_probe:
        grid = sim._build_grid(extra_waveguide_axes='x')
        index = grid.position_to_index((.010, .02286 / 2, .01016 / 2))
        sim.add_probe(tuple(float(grid.node_of(a, i)) for a, i in zip('xyz', index)), 'ez')
    return sim


def _outside_t_scene():
    """Add the +x-axis Ez probe midway from the NTFF face to the CPML entrance."""
    sim = _t_scene()
    grid = sim._build_grid()
    cpml_entrance = float(grid.node_of('x', grid.nx - grid.pad_x_hi - 1))
    midpoint = (float(sim._ntff[1][0]) + cpml_entrance) / 2
    sim.add_probe((midpoint, .030, .030), 'ez')
    return sim


@dataclass
class _Scenes:
    models: dict
    t_drive_end: int
    runs: dict = field(default_factory=dict)

    def read(self, family, variant, n_steps, *, entry='run', **request):
        """Run each equal request once; keep its result and original warnings."""
        key = (family, variant, n_steps, entry, tuple((k, repr(v)) for k, v in sorted(request.items())))
        if key not in self.runs:
            sim = copy.deepcopy(self.models[family][variant])
            self.runs[key] = _observe(lambda: getattr(sim, entry)(
                n_steps=n_steps, skip_preflight=True, **request))
        return self.runs[key]


@pytest.fixture(scope='module')
def scenes():
    """Four admitted scene families, sharing records across their reader rows."""
    t = _t_scene()
    internal = copy.deepcopy(t)
    internal._internal_probe_indices = (0,)
    with pytest.MonkeyPatch.context() as patch:
        call = _capture(patch, copy.deepcopy(t), until_decay=DECAY_THRESHOLD,
                        decay_max_steps=10000)
    drive_end = call.kwargs['n_end']
    assert drive_end is not None
    models = {
        'W': {'W1': _w_scene(), 'W2': _w_scene(True)},
        'C': {'plain': _coax_scene()},
        'T': {'face': t, 'outside': _outside_t_scene(), 'internal': internal},
        'R': {'plain': _box('uniform')},
    }
    yield _Scenes(models, int(drive_end))
    jax.clear_caches()


@pytest.mark.slow
def test_r228_waveguide_delivered_bins(scenes):
    """The warning headline and judged set exclude every withheld S bin."""
    observed = scenes.read('W', 'W1', W_STEPS)
    result = observed.result
    port = result.waveguide_sparams['port1']
    withheld = np.isnan(np.asarray(port.s11))
    freqs = np.asarray(port.freqs)
    headlines = [re.search(r'worst bin ([0-9.eE+\-]+) Hz', str(w.message))
                 for w in observed.warnings if issubclass(w.category, AccuracyWarning)]
    worst = [float(m.group(1)) for m in headlines if m]
    print(f'r228 withheld={np.flatnonzero(withheld).tolist()} warning_worst_hz={worst}', file=sys.stderr)
    assert worst, [str(w.message) for w in observed.warnings]
    assert all(not withheld[int(np.argmin(np.abs(freqs - f)))] for f in worst), worst
    judgement = _record_end(result)
    verdict = judgement.verdict['S[0,0]']
    np.testing.assert_array_equal(verdict.freqs, freqs)
    np.testing.assert_array_equal(verdict.delivered, ~withheld)
    assert all(reason == 'not delivered' for reason, missing in zip(verdict.reasons, withheld) if missing)
    assert not np.any(np.asarray(verdict.judged)[withheld])
    shares = np.asarray(result.settling_witness['share_per_bin'])
    assert shares.shape == np.asarray(verdict.judged).shape
    reasons = [r for value in judgement.verdict.values()
               for r, delivered in zip(value.reasons, value.delivered) if delivered]
    expected = ('fail' if 'fail' in reasons else 'cannot judge'
                if not reasons or any(r.startswith('cannot judge') for r in reasons) else 'pass')
    assert judgement.status == expected, (judgement.status, reasons)


@pytest.mark.slow
def test_r126_waveguide_source_plane(scenes):
    """The field probe on the realized waveguide drive plane is source-dominated."""
    observed = scenes.read('W', 'W2', W_STEPS)
    judgement = _record_end(observed.result)
    assert 'probe0(ez)' in judgement.source_dominated, judgement.source_dominated


@pytest.mark.slow
@pytest.mark.parametrize('variant', ['face', 'outside'])
def test_r126_tfsf_source_region(scenes, variant):
    """An independent outside probe excludes the E-correction-layer record."""
    observed = scenes.read('T', variant, 4 * scenes.t_drive_end)
    judgement = _record_end(observed.result)
    assert 'probe0(ez)' in judgement.source_dominated, judgement.source_dominated
    if variant == 'outside':
        assert 'probe1(ez)' not in judgement.source_dominated
        scored = set(observed.result.settling_witness['per_record_db'])
        assert scored == {'probe1(ez)'}, scored


@pytest.mark.parametrize('n_steps', [60, 300])
def test_r124_r008_coax_arrival(scenes, n_steps):
    """The coax builder refuses unarrived records only on the short arm."""
    observed = scenes.read('C', 'plain', n_steps, compute_s_params=True)
    judgement = _record_end(observed.result)
    reasons = judgement.verdict['S[0,0]'].reasons
    assert reasons
    if n_steps == 60:
        assert all(reason.startswith(ARRIVAL_REASON) for reason in reasons), reasons
    else:
        assert not any(reason.startswith(ARRIVAL_REASON) for reason in reasons), reasons


@pytest.mark.slow
@pytest.mark.parametrize('variant', ['face', 'internal'])
def test_r127_ntff_unrecorded_output(scenes, variant):
    """NTFF needs an independent time record even on the internal-probe branch."""
    observed = scenes.read('T', variant, 4 * scenes.t_drive_end)
    scoped = _prefixed(observed, NTFF_OUTPUT)
    accuracy = [str(w.message) for w in observed.warnings if issubclass(w.category, AccuracyWarning)]
    print(f'r127 NTFF variant={variant} scoped_count={len(scoped)} AccuracyWarning_count={len(accuracy)}', file=sys.stderr)
    if variant == 'internal' and not hasattr(observed.result, 'record_end'):
        assert scenes.models['T'][variant]._internal_probe_indices == (0,)
        assert len(accuracy) == 0, accuracy
    assert len(scoped) == 1, scoped
    judgement = _record_end(observed.result)
    verdict = judgement.verdict['ntff']
    reason = f'cannot judge: no time-domain record of {NTFF_OUTPUT} outside the drive region'
    assert verdict.status == 'cannot judge', verdict.status
    assert all(r == reason for r in verdict.reasons), verdict.reasons
    assert scoped[0].startswith(f'rfx record end [{NTFF_OUTPUT}]: {reason}')


@pytest.mark.slow
def test_r127_rcs_unrecorded_output(scenes):
    """The standalone RCS call judges its own output and warns once."""
    from rfx.measurement.rcs import compute_rcs

    sim = scenes.models['T']['face']
    grid = sim._build_grid()
    materials = sim._assemble_materials(grid)[0]
    observed = _observe(lambda: compute_rcs(
        grid, materials, 4 * scenes.t_drive_end, f0=sim._freq_max / 2,
        bandwidth=sim._tfsf.bandwidth, cpml_layers=8, tfsf_margin=sim._tfsf.margin,
        ntff_offset=2, subtract_incident_reference=True, freqs=np.array([5e9]),
        theta_obs=np.array([np.pi / 2]), phi_obs=np.array([np.pi])))
    scoped = _prefixed(observed, 'RCS')
    print(f'r127 RCS legacy_status={observed.result.settling_witness["status"]!r} scoped_count={len(scoped)}', file=sys.stderr)
    assert len(scoped) == 1, scoped
    judgement = _record_end(observed.result)
    verdict = judgement.verdict['rcs']
    reason = 'cannot judge: no time-domain record of RCS outside the drive region'
    assert verdict.status == 'cannot judge', verdict.status
    assert all(r == reason for r in verdict.reasons), verdict.reasons
    assert observed.result.settling_witness['status'] == judgement.status
    assert scoped[0].startswith(f'rfx record end [RCS]: {reason}')
    assert 'NTFF box' in scoped[0] and 'probe' in scoped[0]


@pytest.mark.slow
def test_r139_decay_cap_reports_judgement(scenes):
    """The predeclared fallback cap emits one warning containing its judged status."""
    cap = int(1.5 * scenes.t_drive_end)
    observed = _observe(lambda: copy.deepcopy(scenes.models['T']['face']).run(
        until_decay=DECAY_THRESHOLD, decay_max_steps=cap, skip_preflight=True))
    stop, = (d for d in observed.result.diagnostics if d.code == 'until_decay.stop')
    assert stop.values['criterion'] == 'cap', stop.values
    assert stop.values['stop_step'] == cap, stop.values
    scoped = _prefixed(observed, f'until_decay cap n={cap}')
    print(f'r139 drive_end={scenes.t_drive_end} cap={cap} criterion={stop.values["criterion"]} scoped_count={len(scoped)}', file=sys.stderr)
    assert len(scoped) == 1, scoped
    judgement = _record_end(observed.result)
    assert scoped[0].startswith(f'rfx record end [until_decay cap n={cap}]: {judgement.status}')


@pytest.mark.parametrize('entry', ['run', 'forward'])
@pytest.mark.parametrize('n_steps,expected', [(300, 'UNJUDGED'), (1500, 'OK')])
def test_r039_ringdown_host_status(scenes, entry, n_steps, expected):
    """Both public host results expose the report's two directions of judgement."""
    request = ({'compute_s_params': True, 's_param_freqs': R_FREQS}
               if entry == 'run' else {'port_s11_freqs': R_FREQS})
    observed = scenes.read('R', 'plain', n_steps, entry=entry,
                           ringdown=RingdownSpec(), **request)
    ringdown = observed.result.ringdown
    assert ringdown is not None and ringdown.report is not None
    ok = bool(ringdown.report.ok)
    legacy_status = getattr(ringdown, 'status', None)
    print(f'r039 entry={entry} n_steps={n_steps} report.ok={ok} status={np.asarray(legacy_status).tolist()}', file=sys.stderr)
    assert ok == (expected == 'OK'), ringdown.report
    assert hasattr(ringdown, 'judged_status'), f'missing API: {type(ringdown).__name__}.judged_status'
    assert ringdown.judged_status == expected
    assert not _prefixed(observed, 'ring-down')


def _r_design_inputs(sim):
    """The two cells immediately above the wire gap, with the fill loss retained."""
    grid = sim._build_grid()
    lo = grid.position_to_index(R_REGION.corner_lo)
    hi = grid.position_to_index(R_REGION.corner_hi)
    shape = tuple(b - a + 1 for a, b in zip(lo, hi))
    assert shape == (1, 1, 2), shape
    region = tuple(slice(a, b + 1) for a, b in zip(lo, hi))
    return grid, sim._assemble_materials(grid)[0].eps_r, region, lo


def _r_power(result):
    """Power reflection at the bin nearest the committed box's 12.4 GHz mode."""
    s11 = result.s_params[0, 0, R_BIN]
    return jnp.real(s11 * jnp.conj(s11))


def _designed_r(base, params):
    """Host declaration of the same two cell permittivities used by eps_override."""
    sim = copy.deepcopy(base)
    grid, _, _, lo = _r_design_inputs(sim)
    sigma = sim._materials['fill'].sigma
    for offset, eps in enumerate(np.asarray(params).reshape(-1)):
        index = (lo[0], lo[1], lo[2] + offset)
        corner = tuple(float(grid.node_of(a, i)) for a, i in zip('xyz', index))
        high = tuple(x + float(getattr(grid, 'd' + a, grid.dx)) for a, x in zip('xyz', corner))
        name = f'design_{offset}'
        sim.add_material(name, eps_r=float(eps), sigma=sigma)
        sim.add(Box(corner, high), material=name)
    return sim


def test_r041_optimize_returned_design(scenes):
    """A single step returns a judged two-cell design and its scoped warning."""
    sim = copy.deepcopy(scenes.models['R']['plain'])
    _r_design_inputs(sim)
    observed = _observe(lambda: optimize(
        sim, R_REGION, _r_power, n_iters=1, n_steps=300,
        port_s11_freqs=R_FREQS, verbose=False, skip_preflight=True, jit=False))
    result = observed.result
    assert result.eps_design.shape == (1, 1, 2), result.eps_design.shape
    print(f'r041 returned_fields={tuple(vars(result))} scoped_count={len(_prefixed(observed, "optimize returned design"))}', file=sys.stderr)
    judgement = _record_end(result)
    assert judgement.status != 'pass', judgement.status
    scoped = _prefixed(observed, 'optimize returned design')
    assert len(scoped) == 1, scoped
    assert scoped[0].startswith(f'rfx record end [optimize returned design]: {judgement.status}')


def test_r048_gradient_record_check(scenes):
    """The params-aware host checks report both lengths without changing gradient tol."""
    sim = copy.deepcopy(scenes.models['R']['plain'])
    _, eps0, region, _ = _r_design_inputs(sim)
    params = jnp.array([2.2, 2.2], dtype=jnp.float32)
    checks = {}
    checked_params = {}

    def objective(values, n_steps):
        eps = eps0.at[region].set(values.reshape((1, 1, 2)))
        result = sim.forward(eps_override=eps, n_steps=n_steps, checkpoint=True,
                             port_s11_freqs=R_FREQS, skip_preflight=True)
        return _r_power(result)

    def record_check(values, n_steps):
        checked_params[n_steps] = np.asarray(values).copy()
        result = _designed_r(sim, values).run(
            n_steps=n_steps, compute_s_params=True, s_param_freqs=R_FREQS,
            skip_preflight=True)
        checks[n_steps] = _record_end(result)
        return checks[n_steps]

    baseline = _observe(lambda: gradient_record_length_witness(
        objective, params, 300, tol=GRAD_TOL, factor=2.))
    print(f'r048 baseline_passed={baseline.result.passed} baseline_worst={baseline.result.worst}', file=sys.stderr)
    observed = _observe(lambda: gradient_record_length_witness(
        objective, params, 300, tol=GRAD_TOL, factor=2., record_check=record_check))
    report = observed.result
    assert set(checks) == {300, 600}, checks
    for n_steps in (300, 600):
        np.testing.assert_array_equal(checked_params[n_steps], np.asarray(params))
    assert report.record_end_status == {n: checks[n].status for n in (300, 600)}
    assert baseline.result.record_end_status == {}
    assert report.passed == baseline.result.passed
    for n_steps in (300, 600):
        scoped = _prefixed(observed, f'gradient witness n={n_steps}')
        status = checks[n_steps].status
        assert len(scoped) == int(status != 'pass'), scoped
        if scoped:
            assert scoped[0].startswith(f'rfx record end [gradient witness n={n_steps}]: {status}')


def _same_verdict(left, right):
    """Equal public per-bin judgements for equal run() and forward() requests."""
    assert left.status == right.status
    assert set(left.verdict) == set(right.verdict)
    for key in left.verdict:
        a, b = left.verdict[key], right.verdict[key]
        np.testing.assert_array_equal(a.freqs, b.freqs)
        np.testing.assert_array_equal(a.delivered, b.delivered)
        np.testing.assert_array_equal(a.judged, b.judged)
        assert a.reasons == b.reasons
        assert a.status == b.status


@pytest.mark.parametrize('family', ['C', pytest.param('W', marks=pytest.mark.slow)])
def test_run_forward_record_end_parity(scenes, family):
    """forward's existing witness carries the same RecordEnd as run's equal request."""
    variant, n_steps = ('plain', 300) if family == 'C' else ('W1', W_STEPS)
    run_request = {'compute_s_params': True} if family == 'C' else {}
    observed = scenes.read(family, variant, n_steps, **run_request)
    forward_request = ({'port_s11_freqs': np.asarray(observed.result.freqs)}
                       if family == 'C' else {})
    forward = scenes.read(family, variant, n_steps, entry='forward', **forward_request)
    _, witness = forward_settling_witness(forward.result)
    print(f'parity {family} forward_witness_keys={tuple(witness)} status={witness["status"]!r}', file=sys.stderr)
    assert 'record_end' in witness, 'missing API: forward_settling_witness witness[record_end]'
    run_end = _record_end(observed.result)
    forward_end = witness['record_end']
    assert isinstance(forward_end, type(run_end))
    assert witness['status'] == forward_end.status
    assert not hasattr(forward.result, 'record_end')
    _same_verdict(run_end, forward_end)


@pytest.mark.slow
def test_msl_driver_warns_once():
    """One user-facing two-port MSL call emits one aggregate record-end warning."""
    observed = _observe(lambda: _msl_scene().compute_msl_s_matrix(
        freqs=MSL_FREQS, num_periods=MSL_PERIODS))
    scoped = _prefixed(observed)
    print(f'MSL scoped_count={len(scoped)} settling_db={np.asarray(observed.result.settling_db).tolist()}', file=sys.stderr)
    assert len(scoped) == 1, scoped
    assert re.match(r'^rfx record end \[[^\]]+\]: (?:pass|fail|cannot judge: )', scoped[0]), scoped
