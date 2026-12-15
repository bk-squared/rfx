"""B2: independent one-device oracle, named records, and determined witnesses.

S error is max_ij |S_multi-S_one| per bin, absolute and divided by
max_ij |S_one| in that bin. Each trace error is max |multi-one| divided
by that trace's own one-device peak over all steps/cells. Witness shares
are compared per bin against the one-device error_per_bin, without scaling.
Both sides use identical scenes, FREQS, lengths and public default options.
"""
import json
import time

import jax
import numpy as np
import pytest

from rfx import Simulation
from tests._multi_device_scene import host_devices
from tests.unit.runners._msl_multidevice_scene import FREQS, build_scene, report_realized, _json


CASES = [pytest.param(scene, lane, n, length,
                     id=f'{scene}-{lane}-n{n}-{length}',
                     marks=[] if n == 2 and length == 1050 else [pytest.mark.slow])
         for scene, lane, n in [('T1A', 'uniform', 2), ('Y1A', 'uniform', 2),
                                ('T1A', 'graded', 2), ('T1A', 'uniform', 3),
                                ('Y1A', 'uniform', 3)]
         for length in (1050, 1400, 2100)
         if (scene, lane, n, length) != ('Y1A', 'uniform', 3, 1400)]


def assert_owners(scene, n):
    row = report_realized(scene, n)
    assert not row['ownership_flags'], row
    if scene.name.startswith('T1A'):
        assert row['grid_shape'][0] == 79
        assert row['seams'] == ([40] if n == 2 else [27, 54])
        assert [p['feed']['x_indices'] for p in row['ports']] == [[18], [58]]
        assert [p['feed']['x_owners'] for p in row['ports']] == [[0], [n - 1]]
        if n == 2:
            assert [[q['prop_index'] for q in p['ladder']] for p in row['ports']] == [
                [30, 33, 36, 39, 42], [42, 39, 36, 33, 30]]
            assert [[q['x_owners'][0] for q in p['ladder']] for p in row['ports']] == [
                [0, 0, 0, 0, 1], [1, 0, 0, 0, 0]]
    elif scene.name == 'T1':
        assert [p['feed']['x_indices'] for p in row['ports']] == [[18], [58]]
        assert [p['feed']['x_owners'] for p in row['ports']] == [[0], [n - 1]]
    elif scene.name == 'Y1A':
        assert row['seams'] == ([29] if n == 2 else [19, 38])
        assert row['grid_shape'][0] == 57
        for port in row['ports']:
            assert port['feed']['x_indices'] == list(range(23, 33))
            assert port['feed']['counts_per_rank'] == ([24, 16] if n == 2 else [0, 40, 0])
    return row


def trace_error(actual, expected):
    actual, expected = np.asarray(actual), np.asarray(expected)
    assert actual.shape == expected.shape
    assert np.all(np.isfinite(actual)) and np.all(np.isfinite(expected))
    peak = float(np.max(np.abs(expected)))
    delta = float(np.max(np.abs(actual - expected)))
    return dict(peak=peak, delta=delta, relative=delta / peak if peak else (0. if delta == 0 else float('inf')))


def compare_s(actual, expected):
    a, b = np.asarray(actual.S), np.asarray(expected.S)
    assert np.array_equal(np.isnan(a), np.isnan(b)), 'B2-a NaN pattern'
    assert np.any(np.isfinite(b)), 'B2-a requires finite bins'
    absolute = np.nanmax(np.abs(a - b), axis=(0, 1))
    peak = np.nanmax(np.abs(b), axis=(0, 1))
    relative = np.divide(absolute, peak, out=np.zeros_like(absolute), where=peak != 0)
    row = dict(absolute=absolute, relative=relative, peak=peak, nan_pattern=np.isnan(b))
    print('B2-a ' + json.dumps(_json(row)), flush=True)
    assert np.all(absolute <= 9e-6), ('B2-a absolute', row)
    assert np.all(absolute <= 1e-4 * peak), ('B2-a relative', row)
    return row


def compare_records(actual, expected, actual_runs, expected_runs):
    rows = []
    for drive, (a, b) in enumerate(zip(actual_runs, expected_runs, strict=True)):
        assert a.dft_time_records.keys() == b.dft_time_records.keys()
        records = {name: trace_error(a.dft_time_records[name], value)
                   for name, value in b.dft_time_records.items()}
        assert np.asarray(a.time_series).shape == np.asarray(b.time_series).shape
        records.update({f'probe{i}': trace_error(a.time_series[:, i], b.time_series[:, i])
                        for i in range(b.time_series.shape[1])})
        wa, wb = actual.settling_witness[drive], expected.settling_witness[drive]
        delta = np.abs(np.asarray(wa['share_per_bin']) - np.asarray(wb['share_per_bin']))
        row = dict(drive=drive, records=records, status=[wa['status'], wb['status']],
                   share_delta=delta, error_per_bin=wb['error_per_bin'])
        print('B2-b ' + json.dumps(_json(row)), flush=True)
        assert wb['status'] in ('pass', 'fail'), ('B2-b cannot judge', row)
        assert all(r['relative'] <= 9e-6 for r in records.values()), ('B2-b records', row)
        assert wa['status'] == wb['status'], ('B2-b status', row)
        assert np.all(delta <= np.asarray(wb['error_per_bin'])), ('B2-b share', row)
        if all(r['delta'] == 0 for r in records.values()):
            assert _json(wa) == _json(wb), ('B2-b exact witness', row)
        rows.append(row)
    return rows


def parity(scene_name, lane, n, length, monkeypatch, mutate=None):
    started = time.monotonic()
    scene = build_scene(scene_name + ('_graded' if lane == 'graded' else ''), excite_all=True)
    if n in (2, 3):
        grid = scene.sim._build_realized_grid()
        domain = [.012 if scene_name == 'T1' else .0124, .008, .0032]
        required = 2.05 * 2 * np.linalg.norm(domain) * np.sqrt(2.2) / 299792458.0 / float(grid.dt)
        upper = 2 * int(np.ceil(required))
        minimum = next(steps for steps in range(upper - 2, upper + 2)
                       if steps - round(steps / 2) >= required)
        length = max(length, minimum)
    owners = assert_owners(scene, n)
    devices = host_devices(n)
    runs, calls = [], []
    original = Simulation.run

    def capture(sim, **kwargs):
        result = original(sim, **kwargs)
        runs.append(result)
        calls.append(kwargs.get('devices'))
        return result

    with monkeypatch.context() as patch:
        patch.setattr(Simulation, 'run', capture)
        expected = scene.sim.compute_msl_s_matrix(freqs=FREQS, n_steps=length)
        expected_runs = runs[:]
        runs.clear()
        if mutate is not None:
            mutate(patch)
        actual = scene.sim.compute_msl_s_matrix(freqs=FREQS, n_steps=length, devices=devices)
    assert len(calls) == 4, ('one scan per drive', calls)
    device_counts = sorted({len(plane.accumulator.sharding.device_set)
                            for result in runs for plane in result.dft_planes.values()})
    assert calls == [None, None, devices, devices], (
        'M4 devices reaches variant.run', calls, 'accumulator device counts', device_counts, 'required', n)
    for result in runs:
        for plane in result.dft_planes.values():
            assert len(plane.accumulator.sharding.device_set) == n, 'M4 accumulator device count'
    s = compare_s(actual, expected)
    records = compare_records(actual, expected, runs, expected_runs)
    row = dict(scene=scene_name, lane=lane, n=n, length=length, owners=owners,
               s=s, drives=records, duration_seconds=time.monotonic() - started)
    print('B2-case ' + json.dumps(_json(row)), flush=True)


@pytest.mark.parametrize('scene,lane,n,length', CASES)
def test_msl_s_matrix(scene, lane, n, length, monkeypatch):
    parity(scene, lane, n, length, monkeypatch)


@pytest.mark.parametrize('graded', [False, True])
@pytest.mark.parametrize('name', ['eps_override', 'checkpoint_every', 'checkpoint_segments'])
def test_msl_devices_refuses_forward_options(graded, name):
    scene = build_scene('T1A_graded' if graded else 'T1A', excite_all=True)
    with pytest.raises(NotImplementedError, match=name + '.*devices.*(forward|gradient)') as error:
        scene.sim.compute_msl_s_matrix(devices=host_devices(2), **{name: 1})
    if name == 'eps_override':
        assert 'a gradient through compute_msl_s_matrix with devices has no parity bar' in str(error.value)


@pytest.mark.slow
@pytest.mark.parametrize('mutation,scene', [('M3', 'T1A'), ('M4', 'T1A'),
                                           ('M9', 'T1A'), ('M9', 'T1'),
                                           ('M10', 'T1A'), ('M10', 'T1')])
def test_mutation_bars(mutation, scene, monkeypatch):
    from dataclasses import replace
    from rfx.runners import _distributed_records as records
    from rfx.sparams import msl, _msl_stages

    def mutate(patch):
        if mutation == 'M3':
            original = records.join_owned
            def drop(buffer, owners, *args, **kwargs):
                if kwargs['kind'] == 'time_planes':
                    owners = [owners[0], []]
                return original(buffer, owners, *args, **kwargs)
            patch.setattr(records, 'join_owned', drop)
        elif mutation in ('M4', 'M10'):
            original = Simulation.run
            def changed(sim, **kwargs):
                if mutation == 'M4':
                    kwargs.pop('devices', None)
                else:
                    entries = sim._msl_ports
                    sim._msl_ports = [replace(e, excite=entries[1-i].excite,
                                             waveform=entries[1-i].waveform)
                                      for i, e in enumerate(entries)]
                return original(sim, **kwargs)
            patch.setattr(Simulation, 'run', changed)
        else:
            solve = msl.msl_solve_s_from_waves
            shift = _msl_stages._shift_msl_reference_planes
            patch.setattr(msl, 'msl_solve_s_from_waves',
                          lambda a, b: solve([row[::-1] for row in a], [row[::-1] for row in b]))
            def relabel(*args):
                args = list(args)
                for index in (3, 4, 8, 9, 10, 12):
                    if args[index] is not None:
                        args[index] = args[index][::-1]
                return shift(*args)
            patch.setattr(_msl_stages, '_shift_msl_reference_planes', relabel)

    if mutation == 'M9' and scene == 'T1':
        original = compare_records
        with monkeypatch.context() as patch:
            patch.setattr(__import__(__name__, fromlist=['compare_records']), 'compare_records',
                          lambda *args: [])
            parity(scene, 'uniform', 2, 1050, patch, mutate)
        assert compare_records is original
        print('mutation M9 T1 GREEN B2-a', flush=True)
    else:
        expected = {'M3': 'B2-b records', 'M4': 'M4 devices',
                    'M9': 'B2-a', 'M10': 'B2-b records'}[mutation]
        with pytest.raises(AssertionError, match=expected) as error:
            parity(scene, 'uniform', 2, 1050, monkeypatch, mutate)
        print(f'mutation {mutation} {scene} RED {error.value}', flush=True)
