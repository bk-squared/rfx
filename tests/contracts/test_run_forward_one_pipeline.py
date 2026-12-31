"""run() and forward() are one pipeline: the C1–C5 contract.

The literal exceptions are progress toward zero at 2.0, not tolerances.
No solver helper supplies an expected value: the other fresh entry does.
"""
import inspect
import json
import os
import subprocess
import sys
import warnings
from fnmatch import fnmatchcase
from pathlib import Path

import pytest

import numpy as np

from tests.contracts.run_forward_census import (
    BUILDERS, SEAMS, FrozenArray, capture, compare, compare_l2, equal_request_pair, freeze,
    l2_differences, normalize_inputs, observables, run_l2, port_s_pair, port_drive_witness_leaves,
    build_p_msl_s, msl_noop_eps_override, invoke,
)

KNOWN_ROWS = ()

PORTED = tuple(d for d in BUILDERS if d.startswith('P-') or d == 'C-full-tensor')
KNOWN_DIRECTIONS = {}
EQUAL_S_REFUSAL_ROWS = tuple(('P-wire', path, 'a') for path in (
    'uniform', 'graded', 'multi-device-uniform', 'multi-device-graded'))

S_REQUEST_REFUSAL_ROWS = (
    ('soft', 'ValueError'),
    ('plane-soft', 'ValueError'),
    ('msl-only', 'ValueError'),
    ('msl', 'NotImplementedError'),
    ('floquet', 'NotImplementedError'),
)


@pytest.mark.parametrize('declaration,error_type', S_REQUEST_REFUSAL_ROWS)
def test_explicit_s_request_shared_refusal(monkeypatch, declaration, error_type):
    import jax
    from tests.contracts.run_forward_census import S_REQUEST_BUILDERS

    def forbidden(*args, **kwargs):
        pytest.fail('unsupported S request reached stepping')

    monkeypatch.setattr(jax.lax, 'scan', forbidden)
    monkeypatch.setattr(jax.lax, 'while_loop', forbidden)
    builder = S_REQUEST_BUILDERS[declaration]
    pair = {
        'run': run_l2(builder, 'run', 'uniform', n_steps=1,
                      entry_options={'compute_s_params': True}),
        'forward': run_l2(builder, 'forward', 'uniform', n_steps=1,
                          entry_options={'port_s11_freqs': np.array([10e9])}),
    }
    assert both_refused(declaration, 'uniform', pair), pair
    assert pair['run']['type'] == error_type
    run_text = pair['run']['message'].removeprefix('run(compute_s_params=True)')
    forward_text = pair['forward']['message'].removeprefix('forward(port_s11_freqs=...)')
    assert run_text == forward_text


def _s_request_device_pair(declaration, compute_s_params):
    import jax
    from contextlib import ExitStack
    from unittest.mock import patch
    from tests.contracts.run_forward_census import S_REQUEST_BUILDERS

    devices = jax.devices('cpu')[:2]
    assert len(devices) == 2

    def builder(path):
        if declaration != 'msl':
            return S_REQUEST_BUILDERS[declaration](path)
        from tests.unit.sparams.test_mixed_port_sparam import _base_sim, _add_msl
        sim, y_c = _base_sim()
        sim.add_port(position=(2e-3, y_c, 0.0), component='ez', impedance=50.0)
        _add_msl(sim, y_c)
        return sim

    def forbidden(*args, **kwargs):
        raise AssertionError('unsupported S request reached stepping')

    with ExitStack() as stack:
        if compute_s_params:
            stack.enter_context(patch.object(jax.lax, 'scan', forbidden))
            stack.enter_context(patch.object(jax.lax, 'while_loop', forbidden))
        pair = {
            name: run_l2(builder, 'run', 'uniform', n_steps=3,
                         entry_options={'compute_s_params': compute_s_params, **options})
            for name, options in (('single', {}), ('multi', {'devices': devices}))
        }
    for record in pair.values():
        if record['outcome'] == 'admitted':
            assert record.pop('result') is not None
    return pair


@pytest.mark.parametrize('declaration,compute_s_params,error_type', [
    ('soft', True, 'ValueError'), ('plane-soft', True, 'ValueError'),
    ('msl', True, 'NotImplementedError'), ('floquet', True, 'NotImplementedError'),
    ('soft-plane', True, 'ValueError'),
    ('plane-soft', False, None), ('soft-plane', False, None),
])
def test_multi_device_s_request_shared_refusal(declaration, compute_s_params, error_type, tmp_path):
    """Run admission agrees across device counts with and without an S request."""
    root = Path(__file__).resolve().parents[2]
    env = dict(os.environ, PYTHONPATH=str(root), JAX_PLATFORMS='cpu',
               PYTHONDONTWRITEBYTECODE='1', JAX_ENABLE_X64='false',
               XLA_FLAGS='--xla_force_host_platform_device_count=2')
    output = tmp_path / 'admission.json'
    script = (
        'import json, sys; from pathlib import Path; '
        'from tests.contracts.test_run_forward_one_pipeline import _s_request_device_pair; '
        'Path(sys.argv[2]).write_text(json.dumps('
        '_s_request_device_pair(sys.argv[1], json.loads(sys.argv[3]))))'
    )
    child = subprocess.run([sys.executable, '-c', script, declaration, str(output),
                            json.dumps(compute_s_params)],
                           cwd=root, env=env, capture_output=True, text=True, timeout=90)
    assert child.returncode == 0, child.stdout + child.stderr
    pair = json.loads(output.read_text())
    print(json.dumps({'declaration': declaration, 'compute_s_params': compute_s_params,
                      **pair}, sort_keys=True), file=sys.stderr)
    single, multi = pair['single'], pair['multi']
    if not compute_s_params:
        assert single['outcome'] == multi['outcome'] == 'admitted', pair
        return
    assert single['outcome'] == multi['outcome'] == 'raised', pair
    assert single['type'] == multi['type'] == error_type, pair
    assert raised_in_rfx(single) and raised_in_rfx(multi), pair
    assert same_raising_line(single, multi), pair
    assert single['message'] == multi['message'], pair


ASSEMBLY_ROWS = (
    ('B-cpml', 'multi-device-uniform'),
    ('P-lumped', 'multi-device-uniform'),
    ('P-lumped2', 'multi-device-uniform'),
    ('P-wire-driven', 'multi-device-uniform'),
    ('P-wire', 'multi-device-uniform'),
    ('P-coax', 'graded'),
    ('P-coax', 'uniform'),
    ('C-conformal', 'uniform'),
    ('P-conformal', 'uniform'),
    ('C-full-tensor', 'graded'),
    ('C-full-tensor', 'uniform'),
    ('O-cm', 'multi-device-graded'),
    ('O-dft', 'multi-device-graded'),
    ('O-flux', 'multi-device-graded'),
    ('O-ntff', 'multi-device-graded'),

    ('B-asym', 'graded'),
    ('B-asym', 'multi-device-graded'),
    ('B-asym', 'uniform'),
    ('B-closed', 'graded'),
    ('B-closed', 'multi-device-graded'),
    ('B-closed', 'uniform'),
    ('B-cpml', 'graded'),
    ('B-cpml', 'multi-device-graded'),
    ('B-cpml', 'uniform'),
    ('B-pecsides', 'graded'),
    ('B-pecsides', 'multi-device-graded'),
    ('B-pecsides', 'uniform'),
    ('B-periodic', 'graded'),
    ('B-periodic', 'uniform'),
    ('B-pmcone', 'graded'),
    ('B-pmcone', 'multi-device-graded'),
    ('B-pmcone', 'uniform'),
    ('B-pmcpair', 'graded'),
    ('B-pmcpair', 'multi-device-graded'),
    ('B-pmcpair', 'uniform'),
    ('C-film', 'graded'),
    ('C-film', 'multi-device-graded'),
    ('C-film', 'uniform'),
    ('C-pecbox', 'graded'),
    ('C-pecbox', 'multi-device-graded'),
    ('C-pecbox', 'uniform'),
    ('C-pinned', 'graded'),
    ('C-pinned', 'multi-device-graded'),
    ('C-pinned', 'uniform'),
    ('C-sheet', 'graded'),
    ('C-sheet', 'multi-device-graded'),
    ('C-sheet', 'uniform'),
    ('C-smooth', 'graded'),
    ('C-smooth', 'uniform'),
    ('C-wire', 'graded'),
    ('C-wire', 'multi-device-graded'),
    ('C-wire', 'uniform'),
    ('M-debye', 'graded'),
    ('M-debye', 'multi-device-graded'),
    ('M-debye', 'uniform'),
    ('M-diel', 'graded'),
    ('M-diel', 'multi-device-graded'),
    ('M-diel', 'uniform'),
    ('M-drude', 'graded'),
    ('M-drude', 'multi-device-graded'),
    ('M-drude', 'uniform'),
    ('M-lorentz', 'graded'),
    ('M-lorentz', 'multi-device-graded'),
    ('M-lorentz', 'uniform'),
    ('M-lossy', 'graded'),
    ('M-lossy', 'multi-device-graded'),
    ('M-lossy', 'uniform'),
    ('M-mu', 'graded'),
    ('M-mu', 'multi-device-graded'),
    ('M-mu', 'uniform'),
    ('O-cm', 'graded'),
    ('O-cm', 'uniform'),
    ('O-dft', 'graded'),
    ('O-dft', 'uniform'),
    ('O-flux', 'graded'),
    ('O-flux', 'uniform'),
    ('O-ntff', 'graded'),
    ('O-ntff', 'uniform'),
    ('O-vector', 'graded'),
    ('O-vector', 'multi-device-graded'),
    ('O-vector', 'uniform'),
    ('P-floquet', 'uniform'),
    ('P-lumped', 'graded'),
    ('P-lumped', 'uniform'),
    ('P-lumped2', 'graded'),
    ('P-lumped2', 'uniform'),
    ('P-msl', 'graded'),
    ('P-msl', 'uniform'),
    ('P-waveguide', 'graded'),
    ('P-waveguide', 'uniform'),
    ('P-waveguide2-one-driven', 'uniform'),
    ('P-waveguide2-one-driven', 'graded'),
    ('P-wire', 'graded'),
    ('P-wire', 'uniform'),
    ('P-wire-driven', 'graded'),
    ('P-wire-driven', 'uniform'),
    ('P-wire-radius-smooth', 'graded'),
    ('P-wire-radius-smooth', 'uniform'),
    ('PW-A', 'graded'),
    ('PW-A', 'uniform'),
    ('PW-B', 'uniform'),
    ('PW-closed', 'multi-device-uniform'),
    ('PW-closed', 'uniform'),
    ('PW-oblique', 'uniform'),
    ('R-rlc', 'graded'),
    ('R-rlc', 'multi-device-graded'),
    ('R-rlc', 'multi-device-uniform'),
    ('R-rlc', 'uniform'),
    ('S-field', 'graded'),
    ('S-field', 'multi-device-graded'),
    ('S-field', 'uniform'),
    ('S-polarized', 'graded'),
    ('S-polarized', 'multi-device-graded'),
    ('S-polarized', 'uniform'),
)

FIELD_ROWS = (
    ('P-coax', 'graded'),
    ('P-coax', 'uniform'),
    ('C-conformal', 'uniform'),
    ('P-conformal', 'uniform'),
    ('C-full-tensor', 'graded'),
    ('C-full-tensor', 'uniform'),
    ('O-cm', 'multi-device-graded'),
    ('O-dft', 'multi-device-graded'),
    ('O-flux', 'multi-device-graded'),
    ('O-ntff', 'multi-device-graded'),

    ('B-asym', 'graded'),
    ('B-asym', 'multi-device-graded'),
    ('B-asym', 'multi-device-uniform'),
    ('B-asym', 'uniform'),
    ('B-closed', 'graded'),
    ('B-closed', 'multi-device-graded'),
    ('B-closed', 'multi-device-uniform'),
    ('B-closed', 'uniform'),
    ('B-cpml', 'graded'),
    ('B-cpml', 'multi-device-graded'),
    ('B-cpml', 'multi-device-uniform'),
    ('B-cpml', 'uniform'),
    ('B-pecsides', 'graded'),
    ('B-pecsides', 'multi-device-graded'),
    ('B-pecsides', 'multi-device-uniform'),
    ('B-pecsides', 'uniform'),
    ('B-periodic', 'graded'),
    ('B-periodic', 'uniform'),
    ('B-pmcone', 'graded'),
    ('B-pmcone', 'multi-device-graded'),
    ('B-pmcone', 'multi-device-uniform'),
    ('B-pmcone', 'uniform'),
    ('B-pmcpair', 'graded'),
    ('B-pmcpair', 'multi-device-graded'),
    ('B-pmcpair', 'multi-device-uniform'),
    ('B-pmcpair', 'uniform'),
    ('C-film', 'graded'),
    ('C-film', 'multi-device-graded'),
    ('C-film', 'multi-device-uniform'),
    ('C-film', 'uniform'),
    ('C-pecbox', 'graded'),
    ('C-pecbox', 'multi-device-graded'),
    ('C-pecbox', 'multi-device-uniform'),
    ('C-pecbox', 'uniform'),
    ('C-pinned', 'graded'),
    ('C-pinned', 'multi-device-graded'),
    ('C-pinned', 'multi-device-uniform'),
    ('C-pinned', 'uniform'),
    ('C-sheet', 'graded'),
    ('C-sheet', 'multi-device-graded'),
    ('C-sheet', 'multi-device-uniform'),
    ('C-sheet', 'uniform'),
    ('C-wire', 'graded'),
    ('C-wire', 'multi-device-graded'),
    ('C-wire', 'multi-device-uniform'),
    ('C-wire', 'uniform'),
    ('M-debye', 'graded'),
    ('M-debye', 'multi-device-graded'),
    ('M-debye', 'multi-device-uniform'),
    ('M-debye', 'uniform'),
    ('M-diel', 'graded'),
    ('M-diel', 'multi-device-graded'),
    ('M-diel', 'multi-device-uniform'),
    ('M-diel', 'uniform'),
    ('M-drude', 'graded'),
    ('M-drude', 'multi-device-graded'),
    ('M-drude', 'multi-device-uniform'),
    ('M-drude', 'uniform'),
    ('M-lorentz', 'graded'),
    ('M-lorentz', 'multi-device-graded'),
    ('M-lorentz', 'multi-device-uniform'),
    ('M-lorentz', 'uniform'),
    ('M-lossy', 'graded'),
    ('M-lossy', 'multi-device-graded'),
    ('M-lossy', 'multi-device-uniform'),
    ('M-lossy', 'uniform'),
    ('M-mu', 'graded'),
    ('M-mu', 'multi-device-graded'),
    ('M-mu', 'multi-device-uniform'),
    ('M-mu', 'uniform'),
    ('O-cm', 'graded'),
    ('O-cm', 'multi-device-uniform'),
    ('O-cm', 'uniform'),
    ('O-dft', 'graded'),
    ('O-dft', 'multi-device-uniform'),
    ('O-dft', 'uniform'),
    ('O-flux', 'graded'),
    ('O-flux', 'multi-device-uniform'),
    ('O-flux', 'uniform'),
    ('O-ntff', 'graded'),
    ('O-ntff', 'multi-device-uniform'),
    ('O-ntff', 'uniform'),
    ('O-vector', 'graded'),
    ('O-vector', 'multi-device-graded'),
    ('O-vector', 'multi-device-uniform'),
    ('O-vector', 'uniform'),
    ('P-floquet', 'uniform'),
    ('P-lumped', 'graded'),
    ('P-lumped', 'multi-device-uniform'),
    ('P-lumped2', 'multi-device-uniform'),
    ('P-lumped', 'uniform'),
    ('P-lumped2', 'graded'),
    ('P-lumped2', 'uniform'),
    ('P-msl', 'multi-device-uniform'),
    ('P-msl', 'multi-device-graded'),
    ('P-msl', 'graded'),
    ('P-msl', 'uniform'),
    ('P-waveguide', 'graded'),
    ('P-waveguide', 'uniform'),
    ('P-waveguide2-one-driven', 'uniform'),
    ('P-waveguide2-one-driven', 'graded'),
    ('P-wire', 'graded'),
    ('P-wire', 'multi-device-graded'),
    ('P-wire', 'multi-device-uniform'),
    ('P-wire', 'uniform'),
    ('P-wire-driven', 'graded'),
    ('P-wire-driven', 'multi-device-uniform'),
    ('P-wire-driven', 'uniform'),
    ('P-wire-radius-smooth', 'graded'),
    ('P-wire-radius-smooth', 'uniform'),
    ('PW-A', 'uniform'),
    ('PW-B', 'uniform'),
    ('PW-closed', 'multi-device-uniform'),
    ('PW-closed', 'uniform'),
    ('PW-oblique', 'uniform'),
    ('R-rlc', 'graded'),
    ('R-rlc', 'multi-device-graded'),
    ('R-rlc', 'multi-device-uniform'),
    ('R-rlc', 'uniform'),
    ('S-field', 'graded'),
    ('S-field', 'multi-device-graded'),
    ('S-field', 'multi-device-uniform'),
    ('S-field', 'uniform'),
    ('S-polarized', 'graded'),
    ('S-polarized', 'multi-device-graded'),
    ('S-polarized', 'multi-device-uniform'),
    ('S-polarized', 'uniform'),
)

ADMISSION_ROWS = (
    ('P-coax', 'graded'),
    ('P-coax', 'uniform'),
    ('O-cm', 'multi-device-graded'),
    ('O-dft', 'multi-device-graded'),
    ('O-flux', 'multi-device-graded'),
    ('O-ntff', 'multi-device-graded'),

    ('B-asym', 'multi-device-uniform'),
    ('B-closed', 'multi-device-uniform'),
    ('B-cpml', 'multi-device-uniform'),
    ('B-pecsides', 'multi-device-uniform'),
    ('B-pmcone', 'multi-device-uniform'),
    ('B-pmcpair', 'multi-device-uniform'),
    ('C-film', 'multi-device-uniform'),
    ('C-pecbox', 'multi-device-uniform'),
    ('C-pinned', 'multi-device-uniform'),
    ('C-sheet', 'multi-device-uniform'),
    ('C-smooth', 'graded'),
    ('C-smooth', 'uniform'),
    ('C-wire', 'multi-device-uniform'),
    ('M-debye', 'multi-device-uniform'),
    ('M-diel', 'multi-device-uniform'),
    ('M-drude', 'multi-device-uniform'),
    ('M-lorentz', 'multi-device-uniform'),
    ('M-lossy', 'multi-device-uniform'),
    ('M-mu', 'multi-device-uniform'),
    ('O-cm', 'multi-device-uniform'),
    ('O-dft', 'multi-device-uniform'),
    ('O-flux', 'multi-device-uniform'),
    ('O-ntff', 'multi-device-uniform'),
    ('O-vector', 'multi-device-uniform'),
    ('P-lumped', 'multi-device-uniform'),
    ('P-lumped2', 'multi-device-uniform'),
    ('P-msl', 'multi-device-graded'),
    ('P-msl', 'multi-device-uniform'),
    ('P-wire', 'graded'),
    ('P-wire', 'multi-device-uniform'),
    ('P-wire', 'uniform'),
    ('PW-A', 'graded'),
    ('S-field', 'multi-device-uniform'),
    ('S-polarized', 'multi-device-uniform'),
    ('P-wire', 'multi-device-graded'),
)


BOTH_REFUSE_ROWS = tuple((declaration, path)
                         for declaration in ('C-conformal', 'P-conformal')
                         for path in ('graded', 'multi-device-graded', 'multi-device-uniform')) + (
    ('PW-port-first', 'uniform'),
    ('PW-port-last', 'uniform'),
    ('PW-slab-soft-first', 'uniform'),
    ('PW-slab-soft-last', 'uniform'),
    ('PW-slab-soft-first', 'graded'),
    ('PW-slab-soft-last', 'graded'),
    ('WG-soft-first', 'uniform'),
    ('WG-soft-last', 'uniform'),
    ('P-waveguide2', 'uniform'),
    ('P-waveguide2', 'graded'),
    ('C-full-tensor', 'multi-device-uniform'),
    ('C-full-tensor', 'multi-device-graded'),
    ('P-floquet', 'graded'),
    ('P-floquet', 'multi-device-graded'),
    ('B-periodic', 'multi-device-graded'),
    ('B-periodic', 'multi-device-uniform'),
    ('C-smooth', 'multi-device-graded'),
    ('C-smooth', 'multi-device-uniform'),
    ('P-coax', 'multi-device-graded'),
    ('P-coax', 'multi-device-uniform'),
    ('P-floquet', 'multi-device-uniform'),
    ('P-waveguide', 'multi-device-graded'),
    ('P-waveguide', 'multi-device-uniform'),
    ('P-waveguide-2mode', 'graded'),
    ('P-waveguide-2mode', 'multi-device-graded'),
    ('P-waveguide-2mode', 'multi-device-uniform'),
    ('P-waveguide-2mode', 'uniform'),
    ('PW-A', 'multi-device-graded'),
    ('PW-A', 'multi-device-uniform'),
    ('PW-B', 'graded'),
    ('PW-B', 'multi-device-graded'),
    ('PW-B', 'multi-device-uniform'),
    ('PW-closed', 'graded'),
    ('PW-closed', 'multi-device-graded'),
    ('PW-oblique', 'graded'),
    ('PW-oblique', 'multi-device-graded'),
    ('PW-oblique', 'multi-device-uniform'),
)

CONSEQUENCE_PAIRS = (
)
ID_PATTERNS = {

    'D4': {'L1': ('/carry_init/flux_monitors/*', '/init/flux_monitors/*',
                  '/ctx/flux_meta/*', '/invariants/ctx/flux_meta/*',
                  '/ctx/use_flux_monitors', '/invariants/ctx/use_flux_monitors'),
           'L2': ('flux_monitors/*',)},
    'D7': {'L1': (), 'L2': ('waveguide_ports/*', 'waveguide_sparams/*')},
}
DISTRIBUTED_L1_SLOW = False


def directions(declaration):
    return ('a', 'b') if declaration in PORTED else (None,)


TWO_GUARD_REFUSALS = {
}


OPEN_CAUSE_REFUSALS = {
}


def uses_port_s_pair(declaration, path, direction):
    return (direction == 'a' and declaration in ('P-lumped', 'P-lumped2', 'P-wire-driven',
                                                 'P-wire-radius-smooth')
            and (path in ('uniform', 'graded') or (path == 'multi-device-uniform' and declaration == 'P-lumped2')))


def parameters(rows, level, *, slow=False):
    def marks(d, p, direction):
        found = [pytest.mark.slow] if (
            slow or (level == 'L1' and p == 'multi-device-graded' and DISTRIBUTED_L1_SLOW)) else []
        if slow and level == 'L2' and (d, p) in ALWAYS_ON_FIELDS:
            found.append(pytest.mark.weekly_field_duplicate)
        if (slow and level == 'admission' and (d, p) in FIELD_ROWS
                and not uses_port_s_pair(d, p, direction)
                and (d, p, direction) not in EQUAL_S_REFUSAL_ROWS
                and known(d, p, level, direction).keys() == known(d, p, 'L2', direction).keys()):
            found.append(pytest.mark.weekly_field_duplicate)
        if level == 'refusal' and (d, p) in TWO_GUARD_REFUSALS:
            found.append(pytest.mark.xfail(strict=True, reason=TWO_GUARD_REFUSALS[d, p]))
        if level == 'refusal' and (d, p) in OPEN_CAUSE_REFUSALS:
            found.append(pytest.mark.xfail(strict=True, raises=AssertionError,
                                           reason=OPEN_CAUSE_REFUSALS[d, p]))
        return found
    return [pytest.param(d, p, direction, id=f'{d}-{p}' + (f'-{direction}' if direction else ''),
                         marks=marks(d, p, direction)) for d, p in rows for direction in directions(d)
            if not (level in ('L1', 'L2') and (d, p, direction) in EQUAL_S_REFUSAL_ROWS)]


def entry_options(declaration):
    if declaration == 'C-full-tensor':
        return {'subpixel_smoothing': 'full_tensor'}
    return ({'subpixel_smoothing': True}
            if declaration in ('C-smooth', 'P-wire-radius-smooth') else {})


@pytest.mark.parametrize('path', ('uniform', 'graded', 'multi-device-uniform', 'multi-device-graded'))
def test_run_forward_snapshots(path):
    from rfx import SnapshotSpec
    from tests.contracts.path_equivalence.comparison import compare as compare_step
    from tests.contracts.run_forward_census import base_scene, invoke

    spec = SnapshotSpec(interval=1, components=('ez', 'hy'))
    steps = np.arange(1, 41)
    run, forward = (
        invoke(base_scene(path, boundary='pec'), entry, path, len(steps), {'snapshot': spec})
        for entry in ('run', 'forward')
    )
    for result in (run, forward):
        assert set(result.snapshots) == set(result.snapshot_axes) == set(spec.components)
        for component in spec.components:
            fields = np.asarray(result.snapshots[component])
            assert fields.shape == (len(steps), *run.grid.shape)
            assert np.any(fields)
            axes = result.snapshot_axes[component]
            np.testing.assert_array_equal(axes.steps, steps)
            offset = 0.5 if component.startswith('h') else 0.
            np.testing.assert_array_equal(axes.times_s, (steps - offset) * run.grid.dt)
    for component in spec.components:
        frames = zip(steps, np.asarray(run.snapshots[component]),
                     np.asarray(forward.snapshots[component]), strict=True)
        for step, left, right in frames:
            compare_step(left, right, record=f'{path}/{component}/{step}', kind='step', measurements=[])


def known(declaration, path, level, direction=None):
    return {ident: reason for d, p, lev, ident, reason in KNOWN_ROWS
            if (d, p, lev) == (declaration, path, level)
            and direction in KNOWN_DIRECTIONS.get((d, p, lev, ident), (direction,))}


def finish(declaration, path, level, ids, matched, unexplained):
    if unexplained:
        pytest.fail(f'unexplained {declaration}/{path}/{level}: ' + json.dumps(unexplained, default=str))
    for ident in ids:
        if ident not in matched:
            pytest.fail(f'{ident} no longer applies to {declaration}/{path}/{level}: remove it from KNOWN_ROWS')
    if ids:
        pytest.xfail('; '.join(ids.values()))


def outcomes(declaration, path, level, pair, direction=None):
    ids = known(declaration, path, level, direction)
    capabilities = {i: reason for i, reason in ids.items() if i.startswith('A')}
    success = 'captured' if level == 'L1' else 'admitted'
    if capabilities:
        matched, unexplained = set(), []
        for ident in capabilities:
            matches = True
            for entry, pattern in ID_PATTERNS[ident].items():
                record = pair[entry]
                wanted = pattern[0]
                if wanted == 'admitted' and level == 'L1':
                    wanted = 'captured'
                ok = record['outcome'] == wanted
                if pattern[0] == 'raised':
                    ok = ok and record.get('type') == pattern[1] and pattern[2] in record.get('message', '')
                if not ok:
                    matches = False
                    if record['outcome'] != success:
                        unexplained.append({entry: {k: v for k, v in record.items() if k != 'value'}})
            if matches:
                matched.add(ident)
        finish(declaration, path, level, ids, matched, unexplained)
    failures = {e: {k: v for k, v in r.items() if k != 'value'}
                for e, r in pair.items() if r['outcome'] != success}
    if failures:
        pytest.fail(f'unexpected outcomes {declaration}/{path}/{level}: {failures}')
    return ids


def classify(declaration, path, level, differences, ids):
    matched, unexplained = set(), []
    for difference in differences:
        explained = set()
        for ident in ids:
            if ident.startswith('A'):
                continue
            common = 'bytes_equal' in difference
            run_only = (difference.get('run') == 'array'
                        and difference.get('forward') != 'array' and not common)
            consequence = (level == 'L2' and common and difference['path'] == 'time_series'
                           and (declaration, path, ident) in CONSEQUENCE_PAIRS)
            pattern_match = any(fnmatchcase(difference['path'], pattern)
                                for pattern in ID_PATTERNS[ident][level])
            if level == 'L2' and ident in ('D4', 'D7'):
                pattern_match = pattern_match and run_only
            if consequence or pattern_match:
                explained.add(ident)
        matched.update(explained)
        if not explained:
            unexplained.append(difference)
    finish(declaration, path, level, ids, matched, unexplained)


def assert_graded_conductor_plane(declaration, path):
    if declaration not in ('C-sheet', 'C-film') or 'graded' not in path:
        return
    from tests.contracts.run_forward_census import PROFILE

    nodes = np.concatenate(([0.], np.cumsum(.001 * np.array(PROFILE))))
    expected = 4 + int(np.flatnonzero(np.isclose(nodes, .0042, rtol=0, atol=1e-15))[0])
    record = BUILDERS[declaration](path).realized_geometry()
    entity, = (e for e in record.entities if e.label == 'thin_conductor[0]')
    assert entity.plane[:2] == (2, expected)


@pytest.mark.parametrize('declaration,path,direction', parameters(ASSEMBLY_ROWS, 'L1'))
def test_assembly(declaration, path, direction):
    assert_graded_conductor_plane(declaration, path)
    differences = []
    for level in (('a', 'b') if path == 'multi-device-graded' else ('b',)):
        if direction:
            pair = equal_request_pair(declaration, path, direction, level=level,
                                      entry_options=entry_options(declaration))
        else:
            pair = {entry: capture(BUILDERS[declaration], entry, path, level,
                                   entry_options=entry_options(declaration), seams=SEAMS)
                    for entry in ('run', 'forward')}
        ids = outcomes(declaration, path, 'L1', pair, direction)
        capture_paths = {cap['capture_path'] for cap in pair.values()}
        assert len(capture_paths) == 1, capture_paths
        capture_path = capture_paths.pop()
        required = {'ctx', 'invariants', 'carry_init', 'init', 'xs'} if capture_path == 'uniform' else (
            {'arguments', 'result'} if capture_path == 'graded' and level == 'b' else {'arguments'})
        for cap in pair.values():
            assert set(cap['value']) == required, cap['seam_sites']
        if path == 'graded' and declaration in ('P-lumped', 'P-lumped2', 'P-wire-driven',
                                                'P-wire-radius-smooth', 'C-full-tensor'):
            for cap in pair.values():
                arguments = cap['value']['arguments']
                freqs = arguments.get('s_param_freqs')
                if isinstance(freqs, FrozenArray):
                    arguments['s_param_freqs'] = freeze(freqs.array().astype(np.float32))
            for section in ('arguments', 'result'):
                ran = pair['run']['value'].get(section, {}).get('wire_ports') or ()
                fwd = pair['forward']['value'].get(section, {}).get('wire_ports') or ()
                assert len(ran) == len(fwd)
                expected = False if direction == 'a' and declaration == 'P-lumped2' else None
                for ports in (ran, fwd):
                    assert all(port.get('record_s') is expected for port in ports)
        if level == 'a' and capture_path == 'graded':
            continue
        comparison_path = path if level == 'a' else capture_path
        differences.extend(compare(normalize_inputs(pair['run']['value'], comparison_path),
                                   normalize_inputs(pair['forward']['value'], comparison_path)))
    classify(declaration, path, 'L1', differences, ids)


def check_fields(declaration, path, direction=None, *, platform='cpu'):
    assert_graded_conductor_plane(declaration, path)
    port_s = uses_port_s_pair(declaration, path, direction)
    if port_s:
        pair = port_s_pair(declaration, path, entry_options=entry_options(declaration), platform=platform)
    elif direction:
        pair = equal_request_pair(declaration, path, direction,
                                  entry_options=entry_options(declaration), platform=platform)
    else:
        pair = {entry: run_l2(BUILDERS[declaration], entry, path,
                              entry_options=entry_options(declaration), platform=platform)
                for entry in ('run', 'forward')}
    ids = outcomes(declaration, path, 'L2', pair, direction)
    if declaration == 'P-waveguide2-one-driven':
        ran = pair['run']['result'].waveguide_sparams
        fwd = pair['forward']['result'].waveguide_sparams
        assert ran.keys() == fwd.keys()
        for name in ran:
            assert ran[name].driven_port == fwd[name].driven_port == next(iter(ran))
            for field in ('s11', 's21', 's_driven'):
                a, b = np.asarray(getattr(ran[name], field)), np.asarray(getattr(fwd[name], field))
                np.testing.assert_array_equal(np.isnan(a), np.isnan(b))
                np.testing.assert_array_equal(a[np.isfinite(a)], b[np.isfinite(b)])
                assert a.tobytes() == b.tobytes()
                if field == 's_driven':
                    assert np.isfinite(a).all()
    values = {entry: observables(value['result']) for entry, value in pair.items()}
    if port_s:
        for value in values.values():
            value['arrays'].pop('s_params', None)
        if declaration == 'P-lumped2' and not path.startswith('multi-device'):
            if path == 'uniform':
                assert port_drive_witness_leaves(BUILDERS[declaration](path), pair['run']['result'], pair['forward']['result']) == ()
            from rfx.measurement.time_records import _without_v_ref
            from rfx.sources.sources import GaussianPulse
            from tests.contracts.run_forward_census import SOURCE, base_scene
            reverse = base_scene(path, source=False)
            reverse.add_port(SOURCE, 'ez', impedance=50., excite=False)
            reverse.add_port((.022, .009, .0055), 'ez', impedance=50.)
            declared = BUILDERS[declaration](path)._ports
            assert [p.position for p in reverse._ports] == [p.position for p in declared]
            assert [p.excite for p in reverse._ports] == [not p.excite for p in declared]
            control = reverse.run(n_steps=pair['run']['result'].time_series.shape[0],
                                  compute_s_params=False, skip_preflight=True)
            drives = pair['forward']['result'].sparam_read_ids.drives
            for column, (reference, evidence) in enumerate(zip(
                    (pair['run']['result'], control), drives, strict=True)):
                records, metadata, _, echo = evidence
                prefix = f'sparam_read_ids/drives/{column}'
                expected_records = reference.sparam_time_records
                if path == 'graded':
                    expected_records = _without_v_ref(expected_records)
                for k, (expected, actual) in enumerate(zip(expected_records, records, strict=True)):
                    assert (expected.id, expected.channels) == (actual.id, actual.channels)
                    *port, source = metadata[actual.id]
                    assert port == [50., 1, k == column]
                    if k == column:
                        pulse = GaussianPulse(f0=reverse._freq_max / 2, bandwidth=0.8)
                        np.testing.assert_allclose(source, pulse(np.arange(len(source)) * float(reference.dt)),
                                                   rtol=0, atol=2e-6)
                        values['run']['arrays'][f'{prefix}/1/{actual.id}/3'] = freeze(source)
                    else:
                        assert source is None
                    values['run']['arrays'][f'{prefix}/0/{k}/samples'] = freeze(expected.samples)
                for key in echo or {}:
                    leaf = f'{prefix}/3/{key}'
                    if leaf in values['forward']['arrays']:
                        values['run']['arrays'][leaf] = freeze(reference.settling_echo_bound[key])
        elif declaration == 'P-lumped2':
            leaves = port_drive_witness_leaves(BUILDERS[declaration](path),
                                               pair['run']['result'], pair['forward']['result'])
            assert len(leaves) == 8
            for leaf in leaves:
                assert leaf in values['run']['arrays'], leaf
                assert leaf not in values['forward']['arrays'], leaf
                values['run']['arrays'].pop(leaf)
    comparison = compare_l2(values['run']['arrays'], values['forward']['arrays'],
                            left_raises=values['run']['raises'], right_raises=values['forward']['raises'])
    differences = l2_differences(comparison)
    classify(declaration, path, 'L2', differences, ids)
    return {entry: record['result'] for entry, record in pair.items()}


ALWAYS_ON_FIELDS = tuple(row for row in FIELD_ROWS if row[0] in ('B-cpml', 'C-conformal', 'P-conformal', 'P-waveguide2-one-driven') or row in (
    ('P-msl', 'multi-device-uniform'), ('P-msl', 'multi-device-graded'),
    ('R-rlc', 'multi-device-graded'), ('R-rlc', 'multi-device-uniform'),
    ('PW-closed', 'multi-device-uniform'),
    ('C-full-tensor', 'graded'),
    ('C-full-tensor', 'uniform'),
    ('P-wire-driven', 'uniform'),
    ('P-wire-driven', 'multi-device-uniform'),
    ('P-wire-radius-smooth', 'graded'),
    ('P-wire-radius-smooth', 'uniform'),
    ('P-coax', 'graded'),
    ('P-coax', 'uniform'),
    ('O-dft', 'uniform'), ('O-ntff', 'uniform'), ('O-cm', 'uniform'), ('P-msl', 'uniform'),
    ('B-closed', 'uniform'), ('P-lumped', 'multi-device-uniform'), ('P-lumped2', 'uniform'),
    ('P-lumped2', 'multi-device-uniform')) or any(
    (d, p, level) == (*row, 'L2') for d, p, level, ident, reason in KNOWN_ROWS))


@pytest.mark.parametrize('declaration,path,direction', parameters(ALWAYS_ON_FIELDS, 'L2'))
def test_fields(declaration, path, direction):
    check_fields(declaration, path, direction)


@pytest.mark.parametrize('declaration,path,direction', parameters(FIELD_ROWS, 'L2', slow=True))
def test_fields_slow(declaration, path, direction):
    check_fields(declaration, path, direction)


@pytest.mark.parametrize('path', [pytest.param('graded', id='C-sheet-off-plane-graded')])
def test_off_plane_sheet_shared_refusal(path):
    from rfx import Box, RfxRefusal
    from tests.contracts.run_forward_census import base_scene

    messages = []
    for entry in ('run', 'forward'):
        sim = base_scene(path).add_thin_conductor(
            Box(((14 - .35) * .001, (6 - .35) * .001, .004),
                ((20 + .35) * .001, (14 + .35) * .001, .004)))
        options = {'checkpoint': False} if entry == 'forward' else {}
        with pytest.raises(RfxRefusal, match='z sheet plane miss') as caught:
            getattr(sim, entry)(n_steps=150, skip_preflight=True, **options)
        messages.append(str(caught.value))
    assert messages[0] == messages[1]


@pytest.mark.parametrize('declaration,path,direction', parameters(ADMISSION_ROWS, 'admission', slow=True))
def test_admission(declaration, path, direction):
    if direction:
        pair = equal_request_pair(declaration, path, direction,
                                  entry_options=entry_options(declaration))
    else:
        pair = {entry: run_l2(BUILDERS[declaration], entry, path,
                              entry_options=entry_options(declaration)) for entry in ('run', 'forward')}
    if (declaration, path, direction) in EQUAL_S_REFUSAL_ROWS:
        run, forward = pair['run'], pair['forward']
        assert run['outcome'] == forward['outcome'] == 'raised', pair
        assert (run['type'], run['message']) == (forward['type'], forward['message']), pair
        assert run['type'] in ('NotImplementedError', 'RfxUnsupported'), pair
        assert 'Lumped/wire S-matrix requests do not support plain sources' in run['message'], pair
        return
    ids = outcomes(declaration, path, 'admission', pair, direction)
    finish(declaration, path, 'admission', ids, set(), [])


DECLARATION_REFUSAL_ROWS = {
    ('PW-port-first', 'uniform'): 'A TF/SF plane wave is not supported together with a lumped or wire port',
    ('PW-port-last', 'uniform'): 'A TF/SF plane wave is not supported together with a lumped or wire port',
    ('WG-soft-first', 'uniform'): 'a lumped or wire port, or a soft source (add_source)',
    ('PW-closed', 'graded'): 'closed_box TFSF require a uniform',
    ('PW-closed', 'multi-device-graded'): 'closed_box TFSF require a uniform',
    ('P-floquet', 'graded'): 'Floquet ports do not support non-uniform z mesh',
    ('P-floquet', 'multi-device-graded'): 'Floquet ports do not support non-uniform z mesh',
}

MESSAGE_COMPARISON_ROWS = {
    ('PW-slab-soft-first', 'graded'): '_ports prevents an invariant periodic replacement',
    ('PW-slab-soft-last', 'graded'): '_ports prevents an invariant periodic replacement',
    ('P-waveguide2', 'uniform'): 'One run() or forward() record supports at most one driven waveguide port',
    ('P-waveguide2', 'graded'): 'One run() or forward() record supports at most one driven waveguide port',
    ('C-full-tensor', 'multi-device-uniform'): 'is supported on a single-device Yee mesh only',
    ('C-full-tensor', 'multi-device-graded'): 'is supported on a single-device Yee mesh only',
    ('P-floquet', 'graded'): DECLARATION_REFUSAL_ROWS['P-floquet', 'graded'],
    ('P-floquet', 'multi-device-graded'): DECLARATION_REFUSAL_ROWS['P-floquet', 'multi-device-graded'],
}


REFUSAL_TYPES = ('NotImplementedError', 'RfxUnsupported', 'ValueError', 'RfxRefusal')


def raised_in_rfx(record):
    source_root = Path(__file__).resolve().parents[2] / 'rfx'
    raising_path = Path(record['raising_site'].rsplit(':', 1)[0]).resolve()
    return raising_path.is_relative_to(source_root)


def same_raising_line(run, forward):
    return (Path(run['raising_site'].rsplit(':', 1)[0]).resolve(),
            run['raising_site'].rsplit(':', 1)[1]) == (
        Path(forward['raising_site'].rsplit(':', 1)[0]).resolve(),
        forward['raising_site'].rsplit(':', 1)[1])


def both_refused(declaration, path, pair):
    run, forward = pair['run'], pair['forward']
    if run['outcome'] == forward['outcome'] == 'raised':
        return (run['type'] == forward['type'] and run['type'] in REFUSAL_TYPES
                and raised_in_rfx(run) and raised_in_rfx(forward)
                and same_raising_line(run, forward))
    if (declaration, path) not in DECLARATION_REFUSAL_ROWS:
        return False
    if not all(record['outcome'] == 'not_called' for record in pair.values()):
        return False
    construction = pair['run']['construction']
    if construction != pair['forward']['construction']:
        return False
    return (construction['outcome'] == 'raised'
            and construction['type'] in REFUSAL_TYPES
            and DECLARATION_REFUSAL_ROWS[declaration, path] in construction['message']
            and raised_in_rfx(construction))


@pytest.mark.parametrize('declaration', [d for d in BUILDERS if d != 'P-wire-refplane'])
def test_run_forward_preflight(declaration, monkeypatch):
    """Stop after the real gate. Partial reference planes have their own entry refusals below."""
    from rfx import Simulation

    class PreflightPassed(Exception):
        pass

    gate = Simulation._run_preflight_gate

    def check(self, issues, **options):
        gate(self, issues, **options)
        raise PreflightPassed(options['context'])

    monkeypatch.setattr(Simulation, '_run_preflight_gate', check)
    pair = equal_request_pair(declaration, 'uniform', 'b', n_steps=1,
                              entry_options={**entry_options(declaration), 'skip_preflight': False})
    if both_refused(declaration, 'uniform', pair):
        if pair['run']['outcome'] == 'raised':
            run = pair['run']['message'].removeprefix('[run] ')
            forward = pair['forward']['message'].removeprefix('[forward] ')
            assert run == forward
        return
    for entry, record in pair.items():
        assert record['outcome'] == 'raised' and record['type'] == 'PreflightPassed', pair
        assert record['message'] == entry


@pytest.mark.parametrize('declaration,path,direction', parameters(BOTH_REFUSE_ROWS, 'refusal'))
def test_both_refuse(declaration, path, direction):
    """One step bounds the cost of a call that unexpectedly passes the pre-stepping refusal."""
    if direction and (declaration, path) not in DECLARATION_REFUSAL_ROWS:
        pair = equal_request_pair(declaration, path, direction, n_steps=1,
                                  entry_options=entry_options(declaration))
    else:
        pair = {entry: run_l2(BUILDERS[declaration], entry, path, n_steps=1,
                              entry_options=entry_options(declaration))
                for entry in ('run', 'forward')}
    assert both_refused(declaration, path, pair), pair
    if (declaration, path) in MESSAGE_COMPARISON_ROWS:
        if (declaration, path) in DECLARATION_REFUSAL_ROWS:
            assert all('construction' in record for record in pair.values()), pair
        records = [record['construction'] if (declaration, path) in DECLARATION_REFUSAL_ROWS else record
                   for record in pair.values()]
        assert records[0]['message'] == records[1]['message'], pair
        expected = MESSAGE_COMPARISON_ROWS[declaration, path]
        for record in records:
            assert expected in record['message'], record
    if path.startswith('multi-device') and declaration in ('P-waveguide', 'PW-A', 'PW-B', 'PW-oblique'):
        expected = ('waveguide ports (add_waveguide_port) are not supported on'
                    if declaration == 'P-waveguide' else
                    'TFSF plane-wave sources (add_tfsf_source) are not supported on the graded multi-device lane'
                    if path == 'multi-device-graded' else {
                        'PW-A': 'open-slab normal-incidence TFSF (periodic y/z is not on slabs)',
                        'PW-B': 'TFSF Method B oblique (is_tfsf_methodB)',
                        'PW-oblique': 'TFSF 2-D Bloch line (is_tfsf_2d)',
                    }[declaration])
        for record in pair.values():
            assert record['type'] in ('NotImplementedError', 'RfxUnsupported'), record
            assert expected in record['message'], record
        print(json.dumps(dict(declaration=declaration, path=path, direction=direction,
                              dispositions=pair)), file=sys.stderr)
    if declaration == 'P-waveguide-2mode':
        expected = ('waveguide ports (add_waveguide_port) are not supported on'
                    if path.startswith('multi-device') else 'compute_waveguide_s_matrix()')
        for record in pair.values():
            assert record['type'] in ('NotImplementedError', 'RfxUnsupported'), record
            assert expected in record['message'], record


def _raised(kind, message, site='rfx/runners/_admission.py:1'):
    root = Path(__file__).resolve().parents[2]
    return {'outcome': 'raised', 'type': kind, 'message': message,
            'raising_site': f'{root / site}'}


@pytest.mark.parametrize('case,run,forward,refused', [
    ('one refusal', _raised('NotImplementedError', 'm'), _raised('NotImplementedError', 'm'), True),
    ('crash on both', _raised('AttributeError', "'list' object has no attribute 'v_probe_t'"),
     _raised('AttributeError', "'list' object has no attribute 'v_probe_t'"), False),
    ('different types', _raised('NotImplementedError', 'm'), _raised('ValueError', 'm'), False),
    ('one entry crashes', _raised('AttributeError', 'm'), _raised('NotImplementedError', 'm'), False),
    ('messages differ by entry name', _raised('ValueError', 'm run()'), _raised('ValueError', 'm forward()'), True),
    ('two guards with one text', _raised('ValueError', 'm', 'rfx/api/_dispatch.py:252'),
     _raised('ValueError', 'm', 'rfx/api/_dispatch.py:190'), False),
    ('two guards in two files', _raised('ValueError', 'm'), _raised('ValueError', 'm', 'rfx/runners/distributed_v2.py:1'), False),
    ('raised outside rfx', _raised('ValueError', 'm', 'tests/x.py:1'),
     _raised('ValueError', 'm', 'tests/x.py:1'), False),
])
def test_both_refused_requires_one_refusal_from_rfx(case, run, forward, refused):
    """#2070: a crash on both entries read as 'both refuse'."""
    assert both_refused('P-waveguide', 'uniform', {'run': run, 'forward': forward}) is refused, case


@pytest.mark.parametrize('error', (TypeError, ValueError, NotImplementedError))
@pytest.mark.parametrize('declaration,path', DECLARATION_REFUSAL_ROWS)
def test_declaration_refusal_rejects_test_builder_defect(error, declaration, path):
    def broken_builder(path):
        raise error('defect raised by the test builder')
    pair = {entry: run_l2(broken_builder, entry, path, n_steps=1)
            for entry in ('run', 'forward')}
    assert not both_refused(declaration, path, pair), pair


def test_declaration_refusal_does_not_extend_to_unlisted_rows():
    pair = {entry: run_l2(BUILDERS['PW-closed'], entry, 'graded', n_steps=1)
            for entry in ('run', 'forward')}
    assert both_refused('PW-closed', 'graded', pair), pair
    assert not both_refused('PW-A', 'graded', pair), pair
    assert not both_refused('P-floquet', 'graded', pair), pair
    floquet_pair = {entry: run_l2(BUILDERS['P-floquet'], entry, 'graded', n_steps=1)
                    for entry in ('run', 'forward')}
    assert both_refused('P-floquet', 'graded', floquet_pair), floquet_pair
    assert not both_refused('PW-A', 'graded', floquet_pair), floquet_pair
    assert not both_refused('PW-closed', 'graded', floquet_pair), floquet_pair


@pytest.mark.parametrize('direction', ('a', 'b'))
@pytest.mark.parametrize('declaration', ('P-lumped', 'P-lumped2', 'P-wire-driven'))
def test_multi_device_graded_ports_reach_both_entries(declaration, direction):
    pair = equal_request_pair(declaration, 'multi-device-graded', direction, n_steps=16)
    assert all(item['outcome'] == 'admitted' for item in pair.values()), pair
    import numpy as np
    for a, b in zip(pair['run']['result'].sparam_time_records,
                    pair['forward']['result'].sparam_time_records, strict=True):
        np.testing.assert_array_equal(a.samples, b.samples)


@pytest.mark.parametrize('declaration', ['P-lumped', 'P-lumped2', 'P-wire-driven'])
@pytest.mark.parametrize('path', ['uniform', 'graded', 'multi-device-graded'])
def test_port_s_equal_requests(declaration, path):
    assert port_s_pair(declaration, path) is not None


@pytest.mark.parametrize('path', ('uniform', 'graded'))
def test_msl_s_equal_requests(path):
    """The 150-step S record is transient because the test checks request equivalence rather than physical S accuracy."""
    import jax.numpy as jnp

    pair = {}
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        for channel in ('run', 'forward'):
            sim = build_p_msl_s(path)
            kwargs = dict(freqs=jnp.array([2e9, 5e9, 8e9]), n_steps=150)
            if channel == 'forward':
                kwargs['eps_override'] = msl_noop_eps_override(sim, path)
            try:
                pair[channel] = sim.compute_msl_s_matrix(**kwargs)
            except Exception as exc:
                pytest.fail(f'P-msl-s/{path}/{channel} must admit: {type(exc).__name__}: {exc}')

    run, forward = pair['run'], pair['forward']
    np.testing.assert_array_equal(run.freqs, forward.freqs)
    s_run, s_forward = np.asarray(run.S), np.asarray(forward.S)
    assert np.all(np.isfinite(s_run)), 'P-msl-s run S must be finite'
    assert np.all(np.isfinite(s_forward)), 'P-msl-s forward S must be finite'
    scale = np.max(np.abs(s_run))
    assert scale >= 0.05, f'P-msl-s/{path} max |S_run| = {scale} < 0.05'
    delta = np.max(np.abs(s_forward - s_run))
    assert delta <= 1e-4 * scale, (
        f'P-msl-s/{path} all S11 bins: max |S_forward - S_run| = {delta} '
        f'> 1e-4 * max |S_run| = {1e-4 * scale}')

    assert len(run.settling_witness) == len(forward.settling_witness) == s_run.shape[1]
    for r, f in zip(run.settling_witness, forward.settling_witness, strict=True):
        assert r['status'] == f['status']
        assert r['reason'] == f['reason']
        assert r['reason'] != 'traced or unavailable S channels'
        assert f['reason'] != 'traced or unavailable S channels'
    r_db, f_db = np.asarray(run.settling_db), np.asarray(forward.settling_db)
    np.testing.assert_array_equal(np.isnan(r_db), np.isnan(f_db))
    finite = np.isfinite(r_db)
    np.testing.assert_array_equal(finite, np.isfinite(f_db))
    np.testing.assert_allclose(r_db[finite], f_db[finite], rtol=0, atol=1e-3)
    np.testing.assert_array_equal(run.reliable, forward.reliable)


def test_msl_s_devices_is_keyword_only():
    """Multi-device results match one device in tests/unit/runners/test_distributed_msl_s_matrix.py."""
    from rfx import Simulation

    params = inspect.signature(Simulation.compute_msl_s_matrix).parameters
    assert params['devices'].kind == inspect.Parameter.KEYWORD_ONLY
    assert all(
        p.kind != inspect.Parameter.VAR_KEYWORD for p in params.values())


@pytest.mark.parametrize('entry', [
    pytest.param('forward', id='P-wire-refplane-uniform-forward'),
    pytest.param('run', id='P-wire-refplane-uniform-run'),
])
@pytest.mark.parametrize('skip_preflight', [True, False])
def test_port_s_refplane_refusals(entry, skip_preflight):
    """Both public entries refuse a partial reference-plane opt-in with the same message."""
    request = {'port_s11_freqs': np.array([5e9])} if entry == 'forward' else {}
    record = run_l2(BUILDERS['P-wire-refplane'], entry, 'uniform', n_steps=1,
                    entry_options={'skip_preflight': skip_preflight, **request})
    assert record['outcome'] == 'raised'
    assert record['type'] in ('ValueError', 'RfxRefusal')
    assert raised_in_rfx(record)
    assert 'reference_plane_cells' in record['message']
    assert 'reference_plane_cells must be set on every wire port of the S-parameter solve' in record['message']


def test_default_port_probes_equal_requests():
    """forward() with ports and no probe equals run() with one probe at each port position.

    The two plans' probe owners have equal nodes and weights; their ids differ
    (``probe:port<i>`` against ``probe:<i>``) and are listed here.
    """
    from unittest.mock import patch
    from rfx.model.conductors import PreparedSolve
    from tests.contracts.path_equivalence.builders import build, FREQS

    def entry(method, declare, **options):
        sim = build(('_ports', 'lumped_port'), 'run_uniform')
        sim._probes = []
        for port in sim._ports if declare else ():
            sim.add_probe(port.position, port.component)
        prepared, original = [], PreparedSolve.__init__

        def remember(self, *args, **kwargs):
            original(self, *args, **kwargs)
            prepared.append(self)
        with patch.object(PreparedSolve, '__init__', remember):
            result = getattr(sim, method)(n_steps=12, skip_preflight=True, **options)
        owners = [o for o in prepared[0].measurement.owners if o.kind == 'probe']
        return np.asarray(result.time_series), owners

    forward, forward_owners = entry('forward', False, checkpoint=False, port_s11_freqs=FREQS)
    run, run_owners = entry('run', True, compute_s_params=False)
    assert forward.dtype == run.dtype and forward.shape == run.shape == (12, 1)
    assert forward.tobytes() == run.tobytes()
    assert [o.id for o in forward_owners] == ['probe:port0']
    assert [o.id for o in run_owners] == ['probe:0']
    for a, b in zip(forward_owners, run_owners, strict=True):
        assert [[(n.component, n.i, n.j, n.k, n.weight) for n in c.nodes] for c in a.channels] == \
            [[(n.component, n.i, n.j, n.k, n.weight) for n in c.nodes] for c in b.channels]


@pytest.mark.parametrize('declaration', ['PW-closed-soft-first', 'PW-closed-soft-last'])
@pytest.mark.parametrize('path', ['uniform', 'multi-device-uniform'])
def test_plane_wave_soft_source_equal_fields(declaration, path):
    pair = equal_request_pair(declaration, path, 'b', n_steps=150)
    assert all(record['outcome'] == 'admitted' for record in pair.values()), pair
    a, b = [np.asarray(pair[entry]['result'].time_series) for entry in ('run', 'forward')]
    if path == 'multi-device-uniform':
        for item in pair.values():
            assert all(d.code != 'distributed.one_device_fallback'
                       for d in getattr(item['result'], 'diagnostics', ()))
    assert a.shape == b.shape == (150, 1) and a.dtype == b.dtype
    assert np.isfinite(a).all() and np.max(np.abs(a)) > 0
    assert a.tobytes() == b.tobytes()


@pytest.mark.parametrize('declaration', ['PW-port-first', 'PW-port-last'])
def test_plane_wave_port_orders_share_refusal(declaration):
    reference = run_l2(BUILDERS['PW-port-first'], 'run', 'uniform', n_steps=1)['construction']
    actual = run_l2(BUILDERS[declaration], 'run', 'uniform', n_steps=1)['construction']
    assert actual['type'] == reference['type'] == 'RfxRefusal'
    assert same_raising_line(reference, actual)
    assert actual['message'] == reference['message']


@pytest.mark.parametrize('declaration', ['WG-soft-first', 'WG-soft-last'])
@pytest.mark.parametrize('entry', ['run', 'forward', 'compute_waveguide_s_matrix'])
def test_waveguide_soft_source_refused_before_step(monkeypatch, declaration, entry, before_step):
    import jax
    from tests.contracts.run_forward_census import exception_record

    def forbidden(*args, **kwargs):
        pytest.fail('mixed waveguide drives reached stepping')

    monkeypatch.setattr(jax.lax, 'scan', forbidden)
    monkeypatch.setattr(jax.lax, 'while_loop', forbidden)
    with pytest.raises(ValueError) as caught:
        sim = BUILDERS[declaration]('uniform')
        options = {'compute_s_params': False} if entry == 'run' else {}
        getattr(sim, entry)(n_steps=1, **options)
    record = exception_record(caught.value)
    assert raised_in_rfx(record)
    assert record['type'] == ('RfxUnsupported' if declaration == 'WG-soft-last' and entry != 'compute_waveguide_s_matrix' else 'ValueError')
    assert 'a lumped or wire port, or a soft source (add_source)' in record['message']


@pytest.mark.parametrize('entry', ['run', 'forward'])
def test_coax_requested_bins_reach_measurement(monkeypatch, entry):
    from tests.contracts.test_coax_port_model_and_drive import scene, Captured
    requested = np.array([4e9, 5e9, 6e9])
    def kernel(grid, materials, n_steps, **kwargs):
        owner, = (o for o in kwargs['measurement'].owners if o.kind == 'coax')
        np.testing.assert_array_equal(owner.frequencies, requested)
        assert len(owner.channels) == 12
        assert owner.reference_planes[-1].index == 8
        raise Captured
    monkeypatch.setattr('rfx.simulation.run', kernel)
    options = {'s_param_freqs': requested} if entry == 'run' else {'port_s11_freqs': requested}
    with pytest.raises(Captured):
        getattr(scene(), entry)(n_steps=3, skip_preflight=True, **options)


def _periodic_ports(path, driven):
    from rfx.boundaries.spec import BoundarySpec
    from tests.contracts.run_forward_census import base_scene
    sim = base_scene(path, source=False, boundary=BoundarySpec(x='cpml', y='periodic', z='cpml'))
    for k, x in enumerate(driven):
        sim.add_port((.011 + .011 * k, 0., .0055), 'ez', impedance=50., extent=.003, excite=x)
    return sim


@pytest.mark.parametrize('path', ('uniform', 'graded'))
def test_periodic_seam_port_s_equal_requests(path):
    run = invoke(_periodic_ports(path, (True,)), 'run', path, 150)
    forward = invoke(_periodic_ports(path, (True,)), 'forward', path, 150,
                     dict(port_s11_freqs=np.asarray(run.freqs)))
    sim = _periodic_ports(path, (True,))
    if path == 'graded':
        from rfx.nonuniform import position_to_index
        assert position_to_index(sim._build_nonuniform_grid(), sim._ports[0].position)[1] == 0
    else:
        assert sim._build_grid().position_to_index(sim._ports[0].position)[1] == 0
    np.testing.assert_array_equal(np.asarray(forward.s_params), np.asarray(run.s_params))


@pytest.mark.parametrize('path', ('uniform', 'graded'))
def test_periodic_seam_two_port_run_s_equals_one_drive_per_column(path):
    freqs = np.array([4e9, 8e9, 12e9])
    run = np.asarray(invoke(_periodic_ports(path, (True, False)), 'run', path, 150,
                            dict(compute_s_params=True, s_param_freqs=freqs)).s_params)
    columns = [np.asarray(invoke(_periodic_ports(path, tuple(k == j for k in range(2))), 'forward', path, 150,
                                 dict(port_s11_freqs=freqs)).s_params)[:, j] for j in range(2)]
    expected = np.stack(columns, axis=1)
    assert run.shape == expected.shape == (2, 2, 3)
    np.testing.assert_allclose(run, expected, rtol=0, atol=1e-4 * np.max(np.abs(expected)))
