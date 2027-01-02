"""Concrete target ownership covers device and vacuum waveguide solves."""

from dataclasses import fields, is_dataclass
from collections.abc import Mapping
from inspect import signature

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import os
import subprocess
import sys

from rfx import Simulation
from rfx.measurement.echo_bound import bound_on_grid
from rfx.measurement.flux_weights import grid_flux_monitor
from rfx.model.host_assembly import _DECISION, single_committed_device
from rfx.model.waveguide_modes import (
    PortMedium, WaveguidePort, init_multimode_waveguide_port, init_waveguide_port,
    with_port_medium,
)


PORT_FIELDS = (
    'ey_profile', 'ez_profile', 'hy_profile', 'hz_profile', 'u_widths', 'v_widths',
    'aperture_dA', 'e_inc_table', 'h_inc_table', 'v_probe_t', 'v_ref_t',
    'i_probe_t', 'i_ref_t', 'v_inc_t', 'n_steps_recorded', 'freqs',
)
FLUX_FIELDS = ('dA', 'dA2', 'e1_dft', 'e2_dft', 'h1_dft', 'h2_dft', 'freqs')
ECHO_FIELDS = ('D', 'g', 'n_max', 'tau_max')
_SUBPROCESS_ENV = 'RFX_WAVEGUIDE_COMMITMENT_SUBPROCESS'


def _leaves(tree):
    if isinstance(tree, jax.Array):
        yield tree
    elif is_dataclass(tree) and not isinstance(tree, type):
        for field in fields(tree):
            yield from _leaves(getattr(tree, field.name))
    elif isinstance(tree, Mapping):
        for value in tree.values():
            yield from _leaves(value)
    elif isinstance(tree, (list, tuple)):
        for value in tree:
            yield from _leaves(value)
    else:
        flat, _ = jax.tree.flatten(tree)
        if len(flat) != 1 or flat[0] is not tree:
            for value in flat:
                yield from _leaves(value)


def _assert_all_jax_leaves_committed(tree, target, label):
    checked = 0
    for leaf in _leaves(tree):
        assert leaf.committed is True, label
        assert leaf.sharding.device_set == {target}, label
        checked += 1
    assert checked > 0, label


def _assert_records(records, target, names, label):
    if isinstance(records, Mapping):
        records = records.values()
    assert records, label
    for record in records:
        _assert_all_jax_leaves_committed(record, target, label)
        for name in names:
            value = getattr(record, name)
            assert isinstance(value, jax.Array), (label, name)
            _assert_all_jax_leaves_committed(value, target, f'{label}.{name}')


def _run_under_two_devices(node_name):
    if len(jax.local_devices()) >= 2:
        return False
    if os.environ.get(_SUBPROCESS_ENV) == '1':
        raise AssertionError('forced two-device child process still exposed fewer than 2 devices')
    subprocess.run(
        [sys.executable, '-m', 'pytest', '-q', '-p', 'no:cacheprovider',
         '-o', 'addopts=', f'{__file__}::{node_name}'],
        env={**os.environ, _SUBPROCESS_ENV: '1', 'JAX_PLATFORMS': 'cpu',
             'XLA_FLAGS': '--xla_force_host_platform_device_count=2',
             'PYTHONDONTWRITEBYTECODE': '1'}, check=True)
    return True


def _scene(freqs=None, *, graded=False, n_modes=1, single_port=False):
    dx = 2e-3
    profile = np.r_[np.full(25, dx), np.full(10, 1.5e-3), np.full(30, dx)]
    sim = Simulation(
        freq_max=18e9 if n_modes > 1 else 12.4e9, domain=(float(profile.sum()) if graded else 65 * dx, 11 * dx, 5 * dx),
        dx=dx, dx_profile=profile if graded else None,
        boundary={'x': 'cpml', 'y': 'pec', 'z': 'pec'}, cpml_layers=4,
    )
    entries = ((10e-3, '+x', 'left'), (110e-3, '-x', 'right'))
    for x, direction, name in entries[:1] if single_port else entries:
        sim.add_waveguide_port(
            x, direction=direction,
            freqs=freqs, n_freqs=3, n_modes=n_modes, f0=16e9 if n_modes > 1 else 10e9, probe_offset=10, ref_offset=3, name=name,
        )
    return sim


def _assert_echoes(tree, target):
    found = 0
    if isinstance(tree, Mapping):
        if 'echo_bound' in tree:
            bound = tree['echo_bound']
            assert bound is not None
            for name in ECHO_FIELDS:
                _assert_all_jax_leaves_committed(bound[name], target, name)
            found += 1
        for name, value in tree.items():
            if name != 'echo_bound':
                found += _assert_echoes(value, target)
    elif isinstance(tree, (tuple, list)):
        for value in tree:
            found += _assert_echoes(value, target)
    return found


def test_uniform_flux_waveguide_commits_port_flux_and_echo_leaves_to_target(monkeypatch):
    if _run_under_two_devices('test_uniform_flux_waveguide_commits_port_flux_and_echo_leaves_to_target'):
        return
    dev0, dev1 = jax.local_devices()[:2]
    import rfx.stepping.uniform_loop as uniform_loop
    original = uniform_loop.run
    calls = []

    def capture(*args, **kwargs):
        arguments = signature(original).bind(*args, **kwargs).arguments
        ports, flux = arguments['waveguide_ports'], arguments['flux_monitors']
        result = original(*args, **kwargs)
        calls.append((ports, flux, result))
        return result

    monkeypatch.setattr(uniform_loop, 'run', capture)
    with jax.default_device(dev0):
        freqs = jax.device_put(jnp.linspace(8.2e9, 12.4e9, 3, dtype=jnp.float32), dev1)
        sim = _scene(freqs)
        res = sim.compute_waveguide_s_matrix(n_steps=4, normalize='flux', skip_preflight=True)
    assert len(calls) == 4
    for ports, flux, result in calls:
        _assert_records(ports, dev1, PORT_FIELDS, 'input ports')
        _assert_records(flux, dev1, FLUX_FIELDS, 'input flux')
        _assert_records(result.waveguide_ports, dev1, PORT_FIELDS, 'output ports')
        _assert_records(result.flux_monitors, dev1, FLUX_FIELDS, 'output flux')
    assert _assert_echoes(res.settling_witness, dev1) > 0
    _assert_all_jax_leaves_committed(res.s_params, dev1, 'S')
    _assert_all_jax_leaves_committed(res.freqs, dev1, 'freqs')


def test_uniform_normalized_waveguide_commits_s_params_and_freqs_to_target():
    if _run_under_two_devices('test_uniform_normalized_waveguide_commits_s_params_and_freqs_to_target'):
        return
    dev0, dev1 = jax.local_devices()[:2]
    with jax.default_device(dev0):
        freqs = jax.device_put(jnp.linspace(8.2e9, 12.4e9, 3, dtype=jnp.float32), dev1)
        res = _scene(freqs).compute_waveguide_s_matrix(
            n_steps=4, normalize=True, skip_preflight=True)
    assert _assert_echoes(res.settling_witness, dev1) > 0
    _assert_all_jax_leaves_committed(res.s_params, dev1, 'normalized S')
    _assert_all_jax_leaves_committed(res.freqs, dev1, 'normalized freqs')


def test_graded_waveguide_propagates_override_target_to_device_and_vacuum_reference(monkeypatch):
    if _run_under_two_devices('test_graded_waveguide_propagates_override_target_to_device_and_vacuum_reference'):
        return
    dev0, dev1 = jax.local_devices()[:2]
    import rfx.runners.nonuniform as nonuniform
    original = nonuniform.run_nonuniform_path
    calls = []

    def capture(sim, *args, **kwargs):
        entries = tuple(sim._waveguide_ports)
        result = original(sim, *args, **kwargs)
        calls.append((kwargs.get('eps_override'), entries, result))
        return result

    monkeypatch.setattr(nonuniform, 'run_nonuniform_path', capture)
    with jax.default_device(dev0):
        sim = _scene(graded=True)
        grid = sim._build_nonuniform_grid()
        eps_override = jax.device_put(jnp.ones(grid.shape, dtype=jnp.float32), dev1)
        res = sim.compute_waveguide_s_matrix(
            n_steps=4, normalize='flux', eps_override=eps_override, skip_preflight=True)
    assert len(calls) == 4
    assert sum(override is not None for override, _, _ in calls) == 2
    assert sum(override is None for override, _, _ in calls) == 2
    for _, entries, result in calls:
        for entry in entries:
            assert isinstance(entry.freqs, jax.Array)
            _assert_all_jax_leaves_committed(entry.freqs, dev1, entry.name)
        _assert_records(result.waveguide_ports, dev1, PORT_FIELDS, 'graded ports')
        _assert_all_jax_leaves_committed(result.waveguide_port_flux, dev1, 'graded flux')
        for name in ECHO_FIELDS:
            _assert_all_jax_leaves_committed(result.settling_echo_bound[name], dev1, name)
    _assert_all_jax_leaves_committed(res.s_params, dev1, 'S')
    _assert_all_jax_leaves_committed(res.freqs, dev1, 'freqs')


def test_unit_constructors_host_fallback_and_jit_passthrough():
    if _run_under_two_devices('test_unit_constructors_host_fallback_and_jit_passthrough'):
        return
    dev0, dev1 = jax.local_devices()[:2]
    with jax.default_device(dev0):
        uncommitted = jnp.linspace(8.2e9, 12.4e9, 3, dtype=jnp.float32)
        assert single_committed_device(uncommitted) is None
        freqs = jax.device_put(uncommitted, dev1)
        assert single_committed_device(freqs) == dev1
        assert single_committed_device(freqs, jax.device_put(uncommitted, dev0)) is None
        sim = _scene(freqs)
        grid = sim._build_grid()
        port = WaveguidePort(5, (0, grid.ny), (0, grid.nz), 22e-3, 10e-3)
        cfg = init_waveguide_port(port, 2e-3, freqs, f0=10e9, dft_total_steps=4, dt=grid.dt)
        _assert_all_jax_leaves_committed(cfg, dev1, 'constructor')
        medium_cfg = with_port_medium(cfg, PortMedium(eps_r=2.0))
        _assert_all_jax_leaves_committed(medium_cfg, dev1, 'medium')
        monitor = grid_flux_monitor(grid, axis=0, index=15, freqs=freqs, dft_total_steps=4)
        _assert_all_jax_leaves_committed(monitor, dev1, 'flux constructor')
        bound = bound_on_grid(grid, jax.device_put(jnp.asarray(1.0), dev1), (cfg,))
        _assert_all_jax_leaves_committed(bound, dev1, 'bound constructor')
        host_n = jax.device_put(jnp.asarray(1.0), dev0)
        token = _DECISION.set(dev0)
        try:
            host_bound = bound_on_grid(grid, host_n, (cfg,))
            for name in ECHO_FIELDS:
                _assert_all_jax_leaves_committed(host_bound[name], dev1, name)
            _DECISION.set(None)
            mixed_bound = bound_on_grid(grid, host_n, (cfg,))
            for name in ('D', 'g'):
                assert mixed_bound[name].committed is False, name
        finally:
            _DECISION.reset(token)
        traced = jax.jit(lambda n: bound_on_grid(grid, n))(jnp.asarray(1.0))
        assert set(traced) == set(ECHO_FIELDS)


def test_uniform_override_only_waveguide_commits_to_override_target(monkeypatch):
    if _run_under_two_devices('test_uniform_override_only_waveguide_commits_to_override_target'):
        return
    dev0, dev1 = jax.local_devices()[:2]
    import rfx.stepping.uniform_loop as uniform_loop
    original = uniform_loop.run
    calls = []

    def capture(*args, **kwargs):
        arguments = signature(original).bind(*args, **kwargs).arguments
        ports, flux = arguments['waveguide_ports'], arguments['flux_monitors']
        result = original(*args, **kwargs)
        calls.append((ports, flux, result))
        return result

    monkeypatch.setattr(uniform_loop, 'run', capture)
    with jax.default_device(dev0):
        sim = _scene()
        grid = sim._build_grid()
        eps_override = jax.device_put(jnp.ones(grid.shape, dtype=jnp.float32), dev1)
        res = sim.compute_waveguide_s_matrix(
            n_steps=4, normalize='flux', eps_override=eps_override, skip_preflight=True)
    assert len(calls) == 4
    for ports, flux, result in calls:
        _assert_records(ports, dev1, PORT_FIELDS, 'input ports')
        _assert_records(flux, dev1, FLUX_FIELDS, 'input flux')
        _assert_records(result.waveguide_ports, dev1, PORT_FIELDS, 'output ports')
        _assert_records(result.flux_monitors, dev1, FLUX_FIELDS, 'output flux')
    assert _assert_echoes(res.settling_witness, dev1) > 0
    _assert_all_jax_leaves_committed(res.s_params, dev1, 'S')
    _assert_all_jax_leaves_committed(res.freqs, dev1, 'freqs')


def test_uniform_unnormalized_waveguide_commits_reset_ports_and_s_params_to_target(monkeypatch):
    if _run_under_two_devices('test_uniform_unnormalized_waveguide_commits_reset_ports_and_s_params_to_target'):
        return
    dev0, dev1 = jax.local_devices()[:2]
    import rfx.stepping.uniform_loop as uniform_loop
    original = uniform_loop.run
    calls = []

    def capture(*args, **kwargs):
        arguments = signature(original).bind(*args, **kwargs).arguments
        ports, flux = arguments['waveguide_ports'], arguments.get('flux_monitors')
        result = original(*args, **kwargs)
        calls.append((ports, flux, result))
        return result

    monkeypatch.setattr(uniform_loop, 'run', capture)
    with jax.default_device(dev0):
        freqs = jax.device_put(jnp.linspace(8.2e9, 12.4e9, 3, dtype=jnp.float32), dev1)
        sim = _scene(freqs)
        res = sim.compute_waveguide_s_matrix(n_steps=4, normalize=False, skip_preflight=True)
    assert len(calls) == 2
    for ports, flux, result in calls:
        _assert_records(ports, dev1, PORT_FIELDS, 'input ports')
        _assert_records(result.waveguide_ports, dev1, PORT_FIELDS, 'output ports')
    assert _assert_echoes(res.settling_witness, dev1) > 0
    _assert_all_jax_leaves_committed(res.s_params, dev1, 'S')
    _assert_all_jax_leaves_committed(res.freqs, dev1, 'freqs')


def test_multimode_waveguide_commits_orthonormalized_profiles_and_s_params_to_target():
    if _run_under_two_devices('test_multimode_waveguide_commits_orthonormalized_profiles_and_s_params_to_target'):
        return
    dev0, dev1 = jax.local_devices()[:2]
    with jax.default_device(dev0):
        freqs = jax.device_put(jnp.linspace(14.5e9, 17.5e9, 3, dtype=jnp.float32), dev1)
        sim = _scene(freqs, n_modes=2)
        grid = sim._build_grid()
        port = WaveguidePort(5, (0, grid.ny), (0, grid.nz), 22e-3, 10e-3)
        cfgs = init_multimode_waveguide_port(
            port, 2e-3, freqs, n_modes=2, f0=16e9, dft_total_steps=4, dt=grid.dt)
        assert len(cfgs) == 2
        _assert_records(cfgs, dev1, PORT_FIELDS, 'orthonormalized ports')
        for normalize in ('flux', False):
            res = sim.compute_waveguide_s_matrix(
                n_steps=4, normalize=normalize, skip_preflight=True)
            _assert_all_jax_leaves_committed(res.s_params, dev1, 'multimode S')
            _assert_all_jax_leaves_committed(res.freqs, dev1, 'multimode freqs')
            assert _assert_echoes(res.settling_witness, dev1) > 0


def test_forward_override_commits_waveguide_and_flux_leaves_to_override_target(monkeypatch):
    if _run_under_two_devices('test_forward_override_commits_waveguide_and_flux_leaves_to_override_target'):
        return
    dev0, dev1 = jax.local_devices()[:2]
    import rfx.stepping.prepared as prepared
    original_advance = prepared.advance
    calls = []

    def capture(*args, **kwargs):
        _assert_records(kwargs['waveguide_ports'], dev1, PORT_FIELDS, 'forward input ports')
        _assert_records(kwargs['flux_monitors'], dev1, FLUX_FIELDS, 'forward input flux')
        result = original_advance(*args, **kwargs)
        calls.append(result)
        return result

    monkeypatch.setattr(prepared, 'advance', capture)
    with jax.default_device(dev0):
        for graded in (False, True):
            sim = _scene(graded=graded, single_port=True)
            sim.add_flux_monitor(axis='x', coordinate=50e-3, freqs=None, n_freqs=3)
            grid = sim._build_nonuniform_grid() if graded else sim._build_grid()
            eps_override = jax.device_put(jnp.ones(grid.shape, dtype=jnp.float32), dev1)
            result = sim.forward(n_steps=4, eps_override=eps_override, skip_preflight=True)
            _assert_records(result.waveguide_ports, dev1, PORT_FIELDS, 'forward output ports')
            _assert_records(result.flux_monitors, dev1, FLUX_FIELDS, 'forward output flux')
        sim = _scene(single_port=True)
        sim.add_flux_monitor(axis='x', coordinate=50e-3, freqs=None, n_freqs=3)
        design_eps_dev1 = jax.device_put(jnp.ones((11, 8, 4), dtype=jnp.float32), dev1)
        result = sim.forward(
            n_steps=4,
            design_box=((40e-3, 4e-3, 2e-3), (60e-3, 18e-3, 8e-3)),
            design_eps_override=design_eps_dev1, skip_preflight=True)
        _assert_records(result.waveguide_ports, dev1, PORT_FIELDS, 'design forward output ports')
        _assert_records(result.flux_monitors, dev1, FLUX_FIELDS, 'design forward output flux')
    assert len(calls) == 3


def test_distributed_periodic_nondividing_length_preserves_periodic_refusal():
    if _run_under_two_devices('test_distributed_periodic_nondividing_length_preserves_periodic_refusal'):
        return
    devices = jax.local_devices()[:2]
    for graded in (False, True):
        sim = Simulation(
            1e9, (0.0103, 0.010, 0.010), dx=0.001,
            boundary={'x': 'periodic', 'y': 'cpml', 'z': 'cpml'}, cpml_layers=2,
            dz_profile=np.full(10, 0.001) if graded else None)
        with pytest.raises(ValueError, match='periodic / Bloch boundaries are not supported') as run_error:
            sim.run(n_steps=1, devices=devices, compute_s_params=False, skip_preflight=True)
        assert 'common dx dividing' not in str(run_error.value)
        with pytest.raises(ValueError, match='periodic / Bloch boundaries are not supported') as forward_error:
            sim.forward(n_steps=1, distributed=True, devices=devices, skip_preflight=True)
        assert 'common dx dividing' not in str(forward_error.value)


def test_step_carry_cpml_rows_and_returns_commit_to_target_when_target_differs_from_default(monkeypatch):
    node = 'test_step_carry_cpml_rows_and_returns_commit_to_target_when_target_differs_from_default'
    if _run_under_two_devices(node):
        return
    import rfx.stepping.uniform_loop as uniform_loop
    import rfx.stepping.graded_loop as graded_loop
    import rfx.stepping.segments as segments
    from collections import namedtuple
    from types import SimpleNamespace
    from rfx.measurement.coax_port import init_coax_records
    from rfx.measurement.plane_records import init_plane_records
    from rfx.measurement.time_records import init_graded_records, init_uniform_records

    dev0, dev1 = jax.local_devices()[:2]
    psi_names = {
        f'psi_{field}{component}_{axis}{side}'
        for field in ('e', 'h')
        for component in 'xyz'
        for axis in 'xyz' if axis != component
        for side in ('lo', 'hi')
    }
    untouched_names = {name for name in psi_names if name.endswith(('ylo', 'yhi', 'zlo', 'zhi'))}
    assert len(psi_names) == 24
    assert len(untouched_names) == 16
    scans = {'uniform': 0, 'graded': 0, 'direct': 0}
    phase = 'uniform'
    direct_inputs = []
    original_run = uniform_loop.run
    original_uniform_scan = uniform_loop.recorded_scan
    original_graded_scan = graded_loop.recorded_scan
    original_plane_scan = segments.plane_scan

    def assert_cpml(carry, label):
        cpml = carry['cpml']
        actual_names = {name for name in cpml._fields if name.startswith('psi_')}
        assert actual_names == psi_names
        for name in sorted(psi_names):
            _assert_all_jax_leaves_committed(getattr(cpml, name), dev1, f'{label}.{name}')
        for name in sorted(untouched_names):
            assert getattr(cpml, name).committed is True, name
            assert getattr(cpml, name).sharding.device_set == {dev1}, name

    def capture_scan(original, carry, rows, function, *args, **kwargs):
        _assert_all_jax_leaves_committed(carry, dev1, f'{phase} carry in')
        _assert_all_jax_leaves_committed(rows, dev1, f'{phase} rows in')
        assert_cpml(carry, f'{phase} cpml in')
        final_carry, outputs = original(function, carry, rows, *args, **kwargs)
        _assert_all_jax_leaves_committed(final_carry, dev1, f'{phase} carry out')
        assert_cpml(final_carry, f'{phase} cpml out')
        _assert_all_jax_leaves_committed(outputs, dev1, f'{phase} outputs')
        scans[phase] += 1
        return final_carry, outputs

    def uniform_scan(function, carry, rows, *args, **kwargs):
        return capture_scan(original_uniform_scan, carry, rows, function, *args, **kwargs)

    def graded_scan(function, carry, rows, *args, **kwargs):
        return capture_scan(original_graded_scan, carry, rows, function, *args, **kwargs)

    def plane_scan(function, carry, rows, *args, **kwargs):
        return capture_scan(original_plane_scan, carry, rows, function, *args, **kwargs)

    def capture_run(*args, **kwargs):
        arguments = signature(original_run).bind(*args, **kwargs).arguments
        _assert_all_jax_leaves_committed(arguments['materials'], dev1, 'uniform materials')
        if not direct_inputs:
            materials = arguments['materials']
            materials = materials[0] if isinstance(materials, list) else materials
            direct_inputs.append((arguments['grid'], materials, tuple(arguments['waveguide_ports'])))
        result = original_run(*args, **kwargs)
        for name in ('waveguide_ports', 'flux_monitors', 'state'):
            _assert_all_jax_leaves_committed(getattr(result, name), dev1, f'uniform result.{name}')
        return result

    def assert_s_result(result):
        _assert_all_jax_leaves_committed(result.s_params, dev1, f'{phase} S')
        _assert_all_jax_leaves_committed(result.freqs, dev1, f'{phase} freqs')
        assert _assert_echoes(result.settling_witness, dev1) > 0

    monkeypatch.setattr(uniform_loop, 'run', capture_run)
    monkeypatch.setattr(uniform_loop, 'recorded_scan', uniform_scan)
    monkeypatch.setattr(graded_loop, 'recorded_scan', graded_scan)
    for module in (segments, graded_loop):
        monkeypatch.setattr(module, 'plane_scan', plane_scan)
    with jax.default_device(dev0):
        freqs = jax.device_put(jnp.linspace(8.2e9, 12.4e9, 3, dtype=jnp.float32), dev1)
        result = _scene(freqs).compute_waveguide_s_matrix(
            n_steps=4, normalize='flux', skip_preflight=True)
        assert_s_result(result)
        assert scans['uniform'] == 4
        phase = 'graded'
        sim = _scene(graded=True)
        grid = sim._build_nonuniform_grid()
        eps_override = jax.device_put(jnp.ones(grid.shape, dtype=jnp.float32), dev1)
        result = sim.compute_waveguide_s_matrix(
            n_steps=4, normalize='flux', eps_override=eps_override, skip_preflight=True)
        assert_s_result(result)
        graded_s_scans = scans['graded']
        assert graded_s_scans > 0
        sim = _scene(graded=True, single_port=True)
        sim.add_flux_monitor(axis='x', coordinate=50e-3, freqs=None, n_freqs=3)
        result = sim.forward(n_steps=4, eps_override=eps_override, skip_preflight=True)
        _assert_all_jax_leaves_committed(result, dev1, 'graded forward result')
        for name in ('dx_arr', 'dy_arr', 'dz', 'inv_dx', 'inv_dy', 'inv_dz',
                     'inv_dx_h', 'inv_dy_h', 'inv_dz_h'):
            _assert_all_jax_leaves_committed(getattr(result.grid, name), dev1, f'grid.{name}')
        assert scans['graded'] > graded_s_scans
        phase = 'direct'
        grid, materials, ports = direct_inputs[0]
        materials = jax.tree_util.tree_map(
            lambda a: jnp.asarray(np.asarray(a)) if isinstance(a, jax.Array) else a, materials)
        assert any(not leaf.committed and leaf.sharding.device_set == {dev0}
                   for leaf in _leaves(materials))
        _assert_all_jax_leaves_committed(ports, dev1, 'direct ports')
        carry = {'fdtd': namedtuple('FDTD', ['ex'])(ex=jax.device_put(jnp.zeros((1,)), dev1))}
        planes = [SimpleNamespace(accumulator=jnp.zeros((2, 3)))]
        init_plane_records(carry, planes, True, 4)
        init_uniform_records(carry, 4, [object()], (), planes, jnp.float32)
        _assert_all_jax_leaves_committed(carry['dft_time_records'], dev1, 'direct plane records')
        _assert_all_jax_leaves_committed(carry['sparam_time_records'], dev1, 'direct uniform records')
        owner = SimpleNamespace(kind='coax', channels=('V', 'I'), frequencies=(8.2e9, 12.4e9))
        coax_carry = {'fdtd': carry['fdtd']}
        init_coax_records(coax_carry, SimpleNamespace(owners=(owner,)), 4)
        for name in ('coax_sparam_accs', 'coax_time_records'):
            _assert_all_jax_leaves_committed(coax_carry[name], dev1, f'direct {name}')
        graded_carry = {'fdtd': carry['fdtd']}
        setup = SimpleNamespace(step_fn_inv=SimpleNamespace(port_owners=(owner,)))
        init_graded_records(graded_carry, 4, setup)
        _assert_all_jax_leaves_committed(graded_carry['sparam_time_records'], dev1, 'direct graded records')
        original_run(grid, materials, n_steps=4, boundary='cpml', cpml_axes='x',
                     pec_axes='yz', waveguide_ports=list(ports))
        assert scans['direct'] == 1
