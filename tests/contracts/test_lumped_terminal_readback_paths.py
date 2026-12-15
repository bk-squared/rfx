"""Selectors preserve the production invocation, including singleton admission."""
import jax
import pytest

from rfx import Simulation


def scene():
    sim = Simulation(freq_max=10e9, domain=(.016, .016, .016), dx=.002,
                     boundary='pec', cpml_layers=0)
    sim.add_port((.008, .008, .008), 'ez', impedance=50.)
    return sim


@pytest.mark.parametrize('execution', ['run', 'forward'])
def test_omitted_selector(execution):
    report = scene().port_terminal_readback(execution=execution)
    assert report.resolved_lane == ('run_uniform' if execution == 'run' else 'fwd_uniform')
    assert report.requested_devices is None
    assert report.invocation_flags == ({'devices': 'omitted'} if execution == 'run' else
                                       {'devices': 'omitted', 'distributed': False})


def test_run_singleton_stays_ordinary():
    report = scene().port_terminal_readback(devices=[jax.devices()[0]])
    assert report.resolved_lane == 'run_uniform'
    assert report.requested_devices['resolved_device_count'] == 1


@pytest.mark.parametrize('execution', ['bad', '', None, 1])
def test_execution_validation(execution):
    with pytest.raises(ValueError, match='execution'):
        scene().port_terminal_readback(execution=execution)


def test_graph_validation():
    with pytest.raises(TypeError, match='graph'):
        scene().port_terminal_readback(graph=1)


@pytest.mark.parametrize('execution', ['run', 'forward'])
def test_readback_source_specs_without_sampling(monkeypatch, execution):
    import jax.numpy as jnp
    from rfx._internal._uniform_specs import SourceSpec
    from rfx.model.terminal_readback import _Preparation, active_terminal_preparation
    from tests.contracts.test_lumped_terminal_readback import Unsampled

    sim = Simulation(freq_max=10e9, domain=(.016,) * 3, dx=.002,
                     boundary='pec', cpml_layers=0)
    sim.add_port((.008, .008, .008), 'ez', impedance=50., waveform=Unsampled())
    sim.add_source((.004, .006, .010), 'ex', waveform=Unsampled(), amplitude_kind='current')
    source_specs = []
    prepare_sources = _Preparation.sources

    def capture_sources(preparation, entries):
        specs = prepare_sources(preparation, entries)
        source_specs.extend(specs)
        return specs

    monkeypatch.setattr(_Preparation, 'sources', capture_sources)
    report = sim.port_terminal_readback(execution=execution)
    assert report.ports[0].load.application_state == 'applied'
    assert active_terminal_preparation() is None
    assert len(source_specs) == 2
    assert {spec[:4] for spec in source_specs} == {(4, 4, 4, 'ez'), (2, 3, 5, 'ex')}
    for spec in source_specs:
        assert isinstance(spec, SourceSpec)
        assert all(type(coordinate) is int for coordinate in spec[:3])
        assert type(spec.component) is str
        assert isinstance(spec.waveform, jax.Array)
        assert spec.waveform.shape == (0,)
        assert spec.waveform.dtype == jnp.float32


@pytest.mark.parametrize('execution', ['run', 'forward'])
@pytest.mark.parametrize('graded', [False, True])
def test_actual_two_cpu_device_lane(execution, graded):
    from tests.contracts.test_lumped_terminal_load_readback import graded_scene
    sim = graded_scene(excite=True) if graded else scene()
    devices = jax.devices('cpu')[:2]
    if len(devices) != 2:
        pytest.skip('UNAVAILABLE: requires two CPU devices configured before JAX import')
    report = sim.port_terminal_readback(execution=execution, devices=devices)
    expected = ('run' if execution == 'run' else 'fwd') + ('_distributed_nu' if graded else '_distributed')
    assert report.resolved_lane == expected
    assert report.requested_devices['resolved_device_count'] == 2
    assert report.ports[0].load.application_state == 'applied'
    assert report.ports[0].load.effective_operator['owning_slab'] is not None
    print(dict(execution=execution, devices=[str(d) for d in devices], lane=report.resolved_lane))


@pytest.mark.parametrize('execution', ['run', 'forward'])
@pytest.mark.parametrize('graded', [False, True])
@pytest.mark.parametrize('suppressed', [False, True])
def test_two_cpu_pec_contacts_and_final_suppression(execution, graded, suppressed):
    import numpy as np
    from rfx import PolylineWire
    from tests.contracts.test_lumped_terminal_readback import Unsampled
    devices = jax.devices('cpu')[:2]
    if len(devices) != 2:
        pytest.skip('UNAVAILABLE: requires two CPU devices configured before JAX import')
    mesh = {f'd{axis}_profile': [.002] * 8 for axis in 'xyz'} if graded else {}
    sim = Simulation(freq_max=10e9, domain=(.016,) * 3, dx=.002,
                     boundary='cpml' if suppressed else 'pec',
                     cpml_layers=2 if suppressed else 0, **mesh)
    position = (-.004, .008, .008) if suppressed else (.008,) * 3
    sim.add_port(position, 'ez', impedance=50., waveform=Unsampled(),
                 allow_in_absorber=suppressed)
    sim.add(PolylineWire(((.004, .008, .008), (.008, .008, .008)), radius=0), material='pec')
    sim.add(PolylineWire(((.008, .008, .010), (.012, .008, .010)), radius=0), material='pec')
    port = sim.port_terminal_readback(execution=execution, devices=devices).ports[0]
    assert port.load.effective_operator['owning_slab'] is not None
    expected_own = np.float32(1 / (50 * float(np.float32(.002)))) if graded else np.float32(10.)
    assert float(np.nextafter(expected_own, np.float32(-np.inf))) <= port.load.own_sigma_s_per_m
    assert port.load.own_sigma_s_per_m <= float(np.nextafter(expected_own, np.float32(np.inf)))
    if suppressed:
        assert port.edge_state == port.load.application_state == 'suppressed'
        assert 'boundary[x_lo]' in port.lower.owner_ids
    else:
        assert port.edge_state == 'active'
        assert port.load.application_state == 'applied'
        assert port.lower.node_index == [4, 4, 4]
        assert port.upper.node_index == [4, 4, 5]
        assert port.lower.owner_ids == ['geometry[0]']
        assert port.upper.owner_ids == ['geometry[1]']
        assert port.relation == 'distinct_components'


@pytest.mark.parametrize('execution,lane', [('run', 'run_distributed_nu'),
                                           ('forward', 'fwd_distributed_nu')])
def test_two_device_graded_colocated_port_and_resistor(execution, lane):
    from tests.contracts.test_lumped_terminal_load_readback import graded_scene
    devices = jax.devices('cpu')[:2]
    assert len(devices) == 2, 'requires the repository two-CPU setup'
    sim = graded_scene(excite=True)
    sim.add_lumped_rlc((.008, .012, .016), 'ex', R=50.)
    report = sim.port_terminal_readback(execution=execution, devices=devices)
    assert report.resolved_lane == lane
    load = report.ports[0].load
    assert load.application_state == 'applied'
    assert load.aggregate_owner_ids == ['lumped_rlc[0]', 'port[0]']


def test_forward_uniform_singleton_is_actual_slab_preparation():
    devices = jax.devices('cpu')[:1]
    report = scene().port_terminal_readback(execution='forward', devices=devices)
    assert report.resolved_lane == 'fwd_distributed'
    assert report.requested_devices['resolved_device_count'] == 1
    assert report.ports[0].load.effective_operator['owning_slab'] == 0


def test_forward_graded_singleton_preserves_default_refusal():
    from tests.contracts.test_lumped_terminal_load_readback import graded_scene
    devices = jax.devices('cpu')[:1]
    with pytest.raises(ValueError, match='at least 2'):
        graded_scene(excite=True).port_terminal_readback(execution='forward', devices=devices)


@pytest.mark.parametrize('execution', ['run', 'forward'])
@pytest.mark.parametrize('selector', [[], ['invalid']])
def test_selector_result_or_refusal_agrees_with_production(execution, selector):
    sim = scene()
    flags = dict(devices=selector)
    if execution == 'forward':
        flags['distributed'] = True
    if execution == 'forward' and selector == []:
        with pytest.raises(ZeroDivisionError, match='modulo by zero'):
            sim.forward(n_steps=1, **flags)
        with pytest.raises(ZeroDivisionError, match='modulo by zero'):
            scene().port_terminal_readback(execution='forward', devices=[])
        return
    try:
        getattr(sim, execution)(n_steps=1, **flags)
    except (ValueError, TypeError, AttributeError, NotImplementedError) as expected:
        with pytest.raises(type(expected)):
            scene().port_terminal_readback(execution=execution, devices=selector)
    else:
        report = scene().port_terminal_readback(execution=execution, devices=selector)
        assert report.resolved_lane == 'run_uniform'
        assert report.requested_devices['resolved_device_count'] == 1


@pytest.mark.parametrize('execution', ['run', 'forward'])
@pytest.mark.parametrize('graded', [False, True])
def test_readback_leaves_ordinary_execution_bit_identical(execution, graded):
    import numpy as np
    from tests.contracts.test_lumped_terminal_load_readback import graded_scene
    sim = graded_scene(excite=True) if graded else scene()
    sim.add_probe(sim._ports[0].position, sim._ports[0].component)
    call = getattr(sim, execution)
    first = call(n_steps=4)
    sim.port_terminal_readback(execution=execution)
    second = call(n_steps=4)
    a, b = np.asarray(first.time_series), np.asarray(second.time_series)
    assert a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()
    assert a.size > 0 and np.any(a != 0)


@pytest.mark.parametrize('execution', ['run', 'forward'])
@pytest.mark.parametrize('graded', [False, True])
def test_two_device_execution_is_bit_identical_after_readback(execution, graded):
    import numpy as np
    from tests.contracts.test_lumped_terminal_load_readback import graded_scene
    devices = jax.devices('cpu')[:2]
    assert len(devices) == 2, 'requires the repository two-CPU setup'
    sim = graded_scene(excite=True) if graded else scene()
    sim.add_probe(sim._ports[0].position, sim._ports[0].component)
    flags = dict(devices=devices)
    if execution == 'forward':
        flags['distributed'] = True
    first = getattr(sim, execution)(n_steps=4, **flags)
    sim.port_terminal_readback(execution=execution, devices=devices)
    second = getattr(sim, execution)(n_steps=4, **flags)
    a, b = np.asarray(first.time_series), np.asarray(second.time_series)
    assert a.tobytes() == b.tobytes()
    assert np.any(a != 0)


@pytest.mark.parametrize('execution', ['run', 'forward'])
@pytest.mark.parametrize('graded', [False, True])
def test_all_supported_preparations_do_not_sample_a_source(execution, graded):
    from dataclasses import replace
    from tests.contracts.test_lumped_terminal_readback import Unsampled
    from tests.contracts.test_lumped_terminal_load_readback import graded_scene
    sim = graded_scene(excite=True) if graded else scene()
    sim._ports[0] = replace(sim._ports[0], waveform=Unsampled())
    for devices in (None, jax.devices('cpu')[:2]):
        report = sim.port_terminal_readback(execution=execution, devices=devices)
        assert report.ports[0].load.application_state == 'applied'


def test_material_gradient_remains_admitted_and_identical_after_readback():
    import jax.numpy as jnp
    import numpy as np
    sim = scene()
    sim.add_probe(sim._ports[0].position, sim._ports[0].component)
    shape = sim._build_grid().shape
    def objective(epsilon):
        result = sim.forward(n_steps=6, eps_override=jnp.full(shape, epsilon),
                             checkpoint=False, skip_preflight=True)
        assert result.time_series.shape == (6, 1)
        return jnp.sum(result.time_series ** 2)
    assert np.asarray(objective(jnp.float32(2.))).item() > 0
    before = jax.grad(objective)(jnp.float32(2.))
    sim.port_terminal_readback(execution='forward')
    after = jax.grad(objective)(jnp.float32(2.))
    assert np.asarray(before).tobytes() == np.asarray(after).tobytes()
    assert np.isfinite(before) and before != 0


def test_independent_red_mutations_restored_green(tmp_path):
    import ast
    import os
    from pathlib import Path
    import shutil
    import subprocess
    import sys
    if os.environ.get('RFX_TERMINAL_MUTATIONS') != '1':
        pytest.skip('explicit bounded mutation verification job')
    target = tmp_path / 'terminal_mutations'
    source_root = Path(__file__).resolve().parents[2]
    target.mkdir()
    shutil.copytree(source_root / 'rfx', target / 'rfx',
        ignore=shutil.ignore_patterns('__pycache__', '*.md', '*.mdx'))
    (target / 'tests' / 'contracts').mkdir(parents=True)
    for source in (source_root / 'tests').glob('*.py'):
        shutil.copyfile(source, target / 'tests' / source.name)
    for name in ('test_lumped_terminal_readback.py', 'test_lumped_terminal_load_readback.py',
                 'test_lumped_terminal_readback_paths.py', '__init__.py'):
        source = source_root / 'tests' / 'contracts' / name
        if source.exists():
            shutil.copyfile(source, target / 'tests' / 'contracts' / name)
    for name in ('conftest.py', 'pyproject.toml'):
        shutil.copyfile(source_root / name, target / name)
    contact = 'tests/contracts/test_lumped_terminal_readback.py'
    load = 'tests/contracts/test_lumped_terminal_load_readback.py'
    cases = [
        ('reader_off', 'rfx/preflight/_registry.py',
         '    ConfigCheck("_validate_cfg_lumped_terminal_contact",\n'
         '                lambda sim, c: sim._validate_cfg_lumped_terminal_contact(c.warn),\n'
         '                "ports"),',
         '', contact + '::test_preflight_local_advisory_is_present_without_global_graph'),
        ('wrong_endpoint', 'rfx/model/terminal_readback.py',
         'n + (a == axis)', 'n + 2 * (a == axis)',
         contact + '::test_only_upper_endpoint_touches_pec_in_both_readers'),
        ('lossy_first', 'rfx/model/terminal_readback.py',
         '            lossy_reasons = [] if local_owners else unavailable.get(key, [])',
         '            lossy_reasons = unavailable.get(key, [])',
         contact + '::test_pec_contacts_take_precedence_over_fr4_at_both_terminals'),
        ('ignore_live_sheet_operator', 'rfx/model/terminal_readback.py',
         '    live_sheet = root.sheet_operator if f0_specs and targets else None',
         '    live_sheet = None',
         contact + '::test_f0_contact_reads_realized_sheet_operator_and_attributes_multiple_sheets'),
        ('conflate_multi_f0_sheets', 'rfx/model/terminal_readback.py',
         '        elif len(f0_specs) == 1 and live_sheet is not None and not isinstance(live_sheet, WallOperator):',
         '        elif live_sheet is not None and not isinstance(live_sheet, WallOperator):',
         contact + '::test_f0_contact_reads_realized_sheet_operator_and_attributes_multiple_sheets'),
        ('primal_for_dual', 'rfx/model/graded_ports.py',
         '                d_perp1, d_perp2 = dual_yj, dual_zk',
         '                d_perp1, d_perp2 = dyj, port_metric(_dz_m[k], _z_host)',
         load + '::test_spacing_step_reads_dual_not_either_adjacent_primal'),
        ('scalar_metric', 'rfx/model/graded_ports.py',
         '            sigma_port = d_parallel / (pe.impedance * d_perp1 * d_perp2)',
         '            sigma_port = 1 / (pe.impedance * float(grid.dx))',
         load + '::test_anisotropic_metrics_all_components'),
        ('wrong_component', 'rfx/model/graded_ports.py',
         '                materials, (i, j, k), sigma_port, pe.component)',
         '                materials, (i, j, k), sigma_port, "ey" if pe.component == "ex" else "ex")',
         load + '::test_anisotropic_metrics_all_components'),
        ('never_applied_stamp', 'rfx/model/materials.py',
         '    sigma_update = tuple(s if p is None else s + p for s, p in zip(sigma, sigma_lumped))',
         '    sigma_update = sigma', load + '::test_bulk_larger_than_load_does_not_mask_its_final_addend'),
    ]
    environment = dict(os.environ, PYTHONDONTWRITEBYTECODE='1')
    for label, filename, original, mutation, node in cases:
        path = target / filename
        source = path.read_text()
        assert original in source, (label, filename)
        changed = source.replace(original, mutation, 1)
        ast.parse(changed, filename=filename)
        try:
            path.write_text(changed)
            red = subprocess.run([sys.executable, '-m', 'pytest', node, '-q', '--tb=short'],
                cwd=target, env=environment, capture_output=True, text=True)
        finally:
            path.write_text(source)
        print(f'MUTATION {label} red rc={red.returncode}\n' + '\n'.join(red.stdout.splitlines()[-12:]), flush=True)
        assert red.returncode == 1 and node.rsplit('::', 1)[1] in red.stdout, red.stdout + red.stderr
        green = subprocess.run([sys.executable, '-m', 'pytest', node, '-q', '--tb=short'],
            cwd=target, env=environment, capture_output=True, text=True)
        print(f'MUTATION {label} restored rc={green.returncode}\n' + '\n'.join(green.stdout.splitlines()[-3:]), flush=True)
        assert green.returncode == 0, green.stdout + green.stderr


@pytest.mark.parametrize('mode', ['plain', 'jvp', 'vmap', 'remat', 'jit'])
def test_existing_cross_trace_fields_are_unchanged_by_readback(mode):
    import jax.numpy as jnp
    import numpy as np
    sim = scene()
    sim.add_probe(sim._ports[0].position, sim._ports[0].component)
    shape = sim._build_grid().shape
    value = jnp.float32(1.75)
    values = jnp.asarray([1.5, 1.75], dtype=jnp.float32)
    def fields(epsilon):
        return sim.forward(n_steps=8, eps_override=jnp.full(shape, epsilon),
                           checkpoint=False, skip_preflight=True).time_series
    reference = (np.stack([np.asarray(fields(v)) for v in values]) if mode == 'vmap'
                 else np.asarray(fields(value)))
    if mode == 'jvp':
        evaluate = lambda: jax.jvp(fields, (value,), (jnp.float32(1),))
    elif mode == 'vmap':
        transformed = jax.vmap(fields)
        evaluate = lambda: transformed(values)
    elif mode == 'remat':
        transformed = jax.checkpoint(fields)
        evaluate = lambda: transformed(value)
    elif mode == 'jit':
        transformed = jax.jit(fields)
        evaluate = lambda: transformed(value)
    else:
        evaluate = lambda: fields(value)
    before = evaluate()
    sim.port_terminal_readback(execution='forward')
    after = evaluate()
    for first, second in zip(jax.tree.leaves(before), jax.tree.leaves(after)):
        a, b = np.asarray(first), np.asarray(second)
        assert a.size > 0 and np.isfinite(a).all() and np.any(a != 0)
        assert a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()
    primal = np.asarray(after[0] if mode == 'jvp' else after)
    peak = float(np.max(np.abs(reference)))
    difference = float(np.max(np.abs(primal.astype(np.float64) - reference.astype(np.float64))))
    assert difference <= 9 * float(np.spacing(np.float32(peak)))
    accumulated = np.sum(primal.astype(np.float64), axis=-2)
    expected_accumulated = np.sum(reference.astype(np.float64), axis=-2)
    accumulated_peak = float(np.max(np.abs(expected_accumulated)))
    accumulated_difference = float(np.max(np.abs(accumulated - expected_accumulated)))
    assert accumulated_difference <= 1e-4 * accumulated_peak


@pytest.mark.parametrize('execution', ['run', 'forward'])
@pytest.mark.parametrize('family', ['coax', 'TF/SF', 'TF/SF graded', 'waveguide', 'Floquet'])
def test_excluded_direct_source_factories_refuse_before_evaluation(monkeypatch, execution, family):
    from rfx.errors import RfxRefusal, RfxUnsupported
    factory_calls = []
    def forbidden(*args, **kwargs):
        factory_calls.append((args, kwargs))
        raise AssertionError('terminal getter evaluated an excluded direct source factory')
    if family == 'coax':
        from tests.contracts.test_coax_port_model_and_drive import scene as coax_scene
        sim = coax_scene()
        monkeypatch.setattr('rfx.model.coax_port._stamp_coax_port_line', forbidden)
    elif family.startswith('TF/SF'):
        mesh = {'dx_profile': [.002] * 8} if family == 'TF/SF graded' else {}
        sim = Simulation(freq_max=10e9, domain=(.016,) * 3, dx=.002,
                         boundary='cpml', cpml_layers=4, **mesh)
        sim.add_tfsf_source()
        monkeypatch.setattr('rfx.sources.tfsf.tfsf_from_declaration', forbidden)
    elif family == 'waveguide':
        import numpy as np
        sim = Simulation(freq_max=20e9, domain=(.030, .020, .010), dx=.001,
                         boundary='cpml', cpml_layers=4)
        sim.add_waveguide_port(.004, y_range=(.002, .018), z_range=(.002, .008),
                               f0=10e9, freqs=np.asarray([10e9]))
        monkeypatch.setattr(sim, '_build_waveguide_port_config', forbidden)
    else:
        sim = Simulation(freq_max=10e9, domain=(.016,) * 3, dx=.002,
                         boundary='cpml', cpml_layers=2)
        sim.add_floquet_port(.008, axis='z', f0=5e9)
        monkeypatch.setattr('rfx.floquet.floquet_port_source', forbidden)
    expected_refusal = RfxRefusal if family == 'waveguide' else RfxUnsupported
    diagnostic_family = 'TF/SF' if family.startswith('TF/SF') else family
    with pytest.raises(expected_refusal, match='port_terminal_readback.*' + diagnostic_family) as refusal:
        sim.port_terminal_readback(execution=execution)
    assert type(refusal.value) is expected_refusal
    if family == 'waveguide':
        assert 'blocking error(s)' in str(refusal.value)
        assert 'waveguide preflight source preparation' in str(refusal.value)
    assert factory_calls == []


@pytest.mark.parametrize('execution', ['run', 'forward'])
def test_coax_mixed_one_cell_keeps_existing_invocation_refusal(execution):
    from tests.contracts.test_coax_port_model_and_drive import scene as coax_scene
    from rfx.errors import RfxUnsupported
    sim = coax_scene()
    sim.add_port((.008, .006, .004), 'ez', impedance=50.)
    expected = 'other excitations' if execution == 'run' else 'no other S-port family'
    with pytest.raises(RfxUnsupported, match=expected):
        sim.port_terminal_readback(execution=execution)


@pytest.mark.parametrize('graded', [False, True])
def test_empty_port_scope_refuses_before_any_step(graded):
    import numpy as np
    from rfx.errors import RfxUnsupported
    profiles = {'dy_profile': np.full(8, .002)} if graded else {}
    sim = Simulation(freq_max=10e9, domain=(.016,) * 3, dx=.002,
                     boundary='pec', cpml_layers=0, **profiles)
    with pytest.raises(RfxUnsupported, match='port_terminal_readback.*without one-cell'):
        sim.port_terminal_readback()
