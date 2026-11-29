"""Host assembly owns every whole-grid setup array outside the CPU mesh."""
from dataclasses import fields, is_dataclass
import os
from pathlib import Path
import subprocess
import sys
import weakref

import jax
import jax.numpy as jnp
import numpy as np
import pytest

pytestmark = pytest.mark.distributed
PRODUCT_FIELDS = ('materials', 'pec_cells', 'pec_edges', 'assembly', 'sheets',
                  'wires', 'sheet_impedance', 'geometry_masks')


def array_leaves(value, ancestors=()):
    """Inspect concrete containers without entering prepared ownership links."""
    if isinstance(value, jax.Array):
        yield value
        return
    if id(value) in ancestors:
        return
    ancestors = (*ancestors, id(value))
    if is_dataclass(value) and not isinstance(value, type):
        items = (getattr(value, f.name) for f in fields(value)
                 if f.name not in ('grid', 'kernel_context', 'realization_table')
                 and not f.name.startswith('_'))
    elif isinstance(value, dict):
        items = value.values()
    elif isinstance(value, (tuple, list)):
        items = value
    else:
        return
    for item in items:
        yield from array_leaves(item, ancestors)


def pin(committed_declaration=False, *, graded_override=False, numpy_devices=False):
    """Count from sharding metadata; retain only weak entry references and scalars."""
    from tests.contracts.test_multidevice_setup_boundary import scene, call_sim
    devices = jax.devices('cpu')
    host, mesh = devices[0], devices[1:3]
    marks, exits, override_checks, moved_overrides = [], [], [], []
    override_consumers = {}
    with jax.default_device(devices[1]):
        sim = scene('lumped_port', 'graded' if graded_override else 'uniform')
        from rfx import Box
        sim.add_thin_conductor(Box((.012, .003, .003), (.012, .009, .009)),
                               sigma_bulk=1000., thickness=1e-5)
        if committed_declaration:
            sim.add_material('caller', eps_r=jax.device_put(
                np.full(sim._build_grid().shape, 2., np.float32), devices[1]))
            sim.add(Box((.008, .003, .003), (.018, .009, .009)), material='caller')
        original_materials = sim._materials
        caller_array = sim._materials['caller'].eps_r if committed_declaration else None
        grid = sim._build_nonuniform_grid() if graded_override else sim._build_grid()
        caller_override = jnp.full(grid.shape, 2., dtype=jnp.float32) if graded_override else None
        original_override = caller_override
        if graded_override:
            assert not caller_override.committed
            assert caller_override.sharding.device_set == {devices[1]}
        cells = int(grid.nx) * int(grid.ny) * int(grid.nz)
        entry = [weakref.ref(a) for a in jax.live_arrays()]

        def mark(name):
            """Count split spatial shards and every element of replicated arrays."""
            whole = []
            for a in jax.live_arrays():
                if any(a is ref() for ref in entry):
                    continue
                sharding = a.sharding
                split = not sharding.is_fully_replicated and len(sharding.device_set) > 1
                shape = sharding.shard_shape(a.shape)
                count = int(np.prod(shape[-3:] if split and len(shape) >= 3 else shape))
                if count >= cells:
                    whole.extend((str(d), a.shape, str(a.dtype))
                                 for d in sharding.device_set if d in mesh)
            marks.append((name, whole))
            assert not whole, ('whole-grid-on-mesh', name, whole)

        def observe(frame, event, arg):
            """Observe production boundaries without retaining frame or array objects."""
            module = frame.f_globals.get('__name__', '')
            name = frame.f_code.co_name
            if not module.startswith('rfx.'):
                return
            if graded_override and event == 'return' and name == 'move' and frame.f_locals.get('a') is caller_override and arg is not caller_override:
                moved_overrides.append(id(arg))
            if graded_override and event == 'call' and name in ('_auto_preflight', 'execute_from_materials'):
                override = (frame.f_locals['tfsf_material_overrides'][0] if name == '_auto_preflight'
                            else frame.f_locals['eps_override'])
                assert override.committed and override.sharding.device_set == {host}
                override_consumers[name] = id(override)
            if graded_override and event == 'call' and name == 'solve_conductors':
                ancestor = frame.f_back
                while ancestor is not None:
                    if ancestor.f_globals.get('__name__') == 'rfx.runners._distributed_nu_execute':
                        override = ancestor.f_locals['eps_override']
                        assert override.committed and override.sharding.device_set == {host}, (
                            'override-host-commit', override.committed, override.sharding)
                        override_checks.append(True)
                        break
                    ancestor = ancestor.f_back
                else:
                    raise AssertionError('graded solve caller was not observed')
            if event == 'call' and name in ('commit_product', 'prepare_uniform', 'place',
                                             'run_nonuniform_distributed_pec',
                                             'recorded_sharded_call', 'execute_from_materials'):
                mark(name + '.entry')
            if event == 'return' and name == 'fold' and module == 'rfx.stepping.slab_lumped':
                mark('fold.exit')
            if event == 'return' and name in ('solve_conductors', 'kernel_conductors',
                                               'sheet_context', 'prepare_uniform',
                                               'sheet_update_coeffs', 'stage_forward_materials',
                                               'finish_measurement', 'lumped_port_stage', 'stamp_lumped_sigma'):
                mark(name + '.exit')
                if name == 'solve_conductors' and arg is not None:
                    exits.extend((a.shape, bool(a.committed and a.sharding.device_set == {host}))
                                 for field in PRODUCT_FIELDS
                                 for a in array_leaves(getattr(arg, field)) if a.size >= cells)
                    assert exits and all(ok for _, ok in exits), ('host-commit', exits)
        mark('run_entry')
        selected_devices = np.asarray(mesh, dtype=object) if numpy_devices else mesh
        sys.setprofile(observe)
        try:
            result = (call_sim(sim, 'forward', selected_devices, eps_override=caller_override) if graded_override
                      else call_sim(sim, 'run', selected_devices))
            jax.block_until_ready(result)
            if graded_override:
                assert override_checks == [True]
                assert len(moved_overrides) == 1, moved_overrides
                assert override_consumers == dict.fromkeys(('_auto_preflight', 'execute_from_materials'), moved_overrides[0]), override_consumers
                assert caller_override is original_override
                assert not caller_override.committed
                assert caller_override.sharding.device_set == {devices[1]}
            if committed_declaration:
                assert sim._materials is original_materials
                assert sim._materials['caller'].eps_r is caller_array
                assert caller_array.sharding.device_set == {devices[1]}
                assert sim._pf_campaign_ctx is None
        finally:
            sys.setprofile(None)
    required = {'run_entry', 'commit_product.entry', 'solve_conductors.exit',
                'kernel_conductors.exit', 'sheet_context.exit', 'place.entry',
                'finish_measurement.exit',
                'recorded_sharded_call.entry', 'lumped_port_stage.exit',
                'stamp_lumped_sigma.exit', 'fold.exit'}
    required.update({'execute_from_materials.entry', 'run_nonuniform_distributed_pec.entry', 'stage_forward_materials.exit'}
                    if graded_override else {'prepare_uniform.entry', 'prepare_uniform.exit'})
    if any(tc.surface_impedance_f0 is not None for tc in sim._thin_conductors):
        required.add('sheet_update_coeffs.exit')
    observed = {name for name, _ in marks}
    assert required <= observed, ('missing-setup-marks', sorted(required - observed), sorted(observed))
    print('SETUP_MARKS', sorted(observed), flush=True)
    assert all(not whole for _, whole in marks), ('whole-grid-on-mesh', marks)
    assert exits and all(ok for _, ok in exits), ('host-commit', exits)


@pytest.mark.parametrize('committed_declaration', [False, True])
def test_host_assembly(committed_declaration):
    env = dict(os.environ, JAX_PLATFORMS='cpu',
               XLA_FLAGS='--xla_force_host_platform_device_count=3', PYTHONDONTWRITEBYTECODE='1')
    code = ('from tests.contracts.test_multidevice_host_assembly import pin; '
            f'pin({committed_declaration!r})')
    child = subprocess.run([sys.executable, '-c', code], env=env,
                           cwd=Path(__file__).resolve().parents[2],
                           capture_output=True, text=True, timeout=240)
    print(child.stdout, flush=True)
    assert child.returncode == 0, child.stdout + child.stderr



def test_plain_run_does_not_open_host_assembly(monkeypatch):
    """A plain run stays single-device even when several CPU devices are available."""
    from rfx.model import conductors, host_assembly
    from tests.contracts.test_multidevice_setup_boundary import scene
    assert len(jax.devices('cpu')) >= 2
    original = conductors.solve_conductors
    decisions = []

    def observe(*args, **kwargs):
        decisions.append(host_assembly._DECISION.get())
        return original(*args, **kwargs)

    monkeypatch.setattr(conductors, 'solve_conductors', observe)
    scene('lumped_port', 'uniform').run(n_steps=32, skip_preflight=True, compute_s_params=False)
    assert decisions == [None]


@pytest.mark.parametrize('raises', [False, True])
def test_caller_declarations_restored_on_entry_exit(raises):
    """Temporary host declarations restore exact originals on success and failure."""
    from rfx.model.host_assembly import admit, entry_scope
    from tests.contracts.test_multidevice_setup_boundary import scene
    sim = scene('lumped_port', 'uniform')
    devices = jax.devices('cpu')[:2]
    caller = jax.device_put(np.ones(sim._build_grid().shape, np.float32), devices[1])
    sim.add_material('caller', eps_r=caller)
    originals = sim._materials
    unchanged = sim._ports

    @entry_scope
    def execute():
        admitted, overrides = admit(sim, devices)
        assert admitted is sim and overrides == ()
        assert sim._ports is unchanged
        assert sim._materials['caller'].eps_r is not caller
        assert sim._materials['caller'].eps_r.sharding.device_set == {devices[0]}
        sim._host_assembly_test_state = 'written'
        if raises:
            raise RuntimeError('entry failure')

    if raises:
        with pytest.raises(RuntimeError, match='entry failure'):
            execute()
    else:
        execute()
    assert sim._materials is originals and sim._materials['caller'].eps_r is caller
    assert sim._host_assembly_test_state == 'written'



def test_traced_admission_does_not_read_addressability():
    """Traced inputs retain the existing traced-input exclusion reason."""
    from rfx.model.host_assembly import material_host_device

    def probe(value):
        assert material_host_device(jax.devices('cpu')[:2], value) == (None, 'traced inputs')
        return value

    jax.make_jaxpr(probe)(np.float32(1.))



def test_graded_uncommitted_override():
    """Graded admission commits its local override and preserves the caller's array."""
    env = dict(os.environ, JAX_PLATFORMS='cpu',
               XLA_FLAGS='--xla_force_host_platform_device_count=3', PYTHONDONTWRITEBYTECODE='1')
    code = ('from tests.contracts.test_multidevice_host_assembly import pin; '
            'pin(graded_override=True)')
    child = subprocess.run([sys.executable, '-c', code], env=env,
                           cwd=Path(__file__).resolve().parents[2],
                           capture_output=True, text=True, timeout=240)
    print(child.stdout, flush=True)
    assert child.returncode == 0, child.stdout + child.stderr


@pytest.mark.parametrize('raises', [False, True])
def test_entry_preserves_replacement_assignment(raises):
    """Waveform replacement of a moved declaration survives success and failure."""
    from dataclasses import replace
    from tests.contracts.test_multidevice_setup_boundary import scene, call_sim
    sim = scene('lumped_port', 'uniform')
    devices = jax.devices('cpu')[:2]
    caller = jax.device_put(np.ones(sim._build_grid().shape, np.float32), devices[1])
    sim.add_material('caller', eps_r=caller)
    original = sim._materials
    replacement = dict(original)
    pulse = sim._ports[0].waveform
    called = []

    def waveform(t):
        assert sim._materials is not original
        sim._materials = replacement
        sim._host_assembly_test_state = 'replacement'
        called.append(True)
        if raises:
            raise RuntimeError('waveform failure')
        return pulse(t)

    sim._ports[0] = replace(sim._ports[0], waveform=waveform)
    if raises:
        with pytest.raises(RuntimeError, match='waveform failure'):
            call_sim(sim, 'run', devices)
    else:
        call_sim(sim, 'run', devices)
    assert called
    assert sim._materials is replacement
    assert original['caller'].eps_r is caller
    assert caller.sharding.device_set == {devices[1]}
    assert sim._host_assembly_test_state == 'replacement'


def test_numpy_device_sequence():
    """A NumPy sequence of devices follows the same multi-device admission."""
    env = dict(os.environ, JAX_PLATFORMS='cpu',
               XLA_FLAGS='--xla_force_host_platform_device_count=3', PYTHONDONTWRITEBYTECODE='1')
    child = subprocess.run([sys.executable, '-c',
                            'from tests.contracts.test_multidevice_host_assembly import pin; pin(numpy_devices=True)'],
                           env=env, cwd=Path(__file__).resolve().parents[2],
                           capture_output=True, text=True, timeout=240)
    print(child.stdout, flush=True)
    assert child.returncode == 0, child.stdout + child.stderr


def waveform_closure_gradient(monkeypatch):
    """Eager differentiation of a captured waveform keeps the original gradient."""
    from contextlib import contextmanager
    import importlib
    from rfx.model import host_assembly
    from tests.contracts.test_multidevice_setup_boundary import scene, call_sim
    execution = importlib.import_module('rfx.api._execute')
    devices = jax.devices('cpu')
    admission = execution.admit_host_assembly
    placement = host_assembly.solve_placement
    decisions = []

    @contextmanager
    def observe():
        with placement() as host:
            decisions.append(None if host is None else str(host))
            yield host

    def objective(amplitude):
        sim = scene('epsilon_box', 'uniform', amplitude=amplitude)
        return jnp.sum(call_sim(sim, 'forward', devices[1:3]).time_series)

    monkeypatch.setattr(host_assembly, 'solve_placement', observe)
    with jax.default_device(devices[1]):
        monkeypatch.setattr(execution, 'admit_host_assembly',
                            lambda sim, devices, **kwargs: admission(sim, devices, **dict(kwargs, enabled=False)))
        old = np.asarray(jax.grad(objective)(jnp.float32(1.)))
        old_decisions = list(decisions)
        decisions.clear()
        monkeypatch.setattr(execution, 'admit_host_assembly', admission)
        new = np.asarray(jax.grad(objective)(jnp.float32(1.)))
    print('WAVEFORM_GRADIENT', dict(old=old.tolist(), new=new.tolist(),
                                     old_admission=old_decisions, host_admission=decisions), flush=True)
    assert old_decisions == [None]
    assert len(devices) == 3
    assert decisions == [str(devices[0])]
    assert (new.dtype, new.shape, new.tobytes()) == (old.dtype, old.shape, old.tobytes())



def test_waveform_closure_gradient_matches_without_host_admission():
    """Compare captured-waveform gradients on a mesh excluding the host CPU."""
    env = dict(os.environ, JAX_PLATFORMS='cpu',
               XLA_FLAGS='--xla_force_host_platform_device_count=3', PYTHONDONTWRITEBYTECODE='1')
    code = ('import pytest; from tests.contracts.test_multidevice_host_assembly import waveform_closure_gradient; '
            'm = pytest.MonkeyPatch(); waveform_closure_gradient(m); m.undo()')
    child = subprocess.run([sys.executable, '-c', code], env=env,
                           cwd=Path(__file__).resolve().parents[2],
                           capture_output=True, text=True, timeout=240)
    print(child.stdout, flush=True)
    assert child.returncode == 0, child.stdout + child.stderr
