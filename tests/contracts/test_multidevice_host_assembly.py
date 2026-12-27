"""Host assembly owns every whole-grid setup array outside the CPU mesh."""
from dataclasses import fields, is_dataclass
import os
import json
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


def pin(committed_declaration=False, *, graded_override=False, numpy_devices=False, frequency_sheet=False, graded=False):
    """Count from sharding metadata; retain only weak entry references and scalars."""
    from tests.contracts.test_multidevice_setup_boundary import scene, call_sim
    devices = jax.devices('cpu')
    host, mesh = devices[0], devices[1:3]
    marks, exits, override_checks, moved_overrides = [], [], [], []
    override_consumers = {}
    coefficient_marks = set()
    sheet_cuts = []
    weighted_pairs = []
    with jax.default_device(devices[1]):
        sim = scene('lumped_port', 'graded' if graded_override or graded else 'uniform')
        from rfx import Box
        sim.add_thin_conductor(Box((.012, .003, .003), (.012, .009, .009)),
                               sigma_bulk=1000., thickness=1e-5,
                               **({'surface_impedance_f0': 5e9} if frequency_sheet else {}))
        if committed_declaration:
            sim.add_material('caller', eps_r=jax.device_put(
                np.full(sim._build_grid().shape, 2., np.float32), devices[1]))
            sim.add(Box((.008, .003, .003), (.018, .009, .009)), material='caller')
        original_materials = sim._materials
        caller_array = sim._materials['caller'].eps_r if committed_declaration else None
        grid = sim._build_nonuniform_grid() if graded_override or graded else sim._build_grid()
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
            if event == 'call' and module == 'rfx.model.materials' and name == 'with_components':
                from rfx.model._drive_window import DriveWindow
                if isinstance(frame.f_locals['view'], DriveWindow):
                    material = frame.f_locals['materials']
                    for a in jax.tree.leaves(material):
                        if isinstance(a, jax.Array):
                            assert a.size <= 8
                            assert a.sharding.device_set == {devices[1]}
                    mark('device-window-realization')
                    coefficient_marks.add('device-window-realization')
            if (event == 'return' and module == 'rfx.stepping.slab_sheets'
                    and name == 'cut_sheets' and arg is not None):
                layout = frame.f_locals['layout']
                context = frame.f_locals['context']
                rows = (np.arange(layout.n_devices)[:, None] * layout.nx_per_rank
                        + np.arange(layout.nx_local)[None, :] - layout.ghost_width).ravel()
                inside = (rows >= 0) & (rows < grid.nx)
                loaded = 0
                for axis, whole, part in zip('xyz', context.sigma_sheet, arg.sigma_sheet, strict=True):
                    mask = getattr(context, 'mask_e' + axis)
                    if mask is None or not np.any(np.asarray(mask)):
                        assert part is None
                        continue
                    source = np.asarray(whole)
                    expected = np.zeros((rows.size, grid.ny, grid.nz), dtype=source.dtype)
                    expected[inside] = source[rows[inside]]
                    np.testing.assert_array_equal(np.asarray(part), expected)
                    assert part.sharding.device_set == set(mesh)
                    loaded += 1
                assert loaded
                sheet_cuts.append(id(arg))
            if (event == 'return' and module == 'rfx.core.yee' and name == 'cell_component_e_materials'
                    and frame.f_locals['device'] is not None and not graded_override):
                material = frame.f_locals['materials']
                cell = tuple(frame.f_locals['cell'])
                axis = ('ex', 'ey', 'ez').index(frame.f_locals['component'])
                transverse = [a for a in range(3) if a != axis]
                indices = []
                for first, second in ((0, 0), (1, 0), (0, 1), (1, 1)):
                    index = list(cell)
                    index[transverse[0]] = max(0, index[transverse[0]] - first)
                    index[transverse[1]] = max(0, index[transverse[1]] - second)
                    indices.append(tuple(index))
                expected = []
                for value, stamps in ((material.eps_r, material.eps_r_lumped),
                                      (material.sigma, material.sigma_lumped)):
                    parts = (None,) * 3 if stamps is None else stamps
                    cells_at_edge = []
                    for index in indices:
                        total = None
                        for part in parts:
                            if part is not None:
                                scalar = np.asarray(part)[index]
                                total = scalar if total is None else total + scalar
                        scalar = np.asarray(value)[index]
                        cells_at_edge.append(scalar if total is None else scalar - total)
                    v = cells_at_edge
                    if graded:
                        fractions = []
                        for transverse_axis in transverse:
                            widths = np.asarray(grid.cells(transverse_axis), dtype=np.asarray(value).dtype)
                            index = cell[transverse_axis]
                            hi = widths[index]
                            lo = widths[max(index - 1, 0)]
                            fractions.append(hi / (lo + hi))
                        upper = v[1] + (v[0] - v[1]) * fractions[0]
                        lower = v[3] + (v[2] - v[3]) * fractions[0]
                        mean = lower + (upper - lower) * fractions[1]
                    else:
                        mean = ((v[0] + v[1]) + (v[2] + v[3])) * np.float32(.25)
                    if parts[axis] is not None:
                        mean = mean + np.asarray(parts[axis])[cell]
                    expected.append(mean)
                film = material.sigma_film
                if film is not None and film[axis] is not None:
                    expected[1] = expected[1] + np.asarray(film[axis])[cell]
                for value, scalar in zip(arg, expected):
                    assert np.asarray(value).tobytes() == np.asarray(scalar).tobytes()
                coefficient_marks.add('independent-four-cell-operands')
            if (event == 'call' and module == 'rfx.core.yee' and name == 'cell_component_e_materials'
                    and frame.f_locals['device'] is not None):
                assert frame.f_locals['device'] == devices[1]
                coefficient_marks.add('cell-gather')
            if event == 'call' and module == 'rfx.core.yee' and name == '_edge_mean_pair':
                values = (frame.f_locals['lo'], frame.f_locals['hi'])
                parent = frame.f_back
                owner = parent.f_back if parent is not None else None
                if (parent is not None and parent.f_code.co_name == 'mean4'
                        and owner is not None and owner.f_code.co_name == 'cell_component_e_materials'
                        and owner.f_locals['device'] is not None):
                    assert owner.f_locals['device'] == devices[1]
                    assert all(getattr(a, 'ndim', None) == 0 and a.sharding.device_set == {devices[1]} for a in values)
                    weighted_pairs.append(tuple(float(np.asarray(a)) for a in values))
                    coefficient_marks.add('device-four-cell-mean')
                    coefficient_marks.add('device-weighted-pair')
            if event == 'call' and module == 'rfx.core.yee' and name == '_edge_mean_four':
                values = frame.f_locals['values']
                parent = frame.f_back
                owner = parent.f_back if parent is not None else None
                if ('cell-gather' in coefficient_marks and parent is not None
                        and parent.f_code.co_name == 'mean4'
                        and owner is not None and owner.f_code.co_name == 'cell_component_e_materials'
                        and owner.f_locals['device'] is not None
                        and all(getattr(a, 'ndim', None) == 0 for a in values)):
                    assert all(a.sharding.device_set == {devices[1]} for a in values)
                    coefficient_marks.add('device-four-cell-mean')
            if (event == 'return' and module == 'rfx.materials.thin_conductor'
                    and name == 'sheet_edge_coeffs'):
                context = frame.f_locals['context']
                assert id(context) in sheet_cuts
                components = frame.f_locals['components']
                assert len(arg) == 3
                for c, axis in enumerate('xyz'):
                    mask = getattr(context, 'mask_e' + axis)
                    if mask is None or not np.any(np.asarray(mask)):
                        assert arg[c] is None
                        continue
                    eps_r = components.eps_update[c]
                    sigma = components.sigma_update[c]
                    film = context.sigma_sheet[c]
                    for value in (eps_r, sigma, film, *arg[c]):
                        assert value.shape == mask.shape
                        assert value.sharding.device_set == set(mesh)
                        assert not value.sharding.is_fully_replicated
                    coefficient_marks.add('device-sheet-arithmetic')
                    eps = eps_r * 8.8541878128e-12
                    total = sigma + film
                    x = total * grid.dt / eps
                    a = jnp.exp(-x)
                    b = jnp.where(total > 0, -jnp.expm1(-x) / jnp.where(total > 0, total, 1.), grid.dt / eps)
                    for actual, wanted in zip(arg[c][:2], (a, b), strict=True):
                        np.testing.assert_array_equal(np.asarray(actual), np.asarray(wanted))
                    coefficient_marks.add('device-sheet-result')
                    coefficient_marks.add('independent-sheet-coefficients')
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
                    if graded_override or graded else {'prepare_uniform.entry', 'prepare_uniform.exit'})
    if any(tc.surface_impedance_f0 is not None for tc in sim._thin_conductors):
        required.add('sheet_update_coeffs.exit')
    observed = {name for name, _ in marks}
    assert required <= observed, ('missing-setup-marks', sorted(required - observed), sorted(observed))
    if not graded_override and not graded:
        assert {'cell-gather', 'device-four-cell-mean'} <= coefficient_marks, coefficient_marks
    if graded and not graded_override:
        assert 'device-window-realization' in observed
        assert 'device-window-realization' in coefficient_marks
    if not graded_override and not graded:
        assert 'independent-four-cell-operands' in coefficient_marks
    if frequency_sheet:
        assert {'device-sheet-arithmetic', 'device-sheet-result'} <= coefficient_marks, coefficient_marks
    print('WEIGHTED_PAIR_OPERANDS', weighted_pairs, flush=True)
    print('COEFFICIENT_MARKS', sorted(coefficient_marks), flush=True)
    print('SETUP_MARKS', sorted(observed), flush=True)
    assert all(not whole for _, whole in marks), ('whole-grid-on-mesh', marks)
    assert exits and all(ok for _, ok in exits), ('host-commit', exits)


@pytest.mark.parametrize('committed_declaration', [False, True])
def test_host_assembly(committed_declaration, capsys):
    env = dict(os.environ, JAX_PLATFORMS='cpu',
               XLA_FLAGS='--xla_force_host_platform_device_count=3', PYTHONDONTWRITEBYTECODE='1')
    code = ('from tests.contracts.test_multidevice_host_assembly import pin; '
            f'pin({committed_declaration!r})')
    child = subprocess.run([sys.executable, '-c', code], env=env,
                           cwd=Path(__file__).resolve().parents[2],
                           capture_output=True, text=True, timeout=240)
    with capsys.disabled():
        print(child.stdout, flush=True)
    assert child.returncode == 0, child.stdout + child.stderr



def test_host_assembly_ends_before_uniform_step_trace(capsys):
    """A first wrapped step hides admission and matches the plain run bitwise."""
    code = """
from unittest.mock import patch
import jax
import numpy as np
from rfx.model import conductors, host_assembly
from rfx.stepping import slab_wrap, slab_wrap_uniform
from tests.contracts.test_multidevice_setup_boundary import scene

devices = jax.devices('cpu')
assert len(devices) == 3
assembly, drivers, traces = [], [], []
solve = conductors.solve_conductors
run_steps = slab_wrap.run_steps
make_step = slab_wrap_uniform.make_uniform_step

def observe_assembly(*args, **kwargs):
    assembly.append(host_assembly.assembly_device())
    return solve(*args, **kwargs)

def observe_driver(*args, **kwargs):
    drivers.append(host_assembly.assembly_device())
    assert drivers[-1] is None
    return run_steps(*args, **kwargs)

def observe_step(ctx, *args, **kwargs):
    traced = any(isinstance(a, jax.core.Tracer) for a in jax.tree.leaves(ctx.materials))
    traces.append(traced)
    assert traced
    assert host_assembly.assembly_device() is None
    return make_step(ctx, *args, **kwargs)

with jax.default_device(devices[1]):
    with patch.object(conductors, 'solve_conductors', observe_assembly), \
         patch.object(slab_wrap, 'run_steps', observe_driver), \
         patch.object(slab_wrap_uniform, 'make_uniform_step', observe_step):
        distributed = scene('lumped_port', 'uniform').run(
            n_steps=1, devices=devices[1:3], skip_preflight=True, compute_s_params=False)
        jax.block_until_ready(distributed)
    assert assembly == [devices[0]], assembly
    assert drivers and traces and all(traces)
    plain = scene('lumped_port', 'uniform').run(
        n_steps=1, skip_preflight=True, compute_s_params=False)
    for expected, actual in zip(jax.tree.leaves((plain.time_series, plain.state)),
                                jax.tree.leaves((distributed.time_series, distributed.state))):
        expected, actual = np.asarray(expected), np.asarray(actual)
        assert (actual.dtype, actual.shape, actual.tobytes()) == (
            expected.dtype, expected.shape, expected.tobytes())
"""
    env = dict(os.environ, JAX_PLATFORMS='cpu',
               XLA_FLAGS='--xla_force_host_platform_device_count=3', PYTHONDONTWRITEBYTECODE='1')
    child = subprocess.run([sys.executable, '-c', code], env=env,
                           cwd=Path(__file__).resolve().parents[2],
                           capture_output=True, text=True, timeout=240)
    with capsys.disabled():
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



def test_graded_uncommitted_override(capsys):
    """Graded admission commits its local override and preserves the caller's array."""
    env = dict(os.environ, JAX_PLATFORMS='cpu',
               XLA_FLAGS='--xla_force_host_platform_device_count=3', PYTHONDONTWRITEBYTECODE='1')
    code = ('from tests.contracts.test_multidevice_host_assembly import pin; '
            'pin(graded_override=True)')
    child = subprocess.run([sys.executable, '-c', code], env=env,
                           cwd=Path(__file__).resolve().parents[2],
                           capture_output=True, text=True, timeout=240)
    with capsys.disabled():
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


def test_numpy_device_sequence(capsys):
    """A NumPy sequence of devices follows the same multi-device admission."""
    env = dict(os.environ, JAX_PLATFORMS='cpu',
               XLA_FLAGS='--xla_force_host_platform_device_count=3', PYTHONDONTWRITEBYTECODE='1')
    child = subprocess.run([sys.executable, '-c',
                            'from tests.contracts.test_multidevice_host_assembly import pin; pin(numpy_devices=True)'],
                           env=env, cwd=Path(__file__).resolve().parents[2],
                           capture_output=True, text=True, timeout=240)
    with capsys.disabled():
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



def test_waveform_closure_gradient_matches_without_host_admission(capsys):
    """Compare captured-waveform gradients on a mesh excluding the host CPU."""
    env = dict(os.environ, JAX_PLATFORMS='cpu',
               XLA_FLAGS='--xla_force_host_platform_device_count=3', PYTHONDONTWRITEBYTECODE='1')
    code = ('import pytest; from tests.contracts.test_multidevice_host_assembly import waveform_closure_gradient; '
            'm = pytest.MonkeyPatch(); waveform_closure_gradient(m); m.undo()')
    child = subprocess.run([sys.executable, '-c', code], env=env,
                           cwd=Path(__file__).resolve().parents[2],
                           capture_output=True, text=True, timeout=240)
    with capsys.disabled():
        print(child.stdout, flush=True)
    assert child.returncode == 0, child.stdout + child.stderr


@pytest.mark.parametrize('graded', [False, True])
def test_sheet_coefficients_on_devices_after_cut(graded, capsys):
    """Both slab paths calculate sheet coefficients on the host-excluding mesh."""
    env = dict(os.environ, JAX_PLATFORMS='cpu',
               XLA_FLAGS='--xla_force_host_platform_device_count=3', PYTHONDONTWRITEBYTECODE='1')
    child = subprocess.run([sys.executable, '-c',
        'from tests.contracts.test_multidevice_host_assembly import pin; '
        f'pin(frequency_sheet=True, graded={graded!r})'], env=env,
        cwd=Path(__file__).resolve().parents[2], capture_output=True, text=True, timeout=240)
    with capsys.disabled():
        print(child.stdout, flush=True)
    assert child.returncode == 0, child.stdout + child.stderr


def test_registered_pytree_tracer_excludes_host_assembly():
    """A registered non-dataclass input exposes its tracer to admission."""
    from rfx.model.host_assembly import material_host_device

    @jax.tree_util.register_pytree_node_class
    class Input:
        def __init__(self, value):
            self.value = value

        def tree_flatten(self):
            return (self.value,), None

        @classmethod
        def tree_unflatten(cls, metadata, children):
            return cls(*children)

    def probe(value):
        assert material_host_device(jax.devices('cpu')[:2], Input(value)) == (None, 'traced inputs')
        return value

    jax.make_jaxpr(probe)(np.float32(1.))


def test_reachable_container_subclasses_preserve_semantics():
    """Moved material declarations retain list/dict subtype state and aliases."""
    from rfx.model.host_assembly import admit, entry_scope
    from tests.contracts.test_multidevice_setup_boundary import scene

    class Mapping(dict):
        pass

    class Sequence(list):
        pass

    sim = scene('lumped_port', 'uniform')
    devices = jax.devices('cpu')[:2]
    caller = jax.device_put(np.ones(sim._build_grid().shape, np.float32), devices[1])
    sim.add_material('caller', eps_r=caller)
    sim._materials = Mapping(sim._materials)
    sim._materials.label = 'material-map'
    sim._ports = Sequence(sim._ports)
    sim._ports.label = 'port-list'
    sim._extra_inputs = Sequence([sim._materials, caller, caller])
    sim._extra_inputs.label = 'input-list'
    original = sim._extra_inputs
    from rfx.sources.wire_radius import _RadiusContours
    sim._radius_inputs = _RadiusContours((caller, None, None), ((2, (6, 6, 6)),),
                                         shares=((2, (6, 6, 6), (7, 6, 6)),))
    original_radius = sim._radius_inputs

    @entry_scope
    def execute():
        admit(sim, devices)
        assert type(sim._materials) is Mapping and sim._materials.label == 'material-map'
        assert type(sim._extra_inputs) is Sequence and sim._extra_inputs.label == 'input-list'
        assert sim._extra_inputs[0] is sim._materials
        assert sim._extra_inputs[1] is sim._extra_inputs[2]
        assert sim._extra_inputs[1].sharding.device_set == {devices[0]}
        assert sim._ports.label == 'port-list'
        assert type(sim._radius_inputs) is _RadiusContours
        assert sim._radius_inputs.edges == ((2, (6, 6, 6)),)
        assert sim._radius_inputs.shares == ((2, (6, 6, 6), (7, 6, 6)),)
        assert sim._radius_inputs[0] is sim._extra_inputs[1]

    execute()
    assert sim._extra_inputs is original
    assert sim._radius_inputs is original_radius
    assert original[1] is caller and caller.sharding.device_set == {devices[1]}


def committed_waveform():
    """A captured committed operand preserves forward values and derivatives."""
    from contextlib import contextmanager
    from unittest.mock import patch
    from rfx.model import host_assembly
    import importlib
    from tests.contracts.test_multidevice_setup_boundary import scene, call_sim
    execution = importlib.import_module('rfx.api._execute')
    admission = execution.admit_host_assembly
    devices = jax.devices('cpu')
    amplitude = jax.device_put(np.float32(1.), devices[2])
    decisions = []
    placement = host_assembly.solve_placement

    @contextmanager
    def observe():
        with placement() as host:
            decisions.append(None if host is None else str(host))
            yield host

    def objective(value):
        sim = scene('epsilon_box', 'uniform', amplitude=value)
        return jnp.sum(call_sim(sim, 'forward', devices[1:3]).time_series)

    with jax.default_device(devices[1]), patch.object(host_assembly, 'solve_placement', observe):
        with patch.object(execution, 'admit_host_assembly',
                          lambda sim, devices, **kw: admission(sim, devices, **dict(kw, enabled=False))):
            old_concrete = objective(amplitude)
            old = jax.value_and_grad(objective)(amplitude)
        new_concrete = objective(amplitude)
        new = jax.value_and_grad(objective)(amplitude)
    for a, b in zip((*old, old_concrete), (*new, new_concrete)):
        a, b = np.asarray(a), np.asarray(b)
        assert (a.dtype, a.shape, a.tobytes()) == (b.dtype, b.shape, b.tobytes())
    assert amplitude.committed and amplitude.sharding.device_set == {devices[2]}

    assert decisions == [None, None, str(devices[0]), str(devices[0])], decisions
    print('COMMITTED_WAVEFORM', dict(decisions=decisions,
        old_value=float(np.asarray(old_concrete)), new_value=float(np.asarray(new_concrete)),
        old_gradient=float(np.asarray(old[1])), new_gradient=float(np.asarray(new[1]))), flush=True)


def test_committed_waveform_closure(capsys):
    """Exercise a captured committed waveform array on a host-excluding mesh."""
    env = dict(os.environ, JAX_PLATFORMS='cpu',
               XLA_FLAGS='--xla_force_host_platform_device_count=3', PYTHONDONTWRITEBYTECODE='1')
    child = subprocess.run([sys.executable, '-c',
        'from tests.contracts.test_multidevice_host_assembly import committed_waveform; committed_waveform()'],
        env=env, cwd=Path(__file__).resolve().parents[2], capture_output=True, text=True, timeout=240)
    with capsys.disabled():
        print(child.stdout, flush=True)
    assert child.returncode == 0, child.stdout + child.stderr


def test_unorderable_dict_subclass_leaves_host_admission_closed(monkeypatch):
    """Unsupported dictionary keys leave declarations and overrides untouched."""
    from collections import defaultdict
    from rfx.model import host_assembly
    from tests.contracts.test_multidevice_setup_boundary import scene

    sim = scene('lumped_port', 'uniform')
    devices = jax.devices('cpu')[:2]
    assert len(devices) == 2
    first, second, override = object(), object(), object()
    factory = lambda: None
    inputs = defaultdict(factory, {0: first, 'metadata': second})
    sim._extra_inputs = inputs
    materials = sim._materials

    def forbidden(*args, **kwargs):
        pytest.fail('unsupported container reached host placement or grid construction')

    monkeypatch.setattr(host_assembly, 'host_cpu_device', forbidden)
    monkeypatch.setattr(sim, '_build_grid', forbidden)
    assert host_assembly.material_host_device(devices, inputs) == (None, 'unsupported container')

    @host_assembly.entry_scope
    def execute():
        admitted, moved = host_assembly.admit(sim, devices, overrides=(override,))
        assert admitted is sim and moved[0] is override
        assert host_assembly._DECISION.get() is None
        assert sim._materials is materials and sim._extra_inputs is inputs

    execute()
    assert list(inputs) == [0, 'metadata']
    assert inputs[0] is first and inputs['metadata'] is second
    assert inputs.default_factory is factory


def test_coefficient_device_uses_first_local_without_configured_device(monkeypatch):
    """The fallback returns the first independently supplied local object."""
    from rfx.model.host_assembly import coefficient_device
    devices = [object(), object()]
    monkeypatch.setattr(jax, 'local_devices', lambda: devices)
    with jax.default_device(None):
        assert coefficient_device() is devices[0]


def test_coefficient_device_preserves_configured_device(monkeypatch):
    """An explicit Device is returned without asking for fallback devices."""
    from rfx.model.host_assembly import coefficient_device
    device = jax.devices('cpu')[1]

    def forbidden():
        pytest.fail('configured Device queried fallback devices')

    monkeypatch.setattr(jax, 'local_devices', forbidden)
    with jax.default_device(device):
        assert coefficient_device() is device


def test_coefficient_device_names_platform_string_refusal(monkeypatch):
    """A configured platform name raises the named error before device lookup."""
    from rfx.model.host_assembly import coefficient_device

    def forbidden():
        pytest.fail('platform string queried fallback devices')

    monkeypatch.setattr(jax, 'local_devices', forbidden)
    with jax.default_device('cpu'):
        with pytest.raises(ValueError) as caught:
            coefficient_device()
    assert str(caught.value) == (
        "coefficient_device() requires a Device or None for jax_default_device; "
        "got platform string 'cpu'.")


def test_assembly_device_reads_isolated_context():
    """Read exact context-local identities without changing the caller's decision."""
    from contextvars import Context
    from rfx.model import host_assembly

    caller = host_assembly._DECISION.get()
    marker = object()
    context = Context()
    assert context.run(host_assembly.assembly_device) is None
    token = context.run(host_assembly._DECISION.set, marker)
    try:
        assert context.run(host_assembly.assembly_device) is marker
        assert Context().run(host_assembly.assembly_device) is None
        assert host_assembly._DECISION.get() is caller
    finally:
        context.run(host_assembly._DECISION.reset, token)
    assert context.run(host_assembly.assembly_device) is None
    assert host_assembly._DECISION.get() is caller


def test_platform_string_matches_excluded_run_outcome(monkeypatch, capsys):
    """Platform strings bypass host effects and match an explicitly excluded run."""
    from rfx.model import host_assembly
    from tests.contracts.test_multidevice_setup_boundary import scene

    sim = scene('lumped_port', 'uniform')
    devices = jax.devices('cpu')[1:3]
    original = sim._materials

    def forbidden(*args, **kwargs):
        pytest.fail('platform string reached host effects')

    with monkeypatch.context() as patch:
        patch.setattr(host_assembly, 'host_cpu_device', forbidden)
        patch.setattr(sim, '_build_grid', forbidden)
        with jax.default_device('cpu'), host_assembly.execution_context() as context:
            admitted, overrides = context.run(host_assembly.admit, sim, devices)
            assert admitted is sim and overrides == ()
            assert context.run(host_assembly.assembly_device) is None
            assert sim._materials is original
    root = Path(__file__).resolve().parents[2]
    code = """
import hashlib, json, sys
sys.path.insert(0, sys.argv[1])
import jax
import numpy as np
from rfx import Simulation, GaussianPulse
if sys.argv[2] == 'excluded':
    import importlib
    from functools import partial
    entry = importlib.import_module('rfx.runners.run')
    entry.admit_host_assembly = partial(entry.admit_host_assembly, enabled=False)
with jax.default_device('cpu'):
    sim = Simulation(freq_max=10e9, domain=(.024, .012, .012), dx=.001,
                     boundary='pec', cpml_layers=0, snap='declared')
    sim.add_port((.006, .006, .006), 'ez', impedance=50.,
                 waveform=GaussianPulse(f0=5e9, bandwidth=.8))
    sim.add_probe((.013, .005, .007), 'ez')
    try:
        result = sim.run(n_steps=2, devices=jax.devices('cpu')[1:3],
                         skip_preflight=True, compute_s_params=False)
    except Exception as error:
        outcome = dict(error=type(error).__name__, message=str(error))
    else:
        value = np.asarray(result.time_series)
        outcome = dict(dtype=str(value.dtype), shape=value.shape,
                       sha256=hashlib.sha256(value.tobytes()).hexdigest())
print('PLATFORM_OUTCOME ' + json.dumps(outcome), flush=True)
"""
    env = dict(os.environ, JAX_PLATFORMS='cpu',
               XLA_FLAGS='--xla_force_host_platform_device_count=3', PYTHONDONTWRITEBYTECODE='1')
    outcomes = []
    for label in ('natural', 'excluded'):
        child = subprocess.run([sys.executable, '-c', code, str(root), label], cwd=root,
                               env=env, capture_output=True, text=True, timeout=240)
        with capsys.disabled():
            print('PLATFORM_RUN', label, child.returncode, child.stdout, child.stderr, flush=True)
        assert child.returncode == 0, child.stdout + child.stderr
        outcomes.append(json.loads(next(line.removeprefix('PLATFORM_OUTCOME ')
            for line in child.stdout.splitlines() if line.startswith('PLATFORM_OUTCOME '))))
    assert outcomes[0] == outcomes[1], outcomes


def _seen_by_uniform_overrides(monkeypatch):
    """Record the override and the admission where the uniform slab runner applies them."""
    from rfx.model import host_assembly, overrides
    apply, seen = overrides.apply_material_overrides, []

    def observe(materials, **kwargs):
        seen.append((kwargs['eps_override'], host_assembly.assembly_device()))
        return apply(materials, **kwargs)
    monkeypatch.setattr(overrides, 'apply_material_overrides', observe)
    return seen


@pytest.mark.parametrize('committed', [False, True])
def test_uniform_override_joins_the_host_materials(committed, monkeypatch):
    from tests.contracts.test_multidevice_setup_boundary import scene
    devices = jax.devices('cpu')[:2]
    sim = scene('lumped_port', 'uniform')
    with jax.default_device(devices[1]):
        eps = jnp.full(sim._build_grid().shape, 2., dtype=jnp.float32)
    if committed:
        eps = jax.device_put(eps, devices[1])
    options = dict(n_steps=16, eps_override=eps, skip_preflight=True)
    one = sim.forward(**options)
    seen = _seen_by_uniform_overrides(monkeypatch)
    many = sim.forward(distributed=True, devices=devices, **options)
    (applied, host), = seen
    assert host == devices[0]
    assert applied.committed and applied.sharding.device_set == {host}
    assert eps.committed is committed and eps.sharding.device_set == {devices[1]}
    peak = np.max(np.abs(np.asarray(one.time_series)))
    assert peak > 0
    assert np.max(np.abs(np.asarray(one.time_series) - np.asarray(many.time_series))) <= 9 * np.spacing(peak)


def test_uniform_traced_override_keeps_host_assembly_closed(monkeypatch):
    from tests.contracts.test_multidevice_setup_boundary import scene
    from rfx.runners.distributed_v2 import run_distributed
    sim = scene('lumped_port', 'uniform')
    eps = jnp.full(sim._build_grid().shape, 2., dtype=jnp.float32)
    seen = _seen_by_uniform_overrides(monkeypatch)
    slope = jax.grad(lambda x: jnp.sum(run_distributed(
        sim, n_steps=16, devices=jax.devices('cpu')[:2], eps_override=x).time_series ** 2))(eps)
    assert [host for _, host in seen] == [None]
    assert np.isfinite(slope).all() and np.any(slope)


def test_msl_preparation_and_drive_assemble_on_host():
    from rfx.model.host_assembly import assembly_device
    from tests._multi_device_scene import host_devices
    from tests.contracts.test_msl_live_substrate import _model, FREQS

    host, first, second = host_devices(3)
    placements = []

    def observe(frame, event, result):
        if event == "return" and frame.f_code.co_name == "_assemble_materials" and result is not None:
            placements.append((assembly_device(), result[0].eps_r.sharding.device_set))

    with jax.default_device(first):
        sim = _model(2.2, precision="float32")
        old = sys.getprofile()
        try:
            sys.setprofile(observe)
            sim.compute_msl_s_matrix(freqs=FREQS, n_steps=50, devices=[first, second])
        finally:
            sys.setprofile(old)
        assert jax.config.jax_default_device == first
        assert assembly_device() is None
    assert len(placements) >= 2
    assert all(pair == (host, {host}) for pair in placements), placements
