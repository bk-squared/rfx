"""Drive windows retain whole-grid component operand and coefficient bytes."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx import Box, DebyePole, GaussianPulse, Simulation
from rfx.materials.lorentz import lorentz_pole
from rfx.model import materials as model
from rfx.model import _drive_window as windows
from rfx.model import host_assembly


def identical(actual, expected):
    """Compare actual array placement, dtype, shape and every stored byte."""
    assert isinstance(actual, jax.Array) and isinstance(expected, jax.Array)
    assert actual.sharding.device_set == expected.sharding.device_set
    a, b = np.asarray(actual), np.asarray(expected)
    assert (a.dtype, a.shape, a.tobytes()) == (b.dtype, b.shape, b.tobytes()), 'windowed operand bytes'
    return dict(dtype=str(a.dtype), shape=a.shape, actual=a.tobytes().hex(),
                expected=b.tobytes().hex(), device=str(actual.sharding))


@pytest.mark.parametrize('case', ['uniform_edge', 'graded_stamped_edge',
                                 'inside_debye', 'inside_lorentz', 'mixed_edge',
                                 'low_x', 'high_x', 'low_y', 'high_y', 'low_z', 'high_z'])
def test_windowed_operands_and_cb(case, monkeypatch, capsys):
    """Compare the admitted drive's actual realization to the uncut reference."""
    devices = jax.devices('cpu')
    assert len(devices) >= 2
    graded = case != 'uniform_edge'
    profile = np.array([.001] * 5 + [.0009, .0011] * 3 + [.001] * 5)
    sim = Simulation(freq_max=10e9, domain=(.016, .012, .012), dx=.001,
                     boundary='pec', cpml_layers=0, snap='declared',
                     **({'dx_profile': profile} if graded else {}))
    poles = {}
    if case in ('inside_debye', 'mixed_edge'):
        poles['debye_poles'] = [DebyePole(1.3, 2.1e-11)]
    if case in ('inside_lorentz', 'mixed_edge'):
        poles['lorentz_poles'] = [lorentz_pole(.7, 2.3e10, 1.2e9, relative=True)]
    sim.add_material('block', eps_r=3.7, sigma=.037, mu_r=1.2, **poles)
    sim.add(Box((.006, .003, .003), (.013, .009, .009)), material='block')
    position = (.010, .006, .006) if case.startswith('inside_') else (.006, .006, .006)
    sim.add_port(position, 'ez', impedance=57., waveform=GaussianPulse(f0=5e9, bandwidth=.8))
    sim.add_lumped_rlc(position, 'ez', R=113., C=2.3e-14, topology='parallel')
    sim.add_thin_conductor(Box((.006, .003, .003), (.006, .009, .009)),
                           sigma_bulk=713., thickness=1.7e-5)
    sim.add_probe(position, 'ez')
    grid = sim._build_nonuniform_grid() if graded else sim._build_grid()
    from rfx._internal._grid_metric import field_index
    cell = field_index(grid, position, 'ez')
    boundary = case.startswith(('low_', 'high_'))
    if boundary:
        axis = 'xyz'.index(case[-1])
        cell = tuple((0 if case.startswith('low_') else grid.shape[a] - 1)
                     if a == axis else i for a, i in enumerate(cell))
    original_realize = model.with_components
    original_window = windows.WindowedDrive.at
    original_builder = windows.windowed_drive_model
    captured = []
    admitted = []

    def at(carrier, materials, queried):
        local_materials, local_cell = original_window(carrier, materials, queried)
        target = host_assembly.coefficient_device()
        raw = jax.tree.map(lambda a: jax.device_put(a, target), materials._replace(components=None))
        specs = jax.tree.map(lambda a: jax.device_put(a, target) if hasattr(a, 'dtype') else a,
                             (carrier.debye_spec, carrier.lorentz_spec))
        reference_grid = jax.tree.map(
            lambda a: jax.device_put(a, target) if isinstance(a, jax.Array) else a, carrier.grid)
        with jax.default_device(target):
            whole = original_realize(raw, reference_grid, periodic=(False,) * 3,
                debye_spec=specs[0], lorentz_spec=specs[1], field_dtype=carrier.field_dtype)
        comparisons = {}
        for name in ('eps', 'sigma', 'mu', 'eps_update', 'sigma_update', 'mu_update',
                     'upml_eps', 'upml_sigma'):
            comparisons[name] = [identical(a[local_cell], b[tuple(queried)])
                for a, b in zip(getattr(local_materials.components, name), getattr(whole.components, name), strict=True)]
        for family in ('debye', 'lorentz'):
            local = getattr(local_materials.components, family)
            full = getattr(whole.components, family)
            assert (local is None) == (full is None)
            if local is not None:
                comparisons[family] = [identical(a[(slice(None), *local_cell)], b[(slice(None), *queried)])
                    for a, b in zip(jax.tree.leaves(local.coefficients), jax.tree.leaves(full.coefficients), strict=True)]
        for component in ('ex', 'ey', 'ez'):
            a = model.e_update_coefficient_at(local_materials, local_cell, component, grid.dt)
            b = model.e_update_coefficient_at(whole, queried, component, grid.dt)
            comparisons[component + '_cb'] = identical(a, b)
        captured.append((tuple(queried), local_materials.eps_r.shape, str(target),
                         np.asarray(local_materials.components.eps_update[2][local_cell]).tobytes().hex()))
        with capsys.disabled():
            print('WINDOW_ARRAY_BYTES', case, tuple(queried), comparisons, flush=True)
        return local_materials, local_cell

    def builder(*args, **kwargs):
        admitted.append(host_assembly.assembly_device())
        return original_builder(*args, **kwargs)

    monkeypatch.setattr(windows.WindowedDrive, 'at', at)
    monkeypatch.setattr(windows, 'windowed_drive_model', builder)
    if graded and not boundary:
        with jax.default_device(devices[1]):
            sim.run(n_steps=2, devices=devices[:2], skip_preflight=True, compute_s_params=False)
    else:
        from rfx.stepping.slab_lumped import fold
        from rfx.sources.sources import stamp_lumped_sigma
        raw, db, lr, *_ = sim._assemble_materials(grid)
        raw = fold(sim, grid, raw)
        raw = stamp_lumped_sigma(raw, cell, jnp.float32(19.31), 'ez')
        carrier = original_builder(raw, grid, db, lr, field_dtype=jnp.float32)
        carrier.components.at(carrier, cell)
    assert captured, 'windowed operand bytes were not compared to whole-grid realization'
    if graded and not boundary:
        assert admitted and all(d is not None for d in admitted)
    assert any(c == tuple(cell) for c, *_ in captured)
    assert all(all(n <= 2 for n in shape) for _, shape, *_ in captured)
    with capsys.disabled():
        print('WINDOW_OPERANDS', case, captured, flush=True)


@pytest.mark.parametrize('field', ['eps_r', 'sigma_lumped', 'debye_spec'])
def test_window_refuses_uncuttable_named_leaf(field, monkeypatch):
    """Unknown spatial arrays are refused by path before any whole-leaf placement."""
    from types import SimpleNamespace
    from rfx.core.yee import MaterialArrays
    from rfx.stepping import slab

    grid = SimpleNamespace(shape=(5, 4, 3))
    raw = MaterialArrays(*(jnp.ones(grid.shape) for _ in range(3)))
    invalid = jnp.ones((5, 4, 4))
    spec = None
    if field == 'eps_r':
        raw = raw._replace(eps_r=invalid)
        path = '.eps_r'
    elif field == 'sigma_lumped':
        raw = raw._replace(sigma_lumped=(None, invalid, None))
        path = '.sigma_lumped[1]'
    else:
        spec = ([DebyePole(1., 1e-11)], [invalid])
        path = '.debye_spec[1][0]'
    placed = []
    original = slab.place

    def place(value, target):
        placed.append(getattr(value, 'shape', None))
        assert value is not invalid
        return original(value, target)

    monkeypatch.setattr(slab, 'place', place)
    with pytest.raises(ValueError) as caught:
        windows.WindowedDrive(grid, spec, None, jnp.float32).at(raw, (2, 2, 1))
    assert path in str(caught.value)
    assert 'cannot safely cut' in str(caught.value)
    assert all(shape == () or all(n <= 2 for n in shape) for shape in placed)
    print('WINDOW_NAMED_REFUSAL', field, str(caught.value), flush=True)
