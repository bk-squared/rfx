"""Whole-grid realization is structural on CPU and a value gate on GPUs."""
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh

from rfx import Simulation, Box, DebyePole
from rfx.boundaries.spec import BoundarySpec
from rfx.geometry.rasterize_grid import unpadded_high_walls
from rfx.materials.lorentz import lorentz_pole
from rfx.model.electric_metrics import stage_forward_materials
from rfx.model.materials import realize_components
from rfx.stepping import slab_setup as setup
from rfx.stepping.slab import Slab
from rfx.stepping.slab_view import stack_and_place, uniform_slab_rows
from tests._stated_plan import stated_plan

pytestmark = pytest.mark.distributed


def test_uniform_pole_coefficients_use_the_owned_input_rows():
    from rfx.core.yee import EPS_0, init_materials

    devices = jax.devices('cpu')[:2]
    if len(devices) < 2:
        pytest.skip('requires two CPU devices')
    sim = Simulation(freq_max=10e9, domain=(.011, .006, .006), dx=.001,
                     boundary='pec')
    grid = sim._build_grid()
    layout = Slab(grid.shape[0], 2)
    mesh = Mesh(np.asarray(devices), ('x',))
    x = np.arange(grid.shape[0], dtype=np.float32)
    eps = np.broadcast_to((2. + x)[:, None, None], grid.shape).copy()
    mats = init_materials(grid.shape)._replace(eps_r=jnp.asarray(eps))
    inputs = stage_forward_materials(mats, layout, mesh)
    poles = [DebyePole(0., 1e-11)]
    masks = [jnp.ones(grid.shape, dtype=bool)]
    coeffs, _ = setup.stage_dispersion(inputs, grid.dt, (poles, masks), grid,
                                       layout, mesh, 'debye', uniform=True)
    cb = np.asarray(coeffs.cb[1])
    for rank, local in ((0, 3), (1, 1)):
        global_x = rank * layout.nx_per_rank + local - 1
        expected = grid.dt / (EPS_0 * (eps[global_x, 2, 2] + eps[global_x - 1, 2, 2]) / 2.)
        np.testing.assert_allclose(cb[rank * layout.nx_local + local, 2, 2],
                                   expected, rtol=1e-6)


def scene(family='plain', scale=1):
    nx, ny, nz = 23 * scale, 12 * scale, 10 * scale
    dx = np.resize(np.array([.89, 1.07, .94, 1.13]), nx) * 1e-3
    dy = np.resize(np.array([.91, 1.09, 1.03]), ny) * 1e-3
    dx[[0, -1]] = dy[[0, -1]] = 1e-3
    xs, ys = np.r_[0., np.cumsum(dx)], np.r_[0., np.cumsum(dy)]
    sim = Simulation(freq_max=15e9, domain=(float(xs[-1]), float(ys[-1]), nz * 1e-3),
                     dx=1e-3, dx_profile=dx, dy_profile=dy, boundary='cpml', cpml_layers=3)
    pole_kw = ({'debye_poles': [DebyePole(.3, 1e-11), DebyePole(.2, 2e-11)]} if family == 'debye'
               else {'lorentz_poles': [lorentz_pole(.3, 2 * np.pi * 3e9, 1e9),
                                      lorentz_pole(.2, 2 * np.pi * 2e9, 2e9)]}
               if family == 'lorentz' else {})
    sim.add_material('board', eps_r=4.4, sigma=.015, **pole_kw)
    sim.add_material('insert', eps_r=2.2)
    corner = 10 * scale
    sim.add(Box((xs[3 * scale], ys[2 * scale], 2e-3 * scale),
                (xs[corner], ys[7 * scale], 8e-3 * scale)), material='board')
    sim.add(Box((xs[corner], ys[7 * scale], 2e-3 * scale),
                (xs[19 * scale], ys[10 * scale], 8e-3 * scale)), material='insert')
    sim.add_source((xs[5 * scale], ys[4 * scale], 4e-3 * scale), 'ez', amplitude_kind='current')
    sim.add_probe((xs[14 * scale], ys[5 * scale], 3e-3 * scale), 'ez')
    grid = sim._build_nonuniform_grid()
    materials, db, lr, _ = sim._assemble_materials_nu(grid)
    corner = int(np.flatnonzero(np.any(np.asarray(materials.eps_r) == np.float32(4.4), axis=(1, 2)))[-1]) + 1
    assert all(corner % Slab(grid.shape[0], count).nx_per_rank != 0 for count in (2, 3)), (
        "The dielectric corner must avoid both two-device and three-device ownership boundaries."
    )
    mu = np.ones(grid.shape, np.float32)
    mu[4 * scale:9 * scale, 3 * scale:8 * scale, 2 * scale:7 * scale] = 1.3
    materials = materials._replace(mu_r=jnp.asarray(mu))
    occupancy = np.zeros(grid.shape, np.float32)
    occupancy[6 * scale:9 * scale, 3 * scale:5 * scale, 3 * scale:6 * scale] = .25
    return SimpleNamespace(sim=sim, grid=grid, materials=materials, occupancy=occupancy,
                           spec=db if family == 'debye' else lr, family=family, corner=corner)


def staged_scene(n, family='plain'):
    devices = jax.devices()[:n]
    if len(devices) < n:
        pytest.skip(f'requires {n} devices')
    s = scene(family)
    s.layout = Slab(s.grid.shape[0], n)
    assert s.corner % s.layout.nx_per_rank != 0
    s.mesh = Mesh(np.asarray(devices), ('x',))
    s.inputs = stage_forward_materials(s.materials, s.layout, s.mesh)
    s.occ = stack_and_place(s.occupancy, uniform_slab_rows(s.layout), s.mesh, outside=0)
    return s


def products(s):
    pole = (None if s.spec is None else setup.stage_dispersion(
        s.inputs, s.grid.dt, s.spec, s.grid, s.layout, s.mesh, s.family))
    mats = setup.realize_materials(s.inputs, s.grid, s.layout, s.mesh, s.occ,
                                  cpml=True, debye=s.family == 'debye', lorentz=s.family == 'lorentz')
    return mats, pole


def build(s):
    pole = (None if s.spec is None else setup.stage_dispersion(
        s.inputs, s.grid.dt, s.spec, s.grid, s.layout, s.mesh, s.family))
    kw = {} if pole is None else {s.family: pole}
    return setup.build_setup(s.grid, s.inputs, s.layout, s.mesh, 2, [], [],
                             measurement=stated_plan(s.grid, [], n_steps=2),
                             occupancy=s.occ, cpml=True, **kw)


def test_cpml_faces_keep_native_depth_and_local_x_rows():
    from rfx.boundaries.cpml import init_cpml

    s = staged_scene(2)
    actual = build(s).carry_init['cpml']
    _, whole = init_cpml(s.grid)
    for name in whole._fields:
        shape = list(getattr(whole, name).shape)
        if name.split('_')[-1][0] == 'x':
            shape[0] *= 2
        else:
            shape[0] = 2 * s.layout.nx_local
        assert getattr(actual, name).shape == tuple(shape), name


@pytest.mark.parametrize('n', [2, 3])
@pytest.mark.parametrize('family', ['plain', 'debye', 'lorentz'])
def test_host_products_release_input_layout_copies(n, family):
    s = staged_scene(n, family)
    before = {id(a) for a in jax.live_arrays()}
    result = products(s)
    jax.block_until_ready(result)
    shapes = {s.inputs.eps_r.shape, (1,) + s.inputs.eps_r.shape[1:]}
    retained = [(a.shape, str(a.sharding)) for a in jax.live_arrays()
                if id(a) not in before and a.shape in shapes]
    assert not retained, retained


@pytest.mark.parametrize('n', [2, 3])
@pytest.mark.parametrize('family', ['debye', 'lorentz'])
def test_every_product_matches_per_slab(n, family, monkeypatch):
    """The eager reference avoids rounding changes from an outer jit."""
    s = staged_scene(n, family)
    if s.mesh.devices.flat[0].platform != 'cpu':
        pytest.skip('#2031: on GPU the eager per-slab reference and the traced products differ by rounding at the corners')
    actual = products(s)
    monkeypatch.setattr(setup, '_material_host_device', lambda *args, **kwargs: (None, 'traced inputs'))
    expected = products(s)
    a_leaves = jax.tree_util.tree_flatten_with_path(actual)[0]
    e_leaves = jax.tree_util.tree_flatten_with_path(expected)[0]
    assert [p for p, _ in a_leaves] == [p for p, _ in e_leaves]
    for (index, a), (_, e) in zip(a_leaves, e_leaves):
        if not hasattr(e, 'shape'):
            assert a == e, index
            continue
        assert a.shape == e.shape, index
        assert a.dtype == e.dtype, index
        assert a.sharding == e.sharding, index
        assert np.array_equal(np.asarray(a), np.asarray(e)), index


@pytest.mark.parametrize('n', [2, 3])
def test_owned_components_match_one_device(n):
    """An earlier CPU-host versus GPU realization at the mu_r=1.3 box face differed by one float32 ULP."""
    s = staged_scene(n)
    mu = np.asarray(s.materials.mu_r)
    assert np.all(mu[4:9, 3:8, 2:7] == np.float32(1.3))
    assert np.count_nonzero(mu != 1) == 5 * 5 * 5
    staged = products(s)[0][0]
    whole = realize_components(s.materials, s.grid, periodic=(False,) * 3)
    for name in ('eps_update', 'sigma_update', 'mu_update'):
        for actual, expected in zip(getattr(staged.components, name), getattr(whole, name)):
            actual, expected = np.asarray(actual), np.asarray(expected)
            for rank in range(n):
                lo = rank * s.layout.nx_per_rank
                hi = min((rank + 1) * s.layout.nx_per_rank, s.grid.shape[0])
                start = rank * s.layout.nx_local + s.layout.ghost_width
                a, e = actual[start:start + hi - lo], expected[lo:hi]
                if name == 'mu_update' and s.mesh.devices.flat[0].platform == 'gpu':
                    assert a.dtype == e.dtype == np.float32
                    np.testing.assert_array_max_ulp(a, e, maxulp=1)
                else:
                    assert np.array_equal(a, e), (name, rank)
                if name == 'mu_update' and lo < 9 and hi > 4:
                    assert np.any(e != 1), 'owned comparison must read the magnetic box'


def test_concrete_widths_are_divided_on_the_host(monkeypatch):
    """A GPU's quotient can miss the host's by one bit, and jax.checkpoint traces every jnp value."""
    from rfx.core import yee

    s = staged_scene(2)
    traced = []
    original = yee._width_fraction

    def observe(lo, d, array_module=jnp):
        traced.append(any(isinstance(v, jax.core.Tracer) for v in (lo, d)))
        return original(lo, d, array_module)

    monkeypatch.setattr(yee, '_width_fraction', observe)
    products(s)
    assert traced and not any(traced)


def wall_scene(n):
    """A dielectric running into the high-x PMC wall of a graded closed box (#1966)."""
    devices = jax.devices()[:n]
    if len(devices) < n:
        pytest.skip(f'requires {n} devices')
    nx, ny, nz = 23, 12, 10
    dx = np.resize(np.array([.89, 1.07, .94, 1.13]), nx) * 1e-3
    dy = np.resize(np.array([.91, 1.09, 1.03]), ny) * 1e-3
    dx[[0, -1]] = dy[[0, -1]] = 1e-3
    xs, ys = np.r_[0., np.cumsum(dx)], np.r_[0., np.cumsum(dy)]
    sim = Simulation(freq_max=15e9, domain=(float(xs[-1]), float(ys[-1]), nz * 1e-3),
                     dx=1e-3, dx_profile=dx, dy_profile=dy,
                     boundary=BoundarySpec(x='pmc', y='pec', z='pec'), cpml_layers=0)
    sim.add_material('insert', eps_r=2.2)
    sim.add(Box((xs[15], ys[3], 2e-3), (xs[-1], ys[9], 8e-3)), material='insert')
    grid = sim._build_nonuniform_grid()
    materials = sim._assemble_materials_nu(grid)[0]
    s = SimpleNamespace(grid=grid, materials=materials, layout=Slab(grid.shape[0], n),
                        mesh=Mesh(np.asarray(devices), ('x',)))
    s.inputs = stage_forward_materials(materials, s.layout, s.mesh)
    s.occ = stack_and_place(np.zeros(grid.shape, np.float32), uniform_slab_rows(s.layout), s.mesh, outside=0)
    return s


@pytest.mark.parametrize('n', [2, 3])
@pytest.mark.parametrize('route', ['whole_grid', 'per_slab'])
def test_owned_components_take_the_high_wall(n, route, monkeypatch):
    s = wall_scene(n)
    assert unpadded_high_walls(s.grid)[0], 'the scene must have an unpadded high-x wall'
    whole = realize_components(s.materials, s.grid, periodic=(False,) * 3)
    blind = realize_components(s.materials, s.grid, periodic=(False,) * 3, high_wall=(False,) * 3)
    assert any(not np.array_equal(np.asarray(a)[-1], np.asarray(b)[-1])
               for a, b in zip(whole.eps_update, blind.eps_update))
    host_reads = []
    original = setup._host_products
    monkeypatch.setattr(setup, '_host_products', lambda *args: host_reads.append(1) or original(*args))
    staged = setup.realize_materials(s.inputs, s.grid, s.layout, s.mesh, s.occ, cpml=False,
                                     debye=route == 'whole_grid')[0]
    assert bool(host_reads) == (route == 'whole_grid')
    for actual, expected in zip(staged.components.eps_update, whole.eps_update):
        actual, expected = np.asarray(actual), np.asarray(expected)
        for rank in range(n):
            lo = rank * s.layout.nx_per_rank
            hi = min(lo + s.layout.nx_per_rank, s.grid.shape[0])
            start = rank * s.layout.nx_local + s.layout.ghost_width
            assert np.array_equal(actual[start:start + hi - lo], expected[lo:hi]), (route, rank)


@pytest.mark.parametrize('n', [2, 3])
def test_non_addressable_input_keeps_slab_views(n, monkeypatch):
    s = staged_scene(n, 'debye')
    target = s.inputs.eps_r
    array_type = type(target)
    addressable = array_type.is_fully_addressable
    monkeypatch.setattr(array_type, 'is_fully_addressable', property(
        lambda a: False if a is target else addressable.__get__(a, array_type)))
    calls = []
    original = setup.realize_components

    def observe(*args, **kwargs):
        calls.append(kwargs.get('view'))
        return original(*args, **kwargs)

    def forbidden(*args, **kwargs):
        raise AssertionError('non-addressable input reached a host read')

    monkeypatch.setattr(setup, 'realize_components', observe)
    monkeypatch.setattr(setup, '_whole_material_rows', forbidden)
    monkeypatch.setattr(jax, 'local_devices', forbidden)
    result = build(s)
    assert result.materials_realized == 'per_slab'
    assert result.materials_realized_reason == 'multi-process'
    assert calls and all(view is not None for view in calls)


def test_multi_process_mesh_never_probes_cpu(monkeypatch):
    mesh = SimpleNamespace(devices=np.asarray([
        SimpleNamespace(process_index=0), SimpleNamespace(process_index=1)]))

    def forbidden(*args, **kwargs):
        raise AssertionError('multi-process mesh probed CPU')

    monkeypatch.setattr(jax, 'local_devices', forbidden)
    assert setup._material_host_device(np.ones(1), mesh=mesh) == (None, 'multi-process')


@pytest.mark.parametrize('n', [2, 3])
def test_float64_cells_give_the_one_device_record(n):
    devices = jax.devices()[:n]
    if len(devices) < n:
        pytest.skip(f'requires {n} devices')
    with jax.enable_x64(True):
        s = scene()
        eps = jnp.asarray(1 + 2 * np.random.default_rng(1).random(s.grid.shape))
        assert eps.dtype == jnp.float64

        def record(**lane):
            return np.asarray(s.sim.forward(eps_override=eps, n_steps=100, skip_preflight=True, **lane).time_series)

        one, several = record(), record(distributed=True, devices=devices)
    assert np.max(np.abs(one)) > 0
    np.testing.assert_array_equal(several, one)
