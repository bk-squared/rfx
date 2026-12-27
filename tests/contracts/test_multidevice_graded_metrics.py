"""A moving graded mesh keeps the global Yee metrics at every slab boundary."""
import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import numpy as np
import pytest

from rfx.boundaries.depths import FACES
from rfx.core.jax_utils import is_tracer
from rfx.core.yee import FDTDState
from rfx.model.graded_admission import NominalProfile
from rfx.model.graded_grid import C0, make_nonuniform_grid
from rfx.runners.distributed_nu import build_sharded_nu_grid
from rfx.stepping.rank import mesh_ranks
from rfx.stepping.slab import Slab, cut, place
from rfx.stepping.slab_exchange import exchange_e_yee_shmap, exchange_h_yee_shmap
from tests._multi_device_scene import host_devices

pytestmark = pytest.mark.distributed

_PAIRS = (('x', 10, 11), ('x', 12, 13), ('y', 10, 11), ('y', 12, 13),
          ('z', 6, 7), ('x', 12, 14), ('x', 6, 8), ('x', 19, 21))
_WINDOWS = {'x': ((6, 9), (10, 15), (19, 22)), 'y': (10, 14), 'z': (6, 8)}


def profile_arguments(parameters):
    """Paired cell displacements in metres, with a fixed domain and time step."""
    traced = is_tracer(parameters)
    xp, dtype = (jnp, parameters.dtype) if traced else (np, np.float64)
    parameters = xp.asarray(parameters, dtype=dtype)
    floor = .88e-3
    args = dict(dt=float(.9 / (C0 * np.sqrt(3.) / floor)), dt_min_cell=floor)
    nominal = {}
    for axis, count in zip('xyz', (12, 10, 7)):
        cells = np.array([.9, 1.1] * count) * 1e-3
        cells[[0, -1]] = 1e-3
        shifts = np.zeros((len(cells), len(_PAIRS)))
        for i, (direction, left, right) in enumerate(_PAIRS):
            if axis == direction:
                shifts[left, i], shifts[right, i] = 1., -1.
        delta = xp.sum(xp.asarray(shifts, dtype=dtype) * parameters, axis=1)
        args[f'd{axis}_profile'] = xp.asarray(cells, dtype=dtype) + delta
        nominal[axis] = NominalProfile(cells, _WINDOWS[axis])
    if traced:
        args['nominal_profiles'] = nominal
    return args


def _rows(nx, n):
    per_rank = (nx + n - 1) // n
    starts = np.arange(n) * per_rank
    return (starts[:, None] + np.arange(-1, per_rank + 1)).ravel()


@pytest.mark.parametrize('n', [2, 3])
@pytest.mark.parametrize('layers', [0, 6], ids=['pec', 'cpml'])
@pytest.mark.parametrize('offset', [0., .02e-3])
def test_graded_metric_values_and_tangents(n, layers, offset):
    mesh = Mesh(np.asarray(host_devices(n)), ('x',))

    def grid(p):
        return make_nonuniform_grid((.024, .020), dx=.001, cpml_layers=layers,
                                    pec_faces=None if layers else set(FACES),
                                    **profile_arguments(p))

    def global_metrics(p):
        g = grid(p)
        return (g.inv_dx, g.inv_dx_h, g.dx_arr, g.inv_dy, g.inv_dy_h, g.inv_dz,
                g.inv_dz_h, g.dy_arr, g.dz)

    def distributed_metrics(p):
        g = build_sharded_nu_grid(grid(p), n)
        return (g.inv_dx_global, g.inv_dx_h_global, g.dx_padded, g.inv_dy, g.inv_dy_h,
                g.inv_dz, g.inv_dz_h, g.dy_cells, g.dz_cells,
                cut(g.inv_dx_global, g.layout, 'inv_dx', mesh=mesh),
                cut(g.inv_dx_h_global, g.layout, 'inv_dx_h', mesh=mesh),
                cut(g.dx_padded, g.layout, 'width', mesh=mesh))

    p = jnp.full((len(_PAIRS),), offset, dtype=jnp.float32)
    direction = jnp.arange(1, len(_PAIRS) + 1, dtype=jnp.float32)
    reference = jax.jvp(global_metrics, (p,), (direction,))
    result = jax.jvp(distributed_metrics, (p,), (direction,))
    nx = len(reference[0][0])
    assert nx == 25 + 2 * layers
    pad = -nx % n
    assert pad > 0
    rows = _rows(nx, n)
    if layers:
        seams = np.arange(1, n) * ((nx + pad) // n)
        assert np.all(np.asarray(reference[1][0])[seams] != 0.)
        assert np.all(np.asarray(reference[1][1])[seams - 1] != 0.)
    for tangent, (ref, actual) in enumerate(zip(reference, result)):
        assert ref[1][-1] == 0.
        for slab in actual[-3:]:
            assert len(slab.addressable_shards) == n
            assert slab.sharding.spec == P('x')
        ex, hx = (np.pad(np.asarray(a), (0, pad)) for a in ref[:2])
        widths = np.pad(np.asarray(ref[2]), (0, pad), mode='edge')
        expected = (ex, hx, widths, *ref[3:],
                    np.pad(ex, 1, constant_values=0. if tangent else 1.)[rows + 1],
                    np.pad(hx, 1)[rows + 1], np.pad(widths, 1, mode='edge')[rows + 1])
        for observed, wanted in zip(actual, expected, strict=True):
            assert observed.dtype == np.float32
            assert np.isfinite(np.asarray(observed)).all()
            np.testing.assert_array_equal(observed, wanted)


@pytest.mark.parametrize('n', [2, 3])
@pytest.mark.parametrize('sharded', [False, True])
def test_graded_metric_transpose_sums_ghosts_on_owners(n, sharded):
    mesh = Mesh(np.asarray(host_devices(n)), ('x',))
    layout = Slab(37, n)
    values = jnp.arange(layout.nx_padded if sharded else layout.nx, dtype=jnp.float32)
    if sharded:
        values = place(values, NamedSharding(mesh, P('x')))
    slabs, pullback = jax.vjp(lambda x: cut(x, layout, 'inv_dx', mesh=mesh), values)
    _check_transpose(slabs, pullback, values, n, layout.nx)


@pytest.mark.parametrize('n', [2, 3])
def test_graded_yee_transpose_returns_both_packed_ghosts(n):
    mesh = Mesh(np.asarray(host_devices(n)), ('x',))
    ranks = mesh_ranks(mesh)
    layout = Slab(37, n)
    values = jnp.arange(layout.nx * 4, dtype=jnp.float32).reshape(layout.nx, 4)

    def stage(x):
        slabs = cut(x, layout, 'state', mesh=mesh).reshape(n, layout.nx_local, 4)
        field = slabs.at[:, 0].set(0.).at[:, -1].set(0.).reshape(-1, 1, 1, 4)
        zero = jnp.zeros_like(field[..., 0])
        state = FDTDState(zero, field[..., 0], field[..., 1],
                          zero, field[..., 2], field[..., 3], jnp.int32(0))
        state = exchange_e_yee_shmap(state, mesh, n, ranks=ranks)
        state = exchange_h_yee_shmap(state, mesh, n, ranks=ranks)
        return jnp.stack((state.ey, state.ez, state.hy, state.hz), axis=-1).reshape(-1, 4)

    slabs, pullback = jax.vjp(stage, values)
    _check_transpose(slabs, pullback, values, n, layout.nx, yee=True)


def _check_transpose(slabs, pullback, values, n, nx, *, yee=False):
    rows = _rows(nx, n)
    random = np.random.default_rng(42).permutation(slabs.size).astype(np.float32)
    cotangents = random.reshape(slabs.shape) + 1
    gradient, = pullback(place(cotangents, slabs.sharding))
    if yee:
        local = np.arange(len(rows)) % (len(rows) // n)
        live_e = local != 0
        live_h = local != len(rows) // n - 1
        cotangents = cotangents * np.stack((live_e, live_e, live_h, live_h), axis=1)
    real = (rows >= 0) & (rows < nx)
    expected = np.zeros(values.shape, np.float32)
    np.add.at(expected, rows[real], cotangents[real])
    np.testing.assert_array_equal(gradient, expected)
