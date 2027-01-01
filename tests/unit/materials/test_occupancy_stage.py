"""The published occupancy factor: one value in every compile context.

The factor is prod(1 - o) over the four cells of an E edge, written as one
subtraction per cell followed by multiplies only. ``reference32`` below is
the same association in NumPy float32 — IEEE arithmetic with no compiler —
and the builder must equal it BITWISE eager, under jit, inside a scan and per
slab. ``reference`` is the float64 product, the independent value. Against
the steps' own in-loop formers (``1 - M``, whose rounding depends on where
they are compiled) the bar is one float32 ULP of 1.0. Ghost values are not
part of the slab contract.
The published product and in-loop 1-M forms differ by at most half a float32 ULP of 1.0 per stage.
"""
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh

from rfx.core.yee import MaterialArrays, init_state
from rfx.model.occupancy import (
    build_edge_keep, publish_occupancy,
)
from tests._stated_plan import stated_plan


def reference(occupancy, periodic=(False, False, False)):
    cells = np.clip(np.asarray(occupancy, np.float64), 0., 1.)
    result = []
    for c in range(3):
        axes = [a for a in range(3) if a != c]
        product = np.ones(cells.shape, np.float64)
        for da in (0, 1):
            for db in (0, 1):
                value = cells.copy()
                for axis, shift in zip(axes, (da, db)):
                    if shift:
                        value = np.roll(value, 1, axis=axis)
                        if not periodic[axis] and cells.shape[axis] != 1:
                            face = [slice(None)] * 3
                            face[axis] = 0
                            value[tuple(face)] = 0.
                product *= 1. - value
        result.append(product)
    return result


ULP1 = float(np.spacing(np.float32(1.0)))


def reference32(occupancy, periodic=(False, False, False), sheets=None):
    """((1-o)(1-o_t1)) * ((1-o_t2)(1-o_t1t2)), t1 < t2, in NumPy float32."""
    occ = np.clip(np.asarray(occupancy, np.float32), np.float32(0), np.float32(1))

    def back(arr, axis):
        out = np.roll(arr, 1, axis=axis)
        if not periodic[axis] and arr.shape[axis] != 1:
            face = [slice(None)] * 3
            face[axis] = 0
            out[tuple(face)] = np.float32(0)
        return out
    one = np.float32(1)
    result = []
    for c in range(3):
        t1, t2 = (t for t in range(3) if t != c)
        b1 = back(occ, t1)
        k = ((one - occ) * (one - b1)).astype(np.float32) * (
            (one - back(occ, t2)) * (one - back(b1, t2))).astype(np.float32)
        k = k.astype(np.float32)
        if sheets is not None:
            k = np.where(np.asarray(sheets[c], bool), np.float32(0), k)
        result.append(k)
    return result


NON_DYADIC = [0.2, 0.37, 'random']


def cells_for(value, shape=(13, 9, 7)):
    if value == 'random':
        return np.random.default_rng(202).uniform(0, .85, shape).astype(np.float32)
    cells = np.zeros(shape, np.float32)
    cells[5:7, 3:6, 2:4] = value
    cells[0, 1:4, 0:2] = value
    return cells


def material(shape):
    return MaterialArrays(jnp.ones(shape), jnp.zeros(shape), jnp.ones(shape))


@pytest.mark.parametrize('periodic', [(False, False, False), (True, False, True)])
@pytest.mark.parametrize('binary', [False, True])
@pytest.mark.parametrize('shape', [(7, 5, 9), (6, 4, 1)])
def test_independent_four_cell_product(shape, binary, periodic):
    cells = np.random.default_rng(194).uniform(-.1, 1.1, shape).astype(np.float32)
    if binary:
        cells = (cells > .5).astype(np.float32)
    actual = build_edge_keep(jnp.asarray(cells), periodic=periodic)
    for got, expected in zip(actual, reference(cells, periodic)):
        if binary:
            np.testing.assert_array_equal(got, expected)
        else:
            np.testing.assert_allclose(got, expected, rtol=0, atol=2.4e-7)
    for got, expected in zip(actual, reference32(cells, periodic)):
        assert np.array_equal(np.asarray(got), expected)


def _contexts(cells, periodic, sheets):
    x = jnp.asarray(cells)
    masks = None if sheets is None else tuple(jnp.asarray(m) for m in sheets)

    def f(v):
        return build_edge_keep(v, periodic=periodic, sheet_edge_masks=masks)

    def in_scan():
        def body(carry, _):
            return carry, f(x + 0.0 * carry)
        return tuple(k[-1] for k in jax.lax.scan(body, jnp.float32(0.), None, length=2)[1])

    def into_field():
        field = jnp.full(x.shape, jnp.float32(0.731))

        def body(carry, _):
            return tuple(c * k for c, k in zip(carry, f(x))), None
        return jax.lax.scan(body, (field,) * 3, None, length=1)[0]
    return {'eager': f(x), 'jit': jax.jit(f)(x), 'in a scan': jax.jit(in_scan)(),
            'into a field in a scan': jax.jit(into_field)()}


def _assert_one_value_in_every_context(value, periodic, with_sheet):
    cells = cells_for(value)
    sheets = None
    if with_sheet:
        sheets = [np.zeros(cells.shape, bool) for _ in range(3)]
        sheets[1][6, 2:7, 1:5] = True
        sheets[2][6, 2:7, 1:5] = True
    expected = reference32(cells, periodic, sheets)
    got = _contexts(cells, periodic, sheets)
    for name in ('eager', 'jit', 'in a scan'):
        for actual, ref in zip(got[name], expected):
            assert np.array_equal(np.asarray(actual), ref), name
    for actual, ref in zip(got['into a field in a scan'], expected):
        assert np.array_equal(np.asarray(actual), (np.float32(0.731) * ref).astype(np.float32))
    for actual, ref in zip(got['eager'], reference(cells, periodic)):
        keep = np.asarray(actual, np.float64)
        if sheets is None:
            np.testing.assert_allclose(keep, ref, rtol=0, atol=2.4e-7)


@pytest.mark.parametrize('with_sheet', [False, True])
@pytest.mark.parametrize('periodic', [(False, False, False), (False, True, True)])
@pytest.mark.parametrize('value', NON_DYADIC)
def test_one_value_in_every_compile_context(value, periodic, with_sheet):
    _assert_one_value_in_every_context(value, periodic, with_sheet)


@pytest.mark.gpu_gate
def test_one_value_in_every_compile_context_on_this_backend():
    """The same bitwise comparison, run on a GPU by the merge train's gate."""
    for value in NON_DYADIC:
        _assert_one_value_in_every_context(value, (False, False, False), False)


@pytest.mark.parametrize('sheet', [False, True])
@pytest.mark.parametrize('comparison', ['graded', 'periodic-translation', 'covered-edge'])
def test_occupancy_records_preserve_lanes_seams_and_covered_edges(comparison, sheet):
    from rfx import Simulation, Box
    from rfx.boundaries.spec import BoundarySpec

    periodic = comparison == 'periodic-translation'
    def scene(graded=False, shift=0, with_sheet=sheet):
        """The sheet spans y so a periodic translation leaves it unchanged."""
        boundary = BoundarySpec(x='pec', y='periodic', z='pec') if periodic else 'pec'
        sim = Simulation(freq_max=15e9, domain=(.008, .006, .004), dx=.001,
                         boundary=boundary, **({'dy_profile': np.full(6, .001)} if graded else {}))
        if with_sheet:
            sim.add(Box((.004, -1., .00065), (.004, 1., .00335)), material='pec')
        y = (0 if periodic else 2) + shift
        sim.add_source((.003, (y % 6) * .001, .001), 'ez', amplitude_kind='field')
        for x, dy, z in ((4, 0, 1), (3, 1, 1), (2, 0, 2)):
            sim.add_probe((x * .001, ((y + dy) % 6) * .001, z * .001), 'ez')
        return sim

    sim = scene()
    grid = sim.freeze_mesh()
    assert grid.shape == (9, 6 if periodic else 7, 5)
    cells = np.random.default_rng(32).uniform(0, .7, grid.shape).astype(np.float32)
    options = dict(n_steps=3, checkpoint=False, skip_preflight=True)
    def record(model, occupancy):
        return np.asarray(model.forward(pec_occupancy_override=jnp.asarray(occupancy), **options).time_series)

    if comparison == 'covered-edge':
        cells[4, 2, 1] = 1.
    expected = record(sim, cells)
    peak = float(np.max(np.abs(expected)))
    assert np.isfinite(expected).all() and peak > 0, 'fixture must excite a live probe'
    if comparison == 'covered-edge':
        actual = expected[:, 0]
        error, bar = float(np.max(np.abs(actual))), 0.
        released = cells.copy()
        released[4, 2, 1] = 0.
        control = float(np.max(np.abs(record(scene(with_sheet=False), released)[:, 0])))
        assert control > 0, 'covered-edge probe is unreachable'
    else:
        twin = scene(graded=comparison == 'graded', shift=2 if periodic else 0)
        assert twin.freeze_mesh().shape == grid.shape
        actual = record(twin, np.roll(cells, 2, axis=1) if periodic else cells)
        error = float(np.max(np.abs(actual - expected)))
        bar = 0. if periodic else 9 * float(np.spacing(np.float32(peak)))
        control = float(np.max(np.abs(record(scene(with_sheet=False), np.zeros_like(cells)) - expected)))
        assert control > 9 * float(np.spacing(np.float32(peak))), 'occupancy/sheet control is unresolved'
    print(f"{comparison} sheet={sheet}: mesh={grid.shape} steps=3 peak={peak:.17g} error={error:.17g} bar={bar:.17g} control={control:.17g}")
    assert error <= bar, f"{comparison} sheet={sheet}: error {error:.17g} exceeds {bar:.17g}"
    if periodic:
        assert actual.tobytes() == expected.tobytes(), 'periodic translation must be bitwise'


def slab_keep(slabs, shape, layout, mesh):
    """The weights the graded slab step reads, from its own per-slab producer."""
    from rfx.nonuniform import make_nonuniform_grid
    from rfx.stepping.slab import cut
    from rfx.stepping.slab_setup import realize_materials
    grid = make_nonuniform_grid(
        ((shape[0] - 1) * .001, (shape[1] - 1) * .001), np.full(shape[2] - 1, .001), .001, cpml_layers=0)
    assert grid.shape == shape
    cells = MaterialArrays(*(cut(v, layout, kind, mesh=mesh)
                             for v, kind in zip(material(shape)[:3], ('eps_r', 'sigma', 'mu_r'))))
    return realize_materials(cells, grid, layout, mesh, slabs, uniform=True)[0].edge_keep


def step_occupancy_on_ones(cells, n_devices):
    """Run the production step, setting E=1 after its E-update shmap.

    Observe at source injection, directly after the occupancy multiply.
    No occupancy arithmetic is implemented by this fixture.
    PEC wall faces are left out so the observation sees only E=1 times the published keep factors.
    """
    import rfx.runners.distributed_nu as nu
    from rfx.nonuniform import make_nonuniform_grid
    from rfx.stepping.slab import Slab, cut
    from rfx.core.yee import FDTDState
    shape = cells.shape
    grid = make_nonuniform_grid(
        ((shape[0] - 1) * .001, (shape[1] - 1) * .001),
        np.full(shape[2] - 1, .001), .001, cpml_layers=0)
    sg = nu.build_sharded_nu_grid(grid, n_devices)
    layout = Slab.from_grid(sg)
    mesh = Mesh(np.asarray(jax.devices('cpu')[:n_devices]), ('x',))
    slabs = cut(jnp.asarray(cells), layout, 'pec_occupancy', mesh=mesh)
    mat = MaterialArrays(*(cut(v, layout, kind, mesh=mesh)
                           for v, kind in zip(material(shape)[:3], ('eps_r', 'sigma', 'mu_r'))))
    import rfx.stepping.graded as graded
    observed = {}
    update = graded.update_e_nu
    inject = graded.inject_drives
    def ones(st, *args, **kwargs):
        st = update(st, *args, **kwargs)
        return st._replace(ex=jnp.ones_like(st.ex), ey=jnp.ones_like(st.ey), ez=jnp.ones_like(st.ez))
    def record(st, *args, **kwargs):
        jax.debug.callback(lambda r, *v: observed.setdefault(int(r), FDTDState(*map(np.asarray, v))),
                           jax.lax.axis_index('x'), *st)
        return inject(st, *args, **kwargs)
    with patch.object(graded, 'update_e_nu', ones), patch.object(graded, 'inject_drives', record), \
            patch.object(graded, 'apply_pec_faces', lambda st, *a, **k: st):
        result = nu.run_nonuniform_distributed_pec(
            sg, mat, None, 1, n_devices=n_devices,
            measurement=stated_plan(sg, [], n_steps=1),
            devices=jax.devices('cpu')[:n_devices], sharded_pec_occupancy=slabs)
        jax.block_until_ready(result)
        jax.effects_barrier()
    assert sorted(observed) == list(range(n_devices))
    return FDTDState(*(np.concatenate([getattr(observed[r], f) for r in range(n_devices)])
                       if f != 'step' else observed[0].step for f in FDTDState._fields))


@pytest.mark.parametrize('n_devices', [2, 3])
def test_slab_owned_rows_match_operator_and_reference(n_devices):
    """A derivative of a product is a sum of products, so gradient equality is to rounding rather than bitwise."""
    if len(jax.devices('cpu')) < n_devices:
        pytest.skip('requires three virtual CPU devices configured before import')
    from rfx.stepping.slab import Slab, cut
    shape = (11, 7, 5)
    cells = np.random.default_rng(202).uniform(0, .85, shape).astype(np.float32)
    cells[0, 2:5, 1:4] = .5
    layout = Slab(shape[0], n_devices)
    cells[layout.nx_per_rank-1:layout.nx_per_rank+1, 1:4, 2:4] = .75
    mesh = Mesh(np.asarray(jax.devices('cpu')[:n_devices]), ('x',))
    slabs = cut(jnp.asarray(cells), layout, 'pec_occupancy', mesh=mesh)
    keeps = slab_keep(slabs, shape, layout, mesh)
    effective = step_occupancy_on_ones(cells, n_devices)
    refs = reference(cells)
    whole = [np.asarray(k) for k in build_edge_keep(jnp.asarray(cells))]
    exact = reference32(cells)
    for c, (component, keep, ref) in enumerate(zip((effective.ex, effective.ey, effective.ez), keeps, refs)):
        for rank, (lo, hi) in enumerate(layout.owned):
            owned = slice(rank * layout.nx_local + 1, rank * layout.nx_local + 1 + hi - lo)
            got = np.asarray(keep)[owned]
            assert np.array_equal(got, whole[c][lo:hi])
            assert np.array_equal(got, exact[c][lo:hi])
            np.testing.assert_array_equal(got, np.asarray(component)[owned])
            np.testing.assert_allclose(np.asarray(component)[owned], ref[lo:hi], rtol=0, atol=2.4e-7)

    def slab_total(v):
        keep = slab_keep(cut(v, layout, 'pec_occupancy', mesh=mesh), shape, layout, mesh)
        total = 0.
        for k in keep:
            for rank, (lo, hi) in enumerate(layout.owned):
                total = total + jnp.sum(k[rank * layout.nx_local + 1: rank * layout.nx_local + 1 + hi - lo] ** 2)
        return total
    g_slab = np.asarray(jax.grad(slab_total)(jnp.asarray(cells)))
    g_whole = np.asarray(jax.grad(lambda v: sum(jnp.sum(k ** 2) for k in build_edge_keep(v)))(jnp.asarray(cells)))
    assert np.isfinite(g_slab).all() and np.any(g_slab != 0)
    np.testing.assert_allclose(g_slab, g_whole, rtol=0, atol=1e-6 * np.max(np.abs(g_whole)))


@pytest.mark.parametrize('n_ranks', [2, 3, 4])
def test_a_slab_with_its_low_ghost_row_gives_the_whole_domain_bits(n_ranks):
    """The per-slab arithmetic with no devices: any slab count, PR lane.

    A slab reads its own cells and one low ghost row; rank 0's ghost is the
    zero outside the lattice. (The compile context of the real shard_map is
    covered by the two-device case above.)
    """
    shape = (13, 7, 5)
    cells = np.random.default_rng(31).uniform(0, .9, shape).astype(np.float32)
    whole = [np.asarray(k) for k in build_edge_keep(jnp.asarray(cells))]
    edges = np.linspace(0, shape[0], n_ranks + 1).astype(int)
    for lo, hi in zip(edges[:-1], edges[1:]):
        ghost = cells[lo - 1:lo] if lo else np.zeros((1,) + shape[1:], np.float32)
        local = [np.asarray(k) for k in build_edge_keep(jnp.asarray(np.concatenate((ghost, cells[lo:hi]))))]
        for c in range(3):
            assert np.array_equal(local[c][1:], whole[c][lo:hi])


@pytest.mark.parametrize('n_devices', [2, 3])
@pytest.mark.parametrize('seams', [False, True], ids=['last-row', 'last-row-and-seams'])
def test_slab_published_ghosts_are_one_outside_and_the_neighbour_inside(n_devices, seams):
    if len(jax.devices('cpu')) < n_devices:
        pytest.skip('requires three virtual CPU devices configured before import')
    from rfx.stepping.slab import Slab, cut
    cells = np.zeros((11, 7, 5), dtype=np.float32)
    cells[-1] = .5
    layout = Slab(11, n_devices)
    assert layout.pad_x == 1
    if seams:
        for seam in range(layout.nx_per_rank, layout.nx, layout.nx_per_rank):
            cells[seam-1:seam+1] = .5
    mesh = Mesh(np.asarray(jax.devices('cpu')[:n_devices]), ('x',))
    slabs = cut(jnp.asarray(cells), layout, 'pec_occupancy', mesh=mesh)
    for component, keep in zip(('ex', 'ey', 'ez'), slab_keep(slabs, cells.shape, layout, mesh)):
        rows = np.asarray(keep).reshape(n_devices, layout.nx_local, 7, 5)
        np.testing.assert_array_equal(rows[0, 0], 1.0, err_msg=f'{component} low outside')
        np.testing.assert_array_equal(rows[-1, -2:], 1.0, err_msg=f'{component} alignment and high outside')
        for low, high in zip(rows[:-1], rows[1:]):
            np.testing.assert_array_equal(high[0], low[-2], err_msg=f'{component} low ghost')
            np.testing.assert_array_equal(low[-1], high[1], err_msg=f'{component} high ghost')


def test_released_cells_and_empty_are_exact():
    cells = jnp.full((7, 5, 9), .5)
    released = jnp.array([[0, 1, 2], [3, 2, 5]], dtype=jnp.int32)
    result = build_edge_keep(cells, released_cells=released)
    cleared = np.asarray(cells).copy()
    cleared[tuple(np.asarray(released).T)] = 0.
    for actual, expected in zip(result, reference(cleared)):
        np.testing.assert_array_equal(actual, expected)
    for actual, expected in zip(build_edge_keep(cells, released_cells=jnp.empty((0, 3), jnp.int32)), build_edge_keep(cells)):
        np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize('bad', [jnp.zeros((0, 2), jnp.int32), jnp.zeros((2, 3), jnp.float32)])
def test_released_cells_require_integer_triples(bad):
    with pytest.raises(ValueError, match='integer array of shape'):
        build_edge_keep(jnp.zeros((3, 4, 5)), released_cells=bad)


def test_absent_input_publishes_none():
    mat = material((4, 5, 6))
    assert publish_occupancy(mat, None).edge_keep is None
    assert build_edge_keep(None, sheet_edge_masks=(jnp.ones((4, 5, 6)),)*3) is None


def test_design_window_equals_the_whole_domain_product_bit_for_bit():
    from rfx.simulation import DesignOccupancySpec
    from rfx.boundaries.pec import apply_pec_occupancy, apply_pec_occupancy_box, pec_occupancy_box_keep
    shape = (7, 6, 5)
    rng = np.random.default_rng(7)
    background_np = rng.uniform(0, .6, shape).astype(np.float32)
    background = jnp.asarray(background_np)
    for bounds in ((2, 4, 1, 4, 2, 3), (0, 2, 0, 3, 0, 2), (4, 7, 3, 6, 2, 5)):
        box = tuple(slice(bounds[2 * a], bounds[2 * a + 1]) for a in range(3))
        x_np = rng.uniform(0, .9, tuple(bounds[2 * a + 1] - bounds[2 * a] for a in range(3))).astype(np.float32)
        x = jnp.asarray(x_np)

        def f(v):
            return build_edge_keep(background, design=DesignOccupancySpec(bounds, v))
        merged = background_np.copy()
        merged[box] = x_np
        for mode in (f, jax.jit(f)):
            for actual, exact in zip(mode(x), reference32(merged)):
                assert np.array_equal(np.asarray(actual), exact), bounds
        one = jnp.ones(shape); st = init_state(shape)._replace(ex=one, ey=one, ez=one)
        write, keep = pec_occupancy_box_keep(bounds, x, shape=shape, dtype=jnp.float32, pec_occupancy=background)
        today = apply_pec_occupancy_box(apply_pec_occupancy(st, background), st, write, keep)
        for a, b in zip(f(x), (today.ex, today.ey, today.ez)):
            np.testing.assert_allclose(a, b, rtol=0, atol=ULP1)
        grad = jax.grad(lambda v: sum(jnp.sum(a) for a in f(v)))(x)
        assert np.isfinite(grad).all() and np.any(np.asarray(grad) != 0)


def test_gradient_is_the_same_whole_domain_and_under_jit():
    cells = jnp.asarray(cells_for('random'))

    def total(v):
        return sum(jnp.sum(k * k) for k in build_edge_keep(v))
    eager = np.asarray(jax.grad(total)(cells))
    jitted = np.asarray(jax.jit(jax.grad(total))(cells))
    assert np.isfinite(eager).all() and np.any(eager != 0)
    np.testing.assert_allclose(jitted, eager, rtol=1e-6, atol=1e-6)


def test_complex_fields_with_an_occupancy_are_refused():
    """The envelope path never ran with an occupancy (it failed inside clip); it stays refused, by name."""
    from rfx.core.yee import init_materials
    from rfx.model.occupancy import with_edge_keep
    with pytest.raises(NotImplementedError, match="complex fields"):
        with_edge_keep(init_materials((4, 4, 4)), jnp.zeros((4, 4, 4)), dtype=jnp.complex64)


@pytest.mark.parametrize('field, built', [(jnp.float16, jnp.float32), (jnp.float32, jnp.float32)])
def test_step_factor_is_never_formed_below_float32(field, built):
    """A half-precision run multiplies by the float32 product rounded once."""
    from rfx.boundaries.pec import apply_edge_keep
    from rfx.core.yee import init_materials, init_state
    from rfx.model.occupancy import with_edge_keep
    shape = (6, 5, 4)
    cells = np.random.default_rng(5).uniform(0, .85, shape).astype(np.float32)
    keep = with_edge_keep(init_materials(shape), jnp.asarray(cells), dtype=field).edge_keep
    for actual, expected in zip(keep, reference32(cells)):
        assert actual.dtype == built
        np.testing.assert_allclose(np.asarray(actual), expected, rtol=0, atol=8 * ULP1)
    state = init_state(shape, field_dtype=field)
    state = state._replace(ex=jnp.ones_like(state.ex), ey=jnp.ones_like(state.ey), ez=jnp.ones_like(state.ez))
    out = apply_edge_keep(state, keep)
    for got, k in zip((out.ex, out.ey, out.ez), keep):
        assert got.dtype == field
        np.testing.assert_array_equal(np.asarray(got), np.asarray(k).astype(field))


def slab_drive_scene(source_i, samples=(.137,), *, material_drive=False):
    """Closed PEC graded box, with the source inside an eight-cell block."""
    import rfx.runners.distributed_nu as nu
    from rfx.nonuniform import make_nonuniform_grid
    from rfx.simulation import SourceSpec, ProbeSpec
    from rfx.stepping.slab import Slab, cut
    grid = make_nonuniform_grid(
        (.010, .006), np.full(4, .001), .001, cpml_layers=0,
        dy_profile=np.array([.001, .0009, .0011, .001, .001, .001]))
    sg = nu.build_sharded_nu_grid(grid, 2)
    layout = Slab.from_grid(sg)
    mesh = Mesh(np.asarray(jax.devices('cpu')[:2]), ('x',))
    mat = MaterialArrays(*(cut(v, layout, kind, mesh=mesh)
                           for v, kind in zip(material(grid.shape)[:3], ('eps_r', 'sigma', 'mu_r'))))
    node = (source_i, 3, 2)
    source = SourceSpec(*node, 'ez', jnp.asarray(samples, jnp.float32))
    block = jnp.zeros(grid.shape, jnp.float32).at[source_i-1:source_i+1, 2:4, 1:3].set(1.)

    def run(occupancy, *, checkpoint_every=None, n_warmup=0):
        slabs = None if occupancy is None else cut(occupancy * block, layout, 'pec_occupancy', mesh=mesh)
        return nu.run_nonuniform_distributed_pec(
            sg, mat, None, len(samples), sources=[source], probes=[ProbeSpec(*node, 'ez')],
            measurement=stated_plan(sg, [ProbeSpec(*node, 'ez')], n_steps=len(samples)),
            n_devices=2, devices=jax.devices('cpu')[:2], sharded_pec_occupancy=slabs,
            material_drive=[1.] if material_drive else None,
            checkpoint_every=checkpoint_every, n_warmup=n_warmup)

    return run, (mat, block, layout, mesh, node)


@pytest.mark.parametrize('source_i', [3, 6], ids=['mid', 'seam'])
@pytest.mark.parametrize('material_drive', [False, True], ids=['field', 'current'])
def test_slab_drive_weight_is_last_float32_product(source_i, material_drive):
    from rfx.stepping.slab import cut
    run, (mat, block, layout, mesh, node) = slab_drive_scene(source_i, material_drive=material_drive)
    v = np.asarray(run(None)['final_state'].ez)[node]
    assert v.dtype == np.float32 and v != 0
    for occupancy in (.2, .5):
        slabs = cut(occupancy * block, layout, 'pec_occupancy', mesh=mesh)
        keep = slab_keep(slabs, block.shape, layout, mesh)[2]
        row = layout.owner(source_i) * layout.nx_local + layout.local_index(source_i)
        w = np.asarray(keep)[row, node[1], node[2]]
        actual = np.asarray(run(occupancy)['final_state'].ez)[node]
        expected = np.float32(w) * np.float32(v)
        assert actual.dtype == np.float32
        assert actual.tobytes() == expected.tobytes()
        if occupancy == .5:
            assert actual.tobytes() == (np.float32(.0625) * v).tobytes()


@pytest.mark.parametrize('n_warmup', [0, 1])
def test_slab_weighted_tables_reach_checkpoint_and_warmup(n_warmup):
    run, _ = slab_drive_scene(6, samples=(.7, .4, -.1, .2, .3))
    def evaluate(checkpoint):
        def loss(occupancy):
            ts = run(occupancy, checkpoint_every=checkpoint, n_warmup=n_warmup)['time_series']
            return jnp.sum(ts ** 2), ts
        return jax.value_and_grad(loss, has_aux=True)(jnp.float32(.5))
    (plain_value, plain_ts), plain_grad = evaluate(None)
    (seg_value, seg_ts), seg_grad = evaluate(2)
    np.testing.assert_array_equal(seg_ts, plain_ts)
    np.testing.assert_array_equal(seg_value, plain_value)
    assert np.isfinite([plain_grad, seg_grad]).all()
    np.testing.assert_allclose(seg_grad, plain_grad, rtol=1e-6, atol=0)
    if n_warmup:
        warm_grad = jax.grad(lambda occ: run(occ, n_warmup=n_warmup)['time_series'][0, 0])(.5)
        assert warm_grad == 0


@pytest.mark.parametrize('material_drive', [False, True], ids=['field', 'current'])
def test_slab_warmup_table_carries_the_same_weight(material_drive):
    """The warm-up scan adds the weighted series too: its samples are the plain run's bits."""
    run, _ = slab_drive_scene(6, samples=(.7, .4, -.1, .2, .3), material_drive=material_drive)
    plain = np.asarray(run(jnp.float32(.5))['time_series'])
    warm = np.asarray(run(jnp.float32(.5), n_warmup=2)['time_series'])
    assert np.any(plain != 0)
    np.testing.assert_array_equal(warm, plain)


@pytest.mark.parametrize("density", [.9, .98, .99, .995])
def test_design_window_of_nearly_full_metal_keeps_its_remainder_and_slope(density):
    """Four box cells of one density x let (1 - x)^4 of the edge through, with slope -4 (1 - x)^3, in single precision."""
    from rfx.boundaries.pec import pec_occupancy_box_keep
    rest = 1. - np.float64(np.float32(density))

    def factor(x, c):
        return pec_occupancy_box_keep((2, 5, 2, 5, 2, 5), jnp.full((3, 3, 3), x), shape=(8, 8, 8), dtype=jnp.float32)[1][c][2, 2, 2]
    for c in range(3):
        value, slope = jax.value_and_grad(factor)(jnp.float32(density), c)
        assert float(value) == pytest.approx(rest**4, rel=1e-6)
        assert float(slope) == pytest.approx(-4 * rest**3, rel=1e-6)
