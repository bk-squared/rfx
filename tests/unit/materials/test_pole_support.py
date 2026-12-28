"""Independent NumPy mask references for the static ADE support contract (E1)."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx.core.yee import init_materials
from rfx.materials.debye import DebyePole, init_debye
from rfx.materials.lorentz import drude_pole, init_lorentz, lorentz_pole
WALL = (False,) * 3


def numpy_fractions(mask, periodic=(False,) * 3):
    """Four incident cell masks, using NumPy only, without product helpers."""
    result = []
    for component in range(3):
        axes = [axis for axis in range(3) if axis != component]
        cells = []
        for first in (0, 1):
            for second in (0, 1):
                a = np.asarray(mask, dtype=np.float32)
                for axis, offset in zip(axes, (first, second)):
                    index = np.arange(a.shape[axis]) - offset
                    index = index % a.shape[axis] if periodic[axis] else np.maximum(index, 0)
                    a = np.take(a, index, axis=axis)
                cells.append(a)
        result.append(np.sum(cells, axis=0) / 4)
    return result


def numpy_bounds(masks, shape, periodic=(False,) * 3):
    if any(m is None for m in masks):
        return tuple((0, n) for n in shape)
    reach = np.any([f > 0 for m in masks for f in numpy_fractions(m, periodic)], axis=0)
    return tuple((int(i.min()), int(i.max()) + 1) if i.size else (0, 0)
                 for i in np.nonzero(reach))


@pytest.mark.parametrize('model', ('debye', 'lorentz', 'drude'))
@pytest.mark.parametrize('kind', ('interior', 'edge', 'two_masks', 'empty', 'everywhere', 'periodic'))
def test_polarization_box_is_exact_pole_reach(model, kind):
    shape = (9, 10, 11)
    mask = np.zeros(shape, bool)
    mask[2:5, 3:6, 4:7] = True
    if kind == 'edge':
        mask[0:2, 0:2, -2:] = True
    if kind == 'periodic':
        mask[-1, -1, -1] = True
    if kind == 'empty':
        mask[:] = False
    masks = [None if kind == 'everywhere' else mask]
    if kind == 'two_masks':
        other = np.zeros(shape, bool)
        other[6:8, 7:9, 8:10] = True
        masks.append(other)
    periodic = (True,) * 3 if kind == 'periodic' else (False,) * 3
    if model == 'debye':
        poles = [DebyePole(2., 1e-10)] * len(masks)
        coeffs, state = init_debye(poles, init_materials(shape), 1e-12, masks, periodic=periodic, high_wall=WALL)
        coupling = coeffs.beta
    else:
        pole = drude_pole(1e10, 1e9) if model == 'drude' else lorentz_pole(2., 1e10, 1e9)
        coeffs, state = init_lorentz([pole] * len(masks), init_materials(shape),
                                     1e-12, masks, periodic=periodic, high_wall=WALL)
        coupling = coeffs.c
    expected = numpy_bounds(masks, shape, periodic)
    assert state.box.bounds == expected
    assert not jax.tree.leaves(state.box)
    assert state.px.shape == (len(masks),) + tuple(b - a for a, b in expected)
    inside = np.zeros(shape, bool)
    inside[tuple(slice(a, b) for a, b in expected)] = True
    for component in coupling:
        if coeffs.box is None:
            assert component.shape == (len(masks),) + shape
            assert not np.any(np.asarray(component)[:, ~inside] != 0)
        else:
            assert coeffs.box == state.box
            assert component.shape == state.px.shape
    for a in jax.tree.leaves(state):
        assert a.shape == state.px.shape


@pytest.mark.parametrize('prepared', (False, True))
def test_final_electric_kick_polarizes_only_incident_edges(prepared):
    from rfx.core.yee import EPS_0, init_state
    from rfx.materials.debye import close_debye_polarization
    from rfx.stepping.pole_support import scan_factors

    shape = (9, 10, 11)
    mask = np.zeros(shape, bool)
    mask[2:5, 3:6, 4:7] = True
    dt = 1e-12
    pole = DebyePole(2., 1e-10)
    coeffs, initial = init_debye([pole], init_materials(shape), dt, [mask], high_wall=WALL)
    if prepared:
        coeffs = scan_factors(coeffs, None, {'debye': initial}, dt)['debye_coeffs']
    before = init_state(shape)
    kick = jnp.arange(np.prod(shape), dtype=jnp.float32).reshape(shape)
    after = before._replace(ex=kick, ey=-kick, ez=2 * kick)
    driven = close_debye_polarization(coeffs, initial, before, after)
    released = close_debye_polarization(coeffs, driven, after, before)
    assert driven.box == released.box == initial.box
    alpha = (2 * pole.tau - dt) / (2 * pole.tau + dt)
    beta = EPS_0 * pole.delta_eps * dt / (2 * pole.tau + dt)
    for i, fraction in enumerate(numpy_fractions(mask)):
        expected = (beta * fraction * np.asarray(after[i]))[2:6, 3:7, 4:8]
        np.testing.assert_allclose(driven[i][0], expected, rtol=5e-7, atol=0)
        np.testing.assert_allclose(released[i][0], (1 + alpha) * expected, rtol=5e-7, atol=0)


def test_traced_fractions_keep_full_state():
    shape = (4, 5, 6)
    mats = init_materials(shape)
    initialize = jax.jit(lambda mask: init_debye([DebyePole(2., 1e-10)], mats, 1e-12, mask, high_wall=WALL)[1])
    state = initialize(jnp.zeros(shape, bool))
    assert state.box.bounds == tuple((0, n) for n in shape)
    assert state.px.shape == (1,) + shape


def test_non_addressable_masks_and_fractions_keep_full_box():
    from rfx.model.pole_support import mask_support

    shape = (4, 5, 6)

    class NonAddressableMask:
        is_fully_addressable = False

        def __array__(self, *args, **kwargs):
            raise AssertionError("a global mask must not be read on the host")

    mask = NonAddressableMask()
    expected = tuple((0, n) for n in shape)
    assert mask_support(shape, mask, high_wall=WALL).bounds == expected


@pytest.mark.parametrize('model', ('debye', 'lorentz'))
def test_state_split_extends_original_x_and_preserves_transverse_support(model):
    from rfx.runners._distributed_common import _split_debye_state, _split_lorentz_state
    shape = (9, 10, 11)
    mask = np.zeros(shape, bool)
    mask[2:5, 3:6, 4:7] = True
    mats = init_materials(shape)
    if model == 'debye':
        _, state = init_debye([DebyePole(2., 1e-10)], mats, 1e-12, mask, high_wall=WALL)
        split = _split_debye_state
    else:
        _, state = init_lorentz([lorentz_pole(2., 1e10, 1e9)], mats, 1e-12, mask, high_wall=WALL)
        split = _split_lorentz_state
    bounds = numpy_bounds([mask], shape)
    values = np.arange(np.prod(state.px.shape), dtype=np.float32).reshape(state.px.shape) + 1
    state = state._replace(px=jnp.asarray(values))
    packed = split(state, 2)
    assert packed.box.bounds == ((0, 7),) + bounds[1:]
    assert packed.px.shape == (2, 1, 7, 4, 4)
    reference = np.zeros((1,) + shape, np.float32)
    reference[(slice(None),) + tuple(slice(lo, hi) for lo, hi in bounds)] = values
    for rank in range(2):
        rows = np.arange(rank * 5 - 1, rank * 5 + 6)
        expected = np.zeros((1, 7, 4, 4), np.float32)
        valid = (rows >= 0) & (rows < shape[0])
        expected[:, valid] = reference[:, rows[valid], 3:7, 4:8]
        np.testing.assert_array_equal(np.asarray(packed.px[rank]), expected)


@pytest.mark.parametrize("graded", (False, True))
def test_boundary_slab_keeps_incident_edges_without_extending_poles(graded):
    from tests.unit.boundaries.test_cpml_pad_material_extension import (
        _assemble_nu, _assemble_uniform, _build_uniform,
    )

    assemble = _assemble_nu if graded else _assemble_uniform
    materials, (poles, masks), lo, hi, _, _ = assemble(_build_uniform(dispersive="lorentz"))
    _, state = init_lorentz(poles, materials, 1e-12, masks, high_wall=WALL)
    assert not np.any(np.asarray(masks[0])[:lo])
    assert not np.any(np.asarray(masks[0])[-hi:])
    assert state.box.bounds == numpy_bounds(masks, materials.eps_r.shape)


@pytest.mark.parametrize("wall,end", [("pec", .008), ("cpml", .012)])
def test_deformed_profile_crosses_material_face_with_periodic_transverse_axis(wall, end):
    """The box also holds the poles that go on through an absorber."""
    from rfx import Box, Simulation
    from rfx.boundaries.spec import BoundarySpec
    from rfx.materials.debye import debye_e_component
    from rfx.model import NominalProfile
    from rfx.model.dispersive_poles import on_whole_grid
    from rfx.model.pole_support import on_grid

    nominal = np.full(12, .001)

    @jax.jit
    def polarization(widths):
        sim = Simulation(freq_max=18e9, domain=(.012,) * 3, dx=.001,
                         boundary=BoundarySpec(x=wall, y="periodic", z="pec"), cpml_layers=4,
                         dx_profile=widths, dy_profile=nominal, dz_profile=nominal,
                         nominal_profiles={'x': NominalProfile(nominal, traced_cells=(1, 7))},
                         dt=1e-12, dt_min_cell=.0007)
        sim.add_material('insert', eps_r=2., debye_poles=[DebyePole(2., 1e-10)])
        sim.add(Box((.004,) * 3, (end, .008, .008)), material='insert')
        grid = sim._build_nonuniform_grid()
        mats, (poles, masks), _, _ = sim._assemble_materials_nu(grid)
        coeffs, state = init_debye(poles, mats, grid.dt, masks, grid=grid,
                                   periodic=sim._periodic_flags())
        field = jnp.ones(grid.shape)
        _, p = debye_e_component(coeffs, 0, field, 0., state.px, box=state.box)
        whole = on_whole_grid(coeffs, grid.shape)._replace(
            cc=tuple(on_grid(v, coeffs.box, grid.shape) for v in coeffs.cc))
        _, full = debye_e_component(whole, 0, field, 0., jnp.zeros((1,) + grid.shape))
        return state._replace(px=p), full

    widths = nominal.copy()
    widths[1:4] = .00125
    widths[4:7] = .00075
    state, full = polarization(widths)
    pad = 4 * (wall == "cpml")
    assert full[0, 3 + pad, 5, 5] != 0
    assert (full[0, -2, 5, 5] != 0) == (wall == "cpml")
    assert state.box.bounds[1:] == ((4, 9), (4, 9))
    restored = np.zeros_like(full)
    restored[(slice(None),) + state.box.slices] = state.px
    np.testing.assert_array_equal(restored, full)


@pytest.mark.parametrize("cells,step,window,change,span,floor,ends", [
    (60, .0002, (30, 60), (slice(30, 60), .9), (.004, .0114), .89, (10, 81)),
    (12, .001, (0, 12), (slice(0, 12), (3.4,) + (.78,) * 11), (.0016, .008), .7, (0, 33)),
    (12, .001, (1, 6), (slice(1, 6), (1.2, 1.2, .8, .8, 1.)), (.0016, .006), .7, (10, 20)),
], ids=["into_the_high_absorber", "into_the_low_absorber", "first_cell_fixed"])
def test_a_moving_mesh_carries_a_debye_body_into_the_absorber(cells, step, window, change, span, floor, ends):
    """The allocated poles hold every mesh that the declared floor and window allow."""
    from rfx import Box, Simulation
    from rfx.boundaries.spec import BoundarySpec
    from rfx.model import NominalProfile

    nominal, side = np.full(cells, step), np.full(6, step)
    seen = {}

    @jax.jit
    def poles(widths):
        sim = Simulation(freq_max=18e9, domain=(cells * step, 6 * step, 6 * step), dx=step, cpml_layers=10,
                         boundary=BoundarySpec(x="cpml", y="pec", z="pec"), dx_profile=widths,
                         dy_profile=side, dz_profile=side, dt=1e-13, dt_min_cell=floor * step,
                         nominal_profiles={"x": NominalProfile(nominal, traced_cells=window)})
        sim.add_material("body", eps_r=2., debye_poles=[DebyePole(2., 1e-10)])
        sim.add(Box((span[0], 0, 0), (span[1], 6 * step, 6 * step)), material="body")
        _, (_, masks), _, _ = sim._assemble_materials_nu(sim._build_nonuniform_grid())
        seen["box"] = masks.box.bounds[0] if hasattr(masks, "box") else (0, masks[0].shape[0])
        return masks[0].any(axis=(1, 2))

    widths = nominal.copy()
    widths[change[0]] *= change[1]
    held = np.flatnonzero(np.asarray(poles(jnp.asarray(widths, jnp.float32))))
    jax.effects_barrier()
    assert seen["box"] == ends
    assert ends[0] <= held[0] and held[-1] < ends[1]


@pytest.mark.parametrize('kind', ('Debye', 'Lorentz'))
@pytest.mark.parametrize('graded', (False, True))
@pytest.mark.parametrize('periodic', ((False,) * 3, (True, False, True)))
@pytest.mark.parametrize('high_wall', ((False,) * 3, (True, True, False)))
@pytest.mark.parametrize('wire', (False, True))
def test_box_coefficients_are_the_whole_grid_coefficients(kind, graded, periodic, high_wall, wire):
    """Blocks inside, at the low edges, at the high edges and across a seam; every value to the bit."""
    from types import SimpleNamespace
    from rfx.materials.lorentz import LorentzPole
    from rfx.model.materials import _realize_poles
    from rfx.model.pole_support import coefficient_box, full_box, on_grid
    from rfx.model.thin_wire import WireFactors
    shape, rng = (9, 8, 7), np.random.default_rng(3)
    factors = WireFactors((jnp.asarray(rng.uniform(1, 3, shape), jnp.float32), None,
                           jnp.asarray(rng.uniform(1, 3, shape), jnp.float32)), (None,) * 3) if wire else None
    widths = (rng.uniform(1, 2, 9), None, rng.uniform(1, 2, 7)) if graded else None
    poles = ([DebyePole(1.3, 2e-11), DebyePole(.4, 9e-11)] if kind == 'Debye' else
             [LorentzPole(3e10, 1e9, 2e21), LorentzPole(0., 2e9, 1e21)])
    fills = (1, 0) if kind == 'Debye' else (1, 1, 0)
    for block in (((3, 6), (2, 5), (3, 5)), ((0, 3), (0, 3), (0, 2)), ((6, 9), (5, 8), (5, 7)), ((7, 9), (3, 4), (0, 7))):
        cells = np.zeros(shape, bool)
        cells[tuple(slice(*b) for b in block)] = True
        masks = [jnp.asarray(cells), jnp.asarray(cells & (rng.random(shape) > .3))]
        boxed, whole = (_realize_poles((poles, masks), periodic, kind, SimpleNamespace(dt=1e-12), shape,
                                       high_wall=high_wall, cell_sizes=widths, field_dtype=jnp.float32, box=box,
                                       wire_factors=factors)
                        for box in (None, full_box(shape)))
        box = coefficient_box(boxed.box)
        assert box is not None
        for value, reference, fill in zip(boxed.coefficients, whole.coefficients, fills):
            for a, b in zip(jax.tree.leaves(value), jax.tree.leaves(reference)):
                assert a.shape[1:] == box.shape
                np.testing.assert_array_equal(on_grid(a, box, shape, fill), b)
        for cell in ((0, 0, 0), (3, 2, 3), (8, 7, 6), (5, 5, 5)):
            jax.tree.map(np.testing.assert_array_equal, boxed.at(cell), whole.at(cell))


@pytest.mark.parametrize('fill', [0., 1.])
def test_a_cut_of_a_box_operand_is_the_cut_of_the_whole_grid(fill):
    from rfx.model.pole_support import BoxOperand, PoleBox, at_edge
    shape, box = (7, 1, 9), PoleBox(((2, 5), (0, 1), (3, 9)), (7, 1, 9))
    whole = np.full((2,) + shape, fill)
    whole[(slice(None),) + box.slices] = np.random.default_rng(0).normal(size=(2,) + box.shape)
    operand = BoxOperand(whole[(slice(None),) + box.slices], box, fill)
    assert operand.shape == whole.shape and operand.ndim == whole.ndim
    for x in (slice(None), slice(0, 1), slice(0, 2), slice(1, 3), slice(4, 5), slice(5, 7), slice(-1, 2)):
        for z in (slice(None), slice(0, 3), slice(2, 3), slice(8, 12)):
            cut = (slice(None), x, slice(None), z)
            np.testing.assert_array_equal(operand[cut], whole[cut])
            np.testing.assert_array_equal(at_edge(whole[(slice(None),) + box.slices], box, (x, 0, z), fill), whole[:, x, 0, z])
