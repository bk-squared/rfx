"""Independent node geometry, SC incidence, operands, and main identity pins."""

from dataclasses import dataclass
from unittest.mock import patch

import jax.numpy as jnp
import numpy as np
import pytest

from rfx import Box, Cylinder, ModulatedGaussian, Sphere, Simulation, GaussianPulse
from rfx.boundaries.spec import Boundary, BoundarySpec
from rfx.geometry.conformal import compute_conformal_fractions, clamp_conformal_weights
from rfx.geometry.conformal_cells import sc_clamp
from rfx.model.tensor_operands import finish_conformal_mu, form_reference_operands
from rfx.model.materials import with_components
from rfx.core.yee import init_materials


@dataclass
class RectGrid:
    shape: tuple = (5, 5, 5)
    widths: tuple = (.001, .002, .003)
    pad_x_lo: int = 1
    pad_y_lo: int = 2
    pad_z_lo: int = 1

    def cells(self, axis):
        return np.full(self.shape[axis], self.widths[axis], dtype=np.float64)


@pytest.mark.parametrize('axis', range(3))
@pytest.mark.parametrize('fraction', [.1, .25, .75, .9])
def test_plane_lengths_and_areas_on_every_component(axis, fraction):
    grid = RectGrid()
    pads = (1, 2, 1)
    plane = (2 - pads[axis] + fraction) * grid.widths[axis]
    lo, hi = [-1.] * 3, [1.] * 3
    hi[axis] = plane
    lengths, areas = compute_conformal_fractions(grid, [Box(tuple(lo), tuple(hi))], clamp=False, field_dtype=np.float32)
    for component in range(3):
        expected_l = np.empty(grid.shape)
        expected_s = np.empty(grid.shape)
        for index in np.ndindex(grid.shape):
            node = (index[axis] - pads[axis]) * grid.widths[axis]
            fraction_open = np.clip((node + grid.widths[axis] - plane) / grid.widths[axis], 0, 1)
            expected_l[index] = fraction_open if component == axis else float(node >= plane)
            expected_s[index] = float(node >= plane) if component == axis else fraction_open
        np.testing.assert_allclose(lengths[component], expected_l, atol=3e-8, rtol=0)
        np.testing.assert_allclose(areas[component], expected_s, atol=3e-8, rtol=0)
        assert lengths[component].dtype == areas[component].dtype == jnp.float32


@pytest.mark.parametrize('normal', range(3))
def test_sphere_faces_against_circle_rectangle_integral(normal):
    grid = RectGrid(widths=(.001,) * 3, pad_x_lo=0, pad_y_lo=0, pad_z_lo=0)
    u, v = [a for a in range(3) if a != normal]
    center = [.002] * 3
    center[u] = .0024 - .2
    radius = .2
    _, areas = compute_conformal_fractions(grid, [Sphere(tuple(center), radius)], clamp=False, field_dtype=np.float32)
    for n, j in ((1, 1), (2, 2), (3, 3)):
        index = [0] * 3
        index[normal], index[u], index[v] = n, 2, j
        r = np.sqrt(radius**2 - (n * .001 - center[normal])**2)
        a, b = j * .001 - center[v], (j + 1) * .001 - center[v]
        def primitive(t):
            return .5 * (t * np.sqrt(r*r - t*t) + r*r * np.arcsin(t / r))
        metal_area = (center[u] - .002) * .001 + primitive(b) - primitive(a)
        expected = 1 - metal_area / 1e-6
        assert 0 < expected < 1
        assert abs(float(areas[normal][tuple(index)]) - expected) < 1e-3


def test_sc_three_cell_incidence():
    lengths = [np.ones((3, 3, 3)) for _ in range(3)]
    lengths[0][1, 1, 1] = .17
    areas = [np.ones((3, 3, 3)) for _ in range(3)]
    areas[0][1, 1, 1], areas[1][1, 1, 1], areas[2][1, 1, 1] = .1, .3, 0.
    expected = [a.copy() for a in lengths]
    for normal in range(3):
        transverse = [a for a in range(3) if a != normal]
        for face in np.ndindex((3, 3, 3)):
            for edge_axis in transverse:
                other = next(a for a in transverse if a != edge_axis)
                for offset in (0, 1):
                    edge = list(face)
                    edge[other] += offset
                    if edge[other] < 3:
                        edge = tuple(edge)
                        expected[edge_axis][edge] = min(expected[edge_axis][edge], 2 * areas[normal][face])
    for actual, want in zip(sc_clamp(lengths, areas), expected):
        np.testing.assert_array_equal(actual, want)


def test_two_box_union_keeps_a_sub_cell_gap_open():
    """An x edge from a node inside one Box to a node inside the other crosses the half-cell gap between them; its free length is that gap."""
    grid = RectGrid(widths=(1.,) * 3, pad_x_lo=0, pad_y_lo=0, pad_z_lo=0)
    shapes = [Box((-10.,) * 3, (.25, 10., 10.)),
              Box((.75, -10., -10.), (10.,) * 3)]
    lengths, _ = compute_conformal_fractions(grid, shapes, clamp=False, field_dtype=np.float32)
    assert float(lengths[0][0, 1, 1]) == .5


@pytest.mark.parametrize('value', [0., .05, .2, float('nan')])
def test_nondefault_floor_refuses_without_conformal_shapes(value):
    with pytest.raises(NotImplementedError, match='SC clamp'):
        Simulation(20e9, (.01,) * 3, dx=.001).run(n_steps=1, conformal_min_weight=value)
    with pytest.raises(NotImplementedError, match='SC clamp'):
        clamp_conformal_weights(None, None, None, value)


def test_mu_faces_and_reference_wall_geometry():
    from rfx.grid import Grid
    grid = Grid(20e9, (.01,) * 3, dx=.001, cpml_layers=0)
    mats = with_components(init_materials(grid.shape), grid, periodic=(False,) * 3)
    wall = Box((-1.,) * 3, (.0027, 1., 1.))
    obstacle = Sphere((.007,) * 3, .0015)
    weights, _ = compute_conformal_fractions(grid, [wall, obstacle], field_dtype=np.float32)
    eps, inv, reference = form_reference_operands(
        grid, mats, dtype=np.float32, subpixel_smoothing=False, conformal_weights=weights, boundary_pec_shapes=[wall])
    assert inv is None
    assert float(reference[0][0][7, 7, 7]) == 1.
    assert float(weights[0][7, 7, 7]) == 0.
    finished = finish_conformal_mu(mats, reference[1])
    for normal in (1, 2):
        assert float(finished.components.mu_update[normal][2, 5, 5]) == pytest.approx(.3)
        assert float(finished.components.mu_update[normal][1, 5, 5]) == 1.
    assert float(eps[0][2, 5, 5]) == pytest.approx(1 / .3)


def identity_scene(aligned):
    boundary = (BoundarySpec(x=Boundary(lo='pec', hi='pec', conformal=True),
                             y='pec', z='pec') if aligned else 'cpml')
    sim = Simulation(20e9, (12/1024, 10/1024, 8/1024), dx=1/1024,
                     boundary=boundary, cpml_layers=3)
    sim.add_source((4/1024, 4/1024, 4/1024), 'ez', amplitude_kind='field',
                   waveform=GaussianPulse(f0=10e9, bandwidth=1.0))
    sim.add_probe((6/1024, 5/1024, 4/1024), 'ez')
    return sim


MAIN_TRACE_BITS = {'False': [0, 0, 0, 0, 917736138, 935342772, 945896509, 953098004, 958945492, 964726106, 968705154, 973532710, 976963100, 981368214, 984216514, 987733456, 990984609, 993686643, 996988164, 999616566, 1002021373, 1004887813, 1007454164, 1009439202, 1011745991, 1014403569, 1016230226, 1017948513, 1019876438, 1022020126, 1023895993, 1025184621, 1026577102, 1028066713, 1029643647, 1031294878, 1032401681, 1033276277, 1034159787, 1035040215], 'True': [0, 0, 0, 0, 917736138, 935342772, 945896509, 953098004, 958945492, 964726106, 968705154, 973534024, 976964823, 981368506, 984212455, 987715655, 990961361, 993634828, 996887208, 999527620, 1001876469, 1004664621, 1007289198, 1009204636, 1011421774, 1013967205, 1015942847, 1017576345, 1019402313, 1021423460, 1023524669, 1024727061, 1026018185, 1027389997, 1028831568, 1030328463, 1031831258, 1032608419, 1033384112, 1034147067]}


@pytest.mark.parametrize('aligned', [False, True])
def test_main_bit_identity(aligned):
    result = identity_scene(aligned).run(n_steps=40, conformal_pec=aligned, skip_preflight=True)
    actual = np.asarray(result.time_series).view(np.uint32).reshape(-1)
    np.testing.assert_array_equal(actual, MAIN_TRACE_BITS[str(aligned)])


@pytest.mark.parametrize('mode', ['3d', '2d_tez', '2d_tmz'])
def test_sphere_cpml_200_steps_finite_fields(mode):
    from rfx import simulation
    sim = Simulation(20e9, (.012,) * 3, dx=.001, boundary='cpml', cpml_layers=3, mode=mode)
    sim.add(Sphere((.006, .006, 0. if mode != '3d' else .006), .0023), material='pec')
    component = 'ez' if mode != '2d_tez' else 'ex'
    z = 0. if mode != '3d' else .006
    sim.add_source((.003, .004, z), component, amplitude_kind='field',
                   waveform=GaussianPulse(f0=10e9, bandwidth=1.))
    sim.add_probe((.008, .008, z), component)
    original, observed = simulation.run, []
    def capture(*args, **kwargs):
        result = original(*args, **kwargs)
        observed.append(result)
        return result
    with patch.object(simulation, 'run', capture):
        result = sim.run(n_steps=200, conformal_pec=True, skip_preflight=True)
    assert np.isfinite(result.time_series).all()
    assert np.any(np.asarray(result.time_series) != 0)
    assert len(observed) == 1
    for component in ('ex', 'ey', 'ez', 'hx', 'hy', 'hz'):
        assert np.isfinite(np.asarray(getattr(observed[0].state, component))).all()


def test_waveguide_boundary_conformal_scan_smoke():
    sim = Simulation(10e9, (.06, .0234, .0104), dx=.002, cpml_layers=4,
                     boundary=BoundarySpec(x='cpml', y=Boundary('pec', 'pec', conformal=True),
                                           z=Boundary('pec', 'pec', conformal=True)), snap='declared')
    sim.add_waveguide_port(.016, direction='+x', f0=8e9, freqs=[8e9], name='left')
    sim.add_waveguide_port(.044, direction='-x', f0=8e9, freqs=[8e9], name='right')
    result = sim.compute_waveguide_s_matrix(n_steps=200, normalize=True)
    assert np.isfinite(np.asarray(result.s_params)).all()


def test_collapsed_2d_geometry_repeats_the_node_slice():
    from rfx.grid import Grid
    from rfx import Cylinder
    grid = Grid(20e9, (.012, .012, .001), dx=.001, cpml_layers=0, mode='2d_tmz')
    sphere = Sphere((.006, .006, 0.), .0023)
    cylinder = Cylinder((.006, .006, 0.), .0023, 1., axis='z')
    for actual, expected in zip(compute_conformal_fractions(grid, [sphere], field_dtype=np.float32),
                                 compute_conformal_fractions(grid, [cylinder], field_dtype=np.float32)):
        np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize('normalize,modes', [(True, 1), ('flux', 1), ('flux', 2), (False, 1), (False, 2)])
def test_waveguide_extractors_receive_e_and_h_operands(monkeypatch, normalize, modes):
    from rfx.stepping import uniform_loop
    sim = Simulation(25e9, (.06, .0234, .0104), dx=.002, cpml_layers=4,
                     boundary=BoundarySpec(x='cpml', y=Boundary('pec', 'pec', conformal=True),
                                           z=Boundary('pec', 'pec', conformal=True)), snap='declared')
    sim.add(Sphere((.030, .012, .006), .0025), material='pec')
    for position, direction, name in ((.016, '+x', 'left'), (.044, '-x', 'right')):
        sim.add_waveguide_port(position, direction=direction, f0=20e9, freqs=[20e9],
                               n_modes=modes, name=name)
    class Captured(Exception):
        pass
    def capture(grid, materials, n_steps, **kwargs):
        if isinstance(materials, list):
            materials = materials.pop()
        assert kwargs['aniso_eps'] is not None
        weights = kwargs['conformal_weights']
        i, _, _ = grid.position_to_index((.03, .0, .0))
        assert float(materials.components.mu_update[2][i, 11, 2]) == pytest.approx(.7)
        body = grid.position_to_index((.030, .012, .006))
        assert float(weights[0][body]) == (1. if normalize else 0.)
        raise Captured
    monkeypatch.setattr(uniform_loop, 'run', capture)
    with pytest.raises(Captured):
        sim.compute_waveguide_s_matrix(n_steps=200, normalize=normalize)


@pytest.mark.parametrize('positive,negative,expected', [(1., -2., 1/9), (2., -1., 8/9), (1., -1., .25)])
def test_marching_square_saddles(positive, negative, expected):
    from rfx.geometry.conformal_cells import face_fraction
    corners = [np.array([d]) for d in (positive, negative, positive, negative)]
    assert face_fraction(corners, (2., 3.))[0] == pytest.approx(expected)


def test_waveguide_reference_conformal_eps_is_the_port_medium():
    """A conformal wall cuts the reference's own medium, not vacuum (review of the #1651 fix)."""
    from rfx.core.yee import init_materials
    from rfx.model.tensor_operands import form_reference_operands
    grid = Simulation(10e9, (.02, .02, .02), dx=.002, boundary='pec')._build_grid()
    wall = Box((-1., .0125, -1.), (1., 1., 1.))
    eps, _, (lengths, _) = form_reference_operands(
        grid, init_materials(grid.shape), dtype=np.float32, subpixel_smoothing=False, conformal_weights=(None,),
        boundary_pec_shapes=[wall], reference_eps=2.5)
    ex, ey = np.asarray(eps[0]), np.asarray(eps[1])
    ly = np.asarray(lengths[1])
    free = np.asarray(lengths[0]) == 1
    assert np.allclose(ex[free], 2.5)
    cut = (ly > 0) & (ly < 1)
    assert cut.any() and np.allclose(ey[cut], 2.5 / ly[cut])


def test_conformal_run_keeps_a_filament_and_refuses_a_body_holding_no_node():
    """A lattice filament reaches the step through its wire edges; a body with no grid node inside would vanish."""
    from rfx.geometry.csg import PolylineWire
    sim = Simulation(10e9, (.02, .02, .02), dx=.002, boundary='pec')
    sim.add(Sphere((.0101, .0099, .0102), .005), material='pec')
    sim.add(PolylineWire(((.004, .004, .004), (.004, .004, .016)), 0.), material='pec')
    sim.add_source((.016, .006, .007), 'ez', amplitude_kind='current')
    assert sim.run(n_steps=2, conformal_pec=True, skip_preflight=True).state is not None
    tiny = Simulation(10e9, (.02, .02, .02), dx=.002, boundary='pec')
    tiny.add(Sphere((.011, .011, .011), .0012), material='pec')
    tiny.add_source((.004, .006, .007), 'ez', amplitude_kind='current')
    with pytest.raises(NotImplementedError, match='holds no grid node'):
        tiny.run(n_steps=2, conformal_pec=True, skip_preflight=True)


@pytest.mark.parametrize('periodic, box, refused', [
    ('', ((.004, .004, .006), (.008, .008, .0064)), True),
    ('', ((.004, .004, .006), (.008, .008, .007)), False),
    ('xy', ((.0043, .004, .006), (.008, .008, .006)), True),
    ('xy', ((.004, .004, .006), (.008, .008, .006)), False),
])
def test_a_box_holding_no_node_inside_is_admitted_only_on_node_planes(periodic, box, refused):
    """Node-plane Boxes are carried by cut-cell fractions even with no node strictly inside.

    C4 found run()
    lost such a box: behind/front Ez energy 1.0003. The old all-1 expectation
    ("staircase faces remain") pinned that skip instead of the closed PEC set.
    E and H span one interval along the component and the other two directions, respectively.
    """
    from rfx.grid import Grid
    grid = Grid(10e9, (.012, .012, .012), dx=.001, cpml_layers=0, periodic_axes=periodic)
    if refused:
        with pytest.raises(NotImplementedError, match='cell off the node lattice'):
            compute_conformal_fractions(grid, [Box(*box)], field_dtype=np.float32)
    elif not periodic:
        lengths, areas = compute_conformal_fractions(grid, [Box(*box)], field_dtype=np.float32)
        edge_ranges = ((slice(4, 8), slice(4, 9), slice(6, 8)),
                       (slice(4, 9), slice(4, 8), slice(6, 8)),
                       (slice(4, 9), slice(4, 9), slice(6, 7)))
        face_ranges = ((slice(4, 9), slice(4, 8), slice(6, 7)),
                       (slice(4, 8), slice(4, 9), slice(6, 7)),
                       (slice(4, 8), slice(4, 8), slice(6, 8)))
        for label, arrays, ranges in (('E', lengths, edge_ranges), ('H', areas, face_ranges)):
            for component, (actual, closed) in enumerate(zip(arrays, ranges)):
                expected = np.ones(grid.shape, dtype=np.float32)
                expected[closed] = 0
                np.testing.assert_array_equal(actual, expected,
                                              err_msg=f'box1: {label}{"xyz"[component]} closed set')
    else:
        lengths, areas = compute_conformal_fractions(grid, [Box(*box)], field_dtype=np.float32)
        assert all(float(jnp.min(a)) == 1. for a in lengths + areas)


@pytest.mark.parametrize('precision,field_dtype,expected_dtype', [
    ('mixed', jnp.float16, jnp.float32),
    ('float32', jnp.float32, jnp.float32),
    ('float64', jnp.float64, jnp.float64),
])
@pytest.mark.parametrize('material_dtype', [jnp.float32, jnp.float64])
def test_conformal_operand_dtype_follows_run(precision, field_dtype, expected_dtype, material_dtype):
    """User permittivity precision does not select the conformal fraction dtype."""
    from tests._x64_compat import enable_x64
    from rfx.model.tensor_operands import form_tensor_operands

    with enable_x64():
        sim = Simulation(20e9, (.012,) * 3, dx=.001, boundary='pec', precision=precision)
        sphere = Sphere((.0061, .0058, .0057), .0023)
        sim.add(sphere, material='pec')
        grid = sim._build_grid()
        materials = init_materials(grid.shape)._replace(
            eps_r=jnp.full(grid.shape, 2.5, dtype=material_dtype))
        _, _, lengths, _, areas = form_tensor_operands(
            sim, grid, materials, subpixel_smoothing=False, conformal=True,
            conformal_min_weight=.1, pec_shapes=[sphere])
        _, _, reference = form_reference_operands(
            grid, materials, dtype=field_dtype, subpixel_smoothing=False,
            conformal_weights=lengths, boundary_pec_shapes=[sphere])
        for fractions in ((lengths, areas), reference):
            for components in fractions:
                assert all(array.dtype == expected_dtype for array in components)
                assert any(np.any((np.asarray(array) > 0) & (np.asarray(array) < 1))
                           for array in components)


@pytest.mark.parametrize("mode", ["3d", "2d_tez"])
def test_conformal_diagonal_rod_gap_remains_bounded(mode):
    mm = 1e-3
    z = 8 * mm if mode == "3d" else 0.
    rods = []
    sim = Simulation(domain=(16 * mm,) * 3, dx=mm, freq_max=15e9,
                     boundary="pec", snap="declared", mode=mode)
    for sign in (-1, 1):
        center = (8.5 + sign * 2.8 / np.sqrt(2)) * mm
        rod = Cylinder((center, center, z), 2.5 * mm, 16 * mm, "z")
        rods.append(rod)
        sim.add(rod, material="pec")
    sim.add_source((3 * mm, 12 * mm, z), "ex", amplitude_kind="current",
                   waveform=ModulatedGaussian(f0=10e9, bandwidth=.8, cutoff=4.5))
    sim.add_probe((12 * mm, 4 * mm, z), "ex")
    weights, areas = compute_conformal_fractions(sim.freeze_mesh(), rods, field_dtype=np.float32)
    site = (8, 8, 8 if mode == "3d" else 0)
    assert 0 < float(weights[0][site]) < 1
    assert 0 < float(areas[2][site]) < 1
    trace = np.asarray(sim.run(n_steps=600, conformal_pec=True).time_series)
    assert np.isfinite(trace).all()
    assert 0 < np.abs(trace).max() < 10 * np.abs(trace[:200]).max()


@pytest.mark.parametrize("radius_mm", [2.0, 2.5, 3.0])
@pytest.mark.parametrize("gap_mm", [0.4, 0.5, 0.6])
def test_diagonal_posts_with_absorbing_sides_keep_ordinary_step(radius_mm, gap_mm):
    """The gap cuts opposite corners of one cell between the PEC end walls."""
    from rfx.grid import Grid

    mm = 1e-3
    sim = Simulation(domain=(20 * mm, 20 * mm, 4 * mm), dx=mm, freq_max=15e9,
                     boundary=BoundarySpec(x="cpml", y="cpml", z="pec"), cpml_layers=8)
    offset = (2 * radius_mm * mm + gap_mm * mm) / np.sqrt(8)
    for sign in (-1, 1):
        xy = 10.5 * mm + sign * offset
        sim.add(Cylinder((xy, xy, 2 * mm), radius_mm * mm, 4 * mm, "z"), material="pec")
    sim.add_source((3 * mm, 15 * mm, 2 * mm), "ex", amplitude_kind="current",
                   waveform=GaussianPulse(f0=10e9, bandwidth=.8))
    sim.add_probe((17 * mm, 5 * mm, 2 * mm), "ex")
    result = sim.run(n_steps=629, conformal_pec=True)
    assert result.dt == Grid.courant_dt(mm, 3)
    trace = np.abs(np.asarray(result.time_series))
    assert trace.shape == (629, 1)
    assert np.isfinite(trace).all()
    assert 0 < trace.max() < 10 * trace[:200].max()
    for component in ("ex", "ey", "ez", "hx", "hy", "hz"):
        assert np.isfinite(np.asarray(getattr(result.state, component))).all(), component


@pytest.mark.parametrize("periodic", [False, True])
def test_cut_face_at_end_of_lattice_limits_shared_edges(periodic):
    from rfx.model.conformal_stability import limit_cut_cells

    grid = RectGrid(shape=(4, 4, 1))
    grid.is_2d = True
    grid.periodic_axes = "x" if periodic else ""
    lengths = [np.ones(grid.shape) for _ in range(3)]
    areas = [np.ones(grid.shape) for _ in range(3)]
    areas[2][-1, 1, 0] = .2
    areas[2][-1, 2, 0] = .1
    limit_cut_cells(lengths, areas, grid)
    x, y, z = lengths
    count = 4 if periodic else 3
    assert x[-1, 2, 0] == pytest.approx(.4 / count)
    assert y[0, 1, 0] == pytest.approx(.2 if periodic else 1.)
    assert y[-1, 1, 0] == pytest.approx(.8 / count)
    np.testing.assert_array_equal(z, np.ones(grid.shape))


def test_single_curved_body_keeps_sc_weights():
    from rfx.geometry.cell_table import build_cell_table

    grid = RectGrid(shape=(12, 12, 12), widths=(.001,) * 3,
                    pad_x_lo=0, pad_y_lo=0, pad_z_lo=0)
    shapes = [Sphere((.0057, .006, .0055), .0031)]
    table = build_cell_table(grid, shapes)
    lengths, areas = (tuple(a[table.sc_lattice_slice] for a in arrays)
                      for arrays in (table.lengths, table.areas))
    expected = sc_clamp(lengths, areas)
    actual, _ = compute_conformal_fractions(grid, shapes, field_dtype=np.float32)
    for weight, old in zip(actual, expected):
        np.testing.assert_array_equal(weight, old[table.sc_physical_slice].astype(np.float32))


@pytest.mark.parametrize("axis", range(3))
def test_cut_cube_across_periodic_seam_matches_interior(axis):
    from rfx.model.conformal_stability import limit_cut_cells

    grid = RectGrid(shape=(6, 6, 6))
    grid.periodic_axes = "xyz"[axis]
    areas = [np.ones(grid.shape) for _ in range(3)]
    gap = [2, 2, 2]
    gap[(axis + 1) % 3] = slice(None)
    areas[(axis + 1) % 3][tuple(gap)] = .4
    original = [np.ones(grid.shape) for _ in range(3)]
    lengths = sc_clamp(original, areas)
    moved = [np.roll(a, 3, axis=axis) for a in lengths]
    limit_cut_cells(lengths, areas, grid)
    limit_cut_cells(moved, [np.roll(a, 3, axis=axis) for a in areas], grid)
    assert 0 < lengths[axis][2, 2, 2] < .7
    for a, b in zip(lengths, moved):
        np.testing.assert_allclose(np.roll(a, 3, axis=axis), b, rtol=1e-12, atol=0)


@pytest.mark.parametrize("mode", ["2d_tez", "3d"])
@pytest.mark.parametrize("part", [.3, .6, .7, .9])
def test_single_block_keeps_sc_weights_and_a_stable_step(mode, part):
    """The curl of a block that ends inside a cell stays below the empty lattice's, so nothing is limited."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import svds

    from rfx.geometry.cell_table import build_cell_table

    mm, plane = 1e-3, mode == "2d_tez"
    sim = Simulation(domain=(9 * mm,) * 3, dx=mm, freq_max=15e9, boundary="pec",
                     snap="declared", mode=mode)
    end = (3 + part) * mm
    block = Box((3 * mm, 3 * mm, -mm if plane else 3 * mm), (3 * mm + end, 3 * mm + end, mm if plane else 3 * mm + end))
    sim.add(block, material="pec")
    grid = sim.freeze_mesh()
    table = build_cell_table(grid, [block])
    lengths, areas = (tuple(a[table.sc_lattice_slice] for a in arrays)
                      for arrays in (table.lengths, table.areas))
    clamped = [a[table.sc_physical_slice] for a in sc_clamp(lengths, areas)]
    faces = [a[table.sc_physical_slice] for a in areas]
    actual, _ = compute_conformal_fractions(grid, [block], field_dtype=np.float32)
    assert any(np.any((a > 0) & (a < 1)) for a in faces)
    for weight, old in zip(actual, clamped):
        np.testing.assert_array_equal(weight, old.astype(np.float32))

    shape = faces[0].shape
    index = np.arange(np.prod(shape)).reshape(shape)
    rows, columns, values = [], [], []
    for normal in ((2,) if plane else (0, 1, 2)):
        u, v = (normal + 1) % 3, (normal + 2) % 3
        for site in np.argwhere(faces[normal] > 0):
            for axis, shift, sign in ((u, None, 1), (u, v, -1), (v, None, -1), (v, u, 1)):
                edge = site.copy()
                if shift is not None:
                    edge[shift] += 1
                if np.all(edge < shape):
                    rows.append(normal * index.size + index[tuple(site)])
                    columns.append(axis * index.size + index[tuple(edge)])
                    values.append(sign * np.sqrt(clamped[axis][tuple(edge)] / faces[normal][tuple(site)]))
    curl = coo_matrix((values, (rows, columns)), shape=(3 * index.size,) * 2).tocsr()
    assert svds(curl, k=1, return_singular_vectors=False)[0] ** 2 < (8 if plane else 12)


POSTS = {"2d_tez": (((0., 4.), .97), ((2., 2.), 1.80)), "3d": (((0., 2.34), .86), ((2.78, .41), 2.16))}


@pytest.mark.parametrize("mode", ["2d_tez", "3d"])
@pytest.mark.parametrize("side", ["lo", "hi"])
def test_metal_beside_a_magnetic_wall_is_limited_as_its_mirrored_pair(mode, side):
    """A magnetic wall is the symmetry plane of a domain twice as wide, so both share the weight of every edge."""
    mm, n = 1e-3, 10
    plane = mode == "2d_tez"

    def weights(posts, cells, wall):
        sim = Simulation(domain=(cells * mm, cells * mm, 4 * mm), dx=mm, freq_max=15e9, mode=mode, snap="declared",
                         boundary=BoundarySpec(x=wall, y=wall, z="pec"))
        shapes = [Cylinder((x * mm, y * mm, 2 * mm), r * mm, 8 * mm, "z") for x, y, r in posts]
        grid = sim.freeze_mesh()
        free, _ = compute_conformal_fractions(grid, shapes, clamp=False, field_dtype=np.float32)
        limited, areas = compute_conformal_fractions(grid, shapes, field_dtype=np.float32)
        return [np.asarray(a) for a in limited], sc_clamp([np.asarray(a) for a in free], [np.asarray(a) for a in areas])

    def place(x):
        return x if side == "lo" else n - x

    half, clamped = weights([(place(x), place(y), r) for (x, y), r in POSTS[mode]], n,
                            Boundary("pmc", "pec") if side == "lo" else Boundary("pec", "pmc"))
    both = [(n + i * x, n + j * y, r) for (x, y), r in POSTS[mode] for i in (-1, 1) for j in (-1, 1)]
    pair, _ = weights(both, 2 * n, "pec")
    cut = slice(n, 2 * n + 1) if side == "lo" else slice(0, n + 1)
    changed = 0
    for axis in (0, 1) if plane else (0, 1, 2):
        real = [slice(None)] * 3
        if side == "hi" and axis < 2:
            real[axis] = slice(0, n)
        one, two, before = half[axis][tuple(real)], pair[axis][cut, cut][tuple(real)], clamped[axis][tuple(real)]
        np.testing.assert_allclose(one, two, rtol=1e-5, atol=1e-7)
        changed += np.count_nonzero(np.abs(one - before) > 1e-4)
    assert changed


def test_metal_beside_a_magnetic_wall_rings_without_growing():
    mm = 1e-3
    sim = Simulation(domain=(10 * mm,) * 3, dx=mm, freq_max=15e9, mode="2d_tez", snap="declared",
                     boundary=BoundarySpec(x="pmc", y="pmc", z="pec"))
    for (x, y), radius in POSTS["2d_tez"]:
        sim.add(Cylinder((x * mm, y * mm, 5 * mm), radius * mm, 20 * mm, "z"), material="pec")
    sim.add_source((2 * mm, 5 * mm, 0), "ex", amplitude_kind="current", waveform=GaussianPulse(f0=10e9, bandwidth=.8))
    sim.add_probe((1.5 * mm, 5 * mm, 0), "ex")
    trace = np.abs(np.asarray(sim.run(n_steps=600, conformal_pec=True, skip_preflight=True).time_series))
    assert 0 < trace.max() < 3 * trace[:200].max()
