"""Local Yee storage for a round PEC wire and the static end capacitance."""

import math

import numpy as np
import pytest

from rfx import Box, PolylineWire, Simulation
from rfx.model.materials import assemble_cells, realize_components
from rfx.model.wire_end import end_factor


def _cells(points, radius=5e-5, *, plane=None, second=None, second_radius=None, element=None, **profiles):
    sizes = [np.sum(profiles.get(f"d{a}_profile", [.001]*10)) for a in "xyz"]
    sim = Simulation(20e9, tuple(sizes), dx=.001, boundary="pec", **profiles)
    sim.add(PolylineWire(points, radius), material="pec")
    if plane:
        sim.add(Box((.002, .002, plane[0]), (.008, .008, plane[1])), material="pec")
    if second:
        sim.add(PolylineWire(second, radius if second_radius is None else second_radius), material="pec")
    if element:
        sim.add_lumped_rlc(*element, R=50.)
    grid = sim._build_realized_grid()
    cells = assemble_cells(sim, grid, pec_wires=[], pec_sheets=[])[0]
    return grid, cells


def _components(grid, cells):
    return realize_components(cells, grid, periodic=(False,)*3)


LINE = ((.005, .005, .002), (.005, .005, .008))


@pytest.mark.parametrize("left,right,dual", [(1., 1., 1.), (1., 1., 1.5), (1., 1.3, 1.)])
def test_radial_edges(left, right, dual):
    profiles = {}
    if right != left:
        profiles["dx_profile"] = np.array([left]*5 + [right]*5)*.001
    if dual != 1:
        profiles["dy_profile"] = np.full(10, dual*.001)
    points = ((.005, 5*dual*.001, .002), (.005, 5*dual*.001, .008))
    grid, cells = _cells(points, **profiles)
    c = _components(grid, cells)
    r0 = math.exp(-np.euler_gamma)*math.hypot((left+right)/2, dual)/4
    for i, p in ((4, left), (5, right)):
        f = 1 + math.log(r0/.05)*(dual/p)/(2*math.atan(dual/p))
        assert float(c.eps_update[0][i, 5, 4]) == pytest.approx(1/f)
        assert float(c.mu_update[1][i, 5, 4]) == pytest.approx(f)
        fy = 1 + math.log(r0/.05)*((left+right)/2/dual)/(2*math.atan((left+right)/2/dual))
        assert float(c.mu_update[2][i, 4, 4]) == pytest.approx(max(1., f, fy))


@pytest.mark.parametrize("radius,expected", [(.005, 7.17), (.02, 4.99), (.05, 3.55),
                                             (.1, 2.50), (.1985, 1.52)])
def test_static_end(radius, expected):
    assert end_factor(radius, 1., 1., 1.) == pytest.approx(expected, rel=.01)


def test_bend_and_free_end():
    c = _components(*_cells((*LINE, (.008, .005, .008))))
    f = 1 + (2/math.pi)*math.log(math.exp(-np.euler_gamma)/math.sqrt(8)/.05)
    for a, cell in [(0, (4, 5, 8)), (2, (5, 5, 8)), (1, (5, 4, 8)), (1, (5, 5, 8))]:
        assert float(c.eps_update[a][cell]) == pytest.approx(1/f)
    assert c.eps_update[0][5, 5, 8] == c.eps_update[2][5, 5, 7] == 1
    assert float(c.mu_update[1][5, 5, 7]) == pytest.approx(f)
    for a, cell in [(2, (5, 5, 1)), (0, (4, 5, 2)), (0, (5, 5, 2)),
                    (1, (5, 4, 2)), (1, (5, 5, 2))]:
        assert float(c.eps_update[a][cell]) == pytest.approx(1/3.5535, rel=.001)
    assert float(c.mu_update[0][5, 5, 1]) == pytest.approx(3.5535, rel=.001)


@pytest.mark.parametrize("plane", [(.002, .002), (.001, .002), (.001, .001)])
def test_metal_contact_and_one_cell_gap(plane):
    c = _components(*_cells(LINE, plane=plane))
    if plane[1] == .002:
        assert c.eps_update[2][5, 5, 1] == 1
        assert c.eps_update[0][5, 5, 2] == 1
        assert c.mu_update[0][5, 5, 1] == 1
    else:
        for a, cell in ((0, (5, 5, 2)), (2, (5, 5, 1))):
            assert float(c.eps_update[a][cell]) == pytest.approx(1/3.5535, rel=.001)


@pytest.mark.parametrize("radius,bar", [(.01, .015), (.05, .01), (.15, .01), (.1985, .01)])
def test_capacitance_one_cell_from_a_wall(radius, bar):
    n = 40
    sim = Simulation(20e9, (n*.001, n*.001, .004), dx=.001, boundary="pec")
    sim.add(PolylineWire(((.001, .02, 0.), (.001, .02, .004)), radius*.001), material="pec")
    grid = sim._build_realized_grid()
    eps = _components(grid, assemble_cells(sim, grid, pec_wires=[], pec_sheets=[])[0]).eps_update
    x, y = (np.asarray(eps[a], dtype=float)[:, :, 2] for a in (0, 1))
    potential = np.zeros((n+1, n+1))
    potential[1, 20] = 1
    matrix = np.zeros(((n+1)**2,)*2)
    index = np.arange((n+1)**2).reshape(n+1, n+1)
    for a, b, w in ((index[:-1], index[1:], x[:-1]), (index[:, :-1], index[:, 1:], y[:, :-1])):
        a, b, w = a.ravel(), b.ravel(), w.ravel()
        for p, q, v in ((a, a, w), (b, b, w), (a, b, -w), (b, a, -w)):
            np.add.at(matrix, (p, q), v)
    free = np.zeros((n+1, n+1), bool)
    free[1:-1, 1:-1] = True
    free[1, 20] = False
    free, potential = free.ravel(), potential.ravel()
    potential[free] = np.linalg.solve(matrix[free][:, free], -(matrix[free] @ potential))
    assert matrix[index[1, 20]] @ potential == pytest.approx(2*math.pi/math.acosh(1/radius), rel=bar)


def test_change_of_radius():
    f = [1 + (2/math.pi)*math.log(math.exp(-np.euler_gamma)/math.sqrt(8)/a) for a in (.05, .15)]
    for first in (0, 1):
        radii = (5e-5, 1.5e-4)[::1 - 2*first]
        c = _components(*_cells(((.005, .005, .002), (.005, .005, .005)), radii[0],
                                second=((.005, .005, .005), (.005, .005, .008)), second_radius=radii[1]))
        joint = 2/(1/f[0] + 1/f[1])
        assert float(c.eps_update[0][5, 5, 5]) == pytest.approx(1/joint)
        assert float(c.mu_update[1][5, 5, 4 if not first else 5]) == pytest.approx(f[0])
        assert float(c.mu_update[1][5, 5, 5 if not first else 4]) == pytest.approx(max(f[1], joint))


@pytest.mark.parametrize("radii", [(5e-5, 1.5e-4), (1.5e-4, 5e-5)])
def test_the_larger_of_two_coincident_wires(radii):
    both = _components(*_cells(LINE, radii[0], second=LINE, second_radius=radii[1]))
    alone = _components(*_cells(LINE, 1.5e-4))
    for a, b in zip(both.eps_update + both.mu_update, alone.eps_update + alone.mu_update):
        np.testing.assert_array_equal(a, b)


def test_a_line_drawn_in_three_pieces():
    whole = _components(*_cells(LINE))
    sim = Simulation(20e9, (.01,)*3, dx=.001, boundary="pec")
    for lo, hi in ((.005, .008), (.002, .004), (.004, .005)):
        sim.add(PolylineWire(((.005, .005, lo), (.005, .005, hi)), 5e-5), material="pec")
    grid = sim._build_realized_grid()
    pieces = _components(grid, assemble_cells(sim, grid, pec_wires=[], pec_sheets=[])[0])
    for a, b in zip(whole.eps_update + whole.mu_update, pieces.eps_update + pieces.mu_update):
        np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("first", ["wire", "solid"])
@pytest.mark.parametrize("points", [((.0032, .005, .003), (.0032, .005, .007)), LINE])
def test_a_wire_in_or_on_a_solid_adds_nothing(points, first):
    """The first wire snaps onto a face of the solid and the second runs inside it."""
    def cells(wire):
        sim = Simulation(20e9, (.01,)*3, dx=.001, boundary="pec")
        drawn = [Box((.003, .003, .002), (.007, .007, .008))]
        if wire:
            drawn.insert(0 if first == "wire" else 1, PolylineWire(points, 5e-5))
        for shape in drawn:
            sim.add(shape, material="pec")
        grid = sim._build_realized_grid()
        return _components(grid, assemble_cells(sim, grid, pec_wires=[], pec_sheets=[])[0])

    alone, both = cells(False), cells(True)
    for a, b in zip(alone.eps_update + alone.mu_update, both.eps_update + both.mu_update):
        np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("solid", [((.003, .003, 0.), (.007, .007, .004)), ((.005, .003, 0.), (.008, .007, .004))])
def test_the_radius_acts_from_the_node_where_the_wire_leaves_the_metal(solid):
    def cells(low):
        sim = Simulation(20e9, (.01,)*3, dx=.001, boundary="pec")
        sim.add(Box(*solid), material="pec")
        sim.add(PolylineWire(((.005, .005, low), (.005, .005, .008), (.008, .005, .008)), 5e-5), material="pec")
        grid = sim._build_realized_grid()
        return _components(grid, assemble_cells(sim, grid, pec_wires=[], pec_sheets=[])[0])

    inside, outside = cells(.001), cells(.004)
    assert float(outside.eps_update[0][5, 5, 6]) < .7
    for a, b in zip(inside.eps_update + inside.mu_update, outside.eps_update + outside.mu_update):
        np.testing.assert_array_equal(a, b)


def test_legs_on_both_sides_of_half_a_cell():
    points = ((.005, .003, .0018), (.005, .003, .006), (.008, .003, .006))
    with pytest.raises(ValueError, match="half a cell across one leg"):
        _cells(points, 4.4e-4, dy_profile=np.array([.0006]*5 + [.0012]*5), dz_profile=np.array([.0006]*16))


def test_an_element_beside_the_wire_keeps_its_edge():
    loaded = _components(*_cells(LINE, element=((.0055, .005, .005), "ex")))
    plain = _components(*_cells(LINE))
    assert loaded.eps_update[0][5, 5, 5] == 1 != plain.eps_update[0][5, 5, 5]


def test_a_large_capacitor_on_a_wire_edge_changes_no_other_edge():
    """1 uF stays whole on its edge, which has no wire factor; every other edge keeps its bits."""
    from rfx.model.lumped_stamp import stamp_lumped_eps
    grid, cells = _cells(LINE, element=((.0055, .005, .005), "ex"))
    stamp = 1e-6/(8.8541878128e-12*.001)
    plain, loaded = (_components(grid, c) for c in (cells, stamp_lumped_eps(cells, (5, 5, 5), stamp, "ex")))
    assert float(loaded.eps_update[0][5, 5, 5]) == pytest.approx(1 + stamp, rel=1e-6)
    for before, after in zip(plain.eps_update + plain.mu_update, loaded.eps_update + loaded.mu_update):
        after = np.array(after)
        if before is plain.eps_update[0]:
            after[5, 5, 5] = before[5, 5, 5]
        np.testing.assert_array_equal(after, before)


def test_wire_runs_one_cell_apart():
    with pytest.raises(ValueError, match="face each other"):
        _cells((*LINE, (.006, .005, .008), (.006, .005, .002)))


def test_neighbour_jump():
    with pytest.raises(ValueError, match="transverse cells.*2 to 1"):
        _cells(LINE, dx_profile=np.array([.001]*5 + [.0021]*5))


def test_short_free_end_cell():
    with pytest.raises(ValueError, match="axial cell at a free end"):
        _cells(LINE, dz_profile=np.array([.001]*2 + [.0004, .0006] + [.001]*7))


@pytest.mark.parametrize("radii", [(50e-6, 50e-6), (50e-6, 0.), (0., 50e-6)])
def test_disjoint_wires(radii):
    with pytest.raises(ValueError, match="two cells"):
        _cells(((.006, .006, .003), (.006, .006, .009)), radii[0],
               second=((.007, .006, .003), (.007, .006, .009)), second_radius=radii[1])


def test_adjacent_lattice_wires_beside_a_distant_physical_wire():
    sim = Simulation(8e9, (.012,) * 3, dx=.001, boundary="pec")
    for x, radius in ((.006, 0.), (.007, 0.), (.003, 50e-6)):
        sim.add(PolylineWire(((x, .006, .003), (x, .006, .009)), radius), material="pec")
    wires = []
    assemble_cells(sim, sim._build_realized_grid(), pec_wires=wires, pec_sheets=[])
    assert [w.radius for w in wires] == [0., 0., 50e-6]


def test_half_width_precedes_lattice_radius_on_rectangular_cells():
    path = ((.005, .020, 0.), (.005, .020, .010))
    widths = dict(dy_profile=np.full(10, .004))
    _, cells = _cells(path, 490e-6, **widths)
    assert cells.wire_factors is not None
    for radius in (500e-6, 550e-6):
        with pytest.raises(ValueError, match="PolylineWire.*volume.*ZERO cells.*lattice.*half the smaller mean"):
            _cells(path, radius, **widths)


def test_checkpoint(tmp_path):
    from rfx.checkpoint import save_materials, load_materials
    grid, cells = _cells(LINE)
    path = tmp_path / "wire.h5"
    save_materials(path, cells)
    expected, actual = (_components(grid, m) for m in (cells, load_materials(path)))
    for a, b in zip(expected.eps_update + expected.mu_update, actual.eps_update + actual.mu_update):
        np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("arm,pin", [(.05, .1), (.1, .05), (.18, math.exp(-np.euler_gamma)/math.sqrt(8))])
def test_right_angle_pin_storage_and_shared_face(arm, pin):
    from tests.unit.ports.test_wire_port_radius_terms import _realize, _scene

    sim = _scene(pin*.001)
    sim.add(PolylineWire(((.004, .004, .004), (.004, .004, .007)), arm*.001), material="pec")
    electric, magnetic = _realize(sim)
    expected = 1 + (2/math.pi)*math.log(math.exp(-np.euler_gamma)/math.sqrt(8)/min(arm, pin))
    assert float(magnetic["mu_h"][0][4, 4, 4]) == pytest.approx(2*expected)
    beside = 1 + (2/math.pi)*math.log(math.exp(-np.euler_gamma)/math.sqrt(8)/arm)
    assert float(electric["eps_e"][1][4, 4, 4]) == 4.
    assert float(electric["eps_e"][1][4, 4, 5]) == pytest.approx(4/beside)


def test_junction_uses_the_normal_segment():
    c = _components(*_cells(LINE, second=((.005, .005, .005), (.008, .005, .005))))
    f = 1 + (2/math.pi)*math.log(math.exp(-np.euler_gamma)/math.sqrt(8)/.05)
    assert float(c.eps_update[0][4, 5, 5]) == pytest.approx(1/f)
    assert float(c.eps_update[1][5, 5, 5]) == pytest.approx(1/f)
    assert c.eps_update[0][5, 5, 5] == c.eps_update[2][5, 5, 5] == 1
    assert float(c.mu_update[1][5, 5, 5]) == pytest.approx(f)


def test_storage_in_a_lossy_dispersive_medium():
    from rfx import DebyePole, LorentzPole
    from rfx.core.yee import EPS_0
    from rfx.model.materials import ComponentCells

    grid, cells = _cells(LINE)
    ones = cells.eps_r
    cells = cells._replace(eps_r=3*ones, sigma=.025*ones, mu_r=2*ones,
                           sigma_film=(.1*ones, None, None))
    omega = 2*math.pi*10e9
    debye = ([DebyePole(delta_eps=1., tau=1e-11)], [ones > 0])
    lorentz = ([LorentzPole(omega_0=omega, delta=1e9, kappa=omega**2)], [ones > 0])
    c = _components(grid, ComponentCells(cells, debye, lorentz))
    f = 1 + (2/math.pi)*math.log(math.exp(-np.euler_gamma)/math.sqrt(8)/.05)
    assert float(c.eps_update[0][5, 5, 5]) == pytest.approx(3/f)
    assert float(c.sigma_update[0][5, 5, 5]) == pytest.approx(.125/f)
    assert float(c.mu_update[1][5, 5, 5]) == pytest.approx(2*f)
    beta = EPS_0 * grid.dt / (2e-11 + grid.dt)
    assert float(c.debye.coefficients[-1][0][0, 5, 5, 5])/beta == pytest.approx(1/f)
    strength = c.lorentz.coefficients[-1][0][0]
    assert float(strength[5, 5, 5]/strength[2, 2, 5]) == pytest.approx(1/f)
