"""A PEC filament owns edges and carries the declared radius across meshes."""
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx import PolylineWire
from tests.unit.ports.test_wire_port_radius import _plates, RADIUS


REFUSAL = r"PolylineWire radius is below 0.005"


def _filament_plates(dx, lane, *, radius=RADIUS, port_radius=None):
    sim = _plates(dx, lane, radius=port_radius)
    sim._ports[0] = replace(sim._ports[0], extent=dx)
    sim.add(PolylineWire(((.004, .004, dx), (.004, .004, .0015)),
                         radius=radius), material="pec")
    return sim


@pytest.mark.parametrize("lane", ["uniform", "nonuniform"])
@pytest.mark.parametrize("entry", ["run", "forward"])
def test_radius_below_range_refuses_before_scan(lane, entry, monkeypatch):
    sim = _filament_plates(.0005, lane, radius=.0049*.0005)
    monkeypatch.setattr(jax.lax, "scan", lambda *a, **k: pytest.fail("stepped"))
    with pytest.raises(ValueError, match=REFUSAL):
        getattr(sim, entry)(n_steps=1, skip_preflight=True)


@pytest.mark.parametrize("ratio,kind", [(0., "filament"), (.005, "filament"), (.1985, "filament"), (.5, "volume"), (1., "volume")])
def test_zero_radius_and_volume_endpoints_keep_ownership(ratio, kind):
    from rfx.geometry.rasterize_grid import wire_filament_nodes
    nodes = tuple(np.arange(10)*.001 for _ in range(3))
    sizes = tuple(np.full(10, .001) for _ in range(3))
    result = wire_filament_nodes(((.004, .004, .002), (.004, .004, .007)),
                                 ratio*.001, nodes, sizes)
    assert (result is None) == (kind == "volume")
    if kind == "filament":
        assert result == [(4, 4, 2), (4, 4, 7)]


@pytest.mark.parametrize("lane", ["uniform", "nonuniform"])
@pytest.mark.parametrize("entry", ["run", "forward"])
@pytest.mark.parametrize("port_radius", [None, RADIUS])
def test_legacy_zero_radius_filament_runs_with_either_port(lane, entry, port_radius):
    sim = _filament_plates(.0005, lane, radius=0., port_radius=port_radius)
    result = getattr(sim, entry)(n_steps=100, skip_preflight=True)
    fields = np.asarray(result.time_series)
    assert np.isfinite(fields).all() and np.max(abs(fields)) > 0


@pytest.mark.parametrize("lane", ["uniform", "nonuniform"])
@pytest.mark.parametrize("kind", ["debye", "lorentz"])
def test_filament_on_dispersive_board(lane, kind):
    from rfx import Box, DebyePole, LorentzPole
    sim = _filament_plates(.0005, lane)
    poles = (dict(debye_poles=[DebyePole(delta_eps=1., tau=1e-11)]) if kind == "debye"
             else dict(lorentz_poles=[LorentzPole(omega_0=2*np.pi*20e9,
                                                delta=1e9, kappa=(2*np.pi*20e9)**2)]))
    sim.add_material("dispersive", eps_r=2., **poles)
    sim.add(Box((.003, .003, .0005), (.005, .005, .0015)), material="dispersive")
    fields = sim.run(n_steps=100, skip_preflight=True, compute_s_params=False).time_series
    assert np.isfinite(fields).all() and np.max(abs(fields)) > 0


@pytest.mark.parametrize("entry", ["R2u", "F2u", "R2g", "F2g"])
def test_small_radius_refuses_before_distributed_scan(entry, monkeypatch):
    from tests.admission import forbid_steps, solve
    forbid_steps(monkeypatch)
    sim = _filament_plates(.0005, "nonuniform" if entry.endswith("g") else "uniform", radius=1e-6)
    with pytest.raises(ValueError, match=REFUSAL):
        solve(sim, entry, n_steps=1)


@pytest.mark.parametrize("graded", [False, True])
def test_traced_mesh_cannot_silently_reclassify_a_radius_filament(graded):
    """The remote minimum cell width must not replace the wire's local cell width."""
    from rfx.geometry.rasterize_grid import GridCoords, classify_pec_entry
    nodes = np.arange(8)*.001
    y_sizes = np.full(8, .001)
    if graded:
        y_sizes[0] = .0001
    y_nodes = np.r_[0., np.cumsum(y_sizes[:-1])]
    sizes = (np.full(8, .001), y_sizes, np.full(8, .001))
    wire = PolylineWire(((.003, .003, .002), (.003, .003, .005)), radius=.00015)

    def classify(x):
        coords = GridCoords(x=x, y=y_nodes, z=nodes, shape=(8,)*3)
        return classify_pec_entry(wire, coords, coords, sizes)

    with pytest.raises(NotImplementedError, match="static nodes at the wire"):
        jax.jit(classify)(nodes)


@pytest.mark.parametrize("ratio,cells", [(.5, 4), (.6, 4), (1.2, 22)])
def test_traced_mesh_resolved_wire_keeps_volume_mask(ratio, cells):
    from rfx.geometry.rasterize_grid import (
        GridCoords, classify_pec_entry, pec_volume_cell_mask,
    )
    nodes = np.arange(8)*.001
    sizes = (np.full(8, .001),)*3
    wire = PolylineWire(((.003, .003, .002), (.003, .003, .005)), radius=ratio*.001)

    def masks(x):
        coords = GridCoords(x=x, y=nodes, z=nodes, shape=(8,)*3)
        mask, sheet, filament = classify_pec_entry(wire, coords, coords, sizes)
        assert sheet is None and filament is None
        return mask, pec_volume_cell_mask(wire, coords, sizes)

    for displacement in (0., .00015):
        x = nodes + displacement*np.sin(np.linspace(0., np.pi, 8))
        mask, main_volume = jax.jit(masks)(x)
        assert np.asarray(mask).tobytes() == np.asarray(main_volume).tobytes()
        assert int(np.sum(mask)) == cells


@pytest.mark.parametrize("ratio", [.15, .6, 1.2])
def test_traced_profile_without_nominal_metrics_refuses(ratio):
    from rfx.geometry.rasterize_grid import (
        cell_sizes_from_nonuniform_grid, centres_from_nonuniform_grid,
        classify_pec_entry, coords_from_nonuniform_grid,
    )
    from rfx.nonuniform import make_nonuniform_grid
    sizes = np.full(7, .001)
    wire = PolylineWire(((.003, .003, .002), (.003, .003, .005)), radius=ratio*.001)

    def classify(profile):
        grid = make_nonuniform_grid((.007, .007), sizes, .001, 0,
                                    dx_profile=profile)
        assert grid.dx_arr_f64 is None
        coords = coords_from_nonuniform_grid(grid)
        return classify_pec_entry(wire, coords, centres_from_nonuniform_grid(grid, coords),
                                  cell_sizes_from_nonuniform_grid(grid))

    with pytest.raises(NotImplementedError, match="x cell sizes are traced.*no nominal untraced"):
        jax.jit(classify)(sizes)


def test_traced_nodes_without_static_cell_sizes_refuse():
    from rfx.geometry.rasterize_grid import GridCoords, classify_pec_entry
    nodes = np.arange(8)*.001
    wire = PolylineWire(((.003, .003, .002), (.003, .003, .005)), radius=.0006)

    def classify(x):
        coords = GridCoords(x=x, y=nodes, z=nodes, shape=(8,)*3)
        return classify_pec_entry(wire, coords, coords)

    with pytest.raises(NotImplementedError, match="x cell sizes are traced.*no nominal untraced"):
        jax.jit(classify)(nodes)


def test_static_graded_profile_without_static_nodes_refuses():
    from rfx.geometry.rasterize_grid import GridCoords, classify_pec_entry
    nodes = np.arange(8)*.001
    x_sizes = np.full(8, .001)
    x_sizes[0] = .0001
    sizes = (x_sizes, np.full(8, .001), np.full(8, .001))
    wire = PolylineWire(((.003, .003, .002), (.003, .003, .005)), radius=.0006)

    def classify(x):
        coords = GridCoords(x=x, y=nodes, z=nodes, shape=(8,)*3)
        return classify_pec_entry(wire, coords, coords, sizes)

    with pytest.raises(NotImplementedError, match="graded x profile has no static node axis"):
        jax.jit(classify)(nodes)


@pytest.mark.parametrize("traced_mesh", [False, True])
@pytest.mark.parametrize("periodic", [False, True])
def test_traced_radius_still_refuses_with_static_metrics(traced_mesh, periodic):
    from rfx.geometry.rasterize_grid import GridCoords, classify_pec_entry
    from rfx.grid import Grid
    nodes = np.arange(8)*.001
    sizes = (np.full(8, .001),)*3
    grid = (Grid(10e9, (.008,)*3, dx=.001, cpml_layers=0, periodic_axes="xyz")
            if periodic else None)

    def classify(radius, x):
        coords = GridCoords(x=x if traced_mesh else nodes, y=nodes, z=nodes, shape=(8,)*3)
        wire = PolylineWire(((.003, .003, .002), (.003, .003, .005)), radius=radius)
        return classify_pec_entry(wire, coords, coords, sizes, grid=grid)

    with pytest.raises(NotImplementedError, match="a traced radius is not supported"):
        jax.jit(classify)(.0006, nodes)


@pytest.mark.parametrize("arm,pin", [(RADIUS, None), (0., RADIUS), (RADIUS, RADIUS)])
def test_preflight_wire_radius_mismatch(arm, pin):
    sim = _filament_plates(.0005, "uniform", radius=arm, port_radius=pin)
    codes = [issue.code for issue in sim.preflight()]
    assert ("wire_radius_mismatch" in codes) == (not arm or pin is None)


def test_preflight_names_a_lumped_port_on_a_wire_with_a_radius():
    sim = _filament_plates(.0005, "uniform")
    sim._ports[0] = replace(sim._ports[0], extent=None)
    messages = [str(issue) for issue in sim.preflight() if issue.code == "wire_radius_mismatch"]
    assert len(messages) == 1 and "extent= and radius=" in messages[0]


def test_a_repeated_vertex_does_not_change_the_kind_of_a_wire():
    from rfx.geometry.rasterize_grid import wire_filament_nodes
    from rfx.errors import RfxRefusal
    sizes = [np.full(11, 1e-3), np.r_[np.full(5, .6e-3), np.full(6, 1.2e-3)], np.full(17, .6e-3)]
    axes = [np.r_[0., np.cumsum(d)][:-1] for d in sizes]
    path = [(5e-3, 3e-3, 1.8e-3), (5e-3, 3e-3, 6e-3), (8e-3, 3e-3, 6e-3)]
    repeated = [path[0], (5e-3, 3e-3, 2e-3), *path[1:]]
    for points in (path, repeated):
        with pytest.raises(RfxRefusal, match="separate wires"):
            wire_filament_nodes(points, .44e-3, axes, sizes)
    nodes = wire_filament_nodes(path, 1e-4, axes, sizes)
    assert [n for i, n in enumerate(wire_filament_nodes(repeated, 1e-4, axes, sizes))
            if i == 0 or n != nodes[0]] == nodes


def test_the_smallest_radius_does_not_depend_on_rounding():
    from rfx.geometry.rasterize_grid import wire_filament_nodes
    sizes = [np.full(9, 1e-3)] * 3
    axes = [np.arange(9) * 1e-3] * 3
    path = [(4e-3, 4e-3, 1e-3), (4e-3, 4e-3, 4e-3)]
    assert wire_filament_nodes(path, 5 * 1e-6, axes, sizes) == wire_filament_nodes(path, 5e-6, axes, sizes)


@pytest.mark.parametrize("window", [(1, 3), (4, 6)])
def test_traced_cells_at_the_wire(window):
    from rfx import Simulation
    from rfx._traced_refusal import TracedStructureRefusal
    from rfx.model.graded_admission import NominalProfile

    widths = np.full(10, .001)

    @jax.jit
    def assemble(dx):
        sim = Simulation(20e9, (.010,)*3, dx=.001, boundary="pec", dx_profile=dx,
                         nominal_profiles={"x": NominalProfile(widths, traced_cells=window)},
                         dt=1e-12, dt_min_cell=.001)
        sim.add(PolylineWire(((.005, .005, .002), (.005, .005, .008)), .00005), material="pec")
        cells = sim._assemble_materials(sim._build_nonuniform_grid(), pec_wires=[])[0]
        return cells.wire_factors.electric[0][5, 5, 5]

    if window == (4, 6):
        with pytest.raises(TracedStructureRefusal, match="PolylineWire radius requires static cell sizes"):
            assemble(widths)
    else:
        assert float(assemble(widths)) == pytest.approx(1.87777, rel=1e-5)


@pytest.mark.parametrize("width", [.001, .0016])
def test_lattice_radius_allows_one_rounding_step(width):
    import math
    from rfx.geometry.rasterize_grid import wire_filament_nodes

    sizes = [np.full(9, w) for w in (.001, width, .001)]
    axes = [np.arange(9) * d for d in sizes]
    path = [(.004, 4 * width, .001), (.004, 4 * width, .004)]
    limit = math.exp(-np.euler_gamma) * math.hypot(.001, width) / 4
    rounded = np.nextafter(limit, np.inf)
    for radius in (limit, rounded):
        assert wire_filament_nodes(path, radius, axes, sizes) == [(4, 4, 1), (4, 4, 4)]
    with pytest.raises(ValueError, match="lattice filament"):
        wire_filament_nodes(path, np.nextafter(rounded, np.inf), axes, sizes)


@pytest.mark.parametrize("radius", [0., 50e-6])
def test_vertices_on_one_mesh_node(radius):
    from rfx import Simulation

    sim = Simulation(8e9, (.012,) * 3, dx=.001, boundary="pec", snap="declared")
    points = tuple((.006, .006, z) for z in (.003, .0031, .009))
    sim.add(PolylineWire(points, radius), material="pec")
    with pytest.raises(ValueError, match="vertices 0 and 1.*same node.*mesh.*Drop.*refine"):
        sim.run(n_steps=2, skip_preflight=True, compute_s_params=False)


@pytest.mark.parametrize("radius,wall,reason", [
    (150e-6, False, "axial cell at a free end"),
    (300e-6, False, "lattice filament radius"),
    (150e-6, True, None),
])
def test_short_axial_cells_do_not_select_volume_sampling(radius, wall, reason):
    from rfx import Simulation

    sim = Simulation(8e9, (.012,) * 3, dx=.001, boundary="pec", snap="declared",
                     dz_profile=np.full(48, .00025))
    ends = (0., .012) if wall else (.003, .009)
    sim.add(PolylineWire(tuple((.0065, .0065, z) for z in ends), radius), material="pec")
    wires = []
    grid = sim._build_nonuniform_grid()
    if reason:
        with pytest.raises(ValueError, match=reason):
            sim._assemble_materials_nu(grid, pec_wires=wires)
    else:
        cells = sim._assemble_materials_nu(grid, pec_wires=wires)[0]
        assert len(wires) == 1 and wires[0].radius == radius
        assert np.max(cells.wire_factors.electric[0]) > 1.


@pytest.mark.parametrize("path", [
    ((.0065, .0065, .0031), (.0064, .0065, .0031), (.0064, .0065, .012)),
    ((.0065, .0065, .003), (.0065, .0065, .0031), (.0065, .0065, .012)),
    ((.0065, .0065, 0.), (.0065, .0065, .0061), (.0064, .0065, .0061), (.0064, .0065, .012))])
def test_thin_wire_with_a_leg_on_one_node_solves_as_its_legs(path):
    from rfx import Simulation

    def solve(*legs):
        sim = Simulation(8e9, (.012,) * 3, dx=.001, boundary="pec", snap="declared", dz_profile=np.full(48, .00025))
        for leg in legs:
            sim.add(PolylineWire(leg, .15e-3), material="pec")
        sim.add_source((.0075, .005, .003), "ex", amplitude_kind="field", waveform=lambda t: jnp.where(t == 0, 1., 0.))
        sim.add_probe((.0075, .005, .003), "ex")
        return sim.conductor_mask(), sim.forward(n_steps=12, skip_preflight=True).time_series

    want = solve(*zip(path, path[1:]))
    assert np.any(want[1])
    for whole in (path, path[::-1]):
        for got, value in zip(solve(whole), want):
            np.testing.assert_array_equal(got, value)


@pytest.mark.parametrize("radius,count,path", [
    (150e-6, 5, ((.0065, .0065, .003), (.0065, .0065, .0031), (.0095, .0065, .0031))),
    (300e-6, 12, ((.0065, .0065, .003), (.0065, .0065, .0031), (.0095, .0065, .0031))),
    (150e-6, 37, ((.0065, .0065, .0031), (.0064, .0065, .0031), (.0064, .0065, .012)))])
def test_collapsed_leg_keeps_its_volume_at_a_bend(radius, count, path):
    """The report and a refused source name the wire that owns each metal edge, in one path as in two."""
    from rfx import Simulation
    from rfx.errors import RfxRefusal

    def mask(*legs):
        sim = Simulation(8e9, (.012,) * 3, dx=.001, boundary="pec", snap="declared",
                         dz_profile=np.full(48, .00025))
        for leg in legs:
            sim.add(PolylineWire(leg, radius), material="pec")
        report = sim.realized_geometry()
        drawn = np.any([entity.edge_masks for entity in report.entities], axis=0)
        np.testing.assert_array_equal(drawn, report.edge_masks)
        sim.add_source((.0065, .006, .003), "ex", amplitude_kind="field", waveform=lambda t: t)
        with pytest.raises(RfxRefusal, match=r"\(assembly\): geometry\["):
            sim.forward(n_steps=1)
        return sim.conductor_mask()

    whole = mask(path)
    assert whole.sum() == count
    np.testing.assert_array_equal(mask(path[:2], path[1:]), whole)


def test_a_leg_on_one_node_is_metal_that_a_later_lossy_solid_takes_over():
    """The cells of such a leg belong to whatever solid is drawn last on them, in one path as in two."""
    from rfx import Box, Simulation
    from rfx.model.wall_loss import build_wall_operator

    path = ((.0065, .0065, .0031), (.0064, .0065, .0031), (.0064, .0065, .012))

    def solve(*legs):
        sim = Simulation(8e9, (.012,) * 3, dx=.001, boundary="pec", snap="declared", dz_profile=np.full(48, .00025))
        for leg in legs:
            sim.add(PolylineWire(leg, .15e-3), material="pec")
        plate = Box((.006, .006, .003), (.008, .007, .00325))
        sim.add(plate, material="pec")
        sim.add_wall_loss(shape=plate, sigma_bulk=1e3, f0=8e9)
        sim.add_source((.0065, .006, .00275), "ex", amplitude_kind="field", waveform=lambda t: jnp.where(t == 0, 1., 0.))
        sim.add_probe((.0065, .006, .003), "ex")
        model = sim._assemble_realized(sim._build_realized_grid(), nonuniform=True)
        lossy = build_wall_operator(sim, model, None, lane="forward")
        return ([int(m.sum()) for m in (lossy.mask_ex, lossy.mask_ey, lossy.mask_ez)],
                np.asarray(sim.forward(n_steps=12, skip_preflight=True, checkpoint=False).time_series[:, 0]))

    (kept, whole), (want, parts) = solve(path), solve(path[:2], path[1:])
    assert kept == want and sum(kept) > 0
    assert whole[1] != 0.
    np.testing.assert_array_equal(whole, parts)


def test_a_wire_with_a_leg_on_one_node_is_no_lossy_solid():
    from rfx import Simulation
    from rfx.errors import RfxRefusal

    sim = Simulation(8e9, (.012,) * 3, dx=.001, boundary="pec", snap="declared", dz_profile=np.full(48, .00025))
    wire = PolylineWire(((.0065, .0065, .0031), (.0064, .0065, .0031), (.0064, .0065, .012)), .15e-3)
    sim.add(wire, material="pec")
    sim.add_wall_loss(shape=wire, sigma_bulk=1e3, f0=8e9)
    with pytest.raises((RfxRefusal, NotImplementedError), match="must realize as a PEC solid, not a sheet or wire"):
        sim.forward(n_steps=2, skip_preflight=True)


def test_reports_count_the_metal_cell_of_a_leg_on_one_node():
    from rfx import Simulation

    path = ((.0065, .0065, .0031), (.0064, .0065, .0031), (.0064, .0065, .012))

    def drawn(*legs):
        sim = Simulation(8e9, (.012,) * 3, dx=.001, boundary="pec", snap="declared", dz_profile=np.full(48, .00025))
        for leg in legs:
            sim.add(PolylineWire(leg, .15e-3), material="pec")
        return sim

    whole, legs = drawn(path), drawn(path[:2], path[1:])
    cells = [sum(e.n_cells for e in sim.realized_geometry().entities) for sim in (whole, legs)]
    assert cells == [1, 1]
    codes = [{finding.code for finding in sim.preflight()} for sim in (whole, legs)]
    assert all("pec_box_one_cell" in found for found in codes)
