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


def test_preflight_names_a_wire_port_without_a_radius():
    codes = {radius: [issue.code for issue in _plates(.0005, "uniform", radius=radius).preflight()]
             for radius in (None, RADIUS)}
    assert "wire_port_no_radius" in codes[None] and "wire_port_no_radius" not in codes[RADIUS]


def test_a_dipole_with_one_radius_settles_over_three_meshes():
    """Arms and pin of 0.15 mm. The same dipole with ``radius=0`` arms still moves by 28 ohm from 1.5 to 1 mm cells."""
    from rfx import GaussianPulse, Simulation

    centre, reactance = .03, []
    for cell in (.003, .0015, .001):
        sim = Simulation(7e9, (2 * centre,) * 3, dx=cell, boundary="cpml", cpml_layers=8)
        for low, high in ((-.015, -.003), (.003, .015)):
            sim.add(PolylineWire(((centre, centre, centre + low), (centre, centre, centre + high)), 1.5e-4),
                    material="pec")
        sim.add_port((centre, centre, centre - .003), "ez", extent=.006, impedance=50., radius=1.5e-4,
                     waveform=GaussianPulse(f0=4.5e9, bandwidth=.6))
        result = sim.run(n_steps=round(3e-9 / (cell * 1.9e-9)), compute_s_params=True,
                         s_param_freqs=np.array([4.5e9]), skip_preflight=True)
        gamma = complex(np.asarray(result.s_params)[0, 0, 0])
        reactance.append((50 * (1 + gamma) / (1 - gamma)).imag)
    assert np.ptp(reactance) < 4 and abs(reactance[2] - reactance[1]) < 1


def test_preflight_names_a_lumped_port_on_a_wire_with_a_radius():
    sim = _filament_plates(.0005, "uniform")
    sim._ports[0] = replace(sim._ports[0], extent=None)
    messages = [str(issue) for issue in sim.preflight() if issue.code == "wire_radius_mismatch"]
    assert len(messages) == 1 and "extent= and radius=" in messages[0]


@pytest.mark.parametrize("covered", [False, True])
def test_only_a_wire_outside_metal_is_compared_with_a_port(covered):
    from rfx import Box, Simulation

    sim = Simulation(8e9, (.012,) * 3, dx=.001, boundary="pec", snap="declared")
    if covered:
        sim.add(Box((.003, .003, 0.), (.009, .009, .006)), material="pec")
    sim.add(Box((.003, .003, .007), (.009, .009, .012)), material="pec")
    sim.add(PolylineWire(((.006, .006, .001), (.006, .006, .006)), 84e-6), material="pec")
    sim.add_port((.006, .006, .0065), "ez", impedance=50.)
    assert ("wire_radius_mismatch" in [issue.code for issue in sim.preflight()]) == (not covered)


@pytest.mark.parametrize("scene,named", [
    ("port edges in metal", False), ("a port edge on the wire", False), ("a lattice wire on the arm", False),
    ("a lattice arm beside the port", True)])
def test_a_port_is_compared_with_the_wire_its_live_edges_meet(scene, named):
    from rfx import Box, Simulation

    sim = Simulation(8e9, (.012,) * 3, dx=.001, boundary="pec", snap="declared")
    held = scene in ("port edges in metal", "a port edge on the wire")
    start = {"port edges in metal": .004, "a port edge on the wire": .003}.get(scene, .006)
    if held:
        sim.add(Box((.003, .003, .004), (.009, .009, .006)), material="pec")
    sim.add(PolylineWire(((.006, .006, .001), (.006, .006, .004 if held else .006)), 84e-6), material="pec")
    if scene == "a lattice wire on the arm":
        sim.add(PolylineWire(((.006, .006, .005), (.006, .006, .006)), 0.), material="pec")
    if scene == "a lattice arm beside the port":
        sim.add(PolylineWire(((.006, .006, .006), (.009, .006, .006)), 0.), material="pec")
    sim.add_port((.006, .006, start), "ez", extent=.008 - start, impedance=50.,
                 radius=None if held else 84e-6)
    assert ("wire_radius_mismatch" in [issue.code for issue in sim.preflight()]) == named


@pytest.mark.parametrize("ends", [(.003, .009), (0., .012)])
def test_the_report_measures_a_wire_along_its_centre_line(ends):
    from rfx import Simulation

    sim = Simulation(8e9, (.012,) * 3, dx=.001, boundary="pec", snap="declared")
    sim.add(PolylineWire(tuple((.006, .006, z) for z in ends), 84e-6), material="pec")
    row = sim.fidelity_report(print_report=False)[1]
    assert row["findings"] == []
    assert row["axes"][2]["declared_extent_um"] == pytest.approx(1e6 * (ends[1] - ends[0]))
    assert max(max(axis["face_residual_um"]) for axis in row["axes"]) < 1e-6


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
    ((.0065, .0065, 0.), (.0064, .0065, 0.), (.0064, .0065, .012)),
    ((.0065, .0065, 0.), (.0065, .0065, .0001), (.0065, .0065, .012)),
    ((.0065, .0065, 0.), (.0065, .0065, .0061), (.0064, .0065, .0061), (.0064, .0065, .012))])
def test_a_thin_wire_refuses_a_leg_on_one_node(path):
    from rfx import Simulation

    for points in (path, path[::-1]):
        sim = Simulation(8e9, (.012,) * 3, dx=.001, boundary="pec", snap="declared", dz_profile=np.full(48, .00025))
        sim.add(PolylineWire(points, .15e-3), material="pec")
        with pytest.raises(ValueError, match="fall on the same node .*Drop the redundant vertex or refine"):
            sim.forward(n_steps=2, skip_preflight=True)


@pytest.mark.parametrize("radius,count,path", [
    (150e-6, 5, ((.0065, .0065, .003), (.0065, .0065, .0031), (.0095, .0065, .0031))),
    (300e-6, 12, ((.0065, .0065, .003), (.0065, .0065, .0031), (.0095, .0065, .0031)))])
def test_a_volume_wire_keeps_the_cells_of_a_leg_on_one_node(radius, count, path):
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


@pytest.mark.parametrize("radius", [0., 150e-6])
def test_a_glass_on_a_thin_wire_is_not_reported_as_metal(radius):
    from rfx import Box, Simulation

    sim = Simulation(8e9, (.012,) * 3, dx=.001, boundary="pec", snap="declared", dz_profile=np.full(48, .00025))
    sim.add(PolylineWire(((.006, .006, 0.), (.006, .006, .012)), radius), material="pec")
    sim.add_material("glass", eps_r=3.)
    sim.add(Box((.006, .006, .003), (.007, .007, .00325)), material="glass")
    kinds = {finding["kind"] for row in sim.fidelity_report(print_report=False) for finding in row.get("findings", ())}
    assert not any("no-op" in kind for kind in kinds), kinds


@pytest.mark.parametrize("radius,realization", [(84e-6, "thin-wire self field outside other metal"),
                                                (0., "lattice filament")])
@pytest.mark.parametrize("low", [.005, .006])
def test_a_wire_beside_a_solid_is_reported_by_its_edges(low, radius, realization):
    from rfx import Box, Simulation

    sim = Simulation(8e9, (.012,) * 3, dx=.001, boundary="pec", snap="declared")
    sim.add(Box((low, low, 0.), (low + .001, low + .001, .007)), material="pec")
    sim.add(PolylineWire(((.006, .006, 0.), (.006, .006, .012)), radius), material="pec")
    row = sim.fidelity_report(print_report=False)[2]
    assert (row["n_cells"], row["edge_counts"], row["realization"]) == (0, (0, 0, 12), realization)
    assert "realized_wall_planes" not in row
    assert not {f["kind"] for f in row["findings"]} & {"absent", "declared-lossy-realized-pec"}
