"""Compare the exported primitives with rfx material cells and sheet nodes."""

import ast

import numpy as np
import pytest

from rfx import Box, Cylinder, GaussianPulse, Simulation
from rfx.boundaries.spec import Boundary, BoundarySpec
from rfx.interop import UnsupportedDesignFeature, design_to_dict, emit_openems_script, plan_openems_projection


def _scene(graded=False):
    profile = np.array([.0005] * 4 + [.001] * 12) if graded else None
    boundary = BoundarySpec(x="pec", y="pmc", z=Boundary(lo="cpml", hi="cpml", lo_thickness=3))
    sim = Simulation(freq_max=5e9, domain=(.016, .012, .014), dx=.001,
                     boundary=boundary, cpml_layers=5, dz_profile=profile)
    sim.add_material("ceramic", eps_r=6.25)
    return sim


def _feed(sim, **kwargs):
    sim.add_port((.013, .008, .001), "ez", impedance=68.,
                 waveform=GaussianPulse(f0=2.7e9, bandwidth=.7), **kwargs)


def _corners(script, primitive):
    offset = 2 if primitive == "AddLumpedPort" else 0
    return [np.array([ast.literal_eval(arg) for arg in node.args[offset:offset + 2]])
            for node in ast.walk(ast.parse(script))
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
            and node.func.attr == primitive]


@pytest.mark.parametrize("graded", [False, True])
def test_boxes_follow_filled_cells_and_leave_the_gap_and_walls(graded):
    sim = _scene(graded)
    gap = .0005 if graded else .001
    sim.add(Box((0., 0., 0.), (.004, .003, .014)), material="ceramic")
    sim.add(Box((.006, .004, gap), (.009, .007, .013)), material="ceramic")
    sim.add(Box((.012, .009, .004), (.016, .012, .009)), material="ceramic")
    sim.add(Box((.002, .006, .005), (.005, .009, .0138)), material="ceramic")
    _feed(sim)
    grid = sim._build_realized_grid()
    materials, *_ = sim._assemble_materials(grid, pec_sheets=[], pec_wires=[])
    eps = np.asarray(materials.eps_r)
    script = emit_openems_script(design_to_dict(sim))
    through, short, wall, partial = _corners(script, "AddBox")
    nodes = 1e3 * np.array([grid.node_of(2, k) for k in range(grid.shape[2])])
    for box, x, y in ((through, 1, 1), (short, 7, 5), (wall, 14, 10), (partial, 3, 7)):
        filled = np.flatnonzero(eps[x, y, :-1] == 6.25)
        np.testing.assert_allclose(box[:, 2], nodes[[filled[0], filled[-1] + 1]])
    np.testing.assert_allclose(through[:, 2], [-3 * gap * 1e3, 19])
    np.testing.assert_allclose(short[:, 2], [gap * 1e3, 13])
    assert eps[-2, -2, grid.index_of(2, .006)] == 6.25
    np.testing.assert_allclose(wall, [[12, 9, 4], [16, 12.5, 9]])
    assert partial[1, 2] == pytest.approx(19)
    port, = _corners(script, "AddLumpedPort")
    np.testing.assert_allclose(port[:, 2], [1, 1.5 if graded else 2])


def test_a_backing_past_the_domain_fills_the_edges_of_the_layers():
    sim = Simulation(5e9, (.02,) * 3, dx=.001, boundary="cpml", cpml_layers=4, snap="declared")
    sim.add_material("glass", eps_r=4.)
    sim.add(Box((.02, 0., 0.), (.028, .02, .02)), material="glass")
    _feed(sim)
    box, = _corners(emit_openems_script(design_to_dict(sim)), "AddBox")
    np.testing.assert_allclose(box, [[20, -4, -4], [24, 24, 24]])


@pytest.mark.parametrize("graded", [False, True])
def test_conductor_cells_and_sheet_planes_reach_the_mesh_ends(graded):
    sim = _scene(graded)
    sim.add_material("foil", sigma=8e6)
    sim.add(Box((.002, .002, 0.), (.004, .005, .014)), material="foil")
    sim.add(Box((.006, .002, 0.), (.006, .006, .014)), material="pec")
    sim.add_thin_conductor(Box((.010, .002, 0.), (.010, .007, .014)), sigma_bulk=3e7)
    _feed(sim)
    grid = sim._build_realized_grid()
    sheets = []
    _, _, _, pec, *_ = sim._assemble_materials(grid, pec_sheets=sheets, pec_wires=[])
    metal, sheet, thin = _corners(emit_openems_script(design_to_dict(sim)), "AddBox")
    assert np.asarray(pec)[2, 3, :-1].all()
    ends = [grid.node_of(2, i) * 1e3 for i in (0, grid.shape[2] - 1)]
    np.testing.assert_allclose(metal[:, 2], ends)
    for spec, box, plane in zip(sheets, (sheet, thin), (6, 10), strict=True):
        assert np.asarray(spec.footprint)[plane, 4, :].all()
        np.testing.assert_allclose(box[:, 2], ends)
        np.testing.assert_allclose(box[:, 0], [plane, plane])


def test_port_termination_holds_the_named_sheet():
    sim = _scene()
    strip = Box((.009, .006, 0.), (.014, .006, .014))
    sim.add(strip, material="pec")
    sim.add_port((.011, .004, .007), "ey", impedance=72., extent=.002, terminates=strip,
                 waveform=GaussianPulse(f0=2.7e9, bandwidth=.7))
    sheet, = _corners(emit_openems_script(design_to_dict(sim)), "AddBox")
    np.testing.assert_allclose(sheet[:, 2], [0, 14])


@pytest.mark.parametrize("material", ["ceramic", "pec"])
def test_one_cylinder_cap_continues_without_moving_the_other(material):
    sim = _scene()
    sim.add(Cylinder((.006, .006, .009), radius=.002, height=.010, axis="z"), material=material)
    _feed(sim)
    cylinder, = _corners(emit_openems_script(design_to_dict(sim)), "AddCylinder")
    np.testing.assert_allclose(cylinder, [[6, 6, 4], [6, 6, 19]])


def test_side_of_cylinder_is_named_in_header():
    sim = _scene()
    sim.add(Cylinder((.006, .006, .002), radius=.002, height=.006, axis="x"), material="ceramic")
    _feed(sim)
    header = emit_openems_script(design_to_dict(sim)).split('"""')[1]
    assert "geometry[0] cylinder is not continued at z-lo" in " ".join(header.split())


def test_lossy_film_cannot_be_replaced_by_pec():
    sim = _scene()
    sim.add_thin_conductor(Box((.008, .002, 0.), (.008, .007, .014)), sigma_bulk=3e4)
    _feed(sim)
    with pytest.raises(UnsupportedDesignFeature, match="sheet loss"):
        emit_openems_script(design_to_dict(sim))


FINE_ENDS = [.0005] * 4 + [.001] * 2 + [.0005] * 4
FINE_MIDDLE = [.001] * 2 + [.0005] * 4 + [.001] * 2


@pytest.mark.parametrize("faces, profile, boxes", [
    (("cpml", "cpml", "pmc", "cpml", "cpml", "pmc"), None,
     [("a", (0, 2, 0), (6, 7, 5.7)), ("void", (.3, 0, 0), (8, 7, 4.7))]),
    (("cpml", "cpml", "cpml", "cpml", "pmc", "pec"), None,
     [("b", (2, .3, 0), (8, 6, 1)), ("void", (0, 1, 0), (8, 4.7, 6))]),
    (("cpml", "cpml", "pmc", "cpml", "cpml", "pmc"), FINE_ENDS,
     [("lossy", (0, .3, 0), (2.7, 7, 6)), ("void", (0, 0, 2), (5, 7, 6)), ("b", (0, .3, 3), (7.3, 7, 6))]),
    (("cpml", "cpml", "cpml", "pmc", "cpml", "pec"), FINE_MIDDLE,
     [("lossy", (3.3, 0, 0), (8, 7, 6)), ("void", (0, 0, 0), (8, 7, 3.3)), ("lossy", (4.7, 0, 0), (8, 4.3, 4.3))]),
    (("pmc", "cpml", "pmc", "cpml", "pmc", "cpml"), FINE_ENDS,
     [("a", (.7, 0, 1), (8, 7, 6)), ("void", (3, 0, 0), (7, 6.3, 1.7)), ("void", (0, 0, 2.3), (8, 7, 6))]),
])
def test_boxes_and_the_holes_cut_in_them_fill_the_cells_rfx_fills(faces, profile, boxes):
    """Read every exported box at the centre of every rfx cell, absorbers and their corners included."""
    x, y, z = (Boundary(lo=faces[i], hi=faces[i + 1]) for i in (0, 2, 4))
    sim = Simulation(freq_max=9e9, domain=(.008, .007, .006), dx=.001, boundary=BoundarySpec(x=x, y=y, z=z),
                     cpml_layers=3, dz_profile=None if profile is None else np.array(profile))
    for name, eps, sigma in (("void", 1., 0.), ("a", 2.5, 0.), ("b", 4., 0.), ("lossy", 6.5, .3)):
        sim.add_material(name, eps_r=eps, sigma=sigma)
    for material, lo, hi in boxes:
        sim.add(Box(tuple(1e-3 * v for v in lo), tuple(1e-3 * v for v in hi)), material=material)
    sim.add_port((.004, .003, .002), "ez", impedance=50., waveform=GaussianPulse(f0=5e9, bandwidth=.7))
    grid = sim._build_realized_grid()
    solved, *_ = sim._assemble_materials(grid, pec_sheets=[], pec_wires=[])
    plan = plan_openems_projection(design_to_dict(sim))
    values = {material.ident: material for material in plan.materials}
    nodes = [1e3 * np.array([grid.node_of(a, i) for i in range(n)]) for a, n in enumerate(grid.shape)]
    centres = np.meshgrid(*((line[1:] + line[:-1]) / 2 for line in nodes), indexing="ij")
    eps, sigma = np.ones(centres[0].shape), np.zeros(centres[0].shape)
    for box in sorted(plan.geometry, key=lambda box: box.priority):
        inside = np.logical_and.reduce([(lo <= c) & (c <= hi) for lo, c, hi in zip(box.start_mm, centres, box.stop_mm)])
        eps[inside], sigma[inside] = values[box.material_ident].epsilon, values[box.material_ident].kappa
    np.testing.assert_allclose(eps, np.asarray(solved.eps_r)[:-1, :-1, :-1], rtol=1e-6)
    np.testing.assert_allclose(sigma, np.asarray(solved.sigma)[:-1, :-1, :-1], rtol=1e-6)


def test_a_drilled_hole_goes_on_through_both_absorbers():
    sim = _scene()
    sim.add_material("void", eps_r=1.)
    sim.add(Box((0., 0., 0.), (.016, .012, .014)), material="ceramic")
    sim.add(Cylinder((.006, .006, .007), radius=.002, height=.014, axis="z"), material="void")
    _feed(sim)
    hole, = _corners(emit_openems_script(design_to_dict(sim)), "AddCylinder")
    np.testing.assert_allclose(hole, [[6, 6, -3], [6, 6, 19]])


@pytest.mark.parametrize("profile", [None, [.0005] * 4 + [.001] * 6])
@pytest.mark.parametrize("height", [.00301, .0033, .0037])
def test_a_sheet_drawn_off_the_mesh_lies_on_the_plane_rfx_solves(profile, height):
    """openEMS gives a sheet between two mesh lines no metal at all."""
    sim = Simulation(freq_max=5e9, domain=(.012, .010, .008), dx=.001, boundary="pec",
                     dz_profile=None if profile is None else np.array(profile))
    sim.add(Box((0, 0, height), (.012, .010, height)), material="pec")
    sim.add_port((.004, .005, .001), "ez", impedance=50., waveform=GaussianPulse(f0=2.7e9, bandwidth=.7))
    solved = []
    grid = sim._build_realized_grid()
    sim._assemble_materials(grid, pec_sheets=solved, pec_wires=[])
    plan = plan_openems_projection(design_to_dict(sim))
    sheet, = plan.geometry
    assert sheet.start_mm[2] == sheet.stop_mm[2] == pytest.approx(1e3 * grid.node_of(2, solved[0].plane))
    assert sheet.start_mm[2] in plan.mesh_lines_mm["z"]


def test_a_port_on_the_last_node_drives_the_last_edge_inside_the_mesh():
    sim = Simulation(freq_max=5e9, domain=(.012, .010, .008), dx=.001, boundary="pec")
    sim.add_port((.004, .005, .008), "ez", impedance=50., waveform=GaussianPulse(f0=2.7e9, bandwidth=.7))
    plan = plan_openems_projection(design_to_dict(sim))
    assert (plan.ports[0].start_mm[2], plan.ports[0].stop_mm[2]) == pytest.approx((7, 8))
    assert plan.mesh_lines_mm["z"] == pytest.approx(range(9))
    assert any("-1.000 cells" in note for note in plan.approximations)
