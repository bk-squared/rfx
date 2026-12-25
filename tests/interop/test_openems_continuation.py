"""Compare the exported primitives with rfx material cells and sheet nodes."""

import ast

import numpy as np
import pytest

from rfx import Box, Cylinder, GaussianPulse, Simulation
from rfx.boundaries.spec import Boundary, BoundarySpec
from rfx.interop import UnsupportedDesignFeature, design_to_dict, emit_openems_script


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
