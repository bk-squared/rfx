"""How far past its last node a sheet's free edge is solved, and what each report says about it.

Bars, fixed before the first run. The offset is ``1/4 sqrt(h_t^2 + h_n^2)`` (``h_t`` across the edge in the
sheet's plane, ``h_n`` normal to the sheet): 0.2577, 0.2795, 0.3536 and 0.5590 cells of ``h_t`` at
``h_n/h_t`` = 1/4, 1/2, 1 and 2, within 1e-4. A report on a microstrip of 8 cells across 1.27 mm (Tsalamengas
and Fikioris, IEEE T-MTT 2003) and on a fin line (Shih and Hoefer, IEEE T-MTT 1980) gives it within 0.002 cell
per free edge. Where the rule does not apply 0.35 stays and the text says so.
"""
import warnings

import numpy as np
import pytest

from rfx import Box, Simulation
from rfx.boundaries.spec import Boundary, BoundarySpec
from rfx.mesh_edges import (
    CHECKED_FILM_OHMS, EDGE_OFFSET, SheetEdge, edge_aware_profile, edge_aware_profiles, edge_offset_rule,
    solved_sheet_span,
)
from rfx.model.sheet_surroundings import SheetSurroundings

MM = 1e-3
STRIP, HEIGHT = 1.27 * MM, 1.27 * MM
CELL = STRIP / 8


def quiet(call, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return call(*args, **kwargs)


def findings(sim, code):
    return [issue for issue in quiet(sim.preflight, strict=False) if issue.code == code]


def sheet_axis(sim, axis, entity="geometry[1]"):
    report = quiet(sim.fidelity_report, print_report=False)
    item = next(item for item in report if item["entity"].startswith(entity))
    return next(ax for ax in item["axes"] if ax["axis"] == axis)


def row(sim, axis, label="geometry[1]"):
    """One axis of one entity of the public record."""
    entity = next(e for e in quiet(sim.realized_geometry).entities if e.label == label)
    return entity.axes["xyz".index(axis)]


def microstrip(ratio, *, above=1.0, thick=False, snap="declared"):
    """8 cells across the strip, uniform along y; the air cells are ``above`` times the substrate's."""
    below = int(round(HEIGHT / (ratio * CELL)))
    air = int(round(4 * HEIGHT / (ratio * CELL * above)))
    dz = np.r_[np.full(below, HEIGHT / below), np.full(air, 4 * HEIGHT / air)]
    domain = (8 * CELL, 40 * CELL, float(dz.sum()))
    sim = Simulation(freq_max=5e9, domain=domain, dx=CELL, boundary="pec", snap=snap,
                     dy_profile=np.full(40, CELL), dz_profile=dz)
    sim.add_material("substrate", eps_r=8.875)
    sim.add(Box((0, 0, 0), (domain[0], domain[1], HEIGHT)), material="substrate")
    top = HEIGHT + (dz[below] if thick else 0.0)
    sim.add(Box((0, 16 * CELL, HEIGHT), (domain[0], 24 * CELL, top)), material="pec")
    return sim


@pytest.mark.parametrize("ratio, cells", [(0.25, 0.2577), (0.5, 0.2795), (1.0, 0.3536), (2.0, 0.5590)])
def test_the_rule(ratio, cells):
    assert edge_offset_rule(1.0, ratio) == pytest.approx(cells, abs=1e-4)
    assert edge_offset_rule(3e-4, ratio * 3e-4) == pytest.approx(cells, abs=1e-4)


@pytest.mark.parametrize("ratio, cells", [(0.5, 0.2795), (1.0, 0.3536), (2.0, 0.5590)])
def test_every_report_on_a_microstrip_uses_the_rule(ratio, cells):
    sim = microstrip(ratio)
    axis = sheet_axis(sim, "y")
    solved = (axis["realized_extent_um"] - 1e6 * STRIP) / 2 / (1e6 * CELL)
    assert solved == pytest.approx(cells, abs=0.002)
    assert "by the rule" in axis["solved_edge"] and f"h_n/h_t = {ratio:.3g}" in axis["solved_edge"]
    size, = findings(sim, "sheet_effective_size")
    assert "each free edge" in str(size) and f"{cells:.3f} cell" in str(size) and "by the rule" in str(size)
    census, = findings(sim, "off_lattice_design_edges")
    assert "by the rule" in str(census)
    record = row(sim, "y")
    assert [offset.basis for offset in record.edge_offsets] == ["rule", "rule"]
    assert record.edge_offsets[0].cells == pytest.approx(cells, abs=0.002)


def test_the_report_on_a_fin_line_with_square_cells():
    """A 7.112 x 3.556 mm guide with a 0.254 mm substrate of eps_r 2.22 and a 0.762 mm slot."""
    cell = 0.127 * MM
    domain = (56 * cell, 28 * cell, 8 * cell)
    sim = Simulation(freq_max=40e9, domain=domain, dx=cell, boundary="pec", snap="declared")
    sim.add_material("substrate", eps_r=2.22)
    sim.add(Box((28 * cell, 0, 0), (30 * cell, domain[1], domain[2])), material="substrate")
    for lo, hi in ((0.0, 11 * cell), (17 * cell, domain[1])):
        sim.add(Box((28 * cell, lo, 0), (28 * cell, hi, domain[2])), material="pec")
    for entity, nodes in (("geometry[1]", 11), ("geometry[2]", 11)):
        axis = sheet_axis(sim, "y", entity)
        assert axis["realized_extent_um"] / (1e6 * cell) - nodes == pytest.approx(0.3536, abs=0.002)
        assert "by the rule" in axis["solved_edge"]


def test_unequal_cells_above_and_below_keep_the_fixed_offset():
    sim = microstrip(1.0, above=2.0)
    axis = sheet_axis(sim, "y")
    solved = (axis["realized_extent_um"] - 1e6 * STRIP) / 2 / (1e6 * CELL)
    assert solved == pytest.approx(EDGE_OFFSET, abs=1e-9)
    size, = findings(sim, "sheet_effective_size")
    for text in (axis["solved_edge"], str(size)):
        assert "0.35 cell" in text and "does not apply" in text
        assert "ratio of 2" in text
        assert "no single offset holds there, because it depends on the substrate, the mode and the frequency" in text
        assert "Use equal cells above and below the trace" in text


def test_a_wall_that_ends_on_a_dielectric_face_keeps_the_fixed_offset():
    domain = (12 * MM, 8 * MM, 12 * MM)
    sim = Simulation(freq_max=5e9, domain=domain, dx=1 * MM, boundary="pec", snap="declared")
    sim.add_material("substrate", eps_r=2.2)
    sim.add(Box((0, 0, 0), (domain[0], domain[1], 5 * MM)), material="substrate")
    sim.add(Box((6 * MM, 0, 0), (6 * MM, domain[1], 5 * MM)), material="pec")
    axis = sheet_axis(sim, "z")
    assert axis["realized_extent_um"] == pytest.approx(5350.0, abs=1e-6)
    assert "does not apply" in axis["solved_edge"] and "dielectric face" in axis["solved_edge"]


def test_metal_one_cell_thick_does_not_claim_the_rule():
    report = quiet(microstrip(1.0, thick=True).fidelity_report, print_report=False)
    item = next(item for item in report if item["entity"].startswith("geometry[1]"))
    assert "does not apply" in item["realization"]
    assert not any("solved_edge" in axis for axis in item["axes"])
    assert next(a for a in item["axes"] if a["axis"] == "y")["realized_extent_um"] == pytest.approx(1e6 * STRIP)


@pytest.mark.parametrize("thick, offset, words", [
    (False, 0.35355, "by the rule"), (True, EDGE_OFFSET, "the metal is one cell thick or thicker")])
def test_the_microstrip_port_clearance_names_its_offset(thick, offset, words):
    cell = 2.0**-13
    domain = (32 * cell, 16 * cell, 12 * cell)
    sim = Simulation(snap="declared", freq_max=5e9, domain=domain, dx=cell, cpml_layers=8,
                     boundary=BoundarySpec(x="cpml", y="cpml", z=Boundary(lo="pec", hi="cpml")))
    sim.add_material("substrate", eps_r=3.66)
    sim.add(Box((0, 0, 0), (domain[0], domain[1], 3 * cell)), material="substrate")
    sim.add(Box((0, 2 * cell, 3 * cell), (domain[0], 6 * cell, (4 if thick else 3) * cell)), material="pec")
    sim.add_msl_port((8 * cell, 4 * cell, 0), width=4 * cell, height=3 * cell, direction="+x", name="feed",
                     n_probe_offset=5, n_probe_spacing=2)
    near, = [f for f in findings(sim, "msl_port_geometry") if f.diagnostic.code == "msl.lateral_clearance"]
    assert near.diagnostic.values["lateral_clearance_m"] == pytest.approx((2 - offset) * cell, rel=1e-4)
    assert words in str(near)


def edge(cells_y, node, *, side=-1, normal=(1.0, 1.0)):
    """The offset of a wide sheet that ends at ``node`` on a graded axis; ``side`` is the metal's side."""
    y = np.r_[0.0, np.cumsum(cells_y)]
    z = np.r_[np.arange(5) * normal[0], 4 * normal[0] + np.arange(1, 5) * normal[1]]
    nodes = (np.arange(9.0), y, z)
    shape = tuple(map(len, nodes))
    footprint = np.zeros(shape, dtype=bool)
    footprint[:, slice(0, node + 1) if side < 0 else slice(node, None), 4] = True
    around = SheetSurroundings(nodes, shape, (False,) * 3, (8.0, y[-1], z[-1]))
    lo, hi = (0.0, y[node]) if side < 0 else (y[node], y[-1])
    span = solved_sheet_span(footprint, 1, y, lo, hi, y[-1], normal_axis=2, surroundings=around)
    return span.offset_hi if side < 0 else span.offset_lo


@pytest.mark.parametrize("ratio", [1.3, 2.0])
@pytest.mark.parametrize("side", [-1, 1])
def test_a_jump_at_the_edge_is_an_estimate_with_the_outside_cell(ratio, side):
    offset = edge([1.0] * 6 + [ratio] * 6, 6, side=side)
    outside = ratio if side < 0 else 1.0
    assert offset.basis == "estimate" and "the cells change near the edge" in str(offset)
    assert offset.cells == pytest.approx(0.25 * np.hypot(outside, 1.0) / outside, abs=1e-12)


def test_the_default_edge_aware_mesh_is_an_estimate():
    """It returns one equal cell and then a wider one."""
    profile = edge_aware_profile(0.0, 23.0, 1.25, sheet_edges=[SheetEdge(9.3, -1)], faces=[10.35])
    node = int(np.argmin(np.abs(profile.nodes - profile.metal_end_nodes[0])))
    beside = profile.cells[node - 2:node + 2]
    assert beside.max() > 1.01 * beside.min()
    assert edge(profile.cells, node, normal=(1.0, 1.0)).basis == "estimate"


def test_two_equal_cells_on_each_side_are_the_rule():
    offset = edge([1.69, 1.3, 1, 1, 1, 1, 1.3, 1.69], 4)
    assert offset.basis == "rule" and offset.cells == pytest.approx(0.35355, abs=1e-5)


def test_a_gap_or_a_strip_of_one_cell_is_an_estimate():
    domain = (12 * MM, 20 * MM, 8 * MM)
    sim = Simulation(freq_max=5e9, domain=domain, dx=1 * MM, boundary="pec", snap="declared")
    for lo, hi in ((4, 8), (9, 13), (16, 17)):
        sim.add(Box((0, lo * MM, 4 * MM), (domain[0], hi * MM, 4 * MM)), material="pec")
    entities = quiet(sim.realized_geometry).entities
    low, high = entities[0].axes[1].edge_offsets
    assert low.basis == "rule" and high.basis == "estimate" and "gap" in high.reason
    assert [offset.basis for offset in entities[2].axes[1].edge_offsets] == ["estimate"] * 2


@pytest.mark.parametrize("ratio, covered, past, refused", [
    (2.0, 20, EDGE_OFFSET, True), (2.0, 20, 0.5590, False),
    (0.5, 8, EDGE_OFFSET, True), (0.5, 8, 0.2795, False)])
def test_strict_follows_the_rule_in_both_directions(ratio, covered, past, refused):
    """A strip drawn 0.35 cell past its last nodes is no longer accepted at these cell shapes."""
    cell = 1 * MM
    width = (covered + 2 * past) * cell
    domain = (4 * cell, (covered + 12) * cell, 12 * ratio * cell)
    sim = Simulation(freq_max=5e9, domain=domain, dx=cell, boundary="pec", snap="strict",
                     dz_profile=np.full(12, ratio * cell))
    lo = (6 - past) * cell
    sim.add(Box((0, lo, 6 * ratio * cell), (domain[0], lo + width, 6 * ratio * cell)), material="pec")
    assert [f.severity for f in findings(sim, "sheet_effective_size")] == (["error"] if refused else [])


@pytest.mark.parametrize("ratio, cells, words", [
    (1.0, 0.3536, "an estimate by the rule"), (2.0, 0.35, "the rule would close it")])
def test_a_gap_of_one_cell_is_never_reported_closed(ratio, cells, words):
    """At h_n/h_t = 2 two edges at 0.56 cell each would overlap in a gap of one cell."""
    cell = 1 * MM
    domain = (4 * cell, 21 * cell, 8 * ratio * cell)
    sim = Simulation(freq_max=5e9, domain=domain, dx=cell, boundary="pec", snap="declared",
                     dz_profile=np.full(8, ratio * cell))
    for lo, hi in ((5, 10), (11, 16)):
        sim.add(Box((0, lo * cell, 4 * ratio * cell), (domain[0], hi * cell, 4 * ratio * cell)), material="pec")
    left, right = (row(sim, "y", f"geometry[{i}]") for i in (0, 1))
    assert left.edge_offsets[1].cells == right.edge_offsets[0].cells == pytest.approx(cells, abs=1e-4)
    assert words in left.edge_offsets_text and "gap beside the edge is one cell wide" in left.edge_offsets_text
    assert right.bounds_m[0] > left.bounds_m[1]


PATCH = (4 * MM, 5 * MM, 5 * MM, 12 * MM, 11 * MM, 5 * MM)


def film(ohms, *, snap="strict", profiles=None, join=False, box=PATCH):
    domain = (16 * MM, 16 * MM, 10 * MM)
    sim = Simulation(freq_max=5e9, domain=domain, dx=1 * MM, boundary="pec", snap=snap, **(profiles or {}))
    thickness = 1e-6
    sim.add_thin_conductor(Box(box[:3], box[3:]), sigma_bulk=1 / (ohms * thickness), thickness=thickness)
    if join:
        for lo, hi in ((0.0, box[0]), (box[3], domain[0])):
            sim.add(Box((lo, box[1], box[2]), (hi, box[4], box[5])), material="pec")
    return sim


@pytest.mark.parametrize("ohms", [0.5, 10.0, 35.0])
def test_a_resistive_patch_is_reported_at_its_solved_size(ohms):
    size, = findings(film(ohms), "sheet_effective_size")
    assert size.severity == "error"
    assert "x: drawn 8mm, nodes cover 8mm, solved as 8.707mm (+8.84%), each free edge 0.354 cell by the rule" in str(size)
    assert "y: drawn 6mm" in str(size)
    axis = sheet_axis(film(ohms), "x", "thin_conductor[0]")
    assert axis["realized_extent_um"] == pytest.approx(8707.1, abs=0.1)
    with pytest.raises(ValueError, match="conductor sheet dimension"):
        quiet(film(ohms).run, n_steps=2)


def test_an_edge_aware_mesh_makes_a_resistive_patch_right_under_strict():
    box = Box(PATCH[:3], PATCH[3:])
    profiles = edge_aware_profiles((16 * MM, 16 * MM, 10 * MM), 1 * MM, sheets=[box], axes="xyz",
                                   equal_normal_cells=True)
    sim = film(10.0, profiles=profiles)
    codes = {issue.code for issue in quiet(sim.preflight, strict=False)}
    assert not codes & {"sheet_effective_size", "dc_film_area"}
    assert sheet_axis(sim, "x", "thin_conductor[0]")["realized_extent_um"] == pytest.approx(8000.0, abs=1e-3)
    quiet(sim.run, n_steps=2)


def test_a_film_joined_along_its_current_keeps_its_covered_width():
    sim = film(10.0, join=True)
    assert not findings(sim, "sheet_effective_size") or "thin_conductor[0]" not in str(
        findings(sim, "sheet_effective_size")[0])
    axis = sheet_axis(sim, "y", "thin_conductor[0]")
    assert axis["realized_extent_um"] == pytest.approx(6000.0, abs=1e-6)
    assert "conducts over the width it covers" in axis["solved_edge"]


def test_a_film_above_the_checked_resistance_says_so():
    sim = film(100.0)
    assert CHECKED_FILM_OHMS == 35.0
    assert not findings(sim, "sheet_effective_size")
    axis = sheet_axis(sim, "x", "thin_conductor[0]")
    assert axis["realized_extent_um"] == pytest.approx(8000.0, abs=1e-6)
    assert "is not checked" in axis["solved_edge"]


class Outline:
    """A flat triangulated outline, drawn on a node plane normal to z."""

    def __init__(self, corners, triangles):
        self.corners, self.triangles = np.asarray(corners, dtype=float), triangles

    def _projected_triangles(self, normal_axis):
        return self.corners[np.asarray(self.triangles)]

    def footprint_area(self, normal_axis):
        a, b, c = np.moveaxis(self._projected_triangles(normal_axis), 1, 0)
        return float(np.sum(np.abs(np.cross(b - a, c - a))) / 2)


def test_a_mesh_outline_along_the_axes_uses_the_rule_and_a_slanted_one_does_not():
    from rfx.boundaries.pec import SheetSpec
    from rfx.geometry.coverage import realized_sheet_size_metrics, straight_outline
    from rfx.geometry.rasterize_grid import coords_from_uniform_grid, sheet_spec_from_shape

    sim = Simulation(freq_max=5e9, domain=(16 * MM, 16 * MM, 10 * MM), dx=1 * MM, boundary="pec")
    grid = sim._build_realized_grid()
    coords = coords_from_uniform_grid(grid)
    spec = sheet_spec_from_shape(Box((4 * MM, 5 * MM, 5 * MM), (12 * MM, 11 * MM, 5 * MM)), coords, grid=grid,
                                 cell_sizes=tuple(grid.cells(a) for a in range(3)))
    assert isinstance(spec, SheetSpec)
    square = Outline([(4 * MM, 5 * MM), (12 * MM, 5 * MM), (12 * MM, 11 * MM), (4 * MM, 11 * MM)],
                     [(0, 1, 2), (0, 3, 2)])
    slanted = Outline([(4 * MM, 5 * MM), (12 * MM, 5 * MM), (12 * MM, 11 * MM), (4 * MM, 10 * MM)],
                      [(0, 1, 2), (0, 2, 3)])
    assert straight_outline(square, 2) and not straight_outline(slanted, 2)
    around = SheetSurroundings(tuple(coords)[:3], grid.shape, (False,) * 3, grid.domain)
    judged = realized_sheet_size_metrics(square, spec, grid, normal_axis=2, surroundings=around)
    fixed = realized_sheet_size_metrics(slanted, spec, grid, normal_axis=2, surroundings=around)
    perimeter = 2 * (8 + 6) * MM * MM
    assert judged.realized_area == pytest.approx(48 * MM**2 + 0.35355 * perimeter, rel=1e-5)
    assert {offset.basis for offset in judged.edge_offsets} == {"rule"}
    assert fixed.realized_area == pytest.approx(48 * MM**2 + EDGE_OFFSET * perimeter, rel=1e-9)
    assert not fixed.edge_offsets
