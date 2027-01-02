"""How far past its last node a sheet's free edge is solved, and what each report says about it.

Bars, fixed before the first run. The offset is ``1/4 sqrt(h_t^2 + h_n^2)`` (``h_t`` across the edge in the
sheet's plane, ``h_n`` normal to the sheet): 0.2577, 0.2795, 0.3536 and 0.5590 cells of ``h_t`` at
``h_n/h_t`` = 1/4, 1/2, 1 and 2, within 1e-4. A report on a microstrip of 8 cells across 1.27 mm (Tsalamengas
and Fikioris, IEEE T-MTT 2003) and on a fin line (Shih and Hoefer, IEEE T-MTT 1980) gives it within 0.002 cell
per free edge. Where the rule does not apply 0.35 stays and the text says so. On a grating of strips the edge
read from the exact capacitance comes closer to the rule over 32, 64 and 128 cells per strip and lies within
2e-4 cell of it at 128.
"""
import warnings

import jax
import numpy as np
import pytest

from rfx import Box, Simulation
from rfx.boundaries.spec import Boundary, BoundarySpec
from rfx.mesh_edges import (
    CHECKED_FILM_OHMS, EDGE_OFFSET, SheetEdge, edge_aware_profile, edge_aware_profiles, edge_offset_rule,
    solved_sheet_span,
)
from rfx.model.sheet_surroundings import SheetSurroundings
from tests._scene_changes import assert_same, mirror, run_pair, turn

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


def grating_edge(cells, height):
    """Where the edge of a strip is solved, in cells past its last node.

    An endless row of strips and gaps, each ``cells`` cells wide, at alternating potential. The charge follows from
    the five-point equations of the two half spaces, whose cells are ``height`` high, and is set against the exact
    ``C = 4 eps0 K(k)/K(k')``, ``k = sin(pi w / 2p)``, of strips ``w`` wide at a pitch ``p``.
    """
    from scipy.optimize import brentq
    from scipy.special import ellipk

    count = 4 * cells
    phase = 2 * np.pi * np.arange(count) / count
    odd = np.arange(count) % 2 == 1
    s = height * np.sin(phase[odd] / 2)
    response = np.zeros(count)
    response[odd] = height / (4 * s * np.sqrt(1 + s * s))
    kernel = np.fft.ifft(response).real
    metal = np.arange(cells + 1)
    charge = np.linalg.solve(kernel[(metal[:, None] - metal[None]) % count], np.ones(cells + 1)).sum() / 2

    def exact(width):
        k = np.sin(np.pi * width / (4 * cells))
        return 4 * ellipk(k * k) / ellipk(1 - k * k)

    return (brentq(lambda width: exact(width) - charge, 1e-9, 2 * cells * (1 - 1e-12)) - cells) / 2


@pytest.mark.parametrize("ratio", [0.25, 0.5, 1.0, 2.0, 3.8])
def test_the_rule_is_where_the_edge_of_a_strip_grating_is_solved(ratio):
    solved = [grating_edge(cells, ratio) for cells in (32, 64, 128)]
    miss = [abs(edge - edge_offset_rule(1.0, ratio)) for edge in solved]
    assert miss[0] > miss[1] > miss[2] and miss[2] < 2e-4
    assert abs(solved[2] - EDGE_OFFSET) > 10 * miss[2]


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
    assert "a thin sheet lying in a face, not of a wall that ends on one" in axis["solved_edge"]


def test_metal_one_cell_thick_does_not_claim_the_rule():
    report = quiet(microstrip(1.0, thick=True).fidelity_report, print_report=False)
    item = next(item for item in report if item["entity"].startswith("geometry[1]"))
    assert "does not apply" in item["realization"] and "about a quarter cell longer" in item["realization"]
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


def test_the_end_a_narrower_strip_feeds_is_no_gap():
    """A patch and its feed strip drawn as two sheets that touch, cells twice as high as wide."""
    domain = (20 * MM, 18 * MM, 16 * MM)
    sim = Simulation(freq_max=5e9, domain=domain, dx=1 * MM, boundary="pec", snap="declared",
                     dz_profile=np.full(8, 2 * MM))
    sim.add(Box((6 * MM, 5 * MM, 8 * MM), (14 * MM, 13 * MM, 8 * MM)), material="pec")
    sim.add(Box((0, 8 * MM, 8 * MM), (6 * MM, 10 * MM, 8 * MM)), material="pec")
    fed, open_end = row(sim, "x", "geometry[0]").edge_offsets
    assert fed.basis == open_end.basis == "rule"
    assert fed.cells == pytest.approx(0.5590, abs=1e-4)


def ground_on_its_board(cells, eps_r=3.0):
    """A 10 mm ground and its 1.6 mm board that end at one place, with that many cells through the board.

    0 cells puts nodes on the edges of the ground, so that it is solved too large by every offset. "equal" asks
    for equal cells beside each edge.
    """
    domain = (24 * MM, 24 * MM, 12 * MM)
    ground = Box((7 * MM, 7 * MM, 4 * MM), (17 * MM, 17 * MM, 4 * MM))
    board = Box((7 * MM, 7 * MM, 4 * MM), (17 * MM, 17 * MM, 5.6 * MM))
    cell = 0.2 * MM if cells in (0, "equal") else 1.6 * MM / cells
    if cells == "equal":
        profiles = edge_aware_profiles(domain, 1 * MM, sheets=[ground], solids=[board], axes="xyz",
                                       normal_cell=cell, equal_normal_cells=True)
    else:
        profiles = {} if cells == 0 else edge_aware_profiles(
            domain, 1 * MM, sheets=[ground], solids=[board], axes="xy")
        profiles["dz_profile"] = np.full(round(domain[2] / cell), cell)
    sim = Simulation(freq_max=5e9, domain=domain, dx=1 * MM, boundary="pec", snap="strict", **profiles)
    sim.add_material("substrate", eps_r=eps_r)
    sim.add(board, material="substrate")
    sim.add(ground, material="pec")
    sim.add_source((12 * MM, 12 * MM, 8 * MM), "ez", amplitude_kind="current")
    sim.add_probe((13 * MM, 12 * MM, 8 * MM), "ez")
    return sim


@pytest.mark.parametrize("cells", [4, 8, "equal"])
def test_a_gradient_over_the_permittivity_runs_where_the_concrete_model_runs(cells):
    """The dielectric face at the edge, where 0.35 cell holds, is not seen in a traced permittivity."""
    def signal(eps_r):
        return ground_on_its_board(cells, eps_r).forward(n_steps=2).time_series.sum()

    quiet(jax.eval_shape, lambda: signal(3.0))
    quiet(jax.eval_shape, jax.grad(signal), 3.0)


def test_a_sheet_that_misses_its_size_with_both_offsets_is_refused_under_a_traced_permittivity():
    def signal(eps_r):
        return ground_on_its_board(0, eps_r).forward(n_steps=2).time_series.sum()

    with pytest.raises(ValueError, match="whichever fits the drawn size better: the material beside the edge is traced"):
        quiet(jax.eval_shape, jax.grad(signal), 3.0)


PATCH = (4 * MM, 5 * MM, 5 * MM, 12 * MM, 11 * MM, 5 * MM)


def film(ohms, *, snap="strict", profiles=None, join=False, box=PATCH, freq_max=5e9):
    domain = (16 * MM, 16 * MM, 10 * MM)
    sim = Simulation(freq_max=freq_max, domain=domain, dx=1 * MM, boundary="pec", snap=snap, **(profiles or {}))
    thickness = 1e-5
    sim.add_thin_conductor(Box(box[:3], box[3:]), sigma_bulk=1 / (ohms * thickness), thickness=thickness)
    if join:
        for lo, hi in ((0.0, box[0]), (box[3], domain[0])):
            sim.add(Box((lo, box[1], box[2]), (hi, box[4], box[5])), material="pec")
    return sim


def coax_patch(cell, plate=15 * MM, **mesh):
    """A 15 x 12 mm patch on 1.5 mm of eps_r 2.2 over a finite plate, fed by an SMA pin from below."""
    top = plate + 1.5 * MM
    sim = Simulation(freq_max=11e9, domain=(36 * MM, 36 * MM, plate + 9 * MM), dx=cell, boundary="cpml", cpml_layers=8, **mesh)
    sim.add_material("substrate", eps_r=2.2)
    patch = Box((10.5 * MM, 12 * MM, top), (25.5 * MM, 24 * MM, top))
    sim.add(Box((3 * MM, 3 * MM, plate), (33 * MM, 33 * MM, plate)), material="pec")
    sim.add(Box((3 * MM, 3 * MM, plate), (33 * MM, 33 * MM, top)), material="substrate")
    sim.add(patch, material="pec")
    sim.add_coaxial_port((19.5 * MM, 15 * MM, plate), face="bottom", pin_length=1.5 * MM, freq_min=6e9,
                         terminates=(patch,))
    return sim


def test_a_coax_fed_patch_is_refused_until_its_edges_are_solved_where_they_are_drawn():
    size, = findings(coax_patch(0.3 * MM), "sheet_effective_size")
    assert size.severity == "error" and "geometry[2]" in str(size) and "geometry[0]" not in str(size)
    assert "x: drawn 15mm, nodes cover 15mm, solved as 15.21mm (+1.41%)" in str(size)
    assert "y: drawn 12mm, nodes cover 12mm, solved as 12.21mm (+1.77%)" in str(size)
    with pytest.raises(ValueError, match="conductor sheet dimension"):
        quiet(coax_patch(0.3 * MM).run, n_steps=2)


def test_the_coax_fed_patch_runs_once_its_solved_size_is_accepted():
    """The feed under the plate is long enough for its reference plane, so the size alone had stopped the run."""
    with pytest.raises(ValueError, match="conductor sheet dimension"):
        quiet(coax_patch(0.5 * MM, plate=42 * MM).run, n_steps=2)
    result = quiet(coax_patch(0.5 * MM, plate=42 * MM, snap="declared").run, n_steps=2)
    assert np.isfinite(np.asarray(result.state.ez)).all() and result.s_params.shape[:2] == (1, 1)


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


@pytest.mark.parametrize("normal_cell", [None, 0.5 * MM])
def test_a_gradient_over_the_sheet_resistance_runs_where_the_concrete_model_runs(normal_cell):
    profiles = edge_aware_profiles((16 * MM, 16 * MM, 10 * MM), 1 * MM, sheets=[Box(PATCH[:3], PATCH[3:])],
                                   axes="xyz", normal_cell=normal_cell, equal_normal_cells=True)

    def signal(ohms):
        sim = film(ohms, profiles=profiles)
        sim.add_source((8 * MM, 8 * MM, 8 * MM), "ez", amplitude_kind="current")
        sim.add_probe((9 * MM, 8 * MM, 8 * MM), "ez")
        return sim.forward(n_steps=2).time_series.sum()

    quiet(jax.eval_shape, lambda: signal(10.0))
    assert np.isfinite(quiet(jax.grad(signal), 10.0))


def pad(width, joint):
    """A 25 ohm film, 4 mm long and ``width`` mm wide, with nodes on its edges and a narrower ``joint``."""
    sim = Simulation(freq_max=5e9, domain=(24 * MM, 16 * MM, 8 * MM), dx=1 * MM, boundary="pec")
    sim.add_thin_conductor(Box((10 * MM, (8 - width / 2) * MM, 4 * MM), (14 * MM, (8 + width / 2) * MM, 4 * MM)),
                           sigma_bulk=1 / (25.0 * 1e-6), thickness=1e-6)
    past = 0.35355
    if joint == "strips":
        for lo, hi in ((0, 10 + past), (14 - past, 24)):
            sim.add(Box((lo * MM, (7 - past) * MM, 4 * MM), (hi * MM, (9 + past) * MM, 4 * MM)), material="pec")
    elif joint == "electrodes":
        for lo, hi in ((10, 11), (13, 14)):
            sim.add(Box((lo * MM, 7 * MM, 4 * MM), (hi * MM, 9 * MM, 5 * MM)), material="pec")
    elif joint == "port":
        sim.add_port((10 * MM, 8 * MM, 0), "ez", impedance=50.0, extent=4 * MM)
    return sim


@pytest.mark.parametrize("width, joint", [(4, "strips"), (6, "strips"), (4, "electrodes"), (4, "port")])
def test_a_film_pad_wider_than_what_feeds_it_keeps_its_covered_size(width, joint):
    sim = pad(width, joint)
    assert not [f for f in findings(sim, "sheet_effective_size") if "thin_conductor[0]" in str(f)]
    for name, size in (("x", 4), ("y", width)):
        axis = sheet_axis(sim, name, "thin_conductor[0]")
        assert axis["realized_extent_um"] == pytest.approx(1000.0 * size, abs=1e-6)
        assert "joins part of an end of the film" in axis["solved_edge"]
    quiet(sim.run, n_steps=2)
    assert [f.severity for f in findings(pad(width, None), "sheet_effective_size")] == ["error"]


def test_a_film_joined_along_its_current_keeps_its_covered_width():
    sim = film(10.0, join=True)
    assert not findings(sim, "sheet_effective_size") or "thin_conductor[0]" not in str(
        findings(sim, "sheet_effective_size")[0])
    axis = sheet_axis(sim, "y", "thin_conductor[0]")
    assert axis["realized_extent_um"] == pytest.approx(6000.0, abs=1e-6)
    assert "conducts over the width it covers" in axis["solved_edge"]


@pytest.mark.parametrize("ohms, freq_max, widest", [(100.0, 5e9, "2"), (10.0, 10.5e9, "0.952")])
def test_a_film_outside_the_checked_range_says_so(ohms, freq_max, widest):
    """The range is 35 ohm per square with cells up to 1/30 of the free-space wavelength; the cells are 1 mm."""
    assert CHECKED_FILM_OHMS == 35.0
    sim = film(ohms, freq_max=freq_max)
    assert not findings(sim, "sheet_effective_size")
    axis = sheet_axis(sim, "x", "thin_conductor[0]")
    assert axis["realized_extent_um"] == pytest.approx(8000.0, abs=1e-6)
    assert f"is not checked above 35 ohm per square, nor with cells above {widest} mm" in axis["solved_edge"]
    assert "still solved longer: with square cells by about 0.35 cell at each edge" in axis["solved_edge"]
    assert findings(film(10.0, freq_max=10e9), "sheet_effective_size")


def sheets_of_every_kind():
    """A ground that ends with its board on one side, a patch fed by a narrower strip next to wider cells, a film
    pad fed on part of one end, and a film that nothing joins. The cells beside them are 0.5 mm high."""
    sim = Simulation(freq_max=5e9, domain=(23 * MM, 24 * MM, 10 * MM), dx=1 * MM, boundary="pec", snap="declared",
                     dx_profile=np.r_[np.full(17, 1 * MM), np.full(4, 1.25 * MM), 1 * MM],
                     dz_profile=np.r_[1 * MM, np.full(16, 0.5 * MM), 1 * MM])
    sim.add_material("substrate", eps_r=3.0)
    sim.add(Box((3 * MM, 2 * MM, 2 * MM), (9 * MM, 14 * MM, 4 * MM)), material="substrate")
    sim.add(Box((5 * MM, 4 * MM, 2 * MM), (9 * MM, 12 * MM, 2 * MM)), material="pec")
    sim.add(Box((11 * MM, 4 * MM, 6 * MM), (17 * MM, 12 * MM, 6 * MM)), material="pec")
    sim.add(Box((6 * MM, 7 * MM, 6 * MM), (11 * MM, 9 * MM, 6 * MM)), material="pec")
    sim.add(Box((5 * MM, 16 * MM, 6 * MM), (11 * MM, 18 * MM, 6 * MM)), material="pec")
    for ohms, lo, hi in ((25.0, (11, 14, 6), (16, 20, 6)), (10.0, (4, 4, 8), (9, 10, 8))):
        sim.add_thin_conductor(Box(tuple(v * MM for v in lo), tuple(v * MM for v in hi)),
                               sigma_bulk=1 / (ohms * 1e-6), thickness=1e-6)
    return sim


BASES = ("covered", "estimate", "fixed", "rule")


def reported_sheets(sim):
    """For each sheet, longer side first: solved size in mm, then offset and basis of its two edges."""
    out = {}
    for entity in quiet(sim.realized_geometry).entities:
        sides = []
        for axis in entity.axes:
            if axis.edge_offsets is not None:
                ends = sorted((0.0, -1) if o is None else (o.cells, BASES.index(o.basis)) for o in axis.edge_offsets)
                sides.append([axis.extent_m / MM, *ends[0], *ends[1]])
        if sides:
            out[entity.label] = np.array(sorted(sides, reverse=True))
    return out


@pytest.mark.parametrize("change", [mirror("x"), mirror("z"), turn("yzx")], ids=lambda change: change.name)
def test_the_reported_edges_follow_a_model_that_is_mirrored_or_turned(change):
    pair = run_pair(sheets_of_every_kind(), change, run=reported_sheets)
    assert_same(pair)
    assert len(pair.first.result) == 6
    assert {BASES[int(k)] for sides in pair.first.result.values()
            for k in sides[:, [2, 4]].ravel() if k >= 0} == set(BASES)


class Outline:
    """A flat triangulated outline, drawn on a node plane normal to z."""

    def __init__(self, corners, triangles):
        self.corners, self.triangles = np.asarray(corners, dtype=float), triangles

    def _projected_triangles(self, normal_axis):
        return self.corners[np.asarray(self.triangles)]

    def footprint_area(self, normal_axis):
        a, b, c = np.moveaxis(self._projected_triangles(normal_axis), 1, 0)
        u, v = b - a, c - a
        return float(np.sum(np.abs(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0])) / 2)


def test_a_mesh_outline_along_the_axes_uses_the_rule_and_a_slanted_one_gets_no_size():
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
    exported = Outline([(4 * MM, 5 * MM), (12 * MM, 5.0004 * MM), (12.0003 * MM, 11 * MM), (4 * MM, 11 * MM)],
                       [(0, 1, 2), (0, 3, 2)])
    flat = np.array([(4., 5.), (12., 5.), (12., 11.), (4., 11.)]) * MM
    lid = flat + np.array([(3., -2.), (-2., 1.), (1., 3.), (-3., -1.)]) * 1e-9
    walls = [side for k in range(4) for side in ((k, (k + 1) % 4, 4 + (k + 1) % 4), (k, 4 + (k + 1) % 4, 4 + k))]
    slab = Outline(np.concatenate([flat, lid]), [(0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7), *walls])
    notched = Outline([(4 * MM, 5 * MM), (12 * MM, 5 * MM), (12.0001 * MM, 5.5 * MM), (12 * MM, 11 * MM), (4 * MM, 11 * MM)],
                      [(0, 1, 2), (0, 2, 3), (0, 3, 4)])
    turn = np.linspace(0, 2 * np.pi, 40001)
    disc = Outline(np.vstack([8 * MM * np.column_stack([np.cos(turn), np.sin(turn)]), [(0., 0.)]]),
                   [(k, k + 1, 40001) for k in range(40000)])
    assert all(straight_outline(shape, 2) for shape in (square, exported, slab, notched))
    assert not straight_outline(slanted, 2) and not straight_outline(disc, 2)
    around = SheetSurroundings(tuple(coords)[:3], grid.shape, (False,) * 3, grid.domain)
    judged = realized_sheet_size_metrics(square, spec, grid, normal_axis=2, surroundings=around)
    fixed = realized_sheet_size_metrics(slanted, spec, grid, normal_axis=2, surroundings=around)
    perimeter = 2 * (8 + 6) * MM * MM
    assert judged.realized_area == pytest.approx(48 * MM**2 + 0.35355 * perimeter, rel=1e-5)
    assert {offset.basis for offset in judged.edge_offsets} == {"rule"}
    assert fixed.realized_area is None and not fixed.edge_offsets
    assert fixed.stepped_cell == pytest.approx(MM)
