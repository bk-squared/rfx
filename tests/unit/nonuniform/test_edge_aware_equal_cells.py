"""Meshes with two equal cells on each side of every sheet edge (``normal_cell=``).

Every free edge has two equal cells on each side of its last metal node, the drawn edge lies
``1/4 sqrt(h_t^2 + h_n^2)`` past that node, the growth stays within ``max_ratio``, faces are nodes and the total
size is exact.
"""
import warnings

import numpy as np
import pytest

from rfx import Box, Simulation
from rfx.mesh_edges import SheetEdge, edge_aware_profile, edge_aware_profiles

MM = 1e-3
RATIO = 1.3


def check(profile, lo, hi, edges, normals, faces, dx, *, pin=None):
    cells, nodes = profile.cells, profile.nodes
    assert abs(nodes[-1] - hi) <= 1e-12 and nodes[0] == lo
    growth = cells[1:] / cells[:-1]
    assert np.maximum(growth, 1 / growth).max() <= RATIO + 1e-9
    assert (cells if pin is None else cells[1:-1]).max() <= dx * (1 + 1e-9)
    if pin is not None:
        assert cells[0] == pytest.approx(pin, rel=1e-12) and cells[-1] == pytest.approx(pin, rel=1e-12)
    for face in faces:
        assert np.abs(nodes - face).min() <= 1e-12
    order = np.argsort([e.position for e in edges])
    for k, end, width in zip(order, profile.metal_end_nodes, profile.edge_cells, strict=True):
        edge, normal = edges[k], normals[k]
        i = int(np.argmin(np.abs(nodes - end)))
        assert cells[i - 2:i + 2] == pytest.approx([width] * 4, rel=1e-6)
        solved = nodes[i] - edge.metal_side * 0.25 * np.hypot(width, normal)
        assert solved == pytest.approx(edge.position, abs=1e-6 * dx)


CASES = {
    "one-end": (20.0, 1.0, [(9.3, -1)], []),
    "patch": (40.0, 1.0, [(10.0, 1), (29.6, -1)], []),
    "patch-on-its-ground": (60.0, 1.0, [(4.0, 1), (18.2, 1), (41.7, -1), (56.0, -1)], []),
    "strip-of-2.3-cells": (20.0, 1.0, [(8.7, 1), (11.0, -1)], []),
    "narrow-gap": (30.0, 1.0, [(14.1, -1), (15.9, 1)], []),
    "coupled-strips": (30.0, 1.0, [(9.0, 1), (12.0, -1), (13.2, 1), (16.2, -1)], []),
    "face-beside-the-edge": (24.0, 1.0, [(9.3, -1)], [11.0, 16.4]),
    "edge-near-the-wall": (20.0, 1.0, [(3.1, 1), (16.9, -1)], []),
}


@pytest.mark.parametrize("normal", [0.5, 1.0, 2.0])
@pytest.mark.parametrize("name", CASES)
def test_every_edge_has_two_equal_cells_on_each_side(name, normal):
    hi, dx, edges, faces = CASES[name]
    edges = [SheetEdge(position * MM, side) for position, side in edges]
    normals = [normal * dx * MM] * len(edges)
    if normal == 2.0 and name in ("narrow-gap", "strip-of-2.3-cells", "coupled-strips"):
        pytest.skip("the edges lie closer than four cells of the width that a normal cell of 2 mm needs")
    profile = edge_aware_profile(0.0, hi * MM, dx * MM, sheet_edges=edges, faces=[f * MM for f in faces],
                                 normal_cell=normals[0], boundary_cell=dx * MM)
    check(profile, 0.0, hi * MM, edges, normals, [f * MM for f in faces], dx * MM, pin=dx * MM)


def test_edges_too_close_for_a_tall_normal_cell_are_refused_with_the_remedy():
    """A 3 mm strip beside a 1.2 mm gap: 2 mm normal cells leave no common cell, 1 mm normal cells do."""
    edges = [SheetEdge(position * MM, side) for position, side in CASES["coupled-strips"][2]]
    with pytest.raises(ValueError, match="smaller cell normal to the sheet"):
        edge_aware_profile(0.0, 30 * MM, 1 * MM, sheet_edges=edges, normal_cell=2 * MM)
    profile = edge_aware_profile(0.0, 30 * MM, 1 * MM, sheet_edges=edges, normal_cell=1 * MM)
    check(profile, 0.0, 30 * MM, edges, [1 * MM] * 4, [], 1 * MM)


def test_one_normal_cell_per_edge_follows_the_order_of_the_edges():
    edges = [SheetEdge(29.6 * MM, -1), SheetEdge(10.0 * MM, 1)]
    profile = edge_aware_profile(0.0, 40 * MM, 1 * MM, sheet_edges=edges, normal_cell=[0.5 * MM, 1.5 * MM])
    check(profile, 0.0, 40 * MM, edges, [0.5 * MM, 1.5 * MM], [], 1 * MM)


def test_uniform_blocks_stay_whole_beside_the_edges():
    edges = [SheetEdge(10.0 * MM, 1), SheetEdge(29.6 * MM, -1)]
    profile = edge_aware_profile(0.0, 40 * MM, 1 * MM, sheet_edges=edges, normal_cell=1 * MM,
                                 uniform_blocks=[(16 * MM, 22 * MM, 0.75 * MM)])
    check(profile, 0.0, 40 * MM, edges, [1 * MM] * 2, [16 * MM, 22 * MM], 1 * MM)
    i, j = (int(np.argmin(np.abs(profile.nodes - x * MM))) for x in (16, 22))
    assert profile.cells[i:j] == pytest.approx([0.75 * MM] * 8, rel=1e-9)


DOMAIN = (40 * MM, 36 * MM, 15 * MM)
SLAB = Box((0, 0, 4 * MM), (40 * MM, 36 * MM, 5.6 * MM))
PATCH = Box((11.3 * MM, 9.1 * MM, 5.6 * MM), (28.8 * MM, 25.4 * MM, 5.6 * MM))


@pytest.mark.parametrize("given", [None, 0.4 * MM])
def test_profiles_with_equal_normal_cells_solve_a_patch_at_its_drawn_size_by_the_rule(given):
    profiles = edge_aware_profiles(DOMAIN, 1 * MM, sheets=[PATCH], solids=[SLAB], axes="xyz",
                                   normal_cell=given, equal_normal_cells=True)
    z = np.r_[0.0, np.cumsum(profiles["dz_profile"])]
    k = int(np.argmin(np.abs(z - 5.6 * MM)))
    below, above = profiles["dz_profile"][k - 1:k + 1]
    assert abs(z[k] - 5.6 * MM) <= 1e-12 and below == pytest.approx(above, rel=1e-9)
    if given is not None:
        assert below == pytest.approx(given, rel=1e-9)
    for axis, length in zip("xyz", DOMAIN):
        assert profiles[f"d{axis}_profile"].sum() == pytest.approx(length, abs=1e-12)
    sim = Simulation(freq_max=5e9, domain=DOMAIN, dx=1 * MM, boundary="pec", snap="strict", **profiles)
    sim.add_material("substrate", eps_r=3.0)
    sim.add(SLAB, material="substrate")
    sim.add(PATCH, material="pec")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert "sheet_effective_size" not in {issue.code for issue in sim.preflight(strict=False)}
        patch = sim.realized_geometry().entities[1]
    for axis, drawn in zip(patch.axes[:2], (17.5 * MM, 16.3 * MM)):
        assert axis.extent_m == pytest.approx(drawn, abs=1e-9)
        assert [offset.basis for offset in axis.edge_offsets] == ["rule", "rule"]


def test_a_ground_that_ends_on_its_board_is_placed_as_the_report_reads_it():
    """The board is cut to its ground, so the rule does not apply at the ground's edges; the patch has it."""
    board = Box((8 * MM, 7 * MM, 4 * MM), (32 * MM, 29 * MM, 5.6 * MM))
    ground = Box((8 * MM, 7 * MM, 4 * MM), (32 * MM, 29 * MM, 4 * MM))
    profiles = edge_aware_profiles(DOMAIN, 1 * MM, sheets=[ground, PATCH], solids=[board], axes="xyz",
                                   equal_normal_cells=True)
    sim = Simulation(freq_max=5e9, domain=DOMAIN, dx=1 * MM, boundary="pec", snap="strict", **profiles)
    sim.add_material("substrate", eps_r=3.0)
    sim.add(board, material="substrate")
    sim.add(ground, material="pec")
    sim.add(PATCH, material="pec")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert "sheet_effective_size" not in {issue.code for issue in sim.preflight(strict=False)}
        entities = sim.realized_geometry().entities
    for entity, drawn, basis in ((entities[1], (24, 22), "fixed"), (entities[2], (17.5, 16.3), "rule")):
        for axis, length in zip(entity.axes[:2], drawn):
            assert axis.extent_m == pytest.approx(length * MM, abs=1e-9)
            assert [offset.basis for offset in axis.edge_offsets] == [basis] * 2
    assert "dielectric face" in entities[1].axes[0].edge_offsets_text


@pytest.mark.parametrize("normal, margins", [
    (0.2, (0.9, 1.1, 1.3, 1.6)), (0.4, (1.2, 1.4, 1.6)), (1.0, (-1.4, 0.7, 1.5)), (2.0, (-1.6, 0.5, 1.4))])
def test_a_board_that_ends_near_the_patch_is_meshed_as_the_report_reads_it(normal, margins):
    """A 10 x 8 mm patch on a board that ends ``margin`` mm past its edges (short of them if negative)."""
    domain = (24 * MM, 24 * MM, 24 * MM)
    patch = Box((7 * MM, 8 * MM, 8 * MM), (17 * MM, 16 * MM, 8 * MM))
    for margin in margins:
        board = Box(((7 - margin) * MM, (8 - margin) * MM, 4 * MM), ((17 + margin) * MM, (16 + margin) * MM, 8 * MM))
        profiles = edge_aware_profiles(domain, 1 * MM, sheets=[patch], solids=[board], axes="xy",
                                       normal_cell=normal * MM)
        sim = Simulation(freq_max=5e9, domain=domain, dx=1 * MM, boundary="pec", snap="strict",
                         dz_profile=np.full(round(24 / normal), normal * MM), **profiles)
        sim.add_material("substrate", eps_r=3.0)
        sim.add(board, material="substrate")
        sim.add(patch, material="pec")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            assert "sheet_effective_size" not in {issue.code for issue in sim.preflight(strict=False)}
            axes = sim.realized_geometry().entities[1].axes[:2]
        assert [axis.extent_m for axis in axes] == pytest.approx([10 * MM, 8 * MM], rel=1e-3)


def test_normal_cells_that_differ_from_the_given_one_are_named():
    with pytest.warns(UserWarning, match="cells below and above the sheet at z"):
        edge_aware_profiles(DOMAIN, 1 * MM, sheets=[PATCH], solids=[SLAB], axes="xyz", normal_cell=0.9 * MM)


@pytest.mark.parametrize("kwargs, words", [
    (dict(normal_cell=1 * MM, edge_offset=0.3), "edge_offset"),
    (dict(normal_cell=1 * MM, min_cell=0.2 * MM), "min_cell"),
    (dict(equal_normal_cells=True), "put that axis in axes="),
    (dict(normal_cell=-1.0), "must be positive"),
    (dict(normal_cell=5 * MM), "3.8 times")])
def test_a_request_the_rule_cannot_place_is_refused(kwargs, words):
    with pytest.raises(ValueError, match=words):
        edge_aware_profiles(DOMAIN, 1 * MM, sheets=[PATCH], solids=[SLAB], axes="xy", **kwargs)


@pytest.mark.parametrize("option", [dict(normal_cell=1 * MM), dict(equal_normal_cells=True, axes="xyz")])
def test_an_end_inside_another_sheet_needs_no_equal_cells(option):
    """Two overlapping halves of one strip are meshed like the strip drawn once."""
    domain = (20 * MM, 20 * MM, 6 * MM)

    def strip(lo, hi):
        return Box((lo * MM, 5 * MM, 3 * MM), (hi * MM, 15 * MM, 3 * MM))

    halves = edge_aware_profiles(domain, 1 * MM, sheets=[strip(3, 10.3), strip(8.3, 17)], **option)
    whole = edge_aware_profiles(domain, 1 * MM, sheets=[strip(3, 17)], **option)
    assert halves.keys() == whole.keys()
    for axis in whole:
        np.testing.assert_array_equal(halves[axis], whole[axis])


def test_a_strip_end_on_a_full_plane_of_metal_needs_no_equal_cells():
    domain = (20 * MM, 20 * MM, 6 * MM)
    ground = Box((0, 0, 3 * MM), (20 * MM, 20 * MM, 3 * MM))
    strip = Box((3 * MM, 5 * MM, 3 * MM), (17 * MM, 15 * MM, 3 * MM))
    both = edge_aware_profiles(domain, 1 * MM, sheets=[ground, strip], normal_cell=1 * MM)
    alone = edge_aware_profiles(domain, 1 * MM, sheets=[ground], normal_cell=1 * MM)
    for axis in alone:
        np.testing.assert_array_equal(both[axis], alone[axis])
