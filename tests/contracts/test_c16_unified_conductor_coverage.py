"""Shared volume and tangential sheet coverage on the Yee lattice."""

import warnings

import numpy as np
import pytest

from rfx import Box, Cylinder, Simulation
from rfx.geometry.coverage import box_axis_sheet_edges
from rfx.geometry.mesh_import import MeshShape
from rfx.mesh_edges import edge_aware_profiles


MM = 1e-3
DOMAIN = (20 * MM, 20 * MM, 10 * MM)
SHEET = Box((4 * MM, 4 * MM, 5 * MM), (12 * MM, 12 * MM, 5 * MM))
VOLUME = Box((4.2 * MM, 4.2 * MM, 2 * MM), (11.8 * MM, 11.8 * MM, 5 * MM))
DISC = Cylinder((8 * MM, 8 * MM, 5 * MM), 3.8 * MM, 0)


def _sim(snap="declared", **profiles):
    return Simulation(10e9, DOMAIN, boundary="pec", dx=MM, snap=snap, **profiles)


def _mesh_box(lo, hi):
    trimesh = pytest.importorskip("trimesh")
    lo, hi = MM * np.asarray(lo), MM * np.asarray(hi)
    mesh = trimesh.creation.box(extents=hi - lo)
    mesh.apply_translation((lo + hi) / 2)
    return mesh


def _mesh_union(*meshes):
    trimesh = pytest.importorskip("trimesh")
    return MeshShape(trimesh.util.concatenate(meshes))


def _mesh_disc():
    trimesh = pytest.importorskip("trimesh")
    angles = np.arange(128) * (2 * np.pi / 128)
    ring = np.column_stack((3.8 * MM * np.cos(angles), 3.8 * MM * np.sin(angles)))
    vertices = np.vstack((np.column_stack((ring, np.full(128, -0.025 * MM))),
                          np.column_stack((ring, np.full(128, 0.025 * MM))),
                          [[0, 0, -0.025 * MM], [0, 0, 0.025 * MM]]))
    faces = []
    for i in range(128):
        j = (i + 1) % 128
        faces.extend(((256, j, i), (257, i + 128, j + 128),
                      (i, j, j + 128), (i, j + 128, i + 128)))
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    assert mesh.is_watertight
    mesh.apply_translation(DISC.center)
    return MeshShape(mesh)


class PointDisc:
    """A custom point-membership shape with an optional analytic area."""

    def bounding_box(self):
        return DISC.bounding_box()

    def mask_on_coords(self, x, y, z):
        return DISC.mask_on_coords(x, y, z)

    def mask(self, grid):
        return DISC.mask(grid)


class MeasuredDisc(PointDisc):
    def footprint_area(self, normal_axis):
        return np.pi * (3.8 * MM)**2


def _entity(sim):
    return sim.realized_geometry().entities[0]


def _run_and_forward(sim):
    sim.add_source((2 * MM, 2 * MM, 7 * MM), component="ex")
    sim.add_probe((8 * MM, 8 * MM, 4 * MM), component="ex")
    sim.add_probe((8 * MM, 8 * MM, 5 * MM), component="ey")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        run = sim.run(n_steps=12, compute_s_params=False)
        forward = sim.forward(n_steps=12)
    np.testing.assert_array_equal(run.time_series, forward.time_series)
    a, b = run.realized_geometry.entities[0], forward.realized_geometry.entities[0]
    assert a.edge_counts == b.edge_counts
    assert a.edge_ranges == b.edge_ranges


def _square_edges(entity):
    u = np.zeros_like(entity.sheet.edge_u)
    v = np.zeros_like(entity.sheet.edge_v)
    u[4:12, 4:13] = True
    v[4:13, 4:12] = True
    np.testing.assert_array_equal(entity.sheet.edge_u, u)
    np.testing.assert_array_equal(entity.sheet.edge_v, v)


@pytest.mark.parametrize("snap", ["declared", "strict"])
@pytest.mark.parametrize("material", ["pec", "fr4"])
def test_volume_sheet_edge_mismatch(snap, material):
    sim = _sim(snap)
    sim.add(VOLUME, material=material)
    sim.add_thin_conductor(Box((4.2 * MM, 4.2 * MM, 5 * MM),
                               (11.8 * MM, 11.8 * MM, 5 * MM)))
    issues = sim.preflight().by_code("volume_sheet_edge_mismatch")
    assert len(issues) == 2
    for issue in issues:
        assert issue.severity == "warning"
        assert "[4, 12] mm" in str(issue)
        assert "[5, 11] mm" in str(issue)
        assert "difference 2 cells" in str(issue)
    sim.add_source((2 * MM, 2 * MM, 7 * MM), component="ex")
    for execute in (lambda: sim.run(n_steps=1, compute_s_params=False),
                    lambda: sim.forward(n_steps=1)):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            if snap == "strict":
                with pytest.raises(ValueError):
                    execute()
            else:
                execute()
        assert len([w for w in caught if getattr(w.message, "code", None) ==
                    "volume_sheet_edge_mismatch"]) == 2


def test_subcell_gap_keeps_sheet_nodes_disjoint():
    masks, x_edges = [], []
    for lo, hi in ((2., 6.7), (7.3, 12.)):
        sim = _sim()
        sim.add_thin_conductor(Box((lo * MM, 4 * MM, 5 * MM),
                                   (hi * MM, 12 * MM, 5 * MM)))
        masks.append(np.asarray(_entity(sim).mask))
        x_edges.append(np.flatnonzero(np.asarray(_entity(sim).sheet.edge_u).any(axis=1)).tolist())
    assert x_edges == [list(range(2, 6)), list(range(8, 12))]
    assert not (masks[0] & masks[1]).any()
    assert np.flatnonzero(masks[0].any(axis=(1, 2))).tolist() == list(range(2, 7))
    assert np.flatnonzero(masks[1].any(axis=(1, 2))).tolist() == list(range(8, 13))


@pytest.mark.parametrize("stepped", [False, True])
def test_mesh_sheet_projects_through_subcell_thickness(stepped):
    if stepped:
        shape = _mesh_union(_mesh_box((4, 4, 4.90), (8, 12, 4.95)),
                            _mesh_box((8, 4, 5.05), (12, 12, 5.10)))
    else:
        shape = MeshShape(_mesh_box((4, 4, 4.975), (12, 12, 5.025)))
    box, mesh = _sim(), _sim()
    box.add_thin_conductor(SHEET)
    mesh.add_thin_conductor(shape)
    a, b = _entity(box), _entity(mesh)
    _square_edges(b)
    np.testing.assert_array_equal(a.sheet.edge_u, b.sheet.edge_u)
    np.testing.assert_array_equal(a.sheet.edge_v, b.sheet.edge_v)
    _run_and_forward(mesh)


def test_mesh_dielectric_uses_cell_centres():
    box, mesh = _sim(), _sim()
    box.add(VOLUME, material="fr4")
    mesh.add(MeshShape(_mesh_box((4.2, 4.2, 2), (11.8, 11.8, 5))), material="fr4")
    actual = _entity(mesh).mask
    expected = np.zeros_like(actual)
    expected[4:12, 4:12, 2:5] = True
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(actual, _entity(box).mask)


def test_mesh_slot_does_not_connect_occupied_endpoints():
    shape = _mesh_union(_mesh_box((4, 4, 4.975), (8, 12, 5.025)),
                        _mesh_box((9, 4, 4.975), (12, 12, 5.025)))
    sim = _sim()
    sim.add_thin_conductor(shape)
    entity = _entity(sim)
    assert entity.mask[8:10, 4:13, 5].all()
    assert not entity.edge_masks[0][8, 4:13, 5].any()
    assert entity.edge_masks[0][[7, 9], 4:13, 5].all()


@pytest.mark.parametrize("impedance", [None, 5e9])
def test_disc_stamps_exact_clipped_edges(impedance):
    sim = _sim()
    sim.add_thin_conductor(DISC, surface_impedance_f0=impedance)
    entity = _entity(sim)
    ex = np.zeros_like(entity.edge_masks[0])
    nodes = np.arange(ex.shape[0]) * MM
    inside = ((nodes[:, None] - 8 * MM)**2 +
              (nodes[None, :] - 8 * MM)**2 <= (3.8 * MM)**2)
    expected_u = inside[:-1] & inside[1:]
    expected_v = inside[:, :-1] & inside[:, 1:]
    ex[:-1, :, 5] = expected_u
    np.testing.assert_array_equal(entity.edge_masks[0], ex)
    np.testing.assert_array_equal(entity.edge_masks[1], ex.transpose(1, 0, 2))
    assert entity.edge_counts == (int(expected_u.sum()), int(expected_v.sum()), 0)
    faces = expected_u[:, :-1] & expected_u[:, 1:] & expected_v[:-1] & expected_v[1:]
    assert int(expected_u.sum()) == int(expected_v.sum()) == 38
    assert int(faces.sum()) == 32
    assert entity.realized_footprint_area_m2 is None
    assert entity.stepped_cell == pytest.approx(MM)


@pytest.mark.parametrize("snap", ["strict", "declared"])
@pytest.mark.parametrize("primitive", ["pec", "f0", "mesh", "custom"])
def test_a_round_sheet_gets_no_size_and_no_refusal(snap, primitive):
    """Where the fields end on its steps depends on the mode (#1958)."""
    sim = _sim(snap)
    shape = _mesh_disc() if primitive == "mesh" else MeasuredDisc() if primitive == "custom" else DISC
    sim.add_thin_conductor(shape, surface_impedance_f0=5e9 if primitive == "f0" else None)
    report = sim.preflight()
    issue, = report.by_code("sheet_outline_unjudged")
    assert issue.severity == "warning" and issue.scope == "object"
    assert "Its cells are up to 1 mm wide" in str(issue)
    assert not report.by_code("sheet_effective_size") and not report.by_code("sheet_size_unjudged")
    assert not [issue for issue in report.by_code("realization") if issue.severity == "error"]
    record = sim.realized_geometry()
    row = next(row for row in record.realization_table.rows if row.label == "thin_conductor[0]")
    entity = record.entities[0]
    assert entity.realized_footprint_area_m2 is None and row.area_miss_percent is None
    assert entity.declared_footprint_area_m2 == pytest.approx(np.pi * (3.8 * MM)**2, rel=1e-3)
    fidelity = next(item for item in sim.fidelity_report(print_report=False)
                    if item["entity"].startswith("thin_conductor[0]"))
    assert fidelity["area_miss_percent"] is None
    assert [(f["kind"], f["severity"]) for f in fidelity["findings"] if f["kind"].startswith("sheet_")] == [
        ("sheet_outline_unjudged", "warning")]
    _run_and_forward(sim)
    for call in (sim.run, sim.forward):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            call(n_steps=12)
        assert len([w for w in caught if "its outline is round or slanted" in str(w.message)]) == 1


class Cut:
    """A flat sheet of the user's own: a rule on x and y, its plane, its bounding box and its area."""

    def __init__(self, rule, z, lo, hi, area):
        self.rule, self.z, self.lo, self.hi, self.area = rule, z, lo, hi, area

    def bounding_box(self):
        return (*self.lo, self.z), (*self.hi, self.z)

    def mask_on_coords(self, x, y, z):
        x, y, z = np.asarray(x), np.asarray(y), np.asarray(z)
        return self.rule(x[:, None, None], y[None, :, None]) & (np.abs(z - self.z) < 1e-9)[None, None, :]

    def footprint_area(self, normal_axis):
        return self.area


def _outline_codes(shape, domain, dx=MM):
    sim = Simulation(5e9, domain, boundary="pec", dx=dx)
    sim.add_thin_conductor(shape)
    return [(issue.code, issue.severity) for issue in sim.preflight()
            if issue.code in ("sheet_effective_size", "sheet_outline_unjudged", "sheet_size_unjudged")]


STRIP = Cut(lambda x, y: (abs(x - y) <= 2 * np.sqrt(2) * MM) & (abs(x + y - 100 * MM) <= 80 * MM), 4 * MM,
            (8 * MM, 8 * MM), (92 * MM, 92 * MM), 4 * 80 * np.sqrt(2) * MM**2)
RING = Cut(lambda x, y: abs(np.hypot(x - 50 * MM, y - 50 * MM) - 40 * MM) <= 2 * MM, 4 * MM,
           (8 * MM, 8 * MM), (92 * MM, 92 * MM), 2 * np.pi * 40 * 4 * MM**2)
SLOTTED = Cut(lambda x, y: (abs(x - 50 * MM) <= 40 * MM) & (abs(y - 50 * MM) <= 40 * MM)
              & ~((abs(x - y) <= 2 * MM) & (abs(x + y - 100 * MM) <= 40 * MM)), 4 * MM,
              (10 * MM, 10 * MM), (90 * MM, 90 * MM), 6400 * MM**2 - 4 * 20 * np.sqrt(2) * np.sqrt(2) * MM**2)


@pytest.mark.parametrize("shape", [STRIP, RING, SLOTTED], ids=["strip", "ring", "slot"])
def test_a_narrow_round_or_slanted_part_of_a_wide_sheet_is_named(shape):
    """4 cells of metal, or of slot, decide the result however wide the whole drawing is."""
    assert _outline_codes(shape, (100 * MM, 100 * MM, 8 * MM)) == [("sheet_outline_unjudged", "warning")]


@pytest.mark.parametrize("width", [0.02, 0.05, 0.1, 0.15, 0.3, 1.])
def test_a_straight_slot_is_straight_and_a_round_hole_is_not_at_any_place(width):
    """Slots and holes of 0.02 to 1 % of the sheet, in a wide sheet."""
    from rfx.geometry.coverage import straight_outline

    def sheet(opening):
        return Cut(lambda x, y: (x >= 0) & (x <= 100 * MM) & (y >= 0) & (y <= 100 * MM) & ~opening(x, y), 0.,
                   (0., 0.), (100 * MM, 100 * MM), 1e4 * MM**2)

    for x0, y0 in np.random.default_rng(0).uniform(20 * MM, 80 * MM, (6, 2)):
        slot = sheet(lambda x, y: (abs(x - x0) <= width * MM / 2) & (abs(y - y0) <= 10 * MM))
        gaps = sheet(lambda x, y: (abs(x - x0) >= 0.5 * MM) & (abs(x - x0) <= (0.5 + width) * MM))
        assert straight_outline(slot, 2) and straight_outline(gaps, 2)
        if width >= 0.3:
            assert not straight_outline(sheet(lambda x, y: np.hypot(x - x0, y - y0) <= width * MM / 2), 2)


@pytest.mark.parametrize("shape", [
    Cut(lambda x, y: (abs(x - 15 * MM) <= 8 * MM) & (abs(y - 15 * MM) <= 8 * MM), 4 * MM,
        (7 * MM, 7 * MM), (23 * MM, 23 * MM), 256 * MM**2),
    Cut(lambda x, y: (abs(x - 15 * MM) <= 8 * MM) & (abs(y - 15 * MM) <= 8 * MM)
        & ~((x > 15 * MM) & (y > 15 * MM)), 4 * MM, (7 * MM, 7 * MM), (23 * MM, 23 * MM), 192 * MM**2)],
    ids=["rectangle", "L"])
def test_a_straight_sheet_of_any_shape_keeps_its_size_check(shape):
    assert _outline_codes(shape, (30 * MM, 30 * MM, 8 * MM)) == [("sheet_effective_size", "error")]


def test_custom_sheet_without_area_emits_unjudged():
    sim = _sim("strict")
    sim.add_thin_conductor(PointDisc())
    issue, = sim.preflight().by_code("sheet_size_unjudged")
    assert issue.severity == "warning"


@pytest.mark.parametrize("offset", [0., 0.35, 0.60, 0.95])
def test_edge_aware_profile_terminal_nodes(offset):
    profiles = edge_aware_profiles(DOMAIN, MM, sheets=[SHEET], edge_offset=offset)
    sim = _sim(**profiles)
    sim.add_thin_conductor(SHEET)
    record = sim.realized_geometry()
    sheet = record.entities[0].sheet
    for a, edges in enumerate((sheet.edge_u, sheet.edge_v.T)):
        nodes = record.nodes[a]
        first, last = np.flatnonzero(edges.any(axis=1))[[0, -1]]
        assert nodes[first] - 4 * MM == pytest.approx(offset * (nodes[first] - nodes[first - 1]))
        end = last + 1
        assert 12 * MM - nodes[end] == pytest.approx(offset * (nodes[end + 1] - nodes[end]))
        past = sum(0.25 * np.hypot(cell, MM) for cell in (
            nodes[first] - nodes[first - 1], nodes[end + 1] - nodes[end]))
        assert record.entities[0].axes[a].extent_m == pytest.approx(
            nodes[end] - nodes[first] + past, abs=1e-9)


def test_box_half_cell_ties_and_narrow_ribbon():
    nodes = MM * np.asarray([4., 5.])
    assert not box_axis_sheet_edges(nodes, 4.5 * MM, 5.5 * MM).item()
    assert not box_axis_sheet_edges(nodes, 3.5 * MM, 4.5 * MM).item()
    assert not box_axis_sheet_edges(nodes, 4.4 * MM, 4.6 * MM).item()


def test_projected_union_area_retains_holes_and_overlaps():
    """A 10 mm square minus a 4 mm square has 84 square mm of metal."""
    frame = _mesh_union(
        _mesh_box((0, 0, 0), (10, 3, .05)),
        _mesh_box((0, 7, 0), (10, 10, .05)),
        _mesh_box((0, 3, 0), (3, 7, .05)),
        _mesh_box((7, 3, 0), (10, 7, .05)))
    assert frame.footprint_area(2) == pytest.approx(84 * MM**2, rel=1e-12)
    overlap = _mesh_union(_mesh_box((0, 0, 0), (6, 4, .05)),
                          _mesh_box((2, 0, .1), (8, 4, .15)))
    assert overlap.footprint_area(2) == pytest.approx(32 * MM**2, rel=1e-12)


@pytest.mark.parametrize("traced", (False, True))
def test_empty_sheet_is_refused_on_concrete_and_traced_carriers(traced):
    """A ribbon missing both carriers must never disappear in assembly."""
    import jax
    import jax.numpy as jnp
    from rfx.geometry.rasterize_grid import (
        GridCoords, sheet_footprint_traced, sheet_spec_from_shape)
    shape = Box((5.1 * MM, 5 * MM, 5 * MM),
                (5.3 * MM, 15 * MM, 5 * MM))
    nodes = np.arange(21, dtype=float) * MM
    coords = GridCoords(nodes, nodes, nodes, (21, 21, 21))
    with pytest.raises((ValueError, RuntimeError), match="ZERO nodes"):
        if traced:
            def sample(line):
                return sheet_footprint_traced(
                    shape, GridCoords(line, nodes, nodes, coords.shape), 2)
            jax.jit(sample)(jnp.asarray(nodes)).block_until_ready()
        else:
            sheet_spec_from_shape(shape, coords)


def test_collapsed_tangent_keeps_the_fin_and_its_out_of_plane_edges():
    """The 2-D fin covers four y edges and five out-of-plane E edges."""
    from rfx.boundaries.pec import realized_pec_edge_masks
    from rfx.geometry.rasterize_grid import GridCoords, sheet_spec_from_shape
    nodes = np.arange(21, dtype=float) * MM
    coords = GridCoords(nodes, nodes, np.zeros(1), (21, 21, 1))
    fin = Box((10 * MM, 0, 0), (10 * MM, 4.75 * MM, MM))
    spec = sheet_spec_from_shape(fin, coords)
    assert spec.normal_axis == 0
    assert int(spec.edge_u.sum()) == 4
    edges = realized_pec_edge_masks(np.zeros(coords.shape, dtype=bool), sheets=[spec])
    assert int(np.asarray(edges[2]).sum()) == 5


@pytest.mark.parametrize("periodic", [False, True])
def test_subcell_sheet_report_matches_solver_stamp(periodic):
    """A sub-cell slot leaves occupied endpoints without a conducting edge."""
    from collections import namedtuple
    from rfx.boundaries.pec import SheetFootprint, SheetSpec, apply_pec_edges, sheet_sparse_edge_masks
    from rfx.boundaries.spec import BoundarySpec
    from rfx.preflight.realization import _realized_edges_np

    class SlottedSheet:
        def bounding_box(self):
            return (4 * MM, 4 * MM, 4.975 * MM), (12 * MM, 12 * MM, 5.025 * MM)

        def mask_on_coords(self, x, y, z):
            lo, hi = self.bounding_box()
            inside = [(np.asarray(line) >= low) & (np.asarray(line) <= high)
                      for line, low, high in zip((x, y, z), lo, hi)]
            slot = (np.asarray(x) > 8.4 * MM) & (np.asarray(x) < 8.6 * MM)
            return (inside[0] & ~slot)[:, None, None] & inside[1][None, :, None] & inside[2][None, None, :]

    shape = SlottedSheet()
    sim = (Simulation(10e9, DOMAIN, dx=MM, snap="declared",
                      boundary=BoundarySpec(x="periodic", y="periodic", z="pec"))
           if periodic else _sim())
    sim.add_thin_conductor(shape)
    record = sim.realized_geometry()
    entity = record.entities[0]
    assert isinstance(entity.sheet.footprint, SheetFootprint)
    assert entity.mask[8:10, 4:13, 5].all()
    assert not entity.edge_masks[0][8, 4:13, 5].any()
    solved = sim._campaign_ctx().realized()
    edges = _realized_edges_np(solved.pec_mask, solved.sheets, solved.wires,
                               record.periodic, entity.mask.shape)
    State = namedtuple("State", "ex ey ez")
    state = State(*(np.ones(entity.mask.shape) for _ in range(3)))
    stamped = apply_pec_edges(state, edges)
    for reported, field in zip(entity.edge_masks, stamped, strict=True):
        np.testing.assert_array_equal(reported, field == 0)

    if periodic:
        from dataclasses import replace
        sp = solved.sheets[0]
        rawless = replace(sp, unwrapped_footprint=None,
                          edge_u=sp.edge_u[:-1, :-1], edge_v=sp.edge_v[:-1, :-1])
        empty = SheetSpec(2, sp.plane + 1,
                          SheetFootprint(sp.footprint.shape, 2, sp.plane + 1,
                                         np.zeros_like(sp.footprint.mask)),
                          unwrapped_footprint=SheetFootprint(
                              sp.unwrapped_footprint.shape, 2, sp.plane + 1,
                              np.zeros_like(sp.unwrapped_footprint.mask)))
        own = sheet_sparse_edge_masks(rawless, entity.mask.shape, record.periodic)
        mixed = _realized_edges_np(None, [rawless, empty], (), record.periodic, entity.mask.shape)
        for sparse, dense in zip(own, mixed, strict=True):
            np.testing.assert_array_equal(sparse, dense)
