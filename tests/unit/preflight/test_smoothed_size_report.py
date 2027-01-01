"""With ``subpixel_smoothing`` the size reports give the body that the run solves, not its whole cells."""
from itertools import permutations

import numpy as np
import pytest

from rfx import Box, Cylinder, Simulation, Sphere
from rfx.boundaries.spec import BoundarySpec
from rfx.errors import RfxUnsupported
from rfx.materials.debye import DebyePole

MM = 1e-3
BOARD = Box((4.4 * MM, 5.2 * MM, 6 * MM), (11 * MM, 12.1 * MM, 8.3 * MM))
BALL = Sphere((15 * MM, 15 * MM, 4 * MM), 2.2 * MM)


def scene(*shapes, poles=False, **mesh):
    sim = Simulation(**{**dict(freq_max=1e10, domain=(20 * MM, 20 * MM, 12 * MM), dx=MM, boundary="pec",
                               snap="declared"), **mesh})
    sim.add_material("dielectric", eps_r=4.0,
                     **(dict(debye_poles=[DebyePole(delta_eps=1.0, tau=1e-11)]) if poles else {}))
    for shape in shapes:
        sim.add(shape, material="dielectric")
    return sim


def sizes(sim, mode=True):
    """Drawn and solved size of each body on x, y and z, in mm."""
    report = sim.fidelity_report(print_report=False, subpixel_smoothing=mode)
    items = [item for item in report if item["entity"].startswith("geometry[")]
    return [np.array([(axis["declared_extent_um"], axis["realized_extent_um"]) for axis in item["axes"]]).T / 1e3
            for item in items]


@pytest.mark.parametrize("mode", [True, "full_tensor", "kottke_pec"])
@pytest.mark.parametrize("shapes, mesh", [
    ([BOARD], {}),
    ([BOARD, BALL], {}),
    ([BOARD, BALL], dict(dz_profile=np.array([0.8, 1.2] * 6) * MM)),
    ([BOARD, Box((11.3 * MM, 5.2 * MM, 6 * MM), (15 * MM, 12.1 * MM, 8.3 * MM))], {}),
    ([BOARD, Box((11 * MM, 5.2 * MM, 6 * MM), (15 * MM, 8.5 * MM, 8.3 * MM))], {}),
    ([BOARD, Box((9 * MM, 8.2 * MM, 7 * MM), (15 * MM, 17.5 * MM, 10.1 * MM))], {}),
    ([Box((0, 0, 0), (20 * MM, 20 * MM, 1.6 * MM))], {}),
    ([Box((-3.1 * MM, 5.2 * MM, 6 * MM), (4.4 * MM, 12.1 * MM, 8.3 * MM))],
     dict(boundary=BoundarySpec(x="periodic", y="pec", z="pec"))),
], ids=["one board", "with a ball", "graded", "a gap inside a cell", "an L", "an overlap", "a board at the walls",
        "across a period"])
def test_a_board_is_solved_at_its_drawn_size(shapes, mesh, mode):
    """The run averages every cell that a face cuts, so a Box keeps its volume wherever its faces lie."""
    if mode == "kottke_pec" and "dz_profile" in mesh:
        with pytest.raises(RfxUnsupported, match="non-uniform"):
            sizes(scene(*shapes, **mesh), mode)
        return
    board, *others = sizes(scene(*shapes, **mesh), mode)
    if mode == "full_tensor" and shapes[-1] is BALL:
        assert np.isnan(board[1]).all()
        return
    for body in [board, *(() if shapes[-1] is BALL else others)]:
        np.testing.assert_allclose(body[1], body[0], rtol=1e-6)


def test_the_solved_size_is_the_content_of_the_solved_cells():
    """The permittivity of the edges, less that of the background, sums to the volume the report gives."""
    from rfx.geometry.smoothing import compute_smoothed_eps
    sim = scene(BOARD, Box((11.3 * MM, 5.2 * MM, 6 * MM), (15 * MM, 12.1 * MM, 8.3 * MM)))
    grid = sim._build_grid()
    along = np.asarray(compute_smoothed_eps(grid, [(entry.shape, 4.0) for entry in sim._geometry],
                                            background_eps=1.0, dtype=np.float64)[2], dtype=float)
    rows = [body[1] for body in sizes(sim)]
    middle = along[:, :, 6]
    assert (middle - 1).sum() / 3 == pytest.approx(sum(row[0] * row[1] for row in rows), rel=1e-6)


def test_whole_cells_without_smoothing_and_a_finding_where_the_average_is_off():
    """Without the argument nothing changes. A ball of 2.2 cells is solved 1 % too wide, which is named."""
    sim = scene(BOARD, BALL)
    plain = sim.fidelity_report(print_report=False)
    assert plain == sim.fidelity_report(print_report=False, subpixel_smoothing=False)
    assert not any("solved_by" in axis for item in plain for axis in item.get("axes", ()))
    item = next(i for i in sim.fidelity_report(print_report=False, subpixel_smoothing=True)
                if i["entity"].startswith("geometry[1]"))
    assert {f["axis"] for f in item["findings"] if f["kind"] == "smoothed-size"} == set("xyz")
    assert all(axis["solved_by"] == "subpixel smoothing" for axis in item["axes"])


def test_preflight_judges_the_size_that_the_run_solves():
    """The board's 6.6 mm fill 7 whole cells, which preflight reports. Smoothing solves 6.6 mm."""
    def judged(**option):
        return [issue for issue in scene(BOARD).preflight(**option) if "6.6" in issue and "geometry[0]" in issue.subjects]
    assert judged() and not judged(subpixel_smoothing=True)


def test_a_dispersive_board_on_a_graded_mesh_is_reported_as_solved():
    sim = scene(BOARD, poles=True, dz_profile=np.array([0.8, 1.2] * 6) * MM)
    body, = sizes(sim)
    np.testing.assert_allclose(body[1], body[0], rtol=1e-6)


def box(*ends):
    return Box(tuple(v * MM for v in ends[:3]), tuple(v * MM for v in ends[3:]))


def volumes(sim, mode):
    """The volume that a run solves for each body, in mm3, from its own report."""
    table = sim.run(n_steps=1, subpixel_smoothing=mode, compute_s_params=False,
                    skip_preflight=True).realized_geometry.realization_table
    return [table.row(f"geometry[{n}]").filled_volume_m3 / MM**3 for n in range(len(sim._geometry))]


@pytest.mark.parametrize("mesh", [{}, dict(dz_profile=np.array([0.85, 1.15] * 6) * MM)], ids=["uniform", "graded"])
@pytest.mark.parametrize("mode", [True, "full_tensor"])
def test_boxes_that_share_cells_keep_their_volume_in_any_order(mode, mesh):
    """Two Boxes overlap and a third one ends 0.2 mm beside them. The overlap of 54 mm3 counts half in each."""
    pieces = [box(2.49, 2.49, 2.49, 7.49, 7.49, 8.49), box(4.49, 4.49, 2.49, 9, 9.49, 8.49),
              box(9.2, 3.49, 2.49, 11.2, 8.49, 8.49)]
    want = np.array([150 - 27, 135.3 - 27, 60.])
    for order in permutations(range(3)):
        sim = scene(*(pieces[n] for n in order), domain=(12 * MM,) * 3, **mesh)
        np.testing.assert_allclose(volumes(sim, mode), want[list(order)], rtol=1e-6)
        for body in sizes(sim, mode):
            np.testing.assert_allclose(body[1], body[0], rtol=1e-6)


@pytest.mark.parametrize("mode", [True, "full_tensor"])
def test_random_boxes_are_reported_as_drawn(mode):
    """Overlaps, gaps inside a cell, periodic seams and magnetic walls: each Box has its size, all have their union."""
    rng = np.random.default_rng(7)
    for _ in range(8):
        faces = dict(zip("xyz", rng.choice(["periodic", "pec", "pmc"], 3)))
        low = rng.uniform(0, 9, (3, 3))
        high = np.minimum(low + rng.uniform(1.2, 6, (3, 3)), 12)
        sim = scene(*(box(*a, *b) for a, b in zip(low, high)), domain=(12 * MM,) * 3, boundary=BoundarySpec(**faces))
        for body in sizes(sim, mode):
            np.testing.assert_allclose(body[1], body[0], rtol=1e-6)
        cuts = [np.unique(np.r_[low[:, a], high[:, a]]) for a in range(3)]
        middle = np.stack(np.meshgrid(*((c[1:] + c[:-1]) / 2 for c in cuts), indexing="ij"), axis=-1)[..., None, :]
        held = np.any(np.all((low < middle) & (middle < high), axis=-1), axis=-1)
        union = np.einsum("ijk,i,j,k->", held.astype(float), *(np.diff(c) for c in cuts))
        assert sum(volumes(sim, mode)) == pytest.approx(union, rel=1e-6)


def test_a_box_ends_inside_the_cell_at_a_magnetic_wall():
    sim = scene(box(0.2, 2.499, 2.499, 3.2, 8.499, 8.499), domain=(12 * MM,) * 3,
                boundary=BoundarySpec(x="pmc", y="periodic", z="pec"))
    body, = sizes(sim, "full_tensor")
    np.testing.assert_allclose(body[1], [3, 6, 6], rtol=1e-6)


@pytest.mark.parametrize("gap", [1.07, 4])
@pytest.mark.parametrize("other", [Sphere, Cylinder])
def test_no_size_is_claimed_for_a_box_near_a_curved_body_under_the_full_tensor(other, gap):
    """At 1.07 mm the rod changes a corner of the Box in the solved tensor by 1.4 % of its section."""
    place = ((5.03 + gap + 1.1) * MM, 7 * MM, 5 * MM), 1.1 * MM, *([6 * MM] if other is Cylinder else [])
    sim = scene(box(2.07, 2.02, 2, 5.03, 8.02, 8), other(*place), domain=(15 * MM, 12 * MM, 12 * MM))
    first, second = sizes(sim, "full_tensor")
    assert np.isnan(second[1]).all()
    findings = [str(issue) for issue in sim.preflight(subpixel_smoothing="full_tensor") if "geometry[0]" in issue.subjects]
    near = any("lie close together" in text for text in findings)
    if gap < 3.6:
        assert near and np.isnan(first[1]).all()
    else:
        assert not near
        np.testing.assert_allclose(first[1], [2.96, 6, 6], rtol=1e-6)


@pytest.mark.parametrize("mode", [True, "full_tensor"])
def test_joined_boxes_keep_their_sizes_on_a_mesh_that_is_averaged_in_slabs(mode):
    sim = scene(box(2.2, 2, 2, 6.1, 8, 8), box(5.6, 2, 2, 9.1, 8, 8), domain=(34 * MM,) * 3)
    for body, want in zip(sizes(sim, mode), (3.9, 3.5)):
        np.testing.assert_allclose(body[1], [want, 6, 6], rtol=1e-6)


def test_a_face_at_the_end_of_a_cell_makes_no_corner_of_it():
    """Both upper faces lie 0.375 mm from an Ez sample. The one on x cuts its cell, the one on y ends with it."""
    from rfx.geometry.smoothing import compute_smoothed_eps_nonuniform
    sim = scene(box(2, 2, 2, 4.375, 4.375, 8), domain=(12 * MM,) * 3, dx_profile=np.array([1, 1, 0.75, 1.25] * 3) * MM,
                dy_profile=np.array([1, 1, 1, 1, 0.75, 1.25, 1, 1, 1, 1, 1, 1]) * MM)
    grid = sim._build_nonuniform_grid()
    ends = [np.r_[0, np.cumsum(np.asarray(grid.cells(a), dtype=float))][:-1] / MM for a in range(2)]
    widths = [np.asarray(grid.cells(a), dtype=float) / MM for a in range(2)]
    part = [np.clip(np.minimum(4.375, x + w / 2) - np.maximum(2, x - np.r_[w[0], w[:-1]] / 2), 0, None)
            / ((w + np.r_[w[0], w[:-1]]) / 2) for x, w in zip(ends, widths)]
    along = np.asarray(compute_smoothed_eps_nonuniform(grid, [(entry.shape, 4.0) for entry in sim._geometry],
                                                       background_eps=1.0, dtype=np.float64)[2], dtype=float)
    np.testing.assert_allclose((along[:, :, 5] - 1) / 3, np.outer(*part), atol=1e-6)
    body, = sizes(sim)
    np.testing.assert_allclose(body[1], [2.375, 2.375, 6], rtol=1e-6)


def test_bodies_that_share_a_cell_with_a_ball_are_not_judged_alone():
    sim = scene(box(2, 2, 2, 5, 8, 8), Sphere((6.5 * MM, 5 * MM, 5 * MM), MM), domain=(12 * MM,) * 3)
    report = sim.fidelity_report(print_report=False, subpixel_smoothing=True)
    for n, item in enumerate(i for i in report if i["entity"].startswith("geometry[")):
        assert all(np.isnan(axis["realized_extent_um"]) for axis in item["axes"])
        assert f"geometry[{1 - n}]" in item["axes"][0]["note"]


def test_a_section_model_reports_its_section():
    sim = scene(box(2.3, 2, 0, 7, 8.4, 1), domain=(12 * MM,) * 3, mode="2d_tmz")
    body, = sizes(sim)
    np.testing.assert_allclose(body[1][:2], [4.7, 6.4], rtol=1e-6)
    assert volumes(sim, True) == pytest.approx([4.7 * 6.4], rel=1e-6)


def test_a_section_of_a_ball_has_the_size_of_the_solved_section():
    """The model holds the circle that its plane cuts, and only the component along z is solved."""
    from rfx.geometry.smoothing import compute_smoothed_eps
    radius = np.sqrt(2.5**2 - 1.56**2)
    ball, rod = (scene(shape, domain=(12 * MM,) * 3, mode="2d_tmz") for shape in (
        Sphere((5 * MM, 5 * MM, 1.56 * MM), 2.5 * MM), Cylinder((5 * MM, 5 * MM, 0), radius * MM, 6 * MM)))
    along = np.asarray(compute_smoothed_eps(rod._build_grid(), [(rod._geometry[0].shape, 4.0)], background_eps=1.0,
                                            dtype=np.float64)[2], dtype=float)
    diameter = 2 * np.sqrt((along - 1).sum() / 3 / np.pi)
    for sim in (ball, rod):
        body, = sizes(sim)
        np.testing.assert_allclose(body[0][:2], 2 * radius, rtol=1e-6)
        np.testing.assert_allclose(body[1][:2], diameter, rtol=1e-6)


@pytest.mark.parametrize("face", ["periodic", "pec"])
@pytest.mark.parametrize("rod", [False, True])
def test_a_body_drawn_past_the_ends_of_the_domain_has_the_size_inside(rod, face):
    shape = Cylinder((6 * MM, 6 * MM, 6 * MM), 4 * MM, 14 * MM, "x") if rod else box(-1, 2, 2, 13, 8, 8)
    sim = scene(shape, domain=(12 * MM,) * 3, boundary=BoundarySpec(x=face, y="pec", z="pec"))
    body, = sizes(sim)
    assert body[0][0] == pytest.approx(12)
    np.testing.assert_allclose(body[1], body[0], rtol=0.01 if rod else 1e-6)


def test_the_table_in_the_report_holds_the_same_sizes():
    sim = scene(BOARD)
    table = sim.fidelity_report(print_report=False, subpixel_smoothing=True)[0]["realization_table"]
    assert table.row("geometry[0]").filled_volume_m3 / MM**3 == pytest.approx(6.6 * 6.9 * 2.3)
    np.testing.assert_allclose(np.array(table.row("geometry[0]").filled_extents_m) / MM, [6.6, 6.9, 2.3], rtol=1e-6)
    assert sim.realized_geometry().realization_table.row("geometry[0]").filled_extents_m is None


def test_two_reports_with_and_without_smoothing_do_not_change_each_other():
    def judged(report):
        return [str(i) for i in report if "extent" in i and "geometry[0]" in i.subjects]
    sim = scene(BOARD)
    plain = sim.preflight()
    rows = plain.realization_table.rows
    assert judged(plain) and not judged(sim.preflight(subpixel_smoothing=True))
    assert plain.realization_table.rows is rows and rows[1].filled_extents_m is None
    other = scene(BOARD)
    assert not judged(other.preflight(subpixel_smoothing=True)) and judged(other.preflight()) == judged(plain)
