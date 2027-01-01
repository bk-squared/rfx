"""The size reports with ``subpixel_smoothing`` where a later body of another medium covers part of one."""
import numpy as np
import pytest

from rfx import Box, Cylinder, Simulation, Sphere
from rfx.boundaries.spec import Boundary, BoundarySpec
from rfx.geometry.via import Via

MM = 1e-3
BOARD = (1.2, 1.3, 2.1, 10.3, 10.4, 3.7)


def box(*ends):
    return Box(tuple(v * MM for v in ends[:3]), tuple(v * MM for v in ends[3:]))


def scene(*bodies, **mesh):
    """Bodies given as (shape, relative permittivity), in the order of drawing."""
    sim = Simulation(**{**dict(freq_max=1e10, domain=(12 * MM,) * 3, dx=MM, boundary="pec", snap="declared"), **mesh})
    for eps in sorted({eps for _, eps in bodies}):
        sim.add_material(f"m{eps}", eps_r=float(eps))
    for shape, eps in bodies:
        sim.add(shape, material=f"m{eps}")
    return sim


def solved(sim, mode=True):
    """The solved size of each body in mm, the note of its first axis, its row, and its preflight lines."""
    report = sim.fidelity_report(print_report=False, subpixel_smoothing=mode)
    items = [item for item in report if item["entity"].startswith("geometry[")]
    lines = [i for i in sim.preflight(subpixel_smoothing=mode) if i.code == "realization"]
    return [(np.array([axis["realized_extent_um"] for axis in item["axes"]]) / 1e3, item["axes"][0].get("note", ""),
             report[0]["realization_table"].row(f"geometry[{n}]"),
             [str(line) for line in lines if f"geometry[{n}]" in line.subjects]) for n, item in enumerate(items)]


@pytest.mark.parametrize("mode", [True, "full_tensor"])
@pytest.mark.parametrize("mesh", [{}, dict(mode="2d_tmz")], ids=["3d", "2d"])
def test_no_size_where_a_later_body_replaces_an_end(mode, mesh):
    """The run holds 4.0 mm of the first Box and its drawing has 4.3 mm."""
    if mesh and mode == "full_tensor":
        pytest.skip("the section models have no full tensor")
    low = -1 if mesh else 2.08
    first, second = (box(2.13, 3.21, low, 6.43, 8.21, 8.34), 4), (box(6.13, 2.16, low, 9.13, 9.16, 9.08), 7)
    (size, note, row, lines), (other, _, _, silent) = solved(scene(first, second, **mesh), mode)
    assert np.isnan(size).all() and row.filled_extents_m is None and row.filled_volume_m3 is None
    assert "overlap: geometry[1]" in note and any("overlap: geometry[1]" in line for line in lines)
    np.testing.assert_allclose(other[:2], [3, 7], rtol=1e-6)
    assert not silent
    size, note, _, lines = solved(scene(second, first, **mesh), mode)[1]
    np.testing.assert_allclose(size[:2], [4.3, 5], rtol=1e-6)
    assert not note and not lines


def test_no_size_where_the_later_body_differs_in_loss_alone():
    """Both have a permittivity of 4. The run holds 4.0 mm of the lossy Box and its drawing has 4.3 mm."""
    sim = scene()
    sim.add_material("lossy", eps_r=4.0, sigma=0.04)
    sim.add_material("clear", eps_r=4.0)
    sim.add(box(2.14, 3.11, 2.36, 6.44, 8.11, 7.36), material="lossy")
    sim.add(box(6.14, 2.10, 1.30, 9.14, 9.10, 8.30), material="clear")
    (size, note, row, _), (other, *_) = solved(sim)
    assert np.isnan(size).all() and "overlap: geometry[1]" in note and row.filled_volume_m3 is None
    np.testing.assert_allclose(other, [3, 7, 7], rtol=1e-6)


@pytest.mark.parametrize("end", ["pec", "pmc"])
def test_an_overlap_between_the_declared_and_the_solved_end(end):
    """The domain is declared 11.66 mm long and solved 12 mm long; the later Box takes the last 0.21 mm."""
    bodies = (box(1.79, 2.16, 3.11, 11.93, 8.16, 8.11), 4), (box(11.79, 1.13, 1.36, 12.79, 10.17, 9.23), 7)
    size, note, _, _ = solved(scene(*bodies, domain=(11.66 * MM, 12 * MM, 12 * MM), boundary=BoundarySpec(
        x=Boundary(lo="pec", hi=end), y="pec", z="pec")))[0]
    assert np.isnan(size).all() and "overlap: geometry[1]" in note


TWICE = box(2.28, 2.14, -1.07, 7.86, 9.22, 7.32)
ROD = Cylinder((7.12 * MM, 7.08 * MM, 5.19 * MM), 2.36 * MM, 7.48 * MM)


@pytest.mark.parametrize("bodies, mesh", [
    ([(TWICE, 4), (TWICE, 7)], {}), ([(TWICE, 4), (TWICE, 4)], dict(mode="2d_tmz")),
    ([(box(2.16, 2.27, 3.21, 10.16, 10.27, 7.21), 4), (ROD, 4), (ROD, 4)], {}),
], ids=["two materials", "a section", "a rod in a board"])
def test_a_model_that_draws_one_shape_object_twice_has_no_averaged_size(bodies, mesh):
    for size, note, row, lines in solved(scene(*bodies, **mesh)):
        assert np.isnan(size).all() and "drawn more than once" in note and any("own" in line for line in lines)
        assert row.filled_volume_m3 is None


@pytest.mark.parametrize("vias, given", [((0, 1), True), ((0, 0), False)], ids=["two vias", "one via twice"])
def test_a_via_that_is_added_twice_counts_as_one_object(vias, given):
    """A metal Via is solved as a barrel and its pads, which are new shapes at each add()."""
    posts = [Via(center=(9.31 * MM, 6.28 * MM), drill_radius=0.94 * MM, pad_radius=1.52 * MM,
                 layers=[(3.13 * MM, 8.28 * MM)]) for _ in range(2)]
    sim = scene((box(1.14, 2.15, 2.20, 5.78, 8.29, 8.63), 4))
    for n in vias:
        sim.add(posts[n], material="pec")
    board = sim.fidelity_report(print_report=False, subpixel_smoothing=True)[1]
    assert board["entity"].startswith("geometry[0]")
    size = [axis["realized_extent_um"] / 1e3 for axis in board["axes"]]
    if given:
        np.testing.assert_allclose(size, [4.64, 6.14, 6.43], rtol=1e-6)
    else:
        assert np.isnan(size).all() and "drawn more than once" in board["axes"][0]["note"]


def test_a_body_beside_a_replaced_one_does_not_say_that_it_is_replaced():
    """The first and the last rod share their material and a cell; the second covers a part of the first alone."""
    rods = [(Cylinder((x * MM, y * MM, z * MM), r * MM, h * MM), eps) for x, y, z, r, h, eps in (
        (3.12, 5.32, 5.65, 1.68, 6.28, 4), (2.15, 5.07, 5.21, 1.24, 6.15, 6), (7.24, 5.32, 5.65, 1.68, 6.28, 4))]
    (_, first, *_), _, (_, last, *_) = solved(scene(*rods))
    assert "replace a part of it" in first and "geometry[1]" in first
    assert "replace a part of it" not in last and "overlap those of one of them" in last


def test_bodies_that_touch_are_judged():
    """The first Box ends 9e-16 mm behind the face where the second begins."""
    assert 2.1 + 2.2 > 4.3
    first, second = solved(scene((box(2, 2, 2, 2.1 + 2.2, 9, 9), 4), (box(4.3, 2, 2, 9.4, 9, 9), 7)))
    np.testing.assert_allclose(first[0], [2.3, 7, 7], rtol=1e-6)
    np.testing.assert_allclose(second[0], [5.1, 7, 7], rtol=1e-6)
    assert first[2].filled_volume_m3 / MM**3 == pytest.approx(2.3 * 7 * 7)


@pytest.mark.parametrize("part", [Cylinder((5 * MM, 5 * MM, 3 * MM), 1.1 * MM, 6 * MM), box(4, 4, 2.8, 6, 6.5, 3.7),
                                  box(1.2, 1.3, 3.6, 5.3, 10.4, 5.1)], ids=["hole", "block", "half cover"])
def test_a_board_with_a_part_in_it_keeps_its_size_and_has_no_volume(part):
    size, note, row, lines = solved(scene((box(*BOARD), 4), (part, 9)))[0]
    np.testing.assert_allclose(size, [9.1, 9.1, 1.6], rtol=1e-6)
    assert row.filled_volume_m3 is None and row.integral_comparison is None
    assert not note and not lines


@pytest.mark.parametrize("gap", [0, 0.4])
def test_two_covers_that_leave_less_than_a_cell_free(gap):
    halves = (box(1.2, 1.3, 3.6, 5.3, 10.4, 5.1), 3), (box(5.3 + gap, 1.3, 3.6, 10.3, 10.4, 5.1), 2)
    size, note, _, _ = solved(scene((box(*BOARD), 4), *halves))[0]
    assert np.isnan(size).all() and "geometry[1], geometry[2]" in note


def test_a_cover_on_the_other_side_of_the_period():
    walls = BoundarySpec(x="periodic", y="pec", z="pec")
    size, note, _, _ = solved(scene((box(10.2, 2, 2, 13.3, 8, 8), 4), (box(0, 1, 1, 1.6, 9, 9), 7), boundary=walls))[0]
    assert np.isnan(size).all() and "overlap: geometry[1]" in note


def test_a_ball_that_a_wall_cuts_says_why_it_has_no_size(capsys):
    sim = scene((Sphere((1.11 * MM, 5.63 * MM, 6.16 * MM), 1.98 * MM), 4))
    size, note, row, _ = solved(sim)[0]
    assert np.isnan(size).all() and "inside the domain" in note and row.filled_volume_m3 > 0
    sim.fidelity_report(subpixel_smoothing=True)
    printed = capsys.readouterr().out
    assert "solved extent not given" in printed and "nan" not in printed


def test_neither_of_a_box_and_a_near_rod_of_another_medium_is_judged_under_the_full_tensor():
    rod = Cylinder((7.2 * MM, 7 * MM, 5 * MM), 1.1 * MM, 6 * MM)
    for size, note, row, _ in solved(scene((box(2.07, 2.02, 2, 5.03, 8.02, 8), 4), (rod, 7)), "full_tensor"):
        assert np.isnan(size).all() and "close together" in note and row.volume_miss_percent is None


@pytest.mark.parametrize("ends, face", [((-1, 2, 2, 13, 8, 8), "periodic"), ((-1.21, 2.18, 2.32, 4.17, 8.49, 8.17), "pec")])
def test_the_volume_of_a_cut_box_is_compared_with_its_part_inside(ends, face):
    row = solved(scene((box(*ends), 4), boundary=BoundarySpec(x=face, y="pec", z="pec")))[0][2]
    assert row.volume_miss_percent == pytest.approx(0, abs=1e-6)


def test_the_side_of_a_rod_that_cuts_a_cell_gives_it_its_face():
    """The end cap is as near to the Ez sample as the side, and ends outside its cell. Along the normal of the side
    0.88 of permittivity 4 gives 2.94; the cap gave 3.99."""
    from rfx.geometry.smoothing import compute_smoothed_eps_nonuniform
    rod = Cylinder((3.21 * MM, 3 * MM, 5.5 * MM), 1.41002 * MM, 2.4 * MM, "x")
    sim = scene((rod, 4), dx_profile=np.array([0.75, 1.25] * 6) * MM, dz_profile=np.ones(12) * MM)
    value = float(compute_smoothed_eps_nonuniform(sim._build_nonuniform_grid(), [(rod, 4.0)], background_eps=1.0,
                                                  dtype=np.float64)[2][4, 3, 4])
    assert value == pytest.approx(2.94, rel=0.08)
