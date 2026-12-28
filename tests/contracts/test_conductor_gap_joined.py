"""Preflight names two resistive films whose cells touch across a gap of the drawing, and no others."""
import contextlib
import io

import numpy as np
import pytest

from rfx import Box, Cylinder, Simulation, Sphere
from rfx.boundaries.spec import BoundarySpec

H = 1e-3
CLOSED = BoundarySpec(x="pec", y="pec", z="pec")
PERIODIC = BoundarySpec(x="periodic", y="periodic", z="pec")


def box(x0, y0, x1, y1):
    return Box((x0 * H, y0 * H, 4 * H), (x1 * H, y1 * H, 4 * H))


def disc(x, y, radius):
    return Cylinder((x * H, y * H, 4 * H), radius * H, 1e-6 * H)


def named(shapes, boundary=CLOSED, metal=(), **mesh):
    sim = Simulation(freq_max=10e9, domain=(20 * H, 20 * H, 8 * H), dx=H, boundary=boundary, snap="declared", **mesh)
    for shape in shapes:
        sim.add_thin_conductor(shape, sigma_bulk=1e3, thickness=1e-6)
    for shape in metal:
        sim.add(shape, material="pec")
    with contextlib.redirect_stdout(io.StringIO()):
        return sim.preflight(check_ntff=False).by_code("conductor_gap_joined")


GAPS = {
    "corner to corner, 0.2 cell apart": ([box(4, 4, 8.2, 8.2), box(8.4, 8.4, 14, 14)], CLOSED, "x = 8mm, y = 8mm"),
    "the other corner": ([box(4, 8.4, 8.2, 14), box(8.4, 4, 14, 8.2)], CLOSED, "x = 8mm, y = 8mm"),
    "corners across the period": ([box(12, 12, 19.8, 19.8), box(.1, .1, 6, 6)], PERIODIC, "x = 0mm, y = 0mm"),
    "discs whose bounding boxes touch": ([disc(6.2, 9, 3.8), disc(13.8, 11, 3.8)], CLOSED, "x = 10mm, y = 9.5mm"),
}
JOINED_OR_OPEN = {
    "a gap of 0.4 cell along an axis": ([box(4, 4, 9.7, 16), box(10.1, 4, 16, 16)], CLOSED),
    "halves that meet across the period": ([box(0, 4, 9.7, 16), box(10.1, 4, 20, 16)], PERIODIC),
    "a slot to the own image": ([box(0, 4, 19.6, 16)], PERIODIC),
    "corners that meet": ([box(4, 4, 8.2, 8.2), box(8.2, 8.2, 14, 14)], CLOSED),
    "four quarters": ([box(4, 4, 8.3, 8.3), box(8.3, 4, 12, 8.3), box(4, 8.3, 8.3, 12), box(8.3, 8.3, 12, 12)], CLOSED),
    "narrow strips end to end": ([box(4, 4.1, 9.4, 4.4), box(9.4, 4.1, 14, 4.4)], CLOSED),
    "discs in line, 0.4 cell apart": ([disc(6.2, 10, 3.6), disc(13.8, 10, 3.6)], CLOSED),
    "discs that overlap": ([disc(6.2, 9, 4.1), disc(13.8, 11, 4.1)], CLOSED),
    "a disc that touches a box": ([disc(10, 10, 3), box(4, 4, 7, 16)], CLOSED),
    "corners that meet, drawn two periods away": ([box(44, 44, 48.2, 48.2), box(48.2, 48.2, 54, 54)], PERIODIC),
    "strips thinner than the reading": ([box(4, 4.99, 8, 5.01), box(8, 4.99, 14, 5.01)], CLOSED),
    "corners two cells apart": ([box(4, 4, 7.6, 7.6), box(9.6, 9.6, 14, 14)], CLOSED),
}


class Lump:
    """Metal of the user's own, which states no bounding box."""

    def mask_on_coords(self, x, y, z):
        near = [np.abs(np.asarray(line) - middle * H) < 1.6 * H for line, middle in zip((x, y, z), (15.5, 15.5, 4))]
        return near[0][:, None, None] & near[1][None, :, None] & near[2][None, None, :]

    def mask(self, grid):
        from rfx.geometry.csg import _grid_coords
        return self.mask_on_coords(*_grid_coords(grid)[:3])


@pytest.mark.parametrize("graded", [False, True])
@pytest.mark.parametrize("case", GAPS)
def test_a_gap_that_the_cells_close_is_named(case, graded):
    shapes, boundary, place = GAPS[case]
    finding, = named(shapes, boundary, **({"dz_profile": np.tile([.9, 1.1], 4) * H} if graded else {}))
    assert finding.severity == "warning" and finding.subjects == ("thin_conductor[0]", "thin_conductor[1]")
    assert f"thin_conductor[0] and thin_conductor[1] near {place}" in str(finding)


@pytest.mark.parametrize("case", JOINED_OR_OPEN)
def test_films_that_meet_or_stay_open_are_not_named(case):
    assert not named(*JOINED_OR_OPEN[case])


def test_every_pair_is_named_once():
    finding, = named([box(4, 4, 8.2, 8.2), box(8.4, 8.4, 12.2, 12.2), box(12.4, 12.4, 16, 16)])
    assert "2 pair(s)" in str(finding) and "thin_conductor[1] and thin_conductor[2]" in str(finding)


def test_metal_without_a_bounding_box_elsewhere_changes_nothing():
    assert not named([box(3, 3, 8, 9), box(8, 3, 12, 9)], metal=[Lump()])
    assert named(GAPS["corner to corner, 0.2 cell apart"][0], metal=[Lump()])


def test_films_of_two_heights_on_one_plane_are_read_at_their_own():
    low, high = box(4, 4, 8.2, 8.2), Box((8.4 * H, 8.4 * H, 4.2 * H), (14 * H, 14 * H, 4.2 * H))
    assert named([low, high])
    assert not named([low, Box((8.2 * H, 8.2 * H, 4.2 * H), (14 * H, 14 * H, 4.2 * H))])


class Spaced(Lump):
    """A sampler that reads the cell from its third line, as many do."""

    def bounding_box(self):
        return (7.9 * H, 7.9 * H, .4 * H), (11.1 * H, 11.1 * H, 7.6 * H)

    def mask_on_coords(self, x, y, z):
        half = .5 * float(z[1] - z[0])
        near = [np.abs(np.asarray(line) - middle * H) < wide * H + half
                for line, middle, wide in zip((x, y, z), (9.5, 9.5, 4), (1, 1, 2))]
        return near[0][:, None, None] & near[1][None, :, None] & near[2][None, None, :]


class Unread(Spaced):
    """A sampler that takes only the lines of the grid it was made for."""

    def mask_on_coords(self, x, y, z):
        if len(x) != len(y) or len(x) != 21:
            raise ValueError("made for another grid")
        return super().mask_on_coords(x, y, z)


@pytest.mark.parametrize("metal", [Spaced(), Unread()], ids=["spacing", "one grid"])
def test_a_sampler_of_the_users_does_not_stop_the_check(metal):
    films = [box(4, 4, 8.2, 8.2), box(8.4, 8.4, 11, 11)]
    assert len(named(films, metal=[metal])) == 1


def test_a_ball_is_read_at_the_height_of_the_films():
    """A ball that only just passes the plane of the films does not close their gap; one with its middle there does."""
    films = [box(4, 4, 7.8, 7.8), box(8.4, 8.4, 14, 14)]
    top, middle = (Sphere((8.1 * H, 8.1 * H, z * H), 2 * H) for z in (2.001, 4))
    assert named(films, metal=[top]) and not named(films, metal=[middle])


def test_a_film_without_cells_is_left_out():
    inside = [box(4, 4, 8.2, 8.2), box(8.4, 8.4, 14, 14)]
    assert not named([inside[0], box(23, 2, 25, 6)])
    finding, = named([*inside, box(23, 2, 25, 6)])
    assert finding.subjects == ("thin_conductor[0]", "thin_conductor[1]")
