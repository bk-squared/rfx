"""A metal CurvedPatch is one bent sheet, closed wherever its drawing touches other metal."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx import Box, CurvedPatch, Cylinder, GaussianPulse, PolylineWire, Simulation
from rfx.boundaries.spec import BoundarySpec
from rfx.errors import RfxRefusal
from tests.contracts.test_sheet_meets_metal import ACROSS, H, TALL, _bend, _box, _is_closed, _masks, _solved


def _kick(t):
    return jnp.where(t == 0, 1., 0.)


def _strip(axis, h, *, graded=False, flat=False):
    def point(i, j, k):
        return (i, j, k) if axis == "x" else (j, i, k)
    options = {"dz_profile": np.full(round(.018/h), h)} if graded else {}
    sim = Simulation(domain=point(.030, .012, .018), dx=h, freq_max=12e9, boundary="pec",
                     snap="declared" if flat else "strict", **options)
    sim.add(Box(point(.003, .003, .009), point(.027, .009, .009)) if flat else
            CurvedPatch(center=point(.015, .006, .009), length=.024, width=.006, radius=.0255, axis=axis), material="pec")
    for side in (-1, 1):
        p = point(.015, .006, .009 + side*2*h)
        component = "ey" if axis == "x" else "ex"
        sim.add_source(p, component, amplitude_kind="field", waveform=_kick)
        sim.add_probe(p, component)
    return sim


@pytest.mark.parametrize("axis", ["x", "y"])
@pytest.mark.parametrize("h", [.0015, .001, .0005])
def test_a_strip_lies_on_the_nearest_planes_and_owns_no_cell(axis, h):
    record = _strip(axis, h).realized_geometry()
    assert not record.refused and record.pec_mask is None
    strip, = record.entities
    assert strip.n_cells == 0 and strip.axes[2].extent_m == pytest.approx(.003)
    first, last, near, far = (round(v/h) for v in (.003, .027, .003, .009))
    middle = (np.arange(first, last) + .5)*h - .015
    planes = [round(.012/h), *np.rint((.0345 - np.sqrt(.0255**2 - middle**2))/h).astype(int), round(.012/h)]
    expected = [np.zeros_like(np.asarray(m), dtype=bool) for m in record.edge_masks]
    if axis == "y":
        expected = [np.swapaxes(expected[i], 0, 1) for i in (1, 0, 2)]
    for i in range(first, last + 1):
        low, high = sorted(planes[i - first:i - first + 2])
        expected[2][i, near:far + 1, low:high] = True
        expected[1][i, near:far, low:high + 1] = True
        if i < last:
            expected[0][i, near:far + 1, planes[i - first + 1]] = True
            expected[1][i:i + 2, near:far, planes[i - first + 1]] = True
    if axis == "y":
        expected = [np.swapaxes(expected[i], 0, 1) for i in (1, 0, 2)]
    for want, got in zip(expected, record.edge_masks, strict=True):
        np.testing.assert_array_equal(got, want)


@pytest.mark.parametrize("axis,graded", [("x", False), ("y", True)])
def test_both_sides_of_a_strip_return_the_same_echo(axis, graded):
    echo = []
    for flat in (False, True):
        sim = _strip(axis, .0005, graded=graded, flat=flat)
        a = np.asarray(sim.run(n_steps=6, compute_s_params=False, skip_preflight=flat).time_series)
        np.testing.assert_array_equal(a, sim.forward(n_steps=6, skip_preflight=True).time_series)
        echo.append(a[:3])
    np.testing.assert_array_equal(echo[0][:, 0], echo[0][:, 1])
    np.testing.assert_array_equal(echo[0], echo[1])


def test_a_bent_sheet_is_not_judged_as_a_thin_volume():
    assert not [f for f in _strip("x", .001).preflight() if "under-resolved" in str(f)]


@pytest.mark.parametrize("seed", range(24))
def test_a_screen_of_touching_metal_is_closed(seed):
    """Bends, solids and flat sheets that touch at arbitrary places, from wall to wall or round a period, on uniform and graded meshes."""
    draw = np.random.default_rng(seed)
    length, periodic, axis = int(draw.integers(12, 25)), bool(seed % 2), "xy"[seed // 2 % 2]
    widths = heights = None
    if seed % 3 == 0:
        heights = np.r_[1., np.tile([.8, 1.2], TALL//2 - 1), 1.]
        if not periodic:
            widths = np.ones(length)
            widths[1:1 + 2*((length - 2)//2)] = np.tile([1.2, .8], (length - 2)//2)
    top, start = draw.uniform(9, 12), draw.uniform(0, length) if periodic else 0.
    ends = [0.]
    while length - ends[-1] > 8:
        ends.append(ends[-1] + draw.uniform(3, 6.5))
    ends = start + np.array([*ends, length])
    parts = []
    for a, b in zip(ends, ends[1:], strict=False):
        other = seed % 6 > 1 and parts and parts[-1][0] == "bend"
        thick = draw.uniform(1.2, 3, 2) if seed % 6 > 3 else (0., 0.)
        parts.append(("box", a, b, top - thick[0], top + thick[1]) if other else _bend(a, b, top, draw.uniform(1.02, 3)))
    assert _is_closed(_masks(parts, length, periodic=periodic, axis=axis, widths=widths, heights=heights), length, periodic)


@pytest.mark.parametrize("gap,closed", [(0., True), (.2, False)])
def test_a_bend_is_joined_to_a_flat_sheet_only_where_they_touch(gap, closed):
    """Both ends lie in the cell from 6 to 7 mm, which neither piece covers alone."""
    parts = [_bend(0, 6.4, 8, 1.1), ("box", 6.4 + gap, 12, 8, 8)]
    assert _is_closed(_masks(parts, 12), 12, False) is closed


@pytest.mark.parametrize("bottom,top", [(10, 10), (10, 13), (7, 10)])
@pytest.mark.parametrize("order", [1, -1])
def test_a_bend_keeps_off_metal_drawn_apart_from_its_end(bottom, top, order):
    """The bend ends at 8.8 mm on the plane of 10 mm, in the cell where a sheet, an upright sheet or a solid begins at 9 mm.

    All of them touch the two side walls, so only the nodes between the walls are compared."""
    bend = "bend", 0., 8.8, 6.4433981132, 4.5
    for stop in (16, 9) if top > bottom else (16,):
        other = "box", 9, stop, bottom, top
        with_gap, rest = (_masks(parts, 16) for parts in ([bend, other][::order], [other]))
        nodes = [np.zeros_like(m) for m in rest]
        for found, masks in zip(nodes, ([m & ~r for m, r in zip(with_gap, rest, strict=True)], rest), strict=False):
            for axis, m in enumerate(masks):
                found |= m | np.roll(m, 1, axis)
        assert not (nodes[0] & nodes[1])[1:ACROSS].any()


def _arc(start, stop, lowest, radius, width):
    middle, size = (start + stop)/2, stop - start
    return CurvedPatch(center=(middle*H, 6*H, lowest*H), length=size*H, width=width*H, radius=radius*H)


APART = {
    "an upright sheet 1.2 mm above a steep bend": (_arc(2.7, 14.6, 6, 6.5, 8), _box(14, 3, 10, 14, 9, 15)),
    "a filament beside the end of a bend": (
        _arc(1, 9.8, 6.4433981132, 4.5, 8), PolylineWire([(.010, .003, .010), (.010, .009, .010)], 0.)),
}


@pytest.mark.parametrize("order", [1, -1])
@pytest.mark.parametrize("drawing", APART)
def test_a_bend_keeps_off_metal_drawn_apart_from_it(drawing, order):
    _, (one, other) = _solved(APART[drawing][::order])
    assert one.any() and other.any() and not (one & other).any()


@pytest.mark.parametrize("end", [17.7, 17.95])
@pytest.mark.parametrize("order", [1, -1])
def test_a_bend_is_joined_to_the_sheet_at_its_end_also_close_to_a_wall(end, order):
    """The upright sheet is solved on the wall at 18 mm. The bend touches the sheet, not the wall."""
    _, (bend, sheet) = _solved([_arc(end - 9, end, 7.5, 6.8, 8), _box(end, 3, 6, end, 9, 12)][::order])[0:2]
    assert (bend & sheet)[18, 3:10].any(axis=1).all()


def test_a_bend_that_ends_below_the_ceiling_does_not_reach_it():
    _, (nodes,) = _solved([_arc(4.6, 13.4, 17.8 - 4.5 + (4.5**2 - 4.4**2)**.5, 4.5, 8)])
    assert nodes[:, :, 17].any() and not nodes[:, :, 18].any()


@pytest.mark.parametrize("order", [1, -1])
def test_a_flat_sheet_is_joined_to_the_middle_of_an_arc(order):
    """The two meet between the nodes 4 and 5 along the bend."""
    masks, _ = _solved([_arc(3, 18, 6.14230294514, 8.5, 12), _box(0, 0, 8.41, 4.72, 12, 8.41)][::order])
    assert masks[0][4, :13, 8].all()


@pytest.mark.parametrize("lowest", [14.2, 14.])
@pytest.mark.parametrize("axis", ["x", "y"])
def test_a_screen_that_runs_through_the_ceiling_closes_the_box(axis, lowest):
    """The last column of cells lies below the ceiling at 18 mm, the drawn end at it or above it."""
    sim = Simulation(domain=(18*H,)*3, dx=H, freq_max=8e9, snap="declared", boundary="pec")
    sim.add(CurvedPatch(center=(9*H, 9*H, lowest*H), length=12*H, width=18*H, radius=6.5*H, axis=axis), material="pec")
    sim.add_source((9*H, 9*H, 16*H), "ez", amplitude_kind="field", waveform=_kick)
    for height in (16, 10):
        sim.add_probe((9*H, 9*H, height*H), "ez")
    inside, outside = np.abs(np.asarray(sim.run(n_steps=120, compute_s_params=False, skip_preflight=True).time_series)).max(axis=0)
    assert inside == 1. and outside == 0.


FED = _arc(3, 15, 6, 7.5, 8)
BESIDE = {"nothing": (), "a solid": (_box(15, 2, 4, 17, 4, 8),), "a sheet": (_box(15, 2, 8, 17, 4, 8),),
          "solids below and above": (_box(15, 2, 4, 17, 4, 8), _box(13, 10, 9, 14.6, 12, 12))}


@pytest.mark.parametrize("row", [8, 8.3])
@pytest.mark.parametrize("order", [1, -1])
@pytest.mark.parametrize("beside", BESIDE)
def test_a_pin_stays_on_a_bend_that_keeps_off_metal_in_other_rows(beside, order, row):
    pin = PolylineWire([(.01454, row*H, .002), (.01454, row*H, float(FED._height(.01454 - .009)))], 0.)
    _, nodes = _solved([FED, pin, *BESIDE[beside]][::order])
    bend, wire, *others = nodes[::order]
    assert (bend & wire)[15, 8, 8]
    assert not any((bend & other).any() for other in others)


@pytest.mark.parametrize("order", [1, -1])
def test_a_pin_is_joined_to_a_bend_beside_its_lowest_point(order):
    """The lowest point lies below the middle of a cell and the pin begins above it."""
    bend = _arc(3, 15, 6.49, 7.5, 8)
    pin = PolylineWire([(.00949, .006, float(bend._height(.00049))), (.00949, .006, .012)], 0.)
    _, (one, other) = _solved([bend, pin][::order])
    assert (one & other).any()


@pytest.mark.parametrize("ceiling", ["pec", "pmc", "periodic"])
@pytest.mark.parametrize("order", [1, -1])
def test_a_pin_is_joined_to_a_steep_end_just_below_the_ceiling(order, ceiling):
    """The end at 17.77 mm may not use a PEC ceiling, and the pin holds the node below their contact. The other two ceilings are controls."""
    bend = _arc(2.9, 14.9, 12.5, 6.05, 8)
    pin = PolylineWire([(.0148, .009, .0115), (.0148, .009, float(bend._height(.0059)))], 0.)
    _, (one, other) = _solved([bend, pin][::order], z=ceiling)
    assert (one & other)[15, 9, 17]


@pytest.mark.parametrize("x, y", [(9.49, 9), (9.49, 9.3), (9.49, 9.7), (10.49, 5), (10.49, 5.3), (11.49, 5)])
@pytest.mark.parametrize("order", [1, -1])
def test_a_wire_is_joined_to_a_bend_at_each_place_where_it_touches(order, x, y):
    """The first foot stands at (9.49, 5) mm. Two feet on grid rows two cells or more apart are controls."""
    bend = _arc(3, 15, 6.49, 7.5, 8)
    feet = [(v*H, w*H, float(bend._height((v - 9)*H))) for v, w in ((9.49, 5), (x, y))]
    pin = PolylineWire([feet[0], (*feet[0][:2], .012), (*feet[1][:2], .012), feet[1]][::order], 0.)
    _, (one, other) = _solved([bend, pin][::order])
    assert {(9, 5), (round(x), round(y))} == {(i, j) for i, j, _ in np.argwhere(one & other).tolist()}


def _pin_near(bend, x, y, short):
    end = float(bend._height(x*H - bend.center[0])) - short*H
    return PolylineWire([(x*H, y*H, end - 4*H), (x*H, y*H, end)], 0.)


@pytest.mark.parametrize("lowest, x, short, joined", [
    (4.72, 11.64, 0, True), (4.72, 11.64, 2.1e-5, True), (4.72, 11.64, 5.4e-3, True), (4.72, 11.64, 6e-3, False),
    (4.503, 9.21, 4.5e-3, True), (4.503, 9.21, 5.5e-3, False)])
@pytest.mark.parametrize("order", [1, -1])
def test_an_arc_touches_metal_within_five_thousandths_of_a_cell(order, lowest, x, short, joined):
    """The reach is a distance. The arc rises by 0.54 at x = 11.64 mm, so there a pin can end 0.0057 cells below it."""
    bend = CurvedPatch(center=(.00921, .00834, lowest*H), length=.00834, width=.00792, radius=.005087)
    _, (one, other) = _solved([bend, _pin_near(bend, x, 9.52, short)][::order])
    assert (one & other)[round(x), 10].any() == joined and (one & other).any() == joined


@pytest.mark.parametrize("start", [12.45, 12.55])
@pytest.mark.parametrize("order", [1, -1])
def test_a_feed_stays_on_a_steep_end_below_another_pin(order, start):
    """The other pin holds the node above the end only when it starts at 12.45 mm. The other start is a control."""
    bend = _arc(2.9, 14.9, 6.5, 6.05, 8)
    other = PolylineWire([(.0154, .009, start*H), (.0154, .009, .016)], 0.)
    _, nodes = _solved([bend, _pin_near(bend, 14.8, 9, 0), other][::order])
    bend, feed, other = nodes[::order]
    assert (bend & feed)[15, 9, 11] and not (other & (bend | feed)).any()


@pytest.mark.parametrize("order", [1, -1])
def test_a_round_post_stands_on_the_steep_end_of_a_bend(order):
    bend = CurvedPatch(center=(.010078, .005988, .012028), length=.012454, width=.008377, radius=.00637)
    post = Cylinder(center=(.016114, .004, .017182), radius=.0009, height=.001636, axis="z")
    _, (one, other) = _solved([bend, post][::order])
    at = np.argwhere(one & other)
    assert (np.abs(at - (16.114, 4, 16.364)) < (1.6, 1.6, 2)).all(axis=1).any()


@pytest.mark.parametrize("x, y", [(15.8, 9), (15.8, 9.3), (15.798, 9)])
@pytest.mark.parametrize("order", [1, -1])
def test_a_round_post_that_only_touches_the_end_of_a_bend_is_joined_to_it(order, x, y):
    """The post is tangent to the end at (14.8, 9, 9) mm. The two other places are controls."""
    bend = CurvedPatch(center=(.0088, .009, .006), length=.012, width=.008, radius=.0075)
    _, (one, other) = _solved([bend, Cylinder((x*H, y*H, .009), .001, .004, "z")][::order])
    assert (one & other)[15, 8:11, 8:11].any()


@pytest.mark.parametrize("lowest, first, second, share", [
    (6.445, 9.43, 10.43, .1), (6.395, 9.37, 10.37, .2), (6.47, 9.455, 10.455, .05), (6.495, 9.5, 10.5, 0)])
@pytest.mark.parametrize("order", [1, -1])
def test_a_wire_with_two_feet_in_neighbouring_columns_is_solved_like_its_two_halves(order, lowest, first, second, share):
    """Both feet lie on the arc. The wire drawn as two wires gives the edges to compare with."""
    bend = CurvedPatch(center=(.009, .009, lowest*H), length=.012, width=.008, radius=.0075)
    path = [(x*H, .0073, z) for x, z in ((first, float(bend._height((first - 9)*H))), (first, .012), (second, .012),
                                         (second, float(bend._height((second - 9)*H))))]
    widths = [1, *[1 - share, 1 + share]*8, 1]
    whole, (one, other) = _solved([bend, PolylineWire(path, 0.)][::order], widths)
    halves, _ = _solved([bend, PolylineWire(path[:2], 0.), PolylineWire(path[1:], 0.)][::order], widths)
    assert (one & other)[9, 7].any() and (one & other)[10, 7].any()
    for a, b in zip(whole, halves, strict=True):
        np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("order", [1, -1])
def test_two_feet_side_by_side_across_a_bend_are_two_contacts(order):
    """One foot stands on a grid row, the other 0.97 cells beside it, just off the next row."""
    bend = CurvedPatch(center=(.00943, .00852, .01022), length=.01064, width=.00889, radius=.005533)
    end = float(bend._height(.00752 - .00943))
    _, (one, other) = _solved([bend, PolylineWire([(.00752, .009, end), (.00752, .009, .0136), (.00752, .00997, .0136),
                                                   (.00752, .00997, end)], 0.)][::order])
    assert (one & other)[8, 9].any() and (one & other)[8, 10].any()


@pytest.mark.parametrize("gap, joined", [(0, True), (.004, True), (.006, False), (.195, False), (.2, False), (.24, False)])
@pytest.mark.parametrize("order", [1, -1])
def test_a_pin_above_the_highest_point_of_a_steep_bend_stays_apart(order, gap, joined):
    """The circle goes on above the end of the sheet and would meet the pin there."""
    bend = CurvedPatch(center=(.0089, .009, .006), length=.012, width=.008, radius=.006004)
    end = float(bend._height(.006))
    _, (one, other) = _solved([bend, PolylineWire([(.0149, .009, end + gap*H), (.0149, .009, .016)], 0.)][::order])
    assert (one & other).any() == joined


@pytest.mark.parametrize("last", [1, .1])
def test_a_small_cell_elsewhere_does_not_change_what_a_bend_touches(last):
    bend = CurvedPatch(center=(.00921, .00834, .004503), length=.00834, width=.00792, radius=.005087)
    _, (one, other) = _solved([bend, _pin_near(bend, 9.21, 9.52, 4.5e-3)], [*[1]*16, 2 - last, last])
    assert (one & other)[9, 10].any()


@pytest.mark.parametrize("up", [0, 9, -9, 18])
def test_a_pin_stays_on_a_bend_that_is_drawn_across_a_period_in_z(up):
    """The pin lies inside the domain and touches the end of the bend or its copy one period away."""
    bend = _arc(3, 15, 6.49 + up, 7.5, 8)
    top = float(bend._height(.0059)) % (18*H)
    _, (one, other) = _solved([bend, PolylineWire([(.0149, .006, top), (.0149, .006, top + H)], 0.)], z="periodic")
    assert (one & other).any()


@pytest.mark.parametrize("radius", [0, -.0075, np.inf, np.nan])
def test_a_bend_without_a_positive_radius_is_refused(radius):
    with pytest.raises(RfxRefusal, match="radius > 0"):
        CurvedPatch(center=(0., 0., 0.), length=.012, width=.008, radius=radius)


@pytest.mark.parametrize("drop", [.8, 0])
@pytest.mark.parametrize("order", [1, -1])
def test_a_wire_with_a_slanted_middle_is_joined_to_a_bend_at_both_ends(order, drop):
    """The wire with the level middle is a control."""
    bend = CurvedPatch(center=(.011441, .007621, .014829), length=.012983, width=.008862, radius=.008546)
    end = float(bend._height(.0058 - bend.center[0]))/H
    wire = PolylineWire([(5.8*H, y*H, z*H) for y, z in ((7.4, end), (7.4, 14.4), (3.4, 14.4 - drop), (3.4, end))], 0.)
    _, (one, other) = _solved([bend, wire][::order])
    at = np.argwhere(one & other)
    assert all((np.abs(at - (5.8, y, end)) < (.6, .6, 2)).all(axis=1).any() for y in (7.4, 3.4))


@pytest.mark.parametrize("low", [8.1, 8.4])
@pytest.mark.parametrize("order", [1, -1])
def test_a_strip_that_meets_a_bend_between_two_rows_is_joined_in_the_row_that_it_holds(order, low):
    """The contact ends at 8.7 mm. The strip holds row 9 only. The second strip is a control."""
    bend = CurvedPatch(center=(.0086, .0047, .006), length=.012, width=.008, radius=.0075)
    _, (one, other) = _solved([bend, _box(14.6, low, 9, 17, low + 1, 9)][::order])
    assert (one & other)[15, 9, 9]


@pytest.mark.parametrize("order", [1, -1])
def test_a_bend_and_the_sheet_at_its_end_are_joined_just_below_the_ceiling(order):
    """The flat sheet is solved on the ceiling at 18 mm. The bend reaches it there only in the rows of their contact."""
    _, nodes = _solved([_arc(2.4, 14.4, 14.8, 7.5, 8), _box(14.4, 5, 17.8, 17, 8, 17.8)][::order])
    bend, sheet = nodes[::order]
    assert sheet[15, 5:9, 18].all()
    np.testing.assert_array_equal(np.argwhere(bend[:, :, 18]), [(14, row) for row in range(5, 9)])


def test_the_report_leaves_out_the_part_of_a_bend_in_the_absorber():
    for start, stop, cells in ((-15, -3, 0), (-6, 6, 6)):
        sim = Simulation(domain=(18*H,)*3, dx=H, freq_max=8e9, snap="declared", boundary="cpml", cpml_layers=8)
        sim.add(_arc(start, stop, 6, 7.5, 8), material="pec")
        bend, = sim.realized_geometry().entities
        assert bend.edge_counts[0] == cells*9 and [a.extent_m for a in bend.axes[:1]] == pytest.approx([cells*H]*bool(cells))


@pytest.mark.parametrize("shape", [_arc(-15, -3, 6, 7.5, 8), _box(-6, 5, 5, -3, 9, 9), _box(-6, 5, 5, -3, 9, 5), PolylineWire([(-.006, .005, .005), (-.003, .005, .005)], 0.)])
def test_the_report_says_that_metal_in_the_absorber_is_solved_there(shape):
    sim = Simulation(domain=(18*H,)*3, dx=H, freq_max=8e9, snap="declared", boundary="cpml", cpml_layers=8)
    sim.add(shape, material="pec")
    finding, = sim.fidelity_report(print_report=False)[1]["findings"]
    solved = sum(int(np.count_nonzero(m)) for m in sim.realized_geometry().edge_masks)
    assert finding["kind"] == "in-absorber" and f"({solved} metal edges)" in finding["detail"]


def test_the_report_gives_the_height_of_a_bend_across_a_periodic_seam_and_of_a_half_circle():
    seam = Simulation(domain=(.018, .012, .016), dx=H, freq_max=8e9, boundary=BoundarySpec(x="pec", y="pec", z="periodic"))
    seam.add(CurvedPatch(center=(.009, .006, .013), length=.016, width=.006, radius=.010), material="pec")
    assert "between z = 13000.00 and 17000.00 um" in seam.fidelity_report(print_report=False)[1]["realization"]
    half = Simulation(domain=(.018, .012, .016), dx=H, freq_max=8e9, boundary="pec")
    half.add(CurvedPatch(center=(.009, .006, .005), length=.014, width=.008, radius=.007), material="pec")
    bend, = half.realized_geometry().entities
    assert bend.axes[2].extent_m == pytest.approx(.007)
    assert bend.declared_footprint_area_m2 == pytest.approx(np.pi*.007*.008)


@pytest.mark.parametrize("periodic", [False, True])
def test_a_bend_reports_its_whole_length_its_faces_and_no_cell(periodic):
    sim = Simulation(domain=(.024, .012, .018), dx=H, freq_max=8e9,
                     boundary=BoundarySpec(x="periodic" if periodic else "pec", y="pec", z="pec"))
    sim.add(CurvedPatch(center=(.012, .006, .009), length=.024, width=.006, radius=.0255), material="pec")
    sim.add_source((.012, .006, .006), "ey", waveform=GaussianPulse(f0=5e9))
    sim.run(n_steps=2, compute_s_params=False)
    bend, = sim.realized_geometry().entities
    assert [a.extent_m for a in bend.axes] == pytest.approx([.024, .006, .003])
    assert bend.realized_footprint_area_m2 == pytest.approx(.006*(.024 + 2*.003))
    assert bend.declared_footprint_area_m2 == pytest.approx(.006*2*.0255*np.arcsin(12/25.5))
    domain, row = sim.fidelity_report()[:2]
    assert not domain["findings"] and not row["findings"]
    assert row["n_cells"] == 0 and row["n_sheet_nodes"] == bend.node_count == 7*(30 + (not periodic))


@pytest.mark.parametrize("centre,built", [((15, 6, 21), False), ((-15, 6, 5), False), ((15, 6, 16), True)])
def test_a_bend_is_built_only_inside_the_domain(centre, built):
    sim = Simulation(domain=(.030, .012, .018), dx=H, freq_max=8e9, snap="declared", boundary="pec")
    sim.add(CurvedPatch(center=tuple(v*H for v in centre), length=.024, width=.006, radius=.0255), material="pec")
    sim.add_source((.015, .006, .013), "ey", amplitude_kind="field", waveform=_kick)
    sim.run(n_steps=2, compute_s_params=False, skip_preflight=True)
    masks = [np.asarray(m) for m in sim.realized_geometry().edge_masks]
    assert any(m.any() for m in masks) is built
    middle = np.arange(30) + .5
    height = centre[2] + 25.5 - np.sqrt(np.maximum(25.5**2 - (middle - centre[0])**2, 0))
    drawn = abs(middle - centre[0]) < 12
    np.testing.assert_array_equal(masks[0][:30, 6], (drawn & (height <= 18))[:, None] & (np.rint(height)[:, None] == np.arange(19)))


@pytest.mark.parametrize("seed", range(12))
def test_a_moved_mirrored_or_doubled_bend_gives_the_same_edges(seed):
    draw = np.random.default_rng(100 + seed)
    length, axis = int(draw.integers(10, 17)), "xy"[seed % 2]
    start, span = draw.uniform(0, length), draw.uniform(4, 1.3*length)
    side = (0., ACROSS) if seed % 3 else (.7, 3.2)
    _, a, b, _, radius = _bend(start, start + span, 0., draw.uniform(1.02, 3))
    rise = radius - np.sqrt(radius**2 - span**2/4)
    low, shift = draw.uniform(1, TALL - 1 - rise), int(draw.integers(1, length))

    def edges(*spans, cells=length, up=0, **options):
        got = _masks([("bend", s, e, low + up, radius, *side) for s, e in spans], cells, periodic=True, axis=axis, **options)
        return [m[:, :cells] for m in got]
    still = edges((a, b))
    for got in (edges((a + shift, b + shift)), edges((a + shift - length, b + shift - length))):
        for m, n in zip(still, got, strict=True):
            np.testing.assert_array_equal(np.roll(m, shift, axis=1), n)
    for c, (m, n) in enumerate(zip(still, edges((length - b, length - a)), strict=True)):
        np.testing.assert_array_equal(np.roll(m[:, ::-1], c != 1, axis=1), n)
    for m, n in zip(still, edges((a, b), (a + length, b + length), cells=2*length), strict=True):
        np.testing.assert_array_equal(np.tile(m, (1, 2, 1)), n)
    for m, n in zip(edges((a, b), z_periodic=True), edges((a, b), up=7, z_periodic=True), strict=True):
        np.testing.assert_array_equal(np.roll(m, 7, axis=2), n)


@pytest.mark.parametrize("axis", ["x", "y", "z"])
def test_a_traced_mesh_moves_the_width_of_a_bend_and_refuses_its_steps(axis):
    nominal = np.full({"x": 30, "y": 12, "z": 18}[axis], H)
    nominal[1:3] = .8*H, 1.2*H

    @jax.jit
    def energy(w):
        profile = jnp.asarray(nominal).at[5].add(w).at[10].add(-w)
        sim = Simulation(domain=(.030, .012, .018), dx=H, freq_max=12e9, boundary="pec", snap="declared",
                         nominal_profiles={axis: nominal}, **{f"d{axis}_profile": profile})
        sim.add(CurvedPatch(center=(.015, .006, .009), length=.024, width=.006, radius=.0255), material="pec")
        sim.add_source((.015, .006, .007), "ex", amplitude_kind="field", waveform=GaussianPulse(f0=10e9, bandwidth=.8))
        sim.add_probe((.015, .006, .012), "ex")
        return 1e3*jnp.sum(sim.forward(n_steps=200, skip_preflight=True).time_series**2)

    if axis != "y":
        with pytest.raises(RfxRefusal, match="set by the nodes along the bend and in z"):
            energy(0.)
        return
    slope, step = float(jax.grad(energy)(0.)), 5e-5
    assert slope == pytest.approx(float(energy(step) - energy(-step))/(2*step), rel=.02) and slope != 0.
