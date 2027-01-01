"""A flat sheet is joined to the metal it touches, also where the two meet inside a cell."""
import time

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx import Box, CurvedPatch, Cylinder, GaussianPulse, PolylineWire, Simulation
from rfx.boundaries.spec import BoundarySpec

H, ACROSS, TALL = 1e-3, 4, 18


def _masks(parts, length, *, periodic=False, axis="y", widths=None, heights=None, z_periodic=False):
    """Edge masks, in mm: ``("bend", start, stop, lowest, radius)`` or ``("box", start, stop, bottom, top)``."""
    def point(s, w, z):
        return tuple(v*H for v in ((s, w, z) if axis == "x" else (w, s, z)))
    faces = {"x": "pec", "y": "pec", "z": "periodic" if z_periodic else "pec", axis: "periodic" if periodic else "pec"}
    options = {} if widths is None else {f"d{axis}_profile": widths*H}
    options |= {} if heights is None else {"dz_profile": heights*H}
    sim = Simulation(domain=point(length, ACROSS, TALL), dx=H, freq_max=8e9, snap="declared",
                     boundary=BoundarySpec(**faces), **options)
    for kind, start, stop, a, b, *side in parts:
        side = side or (0., ACROSS)
        sim.add(CurvedPatch(center=point((start + stop)/2, sum(side)/2, a), length=(stop - start)*H,
                            width=(side[1] - side[0])*H, radius=b*H, axis=axis) if kind == "bend" else
                Box(point(start, side[0], a), point(stop, side[1], b)), material="pec")
    record = sim.realized_geometry()
    assert not record.refused
    masks = [np.asarray(m) for m in record.edge_masks]
    return masks if axis == "y" else [np.swapaxes(masks[i], 0, 1) for i in (1, 0, 2)]


def _is_closed(masks, length, periodic):
    """No way from the lowest cells to the highest ones through a face without metal."""
    level, upright = masks[1][ACROSS//2], masks[2][ACROSS//2]
    reached = {(j, 0) for j in range(length)}
    waiting = list(reached)
    while waiting:
        j, k = waiting.pop()
        for a, b, metal in ((j, k + 1, level[j, k + 1] if k + 1 < TALL else True), (j, k - 1, level[j, k]),
                            (j + 1, k, upright[(j + 1) % length if periodic else j + 1, k]), (j - 1, k, upright[j, k])):
            cell = (a % length if periodic else a, b)
            if not metal and 0 <= cell[0] < length and 0 <= b < TALL and cell not in reached:
                reached.add(cell)
                waiting.append(cell)
    return all(k < TALL - 1 for _, k in reached)


def _bend(start, stop, top, slack):
    half = (stop - start)/2
    radius = max(half*slack, half/.985)
    return "bend", start, stop, top - radius + np.sqrt(radius**2 - half**2), radius

@pytest.mark.parametrize("seed", range(24))
def test_a_screen_of_sheets_solids_bends_and_upright_sheets_is_closed(seed):
    draw = np.random.default_rng(200 + seed)
    length, periodic, axis = int(draw.integers(12, 25)), bool(seed % 2), "xy"[seed // 2 % 2]
    heights = np.r_[1., np.tile([.8, 1.2], 8), 1.] if seed % 3 == 0 else None
    top, start = draw.uniform(9, 12), draw.uniform(0, length) if periodic else 0.
    ends = [0.]
    while length - ends[-1] > 8:
        ends.append(ends[-1] + draw.uniform(3, 6.5))
    ends = start + np.array([*ends, length])
    parts, last = [], None
    for a, b in zip(ends, ends[1:], strict=False):
        kind = draw.choice([k for k in ("sheet", "solid", "bend", "step") if k != last])
        last, drop, rise = kind, *draw.uniform(1.2, 3, 2)
        if kind == "step":
            parts.append(("box", a, b, top - drop, top - drop))
            parts += [("box", v, v, top - drop, top) for v in ((a % length, b % length) if periodic else (a, b))]
        else:
            parts.append(_bend(a, b, top, draw.uniform(1.02, 3)) if kind == "bend" else
                         ("box", a, b, top, top) if kind == "sheet" else ("box", a, b, top - drop, top + rise))
    assert _is_closed(_masks(parts, length, periodic=periodic, axis=axis, heights=heights), length, periodic)


def _window(normal, gap=0., periodic=False):
    """A sheet that fills a window of a metal frame; its four sides lie inside cells."""
    domain, (p, q) = (12, 14, 16), [a for a in range(3) if a != normal]

    def box(along, across, deep):
        corners = np.zeros((2, 3))
        corners[:, p], corners[:, q], corners[:, normal] = along, across, deep
        return Box(*(tuple(c*H) for c in corners))
    faces = dict.fromkeys("xyz", "pec") | ({"xyz"[p]: "periodic"} if periodic else {})
    sim = Simulation(domain=tuple(v*H for v in domain), dx=H, freq_max=8e9, snap="declared", boundary=BoundarySpec(**faces))
    for along, across in (((0, 3.7), (0, domain[q])), ((8.6, domain[p]), (0, domain[q])),
                          ((3.7, 8.6), (0, 4.3)), ((3.7, 8.6), (9.8, domain[q]))):
        sim.add(box(along, across, (4.2, 7.9)), material="pec")
    sim.add(box((3.7, 8.6 - gap), (4.3, 9.8), (6.3, 6.3)), material="pec")
    record = sim.realized_geometry()
    assert not record.refused
    plane = [np.take(np.asarray(record.edge_masks[a]), 6, axis=normal) for a in (p, q)]
    return plane[0][:domain[p], :domain[q] + 1].all() and plane[1][:domain[p], :domain[q]].all()


@pytest.mark.parametrize("normal", [0, 1, 2])
@pytest.mark.parametrize("periodic", [False, True])
def test_a_sheet_fills_a_window_and_keeps_a_drawn_gap(normal, periodic):
    assert _window(normal, periodic=periodic)
    assert not _window(normal, gap=.3, periodic=periodic)


@pytest.mark.parametrize("order", [1, -1])
def test_the_joint_of_one_sheet_leaves_the_gap_of_another_open(order):
    """The first sheet lies 0.3 mm below the solid. The second touches the solid on nodes, on the same node plane."""
    def edges(*boxes):
        sim = Simulation(domain=(.014, .012, .014), dx=H, freq_max=8e9, snap="declared", boundary="pec")
        for lo, hi in boxes[::order]:
            sim.add(Box(tuple(v*H for v in lo), tuple(v*H for v in hi)), material="pec")
        return [np.asarray(m) for m in sim.realized_geometry().edge_masks]
    solid, apart, touching = ((6.7, 3, 7), (12, 12, 11)), ((1, 6, 6.7), (6.7, 10, 6.7)), ((8, .4, 7), (10, 3, 7))
    together = edges(solid, apart, touching)
    assert not together[0][6, :, 7].any()
    for got, alone, rest in zip(together, edges(apart), edges(solid, touching), strict=True):
        np.testing.assert_array_equal(got, alone | rest)


def _box(*v):
    return Box(tuple(c*H for c in v[:3]), tuple(c*H for c in v[3:]))


def _solved(shapes, widths=None, **sides):
    """Edge masks of the model and the nodes of each shape. ``widths`` gives the cells of all three axes, in mm."""
    options = {} if widths is None else {f"d{a}_profile": np.array(widths)*H for a in "xyz"}
    sim = Simulation(domain=(18*H,)*3, dx=H, freq_max=8e9, snap="declared",
                     boundary=BoundarySpec(**(dict.fromkeys("xyz", "pec") | sides)), **options)
    for shape in shapes:
        sim.add(shape, material="pec")
    record = sim.realized_geometry()
    assert not record.refused
    parts = [[np.asarray(m) for m in e.edge_masks] for e in record.entities]
    masks = [np.asarray(m) for m in record.edge_masks]
    return masks, [np.logical_or.reduce([m | np.roll(m, 1, a) for a, m in enumerate(p)]) for p in parts]


FOLD = (1, 2, 7.7, 8.7, 8.6, 7.7), (8.7, 2, 2, 8.7, 8.6, 7.7)


@pytest.mark.parametrize("order", [(0, 1, 2, 3), (3, 2, 1, 0), (2, 0, 3, 1)])
@pytest.mark.parametrize("normal", [0, 1, 2])
def test_two_bent_corners_drawn_apart_stay_apart(normal, order):
    """Each corner joins a flat sheet to an upright one in the middle of a cell. The two corners pass 0.6 mm apart."""
    def box(u, v):
        corners = np.zeros((2, 3))
        corners[:, (normal + 1) % 3], corners[:, (normal + 2) % 3], corners[:, normal] = u, v, (2, 10)
        return _box(*corners.ravel())
    shapes = [box((1, 8.7), (7.7, 7.7)), box((8.7, 8.7), (1, 7.7)), box((9.3, 17), (8.3, 8.3)), box((9.3, 9.3), (8.3, 15))]
    _, nodes = _solved([shapes[i] for i in order])
    first, second = (nodes[order.index(i)] | nodes[order.index(i + 1)] for i in (0, 2))
    assert not (first & second).any()
    _, alone = _solved(shapes[:2])
    assert (alone[0] & alone[1]).any()


def test_every_joint_belongs_to_a_sheet():
    sim = Simulation(domain=(18*H,)*3, dx=H, freq_max=8e9, snap="declared", boundary="pec")
    for v in (*FOLD, (1, 8.6, 3, 5, 14, 9)):
        sim.add(_box(*v), material="pec")
    record = sim.realized_geometry()
    for a, edges in enumerate(record.edge_masks):
        owned = np.logical_or.reduce([np.asarray(e.edge_masks[a]) for e in record.entities])
        np.testing.assert_array_equal(np.asarray(edges), owned)


NEAR = {
    "a fold on another axis 0.6 mm above": [_box(8.4, 8.3, 8.3, 14, 11, 8.3), _box(8.4, 8.3, 8.3, 14, 8.3, 14)],
    "a round wire with 0.031 mm of air": [PolylineWire([(.009, .003, .008), (.009, .008, .008)], .11e-3)],
}


@pytest.mark.parametrize("name", NEAR)
@pytest.mark.parametrize("order", [1, -1])
def test_a_fold_stays_apart_from_metal_beside_its_corner(name, order):
    _, nodes = _solved([*(_box(*v) for v in FOLD), *NEAR[name]][::order])
    fold, other = (np.logical_or.reduce(part) for part in (nodes[::order][:2], nodes[::order][2:]))
    assert not (fold & other).any()


@pytest.mark.parametrize("turns", [1, 4, -3])
def test_whole_periods_change_neither_a_joint_nor_a_gap(turns):
    fold = (10, 2, 7.7, 15.7, 10, 7.7), (15.7, 2, 2, 15.7, 10, 7.7)
    move = np.array([18*turns, 0, 0]*2)
    for still, moved in (((0, 3, 8.3, 4, 9, 8.3), fold), (fold[0], fold[1:])):
        want, _ = _solved([_box(*still), *(_box(*v) for v in moved)], x="periodic")
        for order in (1, -1):
            got, _ = _solved([_box(*(np.array(still) + move)), *(_box(*v) for v in moved)][::order], x="periodic")
            for m, n in zip(want, got, strict=True):
                np.testing.assert_array_equal(m, n)


@pytest.mark.parametrize("side", ["pec", "periodic"])
def test_a_corner_is_whole_when_its_sheets_are_cut_or_cross_a_period(side):
    def corner(*cuts):
        spans = zip((0, *cuts), (*cuts, 18), strict=True)
        return [_box(*v) for a, b in spans for v in ((0, a, 7.7, 8.7, b, 7.7), (8.7, a, 0, 8.7, b, 7.7))]
    whole, _ = _solved(corner(), y=side)
    assert whole[1][9, :18, 8].all()
    for m, n in zip(whole, _solved(corner(5.7), y=side)[0], strict=True):
        np.testing.assert_array_equal(m, n)


@pytest.mark.parametrize("start, z, stop, closed", [(.4, 7.7, 16.5, True), (.4, 8.3, 16.5, True), (.4, 7.7, 18, False),
                                                    (.4, 8.3, 18, False), (1.1, 8.3, 18, False)])
@pytest.mark.parametrize("cut", [None, 12.3])
def test_a_periodic_side_gives_the_edges_of_copies_drawn_side_by_side(start, z, stop, closed, cut):
    """The corner at ``start`` is closed, but not where the far end of the sheet before it holds the node and stops apart from it."""
    ends = [(start, stop)] if cut is None else [(start, cut), (cut, stop)]
    drawn = [(a, 4, z, b, 12, z) for a, b in ends] + [(start, 4, z, start, 12, 13)]
    got, _ = _solved([_box(*v) for v in drawn], x="periodic")
    sim = Simulation(domain=(54*H, 18*H, 18*H), dx=H, freq_max=8e9, snap="declared", boundary="pec")
    for v in drawn:
        for copy in range(3):
            sim.add(_box(*(np.array(v) + [18*copy, 0, 0]*2)), material="pec")
    for m, copies in zip(got, sim.realized_geometry().edge_masks, strict=True):
        np.testing.assert_array_equal(m, np.asarray(copies)[18:36])
    assert got[0][0, 5:12, 8].all() == closed and got[0][1:16, 5:12, 8].all()


def _slot_edges(gap, slot, foot, order):
    """Edges across the gap of a screen, per row strictly inside a drawn slot, and whether the bridged rows are closed."""
    (a, b), (y0, y1) = gap, slot
    shapes = [(0, 0, 7.7, a, 18, 7.7), (b, 0, 7.7, 18, 18, 12), (a - 2, 0, 7.7, b + 2, y0, 7.7), (a - 2, y1, 7.7, b + 2, 18, 7.7),
              (a, 0, min(foot, 7.7), a, 18, max(foot, 7.7))]
    masks, _ = _solved([_box(*v) for v in shapes[::order]])
    across = masks[0][:18, :, 8].all(axis=0)
    rows = np.arange(len(across))
    return across[(rows > y0) & (rows < y1)], across[(rows <= y0) | (rows >= y1) & (rows <= 18)]


@pytest.mark.parametrize("gap", [(8.6, 9.4), (8.6, 8.8), (8.4, 8.6)])
@pytest.mark.parametrize("slot, foot", [((5.25, 6.75), 2), ((5.25, 8.75), 2), ((4.6, 13.1), 2), ((5.25, 6.75), 12)])
@pytest.mark.parametrize("order", [1, -1])
def test_a_slot_stays_open_where_an_upright_sheet_meets_its_lip(gap, slot, foot, order):
    """Metal that touches beside the slot does not close it."""
    inside, beside = _slot_edges(gap, slot, foot, order)
    assert len(inside) and not inside.any() and beside.all()


@pytest.mark.parametrize("end", [5.3, 5.49, 5.51, 5.65, 5.9])
@pytest.mark.parametrize("more", [[], [(8.6, 0, 2, 8.6, 18, 7.7)]])
@pytest.mark.parametrize("order", [1, -1])
def test_a_slot_stays_open_beside_a_solid_that_the_grid_rounds_into_it(end, more, order):
    """The solid bridge ends at ``end``, the slot's only row is y = 6. From 5.5 on the solved bridge holds that row."""
    shapes = [(0, 0, 7.7, 8.6, 18, 7.7), (9.4, 0, 7.7, 18, 18, 12), (8.6, 0, 7.7, 11, end, 12),
              (6, 0, 7.7, 12, 5.25, 7.7), (6, 6.75, 7.7, 12, 18, 7.7), *more]
    across = _solved([_box(*v) for v in shapes[::order]])[0][0][:18, :, 8].all(axis=0)
    assert not across[6] and across[:6].all() and across[7:].all()


@pytest.mark.parametrize("end", [6., 6.25, 6.5])
@pytest.mark.parametrize("order", [1, -1])
def test_a_slot_between_two_grid_lines_closes_beside_a_joint(end, order):
    """The slot from ``end`` to 6.75 holds no row. The added edge, from the sheet to the solid it touches, lies in metal.

    Preflight names the gap where its two sides are Boxes added close after each other."""
    shapes = [(0, 0, 7.7, 8.6, 18, 7.7), (9.4, 0, 7.7, 18, 18, 12), (8.6, 0, 7.7, 11, end, 12),
              (6, 0, 7.7, 12, 5.25, 7.7), (6, 6.75, 7.7, 12, 18, 7.7)]
    across = _solved([_box(*v) for v in shapes[::order]])[0][0][:18, :, 8].all(axis=0)
    assert across.all()
    sim = Simulation(domain=(18*H,)*3, dx=H, freq_max=8e9, snap="declared", boundary="pec")
    for v in shapes[::order]:
        sim.add(_box(*v), material="pec")
    named = [str(issue) for issue in sim.preflight() if issue.code == "mesh_resolution"]
    assert any("Gap between PEC structures" in text and f": {1000 * (6.75 - end):.0f}µm = " in text and "along y" in text for text in named), named


@pytest.mark.parametrize("end", [5.3, 5.65])
@pytest.mark.parametrize("order", [1, -1])
def test_a_joint_at_one_lip_does_not_close_a_slot_that_a_solid_is_rounded_into(end, order):
    """In the row y = 6 the solved bridge reaches from the left lip to the fold on the right, whose own joint would be the last edge."""
    shapes = [(0, 0, 7.7, 8.4, 18, 7.7), (9.4, 0, 7.7, 18, 18, 7.7), (9.4, 0, 7.7, 9.4, 18, 12), (8.4, 0, 3, 9.4, end, 7.7),
              (6, 0, 7.7, 12, 5.25, 7.7), (6, 6.75, 7.7, 12, 18, 7.7)]
    across = _solved([_box(*v) for v in shapes[::order]])[0][0][:18, :, 8].all(axis=0)
    assert not across[6] and across[:6].all() and across[7:].all()


@pytest.mark.parametrize("cut", [5.3, 5.5, 5.7])
@pytest.mark.parametrize("order", [1, -1])
def test_a_solid_drawn_in_two_halves_is_joined_like_a_whole_one(cut, order):
    sheet, solid = (0, 0, 7.7, 8.6, 18, 7.7), (8.6, 0, 5, 13, 18, 12)
    whole = _solved([_box(*v) for v in (sheet, solid)])[0]
    halves = _solved([_box(*v) for v in (sheet, (8.6, 0, 5, 13, cut, 12), (8.6, cut, 5, 13, 18, 12))[::order]])[0]
    assert whole[0][8, :, 8].all()
    for m, n in zip(whole, halves, strict=True):
        np.testing.assert_array_equal(m, n)


@pytest.mark.parametrize("slot, row", [((5.2, 5.8), 5), ((5.4, 5.6), 5), ((5.7, 6.6), 6), ((5.7, 5.7), 5)])
@pytest.mark.parametrize("order", [1, -1])
def test_a_slot_narrower_than_a_cell_stays_open_at_its_end(slot, row, order):
    """The slot between two solids ends at the edge of a sheet that is joined to both."""
    shapes = [(0, 0, 8.7, 8.7, 18, 8.7), (8.6, 0, 5.8, 13, slot[0], 8.7), (8.6, slot[1], 5.8, 13, 18, 8.7)]
    masks, _ = _solved([_box(*v) for v in shapes[::order]])
    assert masks[0][8, :18, 9].sum() >= 17
    assert masks[1][9, row, 9] == (slot[0] == slot[1]) and masks[1][9, :18, 9].sum() == 17 + (slot[0] == slot[1])


@pytest.mark.parametrize("gap", [.4, .3, 0.])
def test_a_gap_to_the_metal_of_the_next_period_stays_open(gap):
    """The solid ends where the period does. The fold of the next period starts there or a little later."""
    drawn = [(gap, 4, 7.7, 16, 12, 7.7), (gap, 4, 2, gap, 12, 7.7), (16, 4, 7.7, 18, 12, 12)]
    got, _ = _solved([_box(*v) for v in drawn], x="periodic")
    sim = Simulation(domain=(54*H, 18*H, 18*H), dx=H, freq_max=8e9, snap="declared", boundary="pec")
    for v in drawn:
        for copy in range(3):
            sim.add(_box(*(np.array(v) + [18*copy, 0, 0]*2)), material="pec")
    for m, copies in zip(got, sim.realized_geometry().edge_masks, strict=True):
        np.testing.assert_array_equal(m, np.asarray(copies)[18:36])
    assert got[0][:, 5:12, 8].all() == (gap == 0.)


def test_the_report_gives_the_joined_end_of_a_sheet():
    sim = Simulation(domain=(.020, .012, .016), dx=H, freq_max=8e9, boundary="pec", snap="declared")
    sim.add(_box(0, 0, 7, 12.7, 12, 7), material="pec")
    sim.add(_box(12.7, 0, 4, 20, 12, 10), material="pec")
    sheet, _ = sim.realized_geometry().entities
    assert sheet.axes[0].bounds_m == pytest.approx((0, .013)) and sheet.node_count == 14*13
    detail, = (f["detail"] for f in sim.fidelity_report(print_report=False)[1]["findings"])
    assert "SIZE 13000.0 um" in detail


@pytest.mark.parametrize("seed", range(8))
def test_moved_mirrored_doubled_or_split_drawings_give_the_same_edges(seed):
    draw = np.random.default_rng(300 + seed)
    length, axis = int(draw.integers(10, 17)), "xy"[seed % 2]
    a = draw.uniform(0, length)
    b, top, (drop, rise) = a + draw.uniform(3.2, length - 4), draw.uniform(5, 12), draw.uniform(1.2, 3, 2)
    c = a + length if seed % 3 == 0 else b + 2.7
    shift, cut = int(draw.integers(1, length)), draw.uniform(a + 1.1, b - 1.1)

    def edges(*spans, cells=length):
        got = _masks([("box", s, e, *((top, top) if flat else (top - drop, top + rise))) for flat, s, e in spans],
                     cells, periodic=True, axis=axis)
        return [m[:, :cells] for m in got]
    drawing = ((True, a, b), (False, b, c))
    still = edges(*drawing)
    for m, n in zip(still, edges(*((f, s + shift, e + shift) for f, s, e in drawing)), strict=True):
        np.testing.assert_array_equal(np.roll(m, shift, axis=1), n)
    for i, (m, n) in enumerate(zip(still, edges(*((f, length - e, length - s) for f, s, e in drawing)), strict=True)):
        np.testing.assert_array_equal(np.roll(m[:, ::-1], i != 1, axis=1), n)
    for m, n in zip(still, edges(*drawing, *((f, s + length, e + length) for f, s, e in drawing), cells=2*length), strict=True):
        np.testing.assert_array_equal(np.tile(m, (1, 2, 1)), n)
    for m, n in zip(still, edges((True, a, cut), (True, cut, b), (False, b, c)), strict=True):
        np.testing.assert_array_equal(m, n)


def test_a_round_post_through_a_step_leaves_the_screen_closed_in_every_order():
    screen = [_box(0, 0, 7.09, 7.08, 18, 7.09), _box(7.08, 0, 7.09, 7.08, 18, 9.74), _box(7.08, 0, 9.74, 18, 18, 9.74)]
    post = Cylinder((7.08*H, 10.03*H, 7.09*H), 1.12*H, 4.45*H, "z")
    orders = [_solved(screen[:i] + [post] + screen[i:])[0] for i in range(4)]
    for masks in orders[1:]:
        for one, other in zip(orders[0], masks, strict=True):
            np.testing.assert_array_equal(one, other)
    alone, _ = _solved(screen)
    assert all((m | ~a).all() for m, a in zip(orders[0], alone, strict=True))


def test_the_preflight_of_a_sheet_on_a_round_block_ends_in_seconds():
    """6,400 contacts on half-millimetre cells: 20 s when each contact is held against all others."""
    sim = Simulation(freq_max=10e9, domain=(44*H, 40*H, 10*H), boundary="pec", dx=.5*H)
    sim.add(Box((3*H, 1.5*H, 2*H), (41*H, 38.5*H, 2*H)), material="pec")
    sim.add(Cylinder((22*H, 20*H, H), 7*H, 2*H, "z"), material="pec")
    sim.add_source((1.5*H, 20*H, 5*H), "ez", waveform=GaussianPulse(f0=5e9, bandwidth=.8))
    start = time.perf_counter()
    sim.preflight()
    assert time.perf_counter() - start < 6.


def _screen(end, *, loss=None, mesh=None):
    options = {} if mesh is None else {"dx_profile": mesh[0], "nominal_profiles": {"x": mesh[1]}}
    sim = Simulation(domain=(.020, ACROSS*H, .014), dx=H, freq_max=15e9, boundary="pec", snap="declared", **options)
    solid = Box((end, 0, .004), (.020, ACROSS*H, .010))
    sim.add(Box((0, 0, .007), (end, ACROSS*H, .007)), material="pec")
    sim.add(solid, material="pec")
    if loss:
        sim.add_wall_loss(shape=solid, sigma_bulk=loss, f0=10e9)
    sim.add_source((.005, .002, .003), "ex", waveform=GaussianPulse(f0=10e9, bandwidth=.8, amplitude=1e-9))
    for z in (.003, .011):
        sim.add_probe((.008, .002, z), "ex")
    return sim


def test_nothing_passes_a_joint_inside_a_cell_and_a_lossy_solid_keeps_its_loss():
    perfect, lossy = (np.asarray(_screen(.0126, loss=loss).run(
        n_steps=1500, compute_s_params=False, skip_preflight=True).time_series) for loss in (None, 5e3))
    assert abs(perfect[:, 0]).max() > 0. and not perfect[:, 1].any()
    assert abs(lossy[:, 1]).max() < 1e-6*abs(lossy[:, 0]).max()
    late = [np.sqrt((r[-400:, 0]**2).mean()) for r in (perfect, lossy)]
    assert late[1] < .9*late[0]


def test_the_joint_follows_a_traced_mesh():
    nominal = np.full(20, H)
    nominal[1:3] = .8*H, 1.2*H

    @jax.jit
    def energy(w):
        mesh = jnp.asarray(nominal).at[5].add(w).at[17].add(-w)
        record = _screen(.0126, mesh=(mesh, nominal)).forward(n_steps=300, skip_preflight=True).time_series
        return jnp.sum(record**2, axis=0)
    front, behind = energy(0.)
    assert front > 0. and behind == 0.
    slope, step = float(jax.grad(lambda w: energy(w)[0])(0.)), 5e-5
    assert slope == pytest.approx(float(energy(step)[0] - energy(-step)[0])/(2*step), rel=.02)


@pytest.mark.parametrize("start", [8, 9, 9.3, 13])
def test_the_steps_of_a_bend_beside_an_upright_sheet_follow_the_cell(start, monkeypatch):
    """On this mesh the nodes at 9 and 13 mm differ from the typed numbers in the last bit. The number of steps may not follow that."""
    drawn = CurvedPatch.to_staircase

    def steps(self, dx):
        assert dx > H/100, "the bend would be cut into millions of steps"
        return drawn(self, dx)

    monkeypatch.setattr(CurvedPatch, "to_staircase", steps)
    left = float(f"{start/1000:.4f}")
    bend = CurvedPatch(center=(.009, .009, .004), length=.010, width=.008, radius=.006)
    _, (one, other) = _solved([bend, Box((left, .0063, .0012), (left + .003, .0063, .0046))])
    assert one.any() and other.any()
