"""Metal beside a microstrip line, off the strip, is judged by its gap to the strip."""
import warnings

import pytest

from rfx import Box, Simulation
from rfx.boundaries.spec import BoundarySpec
from rfx.geometry.csg import PolylineWire
from rfx.preflight.msl import msl_probe_clearance_for_port

H = 1.0e-3
W = 2.0e-3
DX = 0.25e-3
LENGTH, WIDTH = 60e-3, 30e-3
FEED = 6e-3
LINE = 10e-3


def _board(axis, neighbour=None, stub=None, *, ports=1, offset=24, spacing=4,
           centre=LINE, periodic=False):
    along = "xy".index(axis)

    def point(p, w, z):
        xyz = [w, w, z]
        xyz[along] = p
        return tuple(xyz)

    def strip(p0, p1, w0, w1):
        sim.add(Box(point(p0, w0, H), point(p1, w1, H)), material="pec")

    sim = Simulation(freq_max=10e9, domain=point(LENGTH, WIDTH, 6e-3), dx=DX, snap="declared",
                     boundary=BoundarySpec(x="cpml", y="periodic", z="cpml") if periodic else "cpml", cpml_layers=8)
    sim.add_material("board", eps_r=4.0)
    sim.add(Box((0., 0., 0.), point(LENGTH, WIDTH, H)), material="board")
    sim.add(Box((0., 0., 0.), point(LENGTH, WIDTH, 0.)), material="pec")
    centres = [centre]
    strip(FEED, LENGTH - FEED, centre - W / 2, centre + W / 2)
    if neighbour is not None:
        gap, start, end = neighbour
        low = LINE + W / 2 + gap
        strip(start, end, low, low + W)
        centres.append(low + W / 2)
    if stub is not None:
        strip(stub, stub + 1e-3, LINE - W / 2, LINE + W / 2 + 3e-3)
    for centre in centres[:ports]:
        for place, sign in ((FEED, "+"), (LENGTH - FEED, "-")):
            sim.add_msl_port(position=point(place, centre, 0.), width=W, height=H,
                             direction=sign + axis, eps_r_sub=4.0,
                             n_probe_offset=offset, n_probe_spacing=spacing, n_probes=3)
    return sim


def _records(sim):
    grid = sim._build_realized_grid()
    return [msl_probe_clearance_for_port(sim, port, grid) for port in sim._msl_ports]


@pytest.mark.parametrize("axis", ["x", "y"])
def test_a_second_line_on_its_own_ports_is_no_reflector(axis):
    sim = _board(axis, (6 * H, FEED, LENGTH - FEED), ports=2)
    records = _records(sim)
    assert len(records) == 4
    assert [(r.status, r.reflector) for r in records] == [("satisfied", None)] * 4
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        messages = [str(issue) for issue in sim.preflight(strict=False, check_ntff=False)]
    assert not [m for m in messages if "strong reflector candidate" in m]


@pytest.mark.parametrize("axis", ["x", "y"])
def test_a_second_line_does_not_hide_a_stub_on_the_measured_line(axis):
    deepest = FEED + (24 + 2 * 4) * DX
    stub = deepest + 2e-3
    forward, backward = _records(_board(axis, (6 * H, FEED, LENGTH - FEED), stub))
    assert forward.status == "insufficient"
    assert forward.deepest_gap_m == pytest.approx(2e-3, abs=1e-8)
    assert backward.status == "satisfied"
    assert backward.deepest_gap_m == pytest.approx(
        LENGTH - FEED - (24 + 2 * 4) * DX - (stub + 1e-3), abs=1e-8)


@pytest.mark.parametrize("axis", ["x", "y"])
def test_a_second_line_does_not_move_the_automatic_probes(axis):
    def ladder(neighbour):
        sim = _board(axis, neighbour, offset=None, spacing=None)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            entries = sim._resolve_msl_probe_entries(sim._build_realized_grid())
        return [(entry.n_probe_offset, entry.n_probe_spacing) for entry in entries]

    assert ladder((6 * H, FEED, LENGTH - FEED)) == ladder(None)


@pytest.mark.parametrize("gap_h, counts", [(1.75, True), (2.25, False)])
def test_a_line_that_starts_after_the_probes_counts_within_two_heights(gap_h, counts):
    start = FEED + (24 + 2 * 4) * DX + 2e-3
    forward, _ = _records(_board("x", (gap_h * H, start, LENGTH - FEED)))
    if counts:
        assert forward.status == "insufficient"
        assert forward.deepest_gap_m == pytest.approx(2e-3, abs=1e-8)
    else:
        assert (forward.status, forward.reflector) == ("satisfied", None)


@pytest.mark.parametrize("axis", ["x", "y"])
@pytest.mark.parametrize("start", [0., FEED], ids=["behind-the-feed", "at-the-feed"])
def test_automatic_probes_stay_near_the_feed_beside_a_coupled_line(axis, start):
    """A line one height beside the strip, from the feed on: the probes keep the first allowed plane and say so."""
    def ladder(neighbour):
        sim = _board(axis, neighbour, offset=None, spacing=None)
        return sim, sim._resolve_msl_probe_entries(sim._build_realized_grid())

    _, alone = ladder(None)
    with pytest.warns(UserWarning, match="probe"):
        sim, beside = ladder((H, start, LENGTH - FEED))
    assert beside[0].n_probe_offset * DX == pytest.approx(5 * H)
    assert [entry.n_probe_offset for entry in beside] == [entry.n_probe_offset for entry in alone]
    record = msl_probe_clearance_for_port(sim, beside[0], sim._build_realized_grid())
    assert record.status == "insufficient"


def test_a_bent_wire_that_comes_close_behind_the_probes_counts():
    deepest = FEED + (24 + 2 * 4) * DX
    edge = LINE + W / 2
    sim = _board("x")
    path = ((0., edge + 9 * H, H), (deepest + 2e-3, edge + 9 * H, H),
            (deepest + 2e-3, edge + .5 * H, H), (LENGTH - FEED, edge + .5 * H, H))
    sim.add(PolylineWire(points=path, radius=0.), material="pec")
    assert _records(sim)[0].status == "insufficient"


@pytest.mark.parametrize("gap_h, counts", [(1.5, True), (2.5, False)])
def test_the_gap_is_measured_across_a_periodic_seam(gap_h, counts):
    start = FEED + (24 + 2 * 4) * DX + 2e-3
    sim = _board("x", periodic=True, centre=2e-3)
    high = WIDTH - (gap_h * H - (2e-3 - W / 2))
    sim.add(Box((start, high - W, H), (LENGTH - FEED, high, H)), material="pec")
    record = _records(sim)[0]
    assert record.status == ("insufficient" if counts else "satisfied")
    assert (record.reflector is not None) == counts


@pytest.mark.parametrize("centre", [8.3e-3, 11.7e-3])
def test_a_line_at_exactly_two_heights_counts_on_both_sides(centre):
    start = FEED + (24 + 2 * 4) * DX + 2e-3
    near = W / 2 + 2 * H
    for low, high in ((centre + near, centre + near + W), (centre - near - W, centre - near)):
        sim = _board("x", centre=centre)
        sim.add(Box((start, low, H), (LENGTH - FEED, high, H)), material="pec")
        record = _records(sim)[0]
        assert record.status == "insufficient"
        assert record.deepest_gap_m == pytest.approx(2e-3, abs=1e-8)
