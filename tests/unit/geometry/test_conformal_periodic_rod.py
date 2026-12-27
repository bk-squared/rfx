"""An axially periodic PEC cylinder has no buried end faces."""

import numpy as np
import pytest

from rfx import Cylinder, GaussianPulse, Simulation
from rfx.boundaries.spec import Boundary, BoundarySpec
from rfx.geometry.cell_table import build_cell_table


PITCH = 0.0005
PERIOD = 0.004
FULL = ((PERIOD, 0.002), (0.0041, 0.002), (0.0041, 0.003))
SHORT = (0.0035, 0.002)


def _scene(axis, height, center, forward=False):
    a = 'xyz'.index(axis)
    u, v = (a + 1) % 3, (a + 2) % 3

    def point(p, q, t):
        xyz = [0.] * 3
        xyz[u], xyz[v], xyz[a] = p, q, t
        return tuple(xyz)

    walls = ['pec'] * 3
    walls[a] = 'periodic'
    if forward:
        walls[u] = Boundary('pec', 'pec', conformal=True)
    sim = Simulation(domain=point(0.008, 0.008, PERIOD), dx=PITCH, freq_max=20e9,
                     boundary=BoundarySpec(**dict(zip('xyz', walls))), snap='declared')
    body = Cylinder(point(0.004, 0.004, center), 0.002, height, axis)
    sim.add(body, material='pec')
    return sim, body, point, 'e' + 'xyz'[u]


@pytest.mark.parametrize('axis', 'xyz')
@pytest.mark.parametrize('trailing', (False, True))
def test_extrusion_and_real_gap_on_the_full_cell_lattice(axis, trailing):
    a = 'xyz'.index(axis)
    u = (a + 1) % 3
    inside = 3. - np.hypot(2.25, 1.5)
    outside = np.hypot(3., 1.5) - 3.
    expected = outside / (outside + inside)
    for height, center in FULL:
        sim, rod, point, _ = _scene(axis, height, center)
        table = build_cell_table(sim._build_grid(), (rod,), include_trailing_node=trailing)
        np.testing.assert_allclose(table.lengths[u][point(12, 11, slice(None))],
                                   expected, atol=1e-12, rtol=0)
        for raw in (*table.lengths, *table.areas):
            np.testing.assert_array_equal(np.diff(raw, axis=a), 0.)

    sim, rod, point, _ = _scene(axis, *SHORT)
    table = build_cell_table(sim._build_grid(), (rod,), include_trailing_node=trailing)
    np.testing.assert_allclose(table.lengths[a][point(9, 9, 1)], 0.5, atol=1e-12, rtol=0)
    np.testing.assert_allclose(table.lengths[a][point(9, 9, 8)], 0.5, atol=1e-12, rtol=0)

    sim, rod, point, _ = _scene(axis, PERIOD - 2e-8, 0.002)
    table = build_cell_table(sim._build_grid(), (rod,), include_trailing_node=trailing)
    assert table.lengths[u][point(12, 11, 1)] == 1.
    assert 0. < table.lengths[u][point(12, 11, 2)] < 1.


def test_transverse_periodicity_still_selects_the_nearest_rod():
    sim = Simulation(domain=(0.008, 0.008, PERIOD), dx=PITCH, freq_max=20e9,
                     boundary=BoundarySpec(x='periodic', y='pec', z='periodic'))
    rod = Cylinder((0.0075, 0.004, 0.002), 0.002, PERIOD, 'z')
    sim.add(rod, material='pec')
    table = build_cell_table(sim._build_grid(), (rod,))
    inside = 3. - np.hypot(2.25, 1.5)
    outside = np.hypot(3., 1.5) - 3.
    np.testing.assert_allclose(table.lengths[0][3, 11, :], outside / (outside + inside),
                               atol=1e-12, rtol=0)


def _trace(axis, height, center, forward):
    sim, _, point, drive = _scene(axis, height, center, forward)
    for k in range(8):
        t = k * PITCH
        sim.add_source(point(0.004, 0.001, t), drive, amplitude_kind='current',
                       waveform=GaussianPulse(f0=10e9, bandwidth=.9, amplitude=7.5e-7))
        for component in (drive, 'e' + axis):
            sim.add_probe(point(0.004, 0.007, t), component)
    result = sim.forward(n_steps=450) if forward else sim.run(n_steps=450, conformal_pec=True)
    fields = np.asarray(result.time_series)
    assert fields.shape == (450, 16)
    assert np.isfinite(fields).all() and np.max(np.abs(fields[:, ::2])) > 0.
    return fields


@pytest.mark.parametrize('axis', 'xyz')
def test_polarization_and_cap_response_in_both_entries(axis):
    reference = None
    for height, center in FULL:
        run = _trace(axis, height, center, False)
        forward = _trace(axis, height, center, True)
        assert run.dtype == forward.dtype and run.tobytes() == forward.tobytes()
        np.testing.assert_array_equal(run[:, 1::2], 0.)
        np.testing.assert_array_equal(np.diff(run[:, ::2], axis=1), 0.)
        if reference is not None:
            np.testing.assert_array_equal(run, reference)
        reference = run
    short = _trace(axis, *SHORT, False)
    other = _trace(axis, *SHORT, True)
    assert short.dtype == other.dtype and short.tobytes() == other.tobytes()
    assert not np.array_equal(short[:, ::2], reference[:, ::2])


def _pieces(axis, *spans, kind=float):
    _, _, point, _ = _scene(axis, PERIOD, PERIOD / 2)
    return [Cylinder(tuple(kind(v) for v in point(0.004, 0.004, (lo + hi) / 2)), 0.002, kind(hi - lo), axis)
            for lo, hi in spans]


@pytest.mark.parametrize('axis', 'xyz')
def test_single_precision_coordinates_draw_the_same_rod(axis):
    for center in (0.002, 0.003):
        sim, rod, point, _ = _scene(axis, PERIOD, center)
        grid = sim._build_grid()
        whole = build_cell_table(grid, (rod,))
        for kind in (np.float32, np.float64):
            for height in (PERIOD, kind(PERIOD)):
                single = Cylinder(tuple(kind(v) for v in rod.center), 0.002, height, axis)
                table = build_cell_table(grid, (single,))
                for raw, drawn in zip((*table.lengths, *table.areas), (*whole.lengths, *whole.areas)):
                    np.testing.assert_allclose(raw, drawn, atol=5e-6, rtol=0)
                    np.testing.assert_array_equal(np.diff(raw, axis='xyz'.index(axis)), 0.)


@pytest.mark.parametrize('axis', 'xyz')
@pytest.mark.parametrize('walls', (False, True))
def test_touching_pieces_are_one_rod(axis, walls):
    sim, rod, point, _ = _scene(axis, PERIOD, PERIOD / 2)
    if walls:
        sim = Simulation(domain=(0.008,) * 3, dx=PITCH, freq_max=20e9, boundary='pec')
        rod = Cylinder((0.004,) * 3, 0.002, 0.0028, axis)
        layouts = [((0.0026, 0.004), (0.004, 0.0054)), ((0.0045, 0.0054), (0.0026, 0.005))]
        gap = ((0.0026, 0.0035), (0.0045, 0.0054))
    else:
        layouts = [((0., 0.002), (0.002, 0.004)), ((0.001, 0.003), (0.003, 0.005)),
                   ((0.0005, 0.0025), (-0.0015, 0.0005)), ((0.0045, 0.0065), (-0.0015, 0.0005)),
                   ((0., 0.001), (0.002, 0.004), (0.001, 0.0025))]
        gap = ((0., 0.0015), (0.0025, 0.004))
    grid = sim._build_grid()
    whole = build_cell_table(grid, (rod,))
    for spans in layouts:
        parts = _pieces(axis, *spans)
        table = build_cell_table(grid, parts)
        for raw, drawn in zip((*table.lengths, *table.areas), (*whole.lengths, *whole.areas)):
            np.testing.assert_allclose(raw, drawn, atol=1e-9, rtol=0)
        assert set(np.unique(table.owners)) == set(range(len(parts)))
    table = build_cell_table(grid, _pieces(axis, *gap))
    middle = tuple(8 if a == axis else 9 for a in 'xyz') if walls else point(9, 9, 5)
    assert table.lengths['xyz'.index(axis)][middle] == 1.


@pytest.mark.parametrize('forward', (False, True))
def test_two_halves_carry_no_axial_field(forward):
    sim, _, point, drive = _scene('z', PERIOD, PERIOD / 2, forward)
    sim._geometry.clear()
    for part in _pieces('z', (0., 0.002), (0.002, 0.004), kind=np.float32):
        sim.add(part, material='pec')
    for k in range(8):
        sim.add_source(point(0.004, 0.001, k * PITCH), drive, amplitude_kind='current',
                       waveform=GaussianPulse(f0=10e9, bandwidth=.9, amplitude=7.5e-7))
        for component in (drive, 'ez'):
            sim.add_probe(point(0.004, 0.007, k * PITCH), component)
    result = sim.forward(n_steps=300) if forward else sim.run(n_steps=300, conformal_pec=True)
    fields = np.asarray(result.time_series)
    assert np.max(np.abs(fields[:, ::2])) > 0.
    np.testing.assert_array_equal(fields[:, 1::2], 0.)


@pytest.mark.parametrize('walls', (False, True))
@pytest.mark.parametrize('kind', (np.float32, np.float64))
def test_a_gap_below_the_rounding_of_a_coordinate_closes_for_every_drawing(kind, walls):
    length = 0.024
    sim = Simulation(domain=(0.008, 0.008, length), dx=PITCH, freq_max=20e9, snap='declared',
                     boundary=BoundarySpec(x='pec', y='pec', z='pec' if walls else 'periodic'))
    grid = sim._build_grid()

    def rods(*spans):
        return [Cylinder((kind(.004), kind(.004), kind((lo + hi) / 2)), kind(.002), kind(hi - lo), 'z')
                for lo, hi in spans]

    whole = build_cell_table(grid, [Cylinder((.004, .004, length / 2), .002, length, 'z')])
    for gap in (0., 1e-10):
        for spans in ([(gap, length - gap)], [(gap, .0045), (.0045 + gap, length)],
                      [(0., length / 2), (length / 2 + gap, length)]):
            table = build_cell_table(grid, rods(*spans))
            for raw, drawn in zip((*table.lengths, *table.areas), (*whole.lengths, *whole.areas)):
                np.testing.assert_allclose(raw, drawn, atol=5e-6, rtol=0)
    open_gap = build_cell_table(grid, rods((0., .0115), (.0125, length)))
    assert open_gap.lengths[2][9, 9, 24] > 0.


@pytest.mark.parametrize('axis', 'xyz')
@pytest.mark.parametrize('low, high, fewest, others', [
    (.004 - 15e-9, .004 + 15e-9, ((-.002, None), (None, .012)),
     [((-.002, 0.), (0., None), (None, .012)), ((-.002, None), (None, .007), (.007, .012), (.001, .003))]),
    (.016 - 22.5e-9, .016 + 22.5e-9, ((None, None),),
     [((None, .033), (.033, None)), ((None, None), (.040, .041)), ((None, .020), (.020, .030), (.030, None))])])
def test_a_drawn_gap_stays_open_whichever_pieces_draw_the_metal(axis, low, high, fewest, others):
    """Gaps of 30 and 45 nm on a periodic axis of 32 mm, ``None`` for the two faces of the gap."""
    _, _, point, _ = _scene(axis, PERIOD, PERIOD / 2)
    sim = Simulation(domain=point(.008, .008, .032), dx=PITCH, freq_max=20e9, snap='declared',
                     boundary=BoundarySpec(**{b: 'pec' if b != axis else 'periodic' for b in 'xyz'}))
    grid, a = sim._build_grid(), 'xyz'.index(axis)

    def table(spans):
        return build_cell_table(grid, _pieces(axis, *(
            (high if lo is None else lo, (low + .032 * (lo is None or lo > low) if hi is None else hi))
            for lo, hi in spans)))

    first = table(fewest)
    row = round(low / PITCH) + 1
    assert first.lengths[(a + 1) % 3][tuple(np.roll((12, 11, row), a - 2))] == 1.
    assert first.lengths[(a + 1) % 3][tuple(np.roll((12, 11, row + 4), a - 2))] < 1.
    for spans in others:
        drawn = table(spans)
        for raw, whole in zip((*drawn.lengths, *drawn.areas), (*first.lengths, *first.areas)):
            np.testing.assert_allclose(raw, whole, atol=1e-9, rtol=0)


@pytest.mark.parametrize('periodic', [False, True])
def test_pieces_that_touch_join_whatever_else_is_drawn(periodic):
    """A cylinder inside a rod, 1.7 nm thinner, or a separate one keeps the rod's two pieces joined in any order."""
    sim = Simulation(domain=(.008, .008, .016), dx=PITCH, freq_max=20e9, snap='declared',
                     boundary=BoundarySpec(x='pec', y='pec', z='periodic' if periodic else 'pec'))
    grid = sim._build_grid()
    rod = [Cylinder((.004, .004, .006), .00195, .004, 'z'), Cylinder((.004, .004, .010), .00195 + .3e-9, .004, 'z')]
    inside = Cylinder((.004, .004, .006), .00195 - 1.8e-9, .002, 'z')
    apart = Cylinder((.004, .004, .0145), .00195 - 1.8e-9, .001, 'z')
    whole = build_cell_table(grid, [Cylinder((.004, .004, .008), .00195, .008, 'z')])
    for extra in ([inside], [apart], [inside, apart]):
        for shapes in (extra + rod, rod + extra, [rod[1], *extra, rod[0]]):
            table = build_cell_table(grid, shapes)
            for raw, drawn in zip(table.lengths, whole.lengths):
                np.testing.assert_allclose(raw[:, :, 6:26], drawn[:, :, 6:26], atol=5e-6, rtol=0)


def test_a_rod_drawn_45_nm_short_of_a_wall_does_not_reach_it():
    sim = Simulation(domain=(.008, .008, .032), dx=PITCH, freq_max=20e9, snap='declared', boundary='pec')
    for spans in (((45e-9, .032),), ((45e-9, .004), (.004, .032))):
        table = build_cell_table(sim._build_grid(), _pieces('z', *spans))
        assert table.lengths[0][12, 11, 1] == 1. and table.lengths[0][12, 11, 5] < 1.
