"""A contact at one periodic image cannot license a different crossing."""
import jax.numpy as jnp
import numpy as np
import pytest

from rfx import Box, Simulation
from rfx.boundaries.spec import BoundarySpec
from rfx.model.conductors import realized_conductors


def _screen(parts, kind, *, n=17, h=.0005, axis=0, graded=False, strict=False, air=False):
    normal, across = (axis+2) % 3, (axis+1) % 3

    def xyz(x, y, z):
        p = [0.] * 3
        p[axis], p[across], p[normal] = x*h, y*h, z*h
        return tuple(p)

    walls = ["periodic"] * 3
    walls[normal] = "cpml" if air else "pec"
    options = {"d" + "xyz"[normal] + "_profile": np.full(20, h)} if graded else {}
    sim = Simulation(domain=xyz(n, 4, 20), dx=h, freq_max=10e9, cpml_layers=10,
                     boundary=BoundarySpec(x=walls[0], y=walls[1], z=walls[2]),
                     snap="strict" if strict else "declared", **options)
    for lo, hi in parts:
        box = Box(xyz(lo, 0, 10), xyz(hi, 4, 10))
        if kind == "box":
            sim.add(box, material="pec")
        elif kind == "thin":
            sim.add_thin_conductor(box)
        elif kind == "f0":
            sim.add_thin_conductor(box, sigma_bulk=4e4, thickness=1e-4, surface_impedance_f0=8e9)
        else:
            sim.add_thin_conductor(box, sigma_bulk=1e4, thickness=1e-5)
    return sim, xyz


def _layers(parts, n):
    """Layers on each edge: one, and more where pieces overlap by a part of the edge."""
    edge = np.arange(n)
    covered = sum(np.clip(np.minimum(hi+k*n, edge+1) - np.maximum(lo+k*n, edge), 0, None)
                  for lo, hi in parts for k in (-1, 0, 1))
    return np.maximum(covered, 1.)


def _row(parts, kind, *, n=17, axis=0, graded=False, h=.0005):
    sim, _ = _screen(parts, kind, n=n, h=h, axis=axis, graded=graded)
    grid = sim._build_realized_grid()
    assert grid.shape[axis] == n
    root = realized_conductors(sim, grid, nonuniform=graded)
    pick = [slice(None)] * 3
    pick[(axis+2) % 3] = 10
    pick[(axis+1) % 3] = 2
    pick = tuple(pick)
    if kind == "dc":
        density = np.asarray(root.materials.sigma_film[axis])[pick]
        return density > 0
    if kind == "f0":
        ctx = root.sheet_context(root.pec_edges)
        on = np.asarray(getattr(ctx, "mask_e"+"xyz"[axis]))[pick]
        active = np.where(on, np.asarray(ctx.sigma_sheet[axis])[pick], 0.)
        np.testing.assert_allclose(active[on], (_layers(parts, n)*np.sqrt(4e4 / (np.pi*8e9*4e-7*np.pi))/h)[on],
                                   rtol=3e-6, atol=0.)
        return on
    return np.asarray(root.pec_edges[axis])[pick]


@pytest.mark.parametrize("axis", range(3))
@pytest.mark.parametrize("kind", ["box", "thin", "f0"])
def test_contact_has_a_location(axis, kind):
    for parts, slot in (
        ([(0, 5), (6, 17)], 5),
        ([(0, 5), (6, 11), (11, 17)], 5),
        ([(0, 5.125), (5.875, 17)], 5),
        ([(0, 5.5), (5.5, 16)], 16),
        ([(.5, 5), (6, 17.5)], 5),
        ([(.5, 5), (5, 17.25)], 0),
        ([(0, 5.5), (5.5, 17)], None),
        ([(0, 5.6), (5.4, 17)], None),
    ):
        expected = np.arange(17) != (-1 if slot is None else slot)
        for order in (parts, parts[::-1]):
            np.testing.assert_array_equal(_row(order, kind, axis=axis), expected)


@pytest.mark.parametrize("kind", ["box", "thin", "f0"])
@pytest.mark.parametrize("gap, closed", [(0., True), (2e-6, True), (4e-5, False)])
def test_a_slot_is_open_whether_one_box_or_two_draw_the_screen(kind, gap, closed):
    """Slots of 0, 1 and 20 nm inside the edge at 5 on a period of 17 cells of 0.5 mm: one bound of 2 nm decides."""
    lo, hi = 5.5 + gap/2, 22.5 - gap/2
    for parts in ([(lo, hi)], [(lo, 17), (0, hi - 17)], [(lo, 14), (14, hi)]):
        np.testing.assert_array_equal(_row(parts, kind), closed | (np.arange(17) != 5))


def test_a_single_precision_end_closes_the_slot_that_the_same_number_closes():
    """The stored ends leave 5.9 nm open on a period of 17.75 mm, more than the 4.2 nm that count as closed."""
    lo, hi = np.float32(.015125004), np.float32(.032874998)

    def row(parts):
        sim = Simulation(domain=(.01775, .002, .010), dx=.00025, freq_max=10e9, cpml_layers=8, snap="declared",
                         boundary=BoundarySpec(x="periodic", y="periodic", z="cpml"))
        for a, b in parts:
            sim.add(Box((a, 0., .005), (b, .002, .005)), material="pec")
        grid = sim._build_realized_grid()
        return np.asarray(realized_conductors(sim, grid, nonuniform=False).pec_edges[0])[:, 0, grid.pad_z_lo + 20]

    for parts in ([(lo, hi)], [(float(lo), float(hi))], [(lo, .01775), (0., float(hi) - .01775)]):
        np.testing.assert_array_equal(row(parts), np.arange(71) != 60)


@pytest.mark.parametrize("kind", ["dc", "f0"])
def test_a_film_all_the_way_round_holds_an_overlay_wherever_it_starts(kind):
    """The load along y of an overlay from 4.4 to 8 mm, on a base film that covers the period of 12 mm."""
    def load(start):
        sim = Simulation(domain=(.012, .012, .008), dx=.001, freq_max=10e9, snap="declared",
                         boundary=BoundarySpec(x="periodic", y="periodic", z="pec"))
        for lo, hi in ((start, start + .012), (.0044, .008)):
            sim.add_thin_conductor(Box((lo, 0., .004), (hi, .012, .004)), sigma_bulk=4e4, thickness=1e-5,
                                   **({"surface_impedance_f0": 8e9} if kind == "f0" else {}))
        root = realized_conductors(sim, sim._build_realized_grid(), nonuniform=False)
        sheet = root.materials.sigma_film if kind == "dc" else root.sheet_context(root.pec_edges).sigma_sheet
        return np.asarray(sheet[1])[:, 6, 4]

    whole = load(0.)
    np.testing.assert_allclose(whole[4:6]/whole[1], [1.5, 2.] if kind == "dc" else [1.1, 2.], rtol=1e-6)
    for start in (.00425, .0045, .0079):
        np.testing.assert_allclose(load(start), whole, rtol=1e-6)


@pytest.mark.parametrize("kind", ["box", "thin", "f0"])
def test_a_remote_contact_cannot_fill_a_gap_when_the_seam_moves(kind):
    reference = _row([(0, 5), (6, 17)], kind)
    for shift in (1, 7, 10, 11, 12):
        slot = (5 + shift) % 17
        cut = (slot + 6) % 17
        splits = sorted({0, slot, slot+1, cut, 17})
        parts = [(a, b) for a, b in zip(splits, splits[1:]) if a != slot]
        np.testing.assert_array_equal(_row(parts, kind), np.roll(reference, shift))
    np.testing.assert_array_equal(_row([(6, 22)], kind), reference)


@pytest.mark.parametrize("n", [321, 361, 401])
def test_slot_smaller_than_a_cell_away_from_the_seam(n):
    h = .0321/n
    lo, hi = .5*n - .000035/h, .5*n + .000035/h
    expected = np.arange(n) != n//2
    for parts in ([(0, lo), (hi, n)], [(hi, n), (0, lo)]):
        np.testing.assert_array_equal(_row(parts, "thin", n=n, h=h), expected)


def test_two_different_contacts_neither_reject_nor_duplicate_a_real_joint():
    for kind in ("thin", "box", "f0"):
        parts = [(.5, 5.5), (5.5, 17.5)]
        assert _row(parts, kind).all()
        assert _row(parts[::-1], kind).all()


@pytest.mark.parametrize("graded", [False, True])
def test_dc_keeps_only_the_contact_and_drops_the_less_covered_row(graded):
    for parts, missing in (
        ([(0, 4.9), (5.2, 17)], 5),
        ([(0, 4.8), (5.1, 17)], 4),
        ([(0, 4.9), (5.2, 11), (11, 17)], 5),
        ([(.2, 5), (5, 16.9)], 0),
        ([(0, 5), (5, 17)], -1),
        ([(0, 5.1), (5., 17)], -1),
    ):
        for order in (parts, parts[::-1]):
            np.testing.assert_array_equal(_row(order, "dc", graded=graded), np.arange(17) != missing)
    tie = [(0, 4.85), (5.15, 17)]
    for parts, later in ((tie, 5), (tie[::-1], 4)):
        np.testing.assert_array_equal(_row(parts, "dc", graded=graded), np.arange(17) != later)


def _trace(parts, kind, *, slot=80, strict=False, graded=False):
    sim, xyz = _screen(parts, kind, n=241, h=.000125, air=True, strict=strict, graded=graded)
    sim.add_source(xyz(slot, 2, 9), "ex", amplitude_kind="field",
                   waveform=lambda t: jnp.where(t == 0., 1., 0.))
    for z in (9, 11):
        sim.add_probe(xyz(slot, 2, z), "ex")
    r = sim.run(n_steps=12, compute_s_params=False, skip_preflight=not strict)
    a = np.asarray(r.time_series)
    assert a.shape == (12, 2) and np.isfinite(a).all()
    assert a[0, 0] == 1. and np.count_nonzero(a[:2, 1]) == 0
    b = sim.forward(n_steps=12, skip_preflight=not strict)
    np.testing.assert_array_equal(a, b.time_series)
    return a


@pytest.mark.parametrize("kind", ["box", "thin"])
def test_air_transfer_survives_subdivision_and_translation(kind):
    a = _trace([(0, 80), (81, 241)], kind, strict=kind == "thin")
    assert a[2, 1] == pytest.approx((.99/np.sqrt(3))**4, rel=3e-6, abs=0.)
    np.testing.assert_array_equal(a, _trace([(0, 80), (81, 161), (161, 241)], kind))
    np.testing.assert_array_equal(a, _trace([(0, 80), (80, 240)], kind, slot=240))
    closed = _trace([(0, 80.5), (80.5, 241)], kind)
    assert np.count_nonzero(closed[:, 1]) == 0


@pytest.mark.parametrize("kind", ["f0", "dc"])
def test_resistive_laws_leave_the_air_path_free(kind):
    lo, hi = (80, 81) if kind == "f0" else (79.9, 80.2)
    a = _trace([(0, lo), (hi, 241)], kind)
    assert a[2, 1] == pytest.approx((.99/np.sqrt(3))**4, rel=3e-6, abs=0.)
    b = _trace([(0, lo), (hi, 161), (161, 241)], kind)
    np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("kind", ["box", "thin"])
def test_a_strip_that_starts_beside_a_node_by_rounding_still_touches(kind):
    for d in (5e-6, -5e-6, 1e-7):
        parts = [(0, 5+d), (5+d, 5.5), (5.5, 17)]
        for order in (parts, parts[::-1]):
            assert _row(order, kind).all()


@pytest.mark.parametrize("kind", ["box", "thin", "f0", "dc"])
def test_whole_periods_move_nothing(kind):
    lo, hi = (4.8, 5.1) if kind == "dc" else (5, 6)
    expected = np.arange(17) != (4 if kind == "dc" else 5)
    for first, second in ((0, 0), (34, 34), (-34, -34), (17, -34), (0, 34)):
        parts = [(first, lo+first), (hi+second, 17+second)]
        np.testing.assert_array_equal(_row(parts, kind), expected)


def _film(parts, walls=False):
    sim, _ = _screen(parts, "dc")
    if walls:
        sim = Simulation(domain=(17*.0005, 4*.0005, 20*.0005), dx=.0005, freq_max=10e9, snap="declared",
                         boundary=BoundarySpec(x="pec", y="periodic", z="pec"))
        for lo, hi in parts:
            sim.add_thin_conductor(Box((lo*.0005, 0, .005), (hi*.0005, .002, .005)), sigma_bulk=1e4, thickness=1e-5)
    grid = sim._build_realized_grid()
    density = realized_conductors(sim, grid, nonuniform=False).materials.sigma_film[0]
    return np.asarray(density)[:17, 2, 10]


def test_films_narrower_than_a_cell_hold_one_film_per_row():
    whole = _film([(0, 17)])
    assert whole.min() > 0.
    narrow = [(0, 4.9), (4.9, 5.2), (5.2, 17)]
    for parts in (narrow, narrow[::-1], [(-6, 1.3), (1.3, 1.7), (1.7, 11)]):
        np.testing.assert_array_equal(_film(parts), whole)
    np.testing.assert_array_equal(_film(narrow, walls=True), _film([(0, 17)], walls=True))
    np.testing.assert_array_equal(_film(narrow + [(5.05, 5.4)]), whole * np.where(np.arange(17) == 5, 2, 1))
    for parts in ([(5.05, 5.4), (5.6, 5.95)], [(3.2, 8.72), (9.1334, 10.2)], [(8, 11), (2.66, 8), (11.4731, 14.26)]):
        single = _film(parts)
        assert single.max() == whole.max()
        np.testing.assert_array_equal(single, _film(parts, walls=True))
        for shift in (17, -34):
            np.testing.assert_array_equal(single, _film([(a+shift, b+shift) for a, b in parts]))
