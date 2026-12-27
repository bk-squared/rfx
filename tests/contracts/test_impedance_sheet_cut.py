"""A cut in the drawing of an impedance sheet does not change what passes it."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx import Box, Simulation
from rfx.boundaries.spec import BoundarySpec
from rfx.model.conductors import realized_conductors

COPPER = 5.8e7


def _passed(spans, component, walls, sigma=(COPPER,)):
    sim = Simulation(domain=(.012,) * 3, dx=.001, freq_max=12e9, cpml_layers=8, snap="declared",
                     boundary=BoundarySpec(x=walls, y="pec", z="cpml"))
    for n, (lo, hi) in enumerate(spans):
        sim.add_thin_conductor(Box((lo * 1e-3, 0., .006), (hi * 1e-3, .012, .006)),
                               surface_impedance_f0=8e9, sigma_bulk=sigma[n % len(sigma)])
    for x in (.005, .006):
        sim.add_source((x, .006, .005), component, amplitude_kind="field",
                       waveform=lambda t: jnp.where(t < 1e-12, 1., 0.))
        sim.add_probe((x, .006, .007), component)
    return np.asarray(sim.run(n_steps=24, skip_preflight=True).time_series)


@pytest.mark.parametrize("walls", ["pec", "periodic"])
@pytest.mark.parametrize("component", ["ex", "ey"])
def test_a_cut_sheet_passes_what_the_whole_sheet_passes(component, walls):
    whole = _passed([(0, 12)], component, walls)
    assert np.all(whole[2] > 0)
    for spans in ([(0, 6), (6, 12)], [(6, 12), (0, 6)], [(0, 6.5), (6.5, 12)],
                  [(n, n + 1) for n in range(12)]):
        np.testing.assert_array_equal(_passed(spans, component, walls), whole)


@pytest.mark.parametrize("walls", ["pec", "periodic"])
@pytest.mark.parametrize("component", ["ex", "ey"])
def test_a_cut_at_any_place_passes_what_the_whole_sheet_passes(component, walls):
    whole = _passed([(0, 12)], component, walls)
    for spans in ([(0, 6.25), (6.25, 12)], [(0, 5.7), (5.7, 12)], [(0, 6), (6, 6.5), (6.5, 12)],
                  [(0, 4.7), (4.7, 5.2), (5.2, 12)]):
        np.testing.assert_allclose(_passed(spans, component, walls), whole, rtol=0, atol=2e-6*abs(whole).max())
        double = _passed([(0, 12), *spans], component, walls)
        np.testing.assert_allclose(double[2], whole[2]/2, rtol=2e-6)


@pytest.mark.parametrize("graded", [False, True])
def test_layers_of_tiles_load_every_edge_like_whole_layers(graded):
    h = 5e-4
    cells = np.array([1, 1, 1.2, 1.4, 1.2, 1, 1, .8, .8, .8, .8]) * h if graded else np.full(11, h)
    x, y = float(cells.sum()), 9*h

    def loads(tiles):
        sim = Simulation(domain=(x, y, 8*h), dx=h, freq_max=10e9, boundary="pec", snap="declared",
                         **({"dx_profile": cells} if graded else {}))
        for a, b, c, d in tiles:
            sim.add_thin_conductor(Box((a*x, c*y, 4*h), (b*x, d*y, 4*h)), sigma_bulk=4e4, thickness=1e-4,
                                   surface_impedance_f0=8e9)
        root = realized_conductors(sim, sim._build_realized_grid(), nonuniform=graded)
        film = root.sheet_context(root.pec_edges)
        return [np.where(on, load, 0.) for on, load in zip((film.mask_ex, film.mask_ey), film.sigma_sheet)]

    whole = loads([(0, 1, 0, 1)])
    first = [(0, .37, 0, 1), (.37, 1, 0, .43), (.37, 1, .43, 1)]
    second = [(0, .61, .28, 1), (.61, 1, 0, 1), (0, .61, 0, .28)]
    for tiles, layers in ((first, 1), (second, 1), (first + second, 2)):
        for load, one in zip(loads(tiles), whole):
            assert one.max() > 0.
            np.testing.assert_allclose(load, layers*one, rtol=2e-6, atol=1e-6*one.max())


def test_an_open_cut_keeps_the_free_edges_of_both_pieces():
    alone = [_passed([span], "ey", "pec") for span in ((0, 5.25), (6.75, 12))]
    both = _passed([(0, 5.25), (6.75, 12)], "ey", "pec")
    np.testing.assert_allclose(both[2], [alone[0][2, 0], alone[1][2, 1]], rtol=2e-6)


def test_a_real_second_layer_halves_the_field_and_each_side_keeps_its_own_metal():
    whole = _passed([(0, 12)], "ex", "pec")[2]
    np.testing.assert_allclose(_passed([(0, 12), (0, 6), (6, 12)], "ex", "pec")[2], whole / 2, rtol=2e-6)
    np.testing.assert_allclose(_passed([(0, 6), (6, 12)], "ex", "pec", (COPPER, COPPER / 4))[2],
                               whole * [1, 2], rtol=2e-6)


def _row_loads(spans, walls, axis=0):
    h = 1e-3

    def at(*point):
        return tuple(np.roll(np.array(point) * h, axis).tolist())

    faces = dict(zip("xyz", np.roll([walls, "pec", "pec"], axis).tolist()))
    sim = Simulation(domain=at(12, 8, 8), dx=h, freq_max=10e9, boundary=BoundarySpec(**faces), snap="declared")
    for lo, hi in spans:
        sim.add_thin_conductor(Box(at(lo, 0, 4), at(hi, 8, 4)), sigma_bulk=4e4, thickness=1e-4,
                               surface_impedance_f0=8e9)
    root = realized_conductors(sim, sim._build_realized_grid())
    film = root.sheet_context(root.pec_edges)
    line = tuple(np.roll(np.array([slice(12), 4, 4], dtype=object), axis))
    return np.stack([np.asarray(film.sigma_sheet[c])[line] for c in (axis, (axis + 1) % 3)])


@pytest.mark.parametrize("walls", ["pec", "periodic"])
@pytest.mark.parametrize("axis", [0, 1, 2])
def test_pieces_over_each_other_add_by_the_length_they_cover(axis, walls):
    one = _row_loads([(0, 12)], walls, axis).max()
    drawings = [[(0, 12), (2.2, 6.3)], [(0, 6.3), (2.2, 12)], [(2.2, 6.3), (6.3, 12), (0, 2.2), (2.2, 6.3)],
                [(0, 12), (2.2, 4.7), (4.7, 6.3)], [(0, 5), (5, 12), (2.2, 6.3)]]
    if walls == "periodic":
        drawings += [[(2.2, 14.2), (2.2, 6.3)], [(-9.8, -5.7), (-3.6, 8.4)]]
    tenths = np.ones(120)
    tenths[22:63] += 1
    along = tenths.reshape(12, 10).mean(1)
    across = np.roll(tenths, 5).reshape(12, 10).mean(1)
    for spans in drawings:
        for order in (spans, spans[::-1]):
            np.testing.assert_allclose(_row_loads(order, walls, axis) / one, [along, across], rtol=0, atol=1e-5)
    if walls == "periodic":
        both_ends = np.ones(12)
        both_ends[5] = .7
        np.testing.assert_allclose(_row_loads([(0, 12), (5.4, 17.1)], walls, axis)[0] / one, 1 + both_ends, atol=1e-5)


@pytest.mark.parametrize("copies", [1, 2])
@pytest.mark.parametrize("axis", [0, 1, 2])
def test_a_piece_over_a_whole_period_has_no_ends(axis, copies):
    whole = _row_loads([(0, 12)], "periodic", axis)
    assert whole.min() > 0.
    for span in ((2.25, 14.25), (-3.6, 8.4), (np.float32(2.7), np.float32(14.7)), (24.3, 36.3)):
        np.testing.assert_allclose(_row_loads([span] * copies, "periodic", axis), copies * whole, rtol=2e-6)


def test_the_density_of_an_overlapping_piece_has_one_derivative():
    def passed(sigma, spans):
        sim = Simulation(domain=(.012, .008, .008), dx=1e-3, freq_max=10e9, snap="declared",
                         boundary=BoundarySpec(x="periodic", y="pec", z="pec"))
        for lo, hi, density in spans(sigma):
            sim.add_thin_conductor(Box((lo * 1e-3, 0., .004), (hi * 1e-3, .008, .004)), sigma_bulk=4e4 * density,
                                   thickness=1e-4, surface_impedance_f0=8e9)
        sim.add_source((.002, .004, .003), "ex", amplitude_kind="field", waveform=lambda t: jnp.where(t == 0, 1., 0.))
        sim.add_probe((.002, .004, .005), "ex")
        return sim.forward(n_steps=4, skip_preflight=True).time_series[2, 0]

    def jvp(spans):
        return jax.jit(lambda s: jax.jvp(lambda x: passed(x, spans), (s,), (jnp.ones_like(s),)))(jnp.float32(1.))

    whole = jvp(lambda s: [(0, 12, 1.), (2.25, 6.25, s)])
    split = jvp(lambda s: [(0, 2.25, 1.), (2.25, 6.25, 1.), (6.25, 12, 1.), (2.25, 6.25, s)])
    assert abs(split[1]) > 0.
    np.testing.assert_allclose(whole, split, rtol=1e-5)


@pytest.mark.parametrize("periodic", [(False, False), (True, False), (True, True)])
def test_a_sheet_beside_others_loads_the_same_however_it_is_cut(periodic):
    """Three random sheets; one of them is cut in three pieces wider than a cell that meet at a corner."""
    h = 1e-3
    cells = np.array([1., .9, .8, 1.1, 1.2, 1., 1., 1.2, 1.1, .8, .9, 1.]) * h
    walls = BoundarySpec(*["periodic" if p else "pec" for p in periodic], "pec")

    def loads(sheets, graded):
        sim = Simulation(domain=(12*h, 12*h, 8*h), dx=h, freq_max=10e9, boundary=walls, snap="declared",
                         **({"dx_profile": cells} if graded else {}))
        for a, b, c, d in sheets:
            sim.add_thin_conductor(Box((a*h, c*h, 4*h), (b*h, d*h, 4*h)), sigma_bulk=4e4, thickness=1e-4,
                                   surface_impedance_f0=8e9)
        root = realized_conductors(sim, sim._build_realized_grid(), nonuniform=graded)
        film = root.sheet_context(root.pec_edges)
        return np.stack([np.where(on, load, 0.) for on, load in zip((film.mask_ex, film.mask_ey), film.sigma_sheet)])

    rng = np.random.default_rng(sum(periodic))
    for n in range(8):
        sheets = []
        for _ in range(3):
            a, c = rng.uniform(.3, 5.5, 2) + np.array(periodic) * rng.integers(-1, 2, 2) * 5
            sheets.append((a, a + rng.uniform(3.1, 6.2), c, c + rng.uniform(3.1, 6.2)))
        a, b, c, d = sheets[0]
        u, v = rng.uniform([a + 1.26, c + 1.26], [b - 1.26, d - 1.26])
        cut = [(a, u, c, d), (u, b, c, v), (u, b, v, d)]
        whole = loads(sheets, graded=n % 2 and not periodic[0])
        assert whole.any(axis=(1, 2, 3)).all()
        np.testing.assert_allclose(loads(cut + sheets[1:], graded=n % 2 and not periodic[0]), whole,
                                   rtol=0, atol=2e-6*whole.max())


def test_a_sheet_in_another_plane_adds_nothing_on_a_traced_mesh():
    cells = np.array([1, 1, .9, 1.1, 1.2, .8, 1, 1, 1, 1, 1, 1]) * 1e-3

    def loads(widths):
        nominal = {} if isinstance(widths, np.ndarray) else {"nominal_profiles": {"x": cells}}
        sim = Simulation(domain=(.012,) * 3, dx=1e-3, freq_max=10e9, snap="declared", boundary="pec",
                         dx_profile=widths, dt=1.5e-12, dt_min_cell=7e-4, **nominal)
        for z, sigma in ((.004, 4e4), (.008, 9e4)):
            sim.add_thin_conductor(Box((.002, .002, z), (.010, .010, z)), sigma_bulk=sigma, thickness=1e-4,
                                   surface_impedance_f0=8e9)
        root = realized_conductors(sim, sim._build_realized_grid(), nonuniform=True)
        return root.sheet_context(root.pec_edges).sigma_sheet[0][6, 6]

    plain = np.asarray(loads(cells))
    np.testing.assert_array_equal(np.flatnonzero(plain), [4, 8])
    np.testing.assert_allclose(jax.jit(loads)(jnp.asarray(cells)), plain, rtol=2e-6)
