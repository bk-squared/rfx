"""Dielectric smoothing reads the volume an edge stands for, not the way the body was drawn."""
import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx import Box, Cylinder, Simulation
from rfx.geometry.node_tensor import compute_node_tensor_eps
from rfx.geometry.rasterize_grid import coords_from_uniform_grid
from rfx.geometry.smoothing import compute_smoothed_eps, compute_smoothed_eps_nonuniform
from rfx.grid import Grid
from rfx.model.graded_grid import make_nonuniform_grid

H = 2.**-10
LOW, HIGH = (2.3, 3.25, 2.), (7.75, 6.4, 7.3)
CENTRE, RADIUS = (5.12, 4.9, 5.05), 2.31
BASE = 2.
SMOOTHERS = pytest.mark.parametrize("full", [False, True], ids=["diagonal", "full_tensor"])


def uniform(cells=10, **kwargs):
    return Grid(1e9, (cells*H,)*3, dx=H, cpml_layers=0, **kwargs)


def smoothed(grid, shapes, full, background=BASE):
    if full:
        return compute_node_tensor_eps(grid, shapes, background_eps=background).diagonal
    graded = hasattr(grid, "dz")
    solve = compute_smoothed_eps_nonuniform if graded else compute_smoothed_eps
    return solve(grid, shapes, background_eps=background, dtype=np.float32)


def assert_same(actual, expected, ulp=9):
    for a, b in zip(actual, expected):
        b = np.asarray(b)
        np.testing.assert_allclose(np.asarray(a), b, rtol=0, atol=ulp*np.spacing(np.abs(b).max()))


def moved(values, axis, value):
    return tuple(value if a == axis else v for a, v in enumerate(values))


def scaled(values):
    return tuple(v*H for v in values)


def box(axis=0, low=None, high=None, start=LOW, stop=HIGH):
    low = start[axis] if low is None else low
    high = stop[axis] if high is None else high
    return Box(scaled(moved(start, axis, low)), scaled(moved(stop, axis, high)))


def rod(axis, low, high):
    return Cylinder(scaled(moved(CENTRE, axis, (low+high)/2)), RADIUS*H, (high-low)*H, axis="xyz"[axis])


def body(kind, axis, *cuts):
    if kind == "box":
        ends = [LOW[axis], *cuts, HIGH[axis]]
        return [box(axis, a, b) for a, b in zip(ends, ends[1:])]
    ends = [2.2, *cuts, 7.6]
    return [rod(axis, a, b) for a, b in zip(ends, ends[1:])]


CUTS = [("box", 0, (5.1,)), ("box", 1, (4.7,)), ("box", 2, (5.,)), ("box", 0, (5.5,)),
        ("box", 2, (4.6, 4.9, 6.1)), ("rod", 2, (5.3,)), ("rod", 0, (5.5,)), ("rod", 1, (4., 5.2))]
CUT_IDS = [f"{kind}-{'xyz'[axis]}-{'-'.join(map(str, cuts))}" for kind, axis, cuts in CUTS]


@pytest.mark.parametrize("kind,axis,cuts,full", [
    *((*cut, False) for cut in CUTS), ("rod", 2, (5.3,), True), ("rod", 1, (4., 5.2), True)],
    ids=[*CUT_IDS, "full_tensor-rod-z", "full_tensor-rod-y"])
def test_body_in_pieces_is_the_body_in_one(kind, axis, cuts, full):
    grid = uniform()
    whole = smoothed(grid, [(s, 7.) for s in body(kind, axis)], full)
    pieces = [(s, 7.) for s in body(kind, axis, *cuts)]
    for drawing in (pieces, pieces[::-1]):
        assert_same(smoothed(grid, drawing, full), whole)


@pytest.mark.parametrize("kind,axis,cuts", CUTS, ids=CUT_IDS)
def test_two_media_that_are_nearly_one_read_as_one(kind, axis, cuts):
    """The two sides of a cut have one side face. A last-digit difference of permittivity must not bring in vacuum."""
    grid = uniform()
    whole = smoothed(grid, [(s, 7.) for s in body(kind, axis)], False)
    pieces = [(s, 7. if n % 2 else math.nextafter(7., 8.)) for n, s in enumerate(body(kind, axis, *cuts))]
    for drawing in (pieces, pieces[::-1]):
        assert_same(smoothed(grid, drawing, False), whole)


def test_corner_body_does_not_depend_on_how_it_is_cut():
    grid = uniform()
    across = [box(0, 2.3, 7.75, stop=(7.75, 6.4, 4.6)), box(0, 2.3, 4.7, start=(2.3, 3.25, 4.6))]
    upright = [box(0, 2.3, 4.7), box(0, 4.7, 7.75, stop=(7.75, 6.4, 4.6))]
    overlapped = [box(0, 2.3, 4.7), box(0, 2.3, 7.75, stop=(7.75, 6.4, 4.6))]
    expected = smoothed(grid, [(s, 7.) for s in overlapped], False)
    for drawing in (across, across[::-1], upright, upright[::-1], overlapped[::-1]):
        assert_same(smoothed(grid, [(s, 7.) for s in drawing], False), expected)


@pytest.mark.parametrize("cut", [0., .4, 5.3])
def test_cut_moved_around_a_period(cut):
    """A slab that fills a periodic axis has no face on it, wherever its two pieces meet."""
    grid = uniform(periodic_axes="x")
    low, high = (-1., 3.25, 2.), (11., 6.4, 7.3)
    whole = smoothed(grid, [(Box(scaled(low), scaled(high)), 7.)], False)
    pieces = [(box(0, cut, 5.9, start=low, stop=high), 7.), (box(0, 5.9, cut+10, start=low, stop=high), 7.)]
    assert_same(smoothed(grid, pieces, False), whole)


@pytest.mark.parametrize("kind,axis,full", [("box", 0, False), ("rod", 2, False), ("rod", 0, True)])
def test_traced_cut_is_no_face(kind, axis, full):
    grid = uniform()
    whole = smoothed(grid, [(s, 7.) for s in body(kind, axis)], full)

    @jax.jit
    def pieces(cut):
        return tuple(smoothed(grid, [(s, 7.) for s in body(kind, axis, cut)], full))
    for cut in (5., 5.3, 5.5):
        assert_same(pieces(jnp.float32(cut)), whole)


def test_two_traced_media_read_as_the_plain_run():
    grid = uniform()

    @jax.jit
    def pieces(lower, upper):
        return smoothed(grid, list(zip(body("box", 2, 5.3), (lower, upper))), False)
    for media in ((7., 7.), (7., 3.)):
        assert_same(pieces(*map(jnp.float32, media)), smoothed(grid, list(zip(body("box", 2, 5.3), media)), False))


@pytest.mark.parametrize("axis", [0, 1, 2])
@pytest.mark.parametrize("upward", [False, True])
def test_flat_face_on_unequal_cells_is_weighted_by_volume(axis, upward):
    """An edge along a face takes each side by the part of its own cell that the side fills."""
    cells = H*np.array([1., 1., .75, 1.25, 1.25, .75, 1., 1.])
    plain = np.full(8, H)
    grid = make_nonuniform_grid((8*H, 8*H), cells if axis == 2 else plain, H, cpml_layers=0, cpml_axes="",
                                dx_profile=cells if axis == 0 else plain, dy_profile=cells if axis == 1 else plain)
    node = float(np.cumsum(cells)[2])
    along = (axis + 1) % 3
    for offset in (-.3, -.1, 0., .2, .5):
        low, high = [-1.]*3, [1.]*3
        (low if upward else high)[axis] = node + offset*H
        shapes = [(Box((-1.,)*3, (1.,)*3), 2.), (Box(tuple(low), tuple(high)), 10.)]
        below = (.375 + offset) / 1.
        inside = 1 - below if upward else below
        edge = np.asarray(smoothed(grid, shapes, False)[along])[3, 3, 3]
        np.testing.assert_allclose(edge, 2 + 8*inside, rtol=1e-6)
        assert_same(smoothed(grid, shapes, False), smoothed(grid, shapes, True))


@SMOOTHERS
def test_hole_wall_on_nodes_beside_a_face_keeps_the_mirror(full):
    """The wall of the hole runs through nodes, and the slab's faces lie a quarter cell inside those nodes."""
    h = 1.5e-5
    grid = Grid(1e12, (20*h,)*3, dx=h, cpml_layers=0)
    x, _, z = (np.asarray(a) for a in coords_from_uniform_grid(grid)[:3])
    wall = float(x[12] - x[10])
    k = np.arange(5, 16)

    def edges(radius):
        low, high = z[7] + h/4, z[13] - h/4
        shapes = [(Box((4*h, 4*h, low), (16*h, 16*h, high)), 11.7),
                  (Cylinder((x[10], x[10], (low+high)/2), radius, high-low+4*h), 1.)]
        return [np.asarray(a) for a in smoothed(grid, shapes, full, background=1.)]
    on_nodes = edges(wall)
    for values in (on_nodes, edges(wall*(1-1e-9)), edges(wall*(1+1e-9))):
        np.testing.assert_allclose(values[0][k], values[0][19-k], rtol=0, atol=1e-6)
        if not full:
            for a, b in zip(values, on_nodes):
                np.testing.assert_allclose(a, b, rtol=0, atol=1e-6)


def test_array_type_of_a_radius_changes_nothing():
    grid = uniform(8)

    def edges(radius):
        shapes = [(Cylinder((H, 0*H, 4*H), radius, 12*H), 9.), (Cylinder((H, 8*H, 4*H), 5*H, 12*H), 5.)]
        return smoothed(grid, shapes, True, background=1.)
    for a, b in zip(edges(jnp.float32(5*H)), edges(5*H)):
        np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("offset", [0., .3])
@pytest.mark.parametrize("ratio", [.75, 1.25])
def test_layered_cavity_on_unequal_cells_converges_at_second_order(ratio, offset):
    """Two layers between electric walls, with cells of another width on each side of the face.

    The modes of the one-dimensional update with the smoothed permittivity, against tan(k1 a)/n1 + tan(k2 b)/n2 = 0.
    """
    a, b, below, above = 11.71875e-3, 19.53125e-3, 2., 10.
    exact = 2*math.pi*np.array([1.674817666341e9, 3.736623618663e9]) / 299792458.
    roots = [math.tan(k*a*math.sqrt(below))/math.sqrt(below) + math.tan(k*b*math.sqrt(above))/math.sqrt(above)
             for k in exact]
    np.testing.assert_allclose(roots, 0., atol=1e-6)

    def error(cells):
        first = 3*cells//8
        second = round(b / (a/first*ratio))
        upper = b/second
        dz = np.r_[np.full(first, (a - offset*upper)/first), np.full(second, (b + offset*upper)/second)]
        h = float(dz.min())
        grid = make_nonuniform_grid((4*h, 4*h), dz, h, cpml_layers=0, cpml_axes="")
        shapes = [(Box((-1.,)*3, (1.,)*3), below), (Box((-1., -1., a), (1.,)*3), above)]
        eps = np.asarray(smoothed(grid, shapes, False)[0], dtype=np.float64)[2, 2, 1:-1]
        dz = np.asarray(grid.dz, dtype=np.float64)[:len(eps)+1]
        mass = eps*(dz[1:] + dz[:-1])/2
        matrix = np.diag((1/dz[1:] + 1/dz[:-1])/mass)
        matrix -= np.diag(1/dz[1:-1]/mass[:-1], 1) + np.diag(1/dz[1:-1]/mass[1:], -1)
        k = np.sqrt(np.sort(np.linalg.eigvals(matrix).real)[:2])
        return np.abs(k/exact - 1)
    errors = [error(cells) for cells in (64, 128, 256)]
    assert np.all(np.log2(np.divide(errors[:-1], errors[1:])) > 1.9)


@pytest.mark.parametrize("smoothing", [True, "full_tensor"])
def test_size_report_gives_each_piece_its_own_extents(smoothing):
    pieces = [box(2, 2., 4.6), box(2, 4.6, 7.3)]
    sim = Simulation(freq_max=5e9, domain=(10*H,)*3, dx=H, boundary="pec")
    sim.add_material("glass", eps_r=4.)
    for piece in pieces:
        sim.add(piece, material="glass")
    result = sim.run(n_steps=1, subpixel_smoothing=smoothing, compute_s_params=False, skip_preflight=True)
    table = result.realized_geometry.realization_table
    for index, piece in enumerate(pieces):
        drawn = np.subtract(piece.corner_hi, piece.corner_lo)
        np.testing.assert_allclose(table.row(f"geometry[{index}]").filled_extents_m, drawn, rtol=1e-6)
