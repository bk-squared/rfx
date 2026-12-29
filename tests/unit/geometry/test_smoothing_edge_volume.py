"""Dielectric smoothing reads the volume an edge stands for, not the way the body was drawn."""
import itertools
import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx import Box, Cylinder, Simulation, Sphere
from rfx.boundaries.spec import Boundary, BoundarySpec
from rfx.geometry._smoothing_pads import end_on_the_wall
from rfx.geometry.node_tensor import compute_node_tensor_eps
from rfx.geometry.rasterize_grid import coords_from_uniform_grid
from rfx.geometry.smoothing import compute_smoothed_eps, compute_smoothed_eps_nonuniform, smoothed_shape_pairs
from rfx.grid import Grid
from rfx.model.graded_grid import make_nonuniform_grid

H = 2.**-10
LOW, HIGH = (2.3, 3.25, 2.), (7.75, 6.4, 7.3)
CENTRE, RADIUS = (5.12, 4.9, 5.05), 2.31
BASE = 2.
SMOOTHERS = pytest.mark.parametrize("full", [False, True], ids=["diagonal", "full_tensor"])


@pytest.fixture(autouse=True)
def _drop_compiled_programs():
    """Most tests here compile programs of their own. Kept to the end, they take more memory than a CI runner has."""
    yield
    jax.clear_caches()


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


def cells(low, high):
    """A box between two corners in cells of a uniform mesh."""
    return Box(scaled(low), scaled(high))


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


@SMOOTHERS
@pytest.mark.parametrize("periodic", ["x", "y"])
def test_periodic_axis_beside_graded_cells(periodic, full):
    """Away from the seam a periodic axis changes nothing, and a drawing may leave the period on both sides."""
    dz = H*np.array([1., 1., .75, 1.25, 1.25, .75, 1., 1.])

    def grid(axes):
        return make_nonuniform_grid((8*H, 8*H), dz, H, cpml_layers=0, cpml_axes="", periodic_axes=axes,
                                    domain=(8*H,)*3)
    a = "xy".index(periodic)

    def media(low, high):
        start, stop = moved((1., 1., 1.), a, low), moved((4.25, 7., 4.25), a, high)
        return [(cells(start, stop), 7.), (cells(moved(start, 2, 4.25), moved(stop, 2, 7.)), 3.)]
    inner = tuple(slice(1, 7) if axis == a else slice(None) for axis in range(3))
    for ends in ((1., 4.25), (-9., 17.)):
        for values, plain in zip(*(smoothed(grid(axes), media(*ends), full) for axes in (periodic, ""))):
            np.testing.assert_allclose(values[inner], plain[inner], rtol=1e-6)


@pytest.mark.parametrize("media,value", [((3., 7.), 3.25), ((7., math.nextafter(7., 8.)), 5.5)])
def test_two_media_moved_by_whole_periods(media, value):
    """The upper medium fills a quarter of the cell across the seam, and the free space beside them half of it."""
    grid = uniform(8, periodic_axes="x")
    for periods in range(-4, 5):
        x = 8.*periods
        drawing = [(cells((x-3, 1, 1), (x+.25, 6.25, 7)), media[0]), (cells((x+.25, 1, 1), (x+3, 6.25, 7)), media[1])]
        np.testing.assert_allclose(smoothed(grid, drawing, False, background=1.)[2][0, 6, 4], value, rtol=1e-6)


def test_order_of_three_touching_media_changes_nothing_at_a_shared_face():
    """The edge stands for half of the first body, and a quarter of the second and of free space each."""
    drawing = [(cells((1, 1, 1), (4.25, 4.125, 6.25)), 7.), (cells((4.25, 1, 1), (7, 4.125, 6.25)), 3.),
               (cells((1, 4.125, 1), (4.25, 7, 6.25)), 4.)]
    for order in itertools.permutations(drawing):
        edge = smoothed(uniform(8), list(order), False, background=1.)[1][4, 2, 6]
        np.testing.assert_allclose(edge, .75*(.75*7 + .25*3) + .25, rtol=1e-6)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_narrow_gap_between_two_bodies_is_no_contact(dtype):
    """The vacuum gap acts in series even when the returned coefficient rounds to bulk glass."""
    with jax.enable_x64(dtype == np.float64):
        for gap in (2.**-16, 2.**-40, 0.):
            halves = [(cells((-1, -1, -1), (9, 9, 4)), 100.), (cells((-1, -1, 4+gap), (9, 9, 9)), 100.)]
            edge = compute_smoothed_eps(uniform(8), halves, dtype=dtype)[2][4, 4, 4]
            expected = dtype(1/(gap + (1-gap)/100))
            np.testing.assert_allclose(edge, expected, rtol=0, atol=9*np.spacing(expected))


@SMOOTHERS
@pytest.mark.parametrize("low,high", [(2.35, 3.25), (2.5, 3.2), (2.4, 5.), (1., 3.1), (2.5, 2.8)])
def test_slab_with_a_face_on_each_side_of_an_unequal_cell(low, high, full):
    """The node at 2.75 stands for 2.375 to 3.375; the nearer face need not be the one that cuts this cell."""
    dz = H*np.array([1., 1., .75, 1.25, 1.25, .75, 1., 1.])
    grid = make_nonuniform_grid((8*H, 8*H), dz, H, cpml_layers=0, cpml_axes="")
    share = min(high, 3.375) - max(low, 2.375)
    for component in (0, 1):
        edge = smoothed(grid, [(cells((-1, -1, low), (9, 9, high)), 9.)], full, background=1.)[component][3, 3, 3]
        np.testing.assert_allclose(edge, 1 + 8*share, rtol=1e-6)


def test_slope_of_a_cell_width_where_the_widths_are_equal():
    """The lower half of the cell grows by half of the change, of which the slab gains nothing."""
    def edge(change):
        dz = H*jnp.stack([1., 1., 1.+change, 1.-change])
        grid = make_nonuniform_grid((4*H, 4*H), dz, H, cpml_layers=0, cpml_axes="")
        slab = [(cells((-1, -1, -1), (9, 9, 2.125)), 9.)]
        return compute_smoothed_eps_nonuniform(grid, slab, nominal_h_max=1.2*H, dtype=jnp.float32)[0][2, 2, 2]
    value, slope = jax.jvp(edge, (jnp.float32(0.),), (jnp.float32(1.),))
    step = .01
    np.testing.assert_allclose(value, 6., rtol=1e-6)
    np.testing.assert_allclose(slope, -2.5, rtol=1e-5)
    np.testing.assert_allclose((edge(jnp.float32(step)) - edge(jnp.float32(-step)))/(2*step), slope, rtol=1e-3)


def cut_by_a_plane(centre, radius, face, inner, below, component, index):
    """One edge at a sphere above a flat face, by midpoint quadrature over the cell beside the tangent plane."""
    steps = (np.arange(40) + .5)/40 - .5
    offsets = np.stack(np.meshgrid(steps, steps, steps, indexing="ij"), -1).reshape(-1, 3)
    place = np.array(index, dtype=float)
    place[component] += .5
    away = place - centre
    distance = np.linalg.norm(away)
    normal = away/distance
    fill = np.clip(.5 - (distance - radius), 0., 1.)
    outside = offsets[offsets @ normal > radius - distance]
    low = place[2] + outside[:, 2] < face
    if not 0 < fill < 1 or low.all() or not low.any():
        return None
    share = low.mean()
    if component == 2:
        across = share/below + (1-share)
        along = share/(fill*inner + (1-fill)*below) + (1-share)/(fill*inner + (1-fill))
    else:
        mean = share*below + (1-share)
        across, along = 1/mean, 1/(fill*inner + (1-fill)*mean)
    square = normal[component]**2
    return 1/(square*(fill/inner + (1-fill)*across) + (1-square)*along)


@pytest.mark.parametrize("centre,radius,face", [((4.31, 4.57, 4.22), 2.13, 3.4), ((4.8, 4.1, 4.6), 1.71, 4.95)])
def test_flat_face_beside_a_sphere_counts_by_volume(centre, radius, face):
    drawing = [(cells((-1, -1, -1), (10, 10, face)), 9.), (Sphere(scaled(centre), radius*H), 3.)]
    edges = np.stack([np.asarray(a, dtype=float) for a in smoothed(uniform(9), drawing, False, background=1.)])
    compared = 0
    for component, *index in np.ndindex(3, 9, 9, 9):
        expected = cut_by_a_plane(centre, radius, face, 3., 9., component, index)
        if expected is not None:
            compared += 1
            np.testing.assert_allclose(edges[component][tuple(index)], expected, rtol=0, atol=.03)
    assert compared > 20


def test_flat_face_moved_past_a_sphere_makes_no_jump():
    def edge(face):
        drawing = [(cells((-1, -1, -1), (9, 9, face)), 9.), (Sphere(scaled((2, 4.5, 3)), 2*H), 3.)]
        return float(smoothed(uniform(8), drawing, False, background=1.)[1][4, 4, 3])
    np.testing.assert_allclose([edge(3-1e-4), edge(3.), edge(3+1e-4)], 4., rtol=0, atol=1e-3)


def test_traced_face_between_two_others_counts():
    """Between the edge's own body and the next face, a moving one holds an eighth of the cell."""
    def edge(move, *more):
        slabs = [(cells((0, 0, 3.625+move), (8, 8, 3.875)), 9.), (cells((0, 0, 4.125), (8, 8, 4.375)), 9.)]
        slabs += [(cells((0, 0, low), (8, 8, low+.03125)), 9.) for low in more]
        own = [(cells((0, 0, 0), (4.25, 8, 8)), 3.)]
        return smoothed(uniform(8), slabs + own, False, background=1.)[1][4, 4, 4]
    np.testing.assert_allclose(edge(0.), 3.5, rtol=1e-6)
    value, slope = jax.jit(lambda move: jax.jvp(edge, (move,), (1.,)))(jnp.float32(0.))
    np.testing.assert_allclose([value, slope], [3.5, -2.], rtol=1e-5)
    with pytest.raises(Exception, match="6 flat faces of bodies with traced coordinates"):
        jax.block_until_ready(jax.jit(lambda move: edge(move, 3.9375))(jnp.float32(0.)))
        jax.effects_barrier()


def _equations(jaxpr):
    """Equations of a traced program, those of the programs inside it included."""
    inner = [getattr(v, "jaxpr", v) for e in jaxpr.eqns for held in e.params.values()
             for v in (held if isinstance(held, (tuple, list)) else (held,))]
    return len(jaxpr.eqns) + sum(_equations(j) for j in inner if hasattr(j, "eqns"))


def test_boxes_a_traced_face_cannot_reach_cost_no_more_than_boxes_of_other_media():
    """Three Boxes of one medium lie apart wherever the traced face of the first is, so nothing asks whether they join."""
    def program(media):
        def solve(low):
            slabs = [cells((0, 0, a), (8, 8, b)) for a, b in ((low, 1.5), (3., 3.5), (5., 5.5))]
            return smoothed(uniform(8), list(zip(slabs, media)), False)
        return _equations(jax.make_jaxpr(solve)(jnp.float32(1.)).jaxpr)
    assert program((3., 3., 3.)) < program((3., 3.5, 4.))


def test_a_traced_face_joins_through_a_chain_of_boxes():
    """The first Box reaches the second at 3 cells; the second and the third always touch. Each place reads as drawn."""
    places = [2.6, 2.999, 3., 3.2, 4.4]

    def solve(high):
        parts = [cells((1, 1, a), (7, 7, b)) for a, b in ((1, high), (3, 4.3), (4.3, 5.7))]
        return smoothed(uniform(8), [(part, 5.) for part in parts], False)
    for n, traced in enumerate(zip(*jax.jit(jax.vmap(solve))(jnp.asarray(places, dtype=np.float32)))):
        assert_same(traced, solve(np.float32(places[n])))


@pytest.mark.parametrize("number, wall", [(float, None), (np.float32, "x_hi")])
def test_a_rod_longer_than_the_period_fills_it_wherever_its_traced_centre_is(number, wall):
    """Moving it along its axis changes nothing, also beside another body or with its centre on a magnetic wall."""
    walls = {} if wall is None else {"pmc_faces": {wall}, "pec_faces": {"x_lo", "y_lo", "y_hi"}}
    grid = uniform(8, periodic_axes="z", **walls)
    x = 4.1 if wall is None else 8

    def solve(z):
        rod = Cylinder((number(x*H), number(4.2*H), z), number(2.1*H), 12*H)
        return smoothed(grid, [(rod, 3.), (cells((1, 1, 2), (4, 4, 5.4)), 3.)][:2 if wall is None else 1], False)
    for values, slope, plain in zip(*jax.jvp(solve, (jnp.float32(4*H),), (jnp.float32(1.),)), solve(4*H)):
        assert_same([values], [plain])
        assert not np.any(slope)


def test_two_media_that_touch_have_their_own_slopes():
    """At equal values too, each medium counts by the part of the cell that it fills."""
    def edge(lower, upper):
        drawing = [(cells((0, 0, 0), (2.25, 4, 2.25)), lower), (cells((0, 0, 2.25), (2.25, 4, 4)), upper)]
        return smoothed(uniform(4), drawing, False, background=1.)[1][2, 2, 2]
    np.testing.assert_allclose(jax.grad(edge, (0, 1))(7., 7.), [.75*.75, .75*.25], rtol=1e-6)
    pushes = [jax.jvp(edge, (7., 7.), tangent)[1] for tangent in ((1., 0.), (0., 1.))]
    np.testing.assert_allclose(pushes, [.75*.75, .75*.25], rtol=1e-6)


@pytest.mark.parametrize("kind,axis,full", [("box", 0, False), ("rod", 2, False), ("rod", 0, True)])
def test_traced_cut_is_no_face(kind, axis, full):
    grid = uniform()
    whole = smoothed(grid, [(s, 7.) for s in body(kind, axis)], full)

    @jax.jit
    def pieces(cut):
        return tuple(smoothed(grid, [(s, 7.) for s in body(kind, axis, cut)], full))
    for cut in (5., 5.3, 5.5):
        assert_same(pieces(jnp.float32(cut)), whole)


def stepped_post(y, *, base_radius=2.375, on_box=False):
    tip = Cylinder((2.4375*H, y, 4*H), 1.375*H, 3.375*H, "x")
    base = (cells((4.125, 1.625, 1.625), (7.25, 6.375, 6.375)) if on_box else
            Cylinder(scaled((5.6875, 4., 4.)), base_radius*H, 3.125*H, "x"))
    return [(tip, 4.), (base, 4.)]


@SMOOTHERS
def test_traced_post_offset(full):
    grid = uniform(8)

    def read(y):
        return tuple(smoothed(grid, stepped_post(y), full))

    y = 4.3125*H
    assert_same(jax.jit(read)(jnp.float32(y)), read(y))


def test_traced_post_on_box():
    grid = uniform(8)

    def read(y):
        return smoothed(grid, stepped_post(y, on_box=True), False)

    y = 4.3125*H
    assert_same(jax.jit(read)(jnp.float32(y)), read(y))


def test_traced_post_intervening_material():
    """The tip may extend through the base only while the intervening box misses the base."""
    grid = uniform(8)
    insert = cells((6.375, 6.375, 3.), (7.125, 7.625, 5.))

    def read(radius):
        tip, base = stepped_post(4.3125*H, base_radius=radius)
        return smoothed(grid, [base, (insert, 3.), tip], False)

    compiled = jax.jit(read)
    for radius in (2.25, 2.625):
        assert_same(compiled(jnp.float32(radius)), read(radius))


def test_traced_post_vmap():
    """Only the first two offsets put the entire cap inside the larger disc."""
    grid = uniform(8)

    def read(y):
        return smoothed(grid, stepped_post(y), False)

    offsets = scaled((4., 4.3125, 5.25))
    batch = jax.jit(jax.vmap(read))(jnp.float32(offsets))
    for n, y in enumerate(offsets):
        assert_same([a[n] for a in batch], read(y))


def _rods(rows, mm=1e-3):
    return [(Cylinder((x*mm, y*mm, z*mm), r*mm, height*mm, "x"), 16.) for x, y, z, r, height in rows]


@pytest.mark.parametrize("rows", [
    pytest.param([(2.5625, 4., 4.25, 1.875, 3.125), (6.0125, 4., 4.25, 1.25, 3.775)], id="common-end"),
    pytest.param([(2., 5., 3.5, 1.875, 2.), (4.6875, 5., 3.5, 1.375, 3.375)], id="face-at-a-sample"),
    pytest.param([(2.4375, 4.3125, 4., 1.375, 3.375), (5.6875+3*2**-21, 4., 4., 2.375, 3.125)], id="narrow-gap"),
])
def test_traced_rods_on_round_numbers_read_as_drawn(rows):
    """Faces that coincide, or lie on a sample, are judged by the numbers and not by the rounding of the arithmetic."""
    grid = Grid(1e9, (8e-3,)*3, dx=1e-3, cpml_layers=0)
    drawn = np.float32(rows)*np.float32(1e-3)

    def read(numbers):
        return smoothed(grid, _rods(numbers, 1.), False)
    assert_same(jax.jit(read)(drawn), read(drawn), ulp=32)


@SMOOTHERS
def test_a_joined_rod_that_reaches_a_wall_between_nodes_keeps_its_other_half(full):
    """The first rod ends on the wall and passes through its partner: its new span must reach the surface reader too."""
    grid = Grid(1e9, (7.75*H, 8*H, 8*H), dx=H, cpml_layers=0)
    nodes = coords_from_uniform_grid(grid)[:3]

    def read(length):
        rods = [Cylinder(scaled((at, 4.3125, 4.1875)), 1.375*H, L, "x") for at, L in ((5.875, 3.75*H), (2.5, length))]
        return smoothed(grid, [(end_on_the_wall(rod, nodes, grid), 16.) for rod in rods], full)
    for length in (3., 3.5):
        drawn = read(np.float32(length*H))
        assert float(drawn[0][1, 4, 4]) == pytest.approx(16.)
        assert_same(jax.jit(read)(jnp.float32(length*H)), drawn, ulp=32)
    slope = jax.jvp(lambda x: read(x)[1][1, 4, 4]/H, (jnp.float32(3.5*H),), (jnp.float32(1.),))[1]
    step = 2.**-8*H
    central = (float(read(np.float32(3.5*H+step))[1][1, 4, 4]) - float(read(np.float32(3.5*H-step))[1][1, 4, 4]))/(2*step*H)
    assert float(slope) == pytest.approx(central, rel=2e-3) and central*H*H > 1.


@SMOOTHERS
@pytest.mark.parametrize("cell", [H, 1e-3])
def test_a_joined_rod_keeps_its_end_on_a_far_wall(full, cell):
    """Only the near end moves: the far one stays on the wall, 128 cells away, without a rounding of its own."""
    grid = Grid(1e9, (127.75*cell, 8*cell, 8*cell), dx=cell, cpml_layers=0)
    nodes = coords_from_uniform_grid(grid)[:3]

    def read(length):
        rods = [Cylinder((at*cell, 4.3125*cell, 4.1875*cell), 1.375*cell, L, "x")
                for at, L in ((65.875, 123.75*cell), (2.5, length))]
        return smoothed(grid, [(end_on_the_wall(rod, nodes, grid), 37.84) for rod in rods], full)
    drawn = read(np.float32(3.2*cell))
    assert float(drawn[0][127, 4, 4]) == pytest.approx(37.84, rel=1e-6)
    assert_same(jax.jit(read)(jnp.float32(3.2*cell)), drawn, ulp=32)


@pytest.mark.parametrize("turned", [False, True])
@pytest.mark.parametrize("traced", ["centre", "low end"])
def test_a_traced_centre_leaves_the_other_end_on_its_wall(traced, turned):
    """The wall lies at 129 mm, which single precision misses by 7e-9 m: enough to lose the face of the last cell."""
    cell = 1e-3
    grid = Grid(1e9, (128.75*cell, 8*cell, 8*cell), dx=cell, cpml_layers=0)
    nodes = coords_from_uniform_grid(grid)[:3]

    def read(value):
        middle, length = ((value, np.float32(124.75*cell)) if traced == "centre" else
                          ((np.float32(.12875) + value) / 2, np.float32(.12875) - value))
        rods = [Cylinder((x, np.float32(4.3125*cell), np.float32(4.1875*cell)), np.float32(1.375*cell), L, "x")
                for x, L in ((middle, length), (np.float32(2.5*cell), np.float32(3.2*cell)))]
        rods = rods[::-1 if turned else 1]
        return smoothed(grid, [(end_on_the_wall(rod, nodes, grid), 37.84) for rod in rods], False)
    at = np.float32(66.375*cell if traced == "centre" else 4*cell)
    drawn = read(at)
    assert float(drawn[0][128, 4, 4]) == pytest.approx(37.84, rel=1e-6)
    assert_same(jax.jit(read)(jnp.asarray(at)), drawn, ulp=32)


@pytest.mark.parametrize("turned", [False, True])
def test_a_traced_radius_leaves_the_joint_of_two_rods_closed(turned):
    """The caps meet 6e-8 cells apart, within the rounding of the single-precision numbers they are drawn with."""
    grid = Grid(1e9, (10*H, 8*H, 8*H), dx=H, cpml_layers=0)
    rows = np.float32([(4.75, 4.3125, 4.1875, 1.4), (6.75, 4.3125, 4.1875, 2.6)])*np.float32(H)

    def read(radius):
        rods = [(Cylinder((x, y, z), radius, height, "x"), 37.84) for x, y, z, height in rows]
        return smoothed(grid, rods[::-1 if turned else 1], False, background=1.)

    def at(radius):
        return read(radius)[0][5, 4, 3]
    radius, step = np.float32(1.375*H), .01*H
    assert_same(jax.jit(read)(jnp.asarray(radius)), read(radius), ulp=32)
    slope = (at(float(radius) + step) - at(float(radius) - step)) / (2*step)
    assert float(slope)*H == pytest.approx(36.84, rel=1e-3)
    assert float(jax.jit(jax.grad(at))(jnp.asarray(radius))) == pytest.approx(float(slope), rel=1e-3)


@pytest.mark.parametrize("length, faces, heights, centres, traced", [
    pytest.param(10.75, (), (.898, 5.551), (4.75, 7.9745), 3, id="ends-on-a-wall-between-nodes"),
    pytest.param(40, ("x_hi",), (1.250002, 2.749998), (4.75, 6.75), 1, id="magnetic-wall-far-away"),
])
def test_a_wall_leaves_the_joint_of_two_traced_rods_closed(length, faces, heights, centres, traced):
    """A wall moves a rod or adds its image; whether two caps meet is still read from the numbers as drawn."""
    walls = {f"{a}_{side}" for a in "xyz" for side in ("lo", "hi")}
    grid = Grid(1e9, (length*H, 8*H, 8*H), dx=H, cpml_layers=0, pmc_faces=set(faces), pec_faces=walls - set(faces))
    nodes = coords_from_uniform_grid(grid)[:3]
    fixed, drawn = (np.float32(row)*np.float32(H) for row in (heights, [*centres, 1.375]))

    def read(numbers):
        numbers = [*numbers, *drawn[traced:]]
        rods = [Cylinder((x, np.float32(4.3125*H), np.float32(4.1875*H)), numbers[2], height, "x")
                for x, height in zip(numbers[:2], fixed)]
        pairs = [(end_on_the_wall(rod, nodes, grid), 37.84) for rod in rods]
        return smoothed(grid, pairs, False, background=1.)
    assert_same(jax.jit(read)(jnp.asarray(drawn[:traced])), read(drawn[:traced]), ulp=32)
    if traced == 3:
        slope = jax.jit(jax.grad(lambda numbers: read(numbers)[1][5, 3, 5]))(jnp.asarray(drawn))[2]*H
        assert float(slope) == pytest.approx(18.84, rel=2e-3)


@pytest.mark.parametrize("turned", [False, True])
def test_traced_cells_leave_a_rod_outside_a_box_that_does_not_hold_its_cap(turned):
    """The rod is 1.8e-7 cells wider than the Box: more than the rounding of the numbers, less than that of the cells."""
    def read(width):
        traced = isinstance(width, jax.core.Tracer)
        cells = jnp.full(8, width) if traced else np.full(8, width)
        sim = Simulation(6e9, (10*H, 8*H, 8*H), dx=H, snap="declared", cpml_layers=4, dt=1e-12, dt_min_cell=.8*H,
                         boundary=BoundarySpec(x="pec", y="cpml", z="cpml"), dy_profile=cells, dz_profile=cells,
                         nominal_profiles=dict.fromkeys("yz", np.full(8, H)) if traced else None)
        sim.add_material("glass", eps_r=37.84)
        grid = sim._build_realized_grid()
        shapes = [Box((1.25*H, 1.75*H, 2.25*H), (5.45*H, 5.68749982*H, 5.56249982*H)),
                  Cylinder((6.75*H, 4.3125*H, 4.1875*H), 1.375*H, 2.6*H, "x")]
        for shape in shapes[::-1 if turned else 1]:
            sim.add(shape, material="glass")
        return compute_smoothed_eps_nonuniform(grid, smoothed_shape_pairs(sim, grid)[0], background_eps=1.,
                                               dtype=np.float32, nominal_h_max=H)
    assert_same(jax.jit(read)(jnp.float32(H)), read(np.float32(H)), ulp=32)


@pytest.mark.parametrize("turned", [False, True])
def test_a_box_behind_a_magnetic_wall_is_the_mirror_image_of_its_inside(turned):
    """A Box that ends 1.5 cells behind the wall holds a rod that reaches 2 cells behind it, traced or not.

    Their solid fills 5/7 of the edge's cell and the circle's part of the rest.
    """
    cells = np.float32([1, 1, 1, 1, 1, .875, 1.125, 1, 1, 1])*np.float32(H)
    low, centre = np.float32(-1.5*H), np.float32(6.75*H)

    def read(cells, centre):
        traced = isinstance(cells, jax.core.Tracer)
        sim = Simulation(2e9, (10*H, 8*H, 8*H), dx=H, snap="declared", dt=1e-12, dt_min_cell=.8*H,
                         boundary=BoundarySpec(x="pec", y=Boundary(lo="pmc", hi="pec"), z="pec"), dx_profile=cells,
                         nominal_profiles={"x": np.asarray(profile, dtype=float)} if traced else None)
        sim.add_material("glass", eps_r=37.84)
        grid = sim._build_realized_grid()
        shapes = [Box((1.25*H, low, 1.5*H), (5.625*H, 3.5*H, 6.625*H)),
                  Cylinder((centre, .25*H, 4*H), 2.25*H, 2.5*H, "x")]
        for shape in shapes[::-1 if turned else 1]:
            sim.add(shape, material="glass")
        return compute_smoothed_eps_nonuniform(grid, smoothed_shape_pairs(sim, grid)[0], background_eps=1.,
                                               dtype=np.float32, nominal_h_max=H)
    profile, y = cells, 1.5 + (np.arange(2000) + .5)/2000
    drawn = read(cells, centre)
    assert_same(jax.jit(read)(jnp.asarray(cells), jnp.asarray(centre)), drawn, ulp=32)
    disc = np.clip(np.sqrt(np.maximum(2.25**2 - (y - .25)**2, 0.)) - .5, 0., 1.).mean()
    assert float(drawn[0][5, 2, 3]) == pytest.approx(1 + 36.84*(5 + 2*disc)/7, rel=.03)


@pytest.mark.parametrize("wall", ["pmc", "pec"])
@pytest.mark.parametrize("radius", [2.07, 2.21])
def test_a_rod_held_by_a_box_leaves_the_edges_of_the_box_as_they_are(wall, radius):
    """The end of the rod lies against the Box and is carried on through it. At the far corner of the Box the edge along z
    fills 0.27 of the section across it and 0.51 of its length."""
    low, across, high = (-1.5, .23, 3.44) if wall == "pmc" else (1., 3.2, 6.44)
    pec = {f"{a}_{side}" for a in "xyz" for side in ("lo", "hi")} - ({"y_lo"} if wall == "pmc" else set())
    grid = Grid(2e9, (10*H, 8*H, 8*H), dx=H, cpml_layers=0, pec_faces=pec, pmc_faces={"y_lo"} if wall == "pmc" else set())
    box = Box((1.23*H, low*H, 1.49*H), (5.625*H, high*H, 6.61*H))
    rod = Cylinder((6.75*H, across*H, 4.04*H), radius*H, 2.25*H, "x")
    for shapes in ((box, rod), (rod, box)):
        found = smoothed(grid, [(shape, 37.84) for shape in shapes], False, background=1.)
        column = 1/(.49 + .51/(1 + 36.84*.27))
        np.testing.assert_allclose(found[2][1, 1 if wall == "pmc" else 5, 1], column, rtol=1e-5)


@pytest.mark.parametrize("number", [float, np.float32])
def test_a_box_moved_to_the_wall_is_as_exact_as_the_wall(number):
    """A rod 1.8e-7 cells beyond the wall is not held by a Box that ends there, whatever number the Box was drawn with."""
    grid = Grid(5e9, (10*H, 7.75*H, 8*H), dx=H, cpml_layers=0)
    nodes = coords_from_uniform_grid(grid)[:3]
    box = Box((1.25*H, 3.75*H, 2.25*H), (5.45*H, number(7.75*H), 5.75*H))
    rod = Cylinder((6.75*H, 6.62500018*H, 4.1875*H), 1.375*H, 2.6*H, "x")
    found = smoothed(grid, [(end_on_the_wall(shape, nodes, grid), 37.84) for shape in (box, rod)], False, background=1.)
    assert float(found[0][5, 6, 3]) == pytest.approx(20.638226, rel=1e-5)


@pytest.mark.parametrize("kind", ["rod", "sphere"])
@pytest.mark.parametrize("across", [0., 1., 4.])
def test_a_traced_centre_beside_a_magnetic_wall_reads_as_drawn(kind, across):
    grid = uniform(8, pmc_faces={"y_lo"}, pec_faces={"x_lo", "x_hi", "y_hi", "z_lo", "z_hi"})

    def read(y):
        centre, radius = (4*H, y, 4*H), 1.4*H
        return smoothed(grid, [(Sphere(centre, radius) if kind == "sphere" else
                                Cylinder(centre, radius, 3*H, "x"), 4.)], False)
    assert_same(jax.jit(read)(jnp.float32(across*H)), read(np.float32(across*H)))


def test_a_traced_centre_behind_a_magnetic_wall_is_refused():
    grid = uniform(8, pmc_faces={"y_lo"}, pec_faces={"x_lo", "x_hi", "y_hi", "z_lo", "z_hi"})

    def read(y):
        return smoothed(grid, [(Sphere((4*H, y, 4*H), 1.4*H), 4.)], False)
    with pytest.raises(Exception, match="behind the wall and the body reaches inside"):
        jax.block_until_ready(jax.jit(read)(jnp.float32(-.5*H)))
        jax.effects_barrier()


def test_the_nearer_of_two_faces_supplies_the_normal_in_either_order():
    """The faces lie 1e-5 cells apart, far more than rounding, so the order of drawing must not choose between them."""
    grid = uniform(8)
    rows = np.float32([(5., 4.25, 4., 1.25, 2.74998), (2.5, 2.625, 4., 1.25, 4.)])*np.float32(H)
    drawn, swapped = (smoothed(grid, _rods(order, 1.), False) for order in (rows, rows[::-1]))
    for one, other in zip(drawn, swapped):
        np.testing.assert_allclose(one, other, atol=1e-3)


def test_traced_radius_beside_a_box_and_another_material():
    grid = uniform(8)
    base, insert = cells((4.125, 1.625, 1.625), (7.25, 6.375, 6.375)), cells((2., 2.875, 3.5), (3.25, 4.375, 5.))

    def read(radius):
        rod = Cylinder(scaled((1.875, 4.25, 4.)), radius*H, 2.25*H, "x")
        return smoothed(grid, [(rod, 16.), (base, 16.), (insert, 3.)], False)
    assert_same(jax.jit(read)(jnp.float32(1.375)), read(1.375))


def test_reverse_slope_of_a_joined_post():
    """The offset and the radius of the tip, while the tip stays on the larger disc."""
    grid = uniform(8)

    def share(numbers):
        y, radius = numbers
        rods = [(2.4375, y, 3.856, radius, 3.375), (5.6875, 4., 4., 2.375, 3.125)]
        return smoothed(grid, _rods(rods, H), False)[0][2, 6, 4]
    at = np.array([4.276, 1.326], dtype=np.float32)
    slope = jax.grad(share)(jnp.asarray(at))
    step = 2.**-8
    central = [(float(share(at+d)) - float(share(at-d)))/(2*step) for d in np.eye(2, dtype=np.float32)*step]
    np.testing.assert_allclose(slope, central, rtol=2e-3)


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


def reported(pieces, smoothing, cells_each_way):
    """The volume, in cells, and the extents that a run reports for each body of one medium."""
    sim = Simulation(freq_max=5e9, domain=(cells_each_way*H,)*3, dx=H, boundary="pec")
    sim.add_material("glass", eps_r=4.)
    for piece in pieces:
        sim.add(piece, material="glass")
    result = sim.run(n_steps=1, subpixel_smoothing=smoothing, compute_s_params=False, skip_preflight=True)
    rows = [result.realized_geometry.realization_table.row(f"geometry[{n}]") for n in range(len(pieces))]
    return [row.filled_volume_m3/H**3 for row in rows], [row.filled_extents_m for row in rows]


@pytest.mark.parametrize("smoothing", [True, "full_tensor"])
def test_size_report_gives_each_piece_its_own_extents(smoothing):
    """Also beside another body of the medium that touches neither."""
    pieces = [box(2, 2., 4.6), box(2, 4.6, 7.3)]
    apart = cells((2.3, 7.5, 2.), (7.75, 10.5, 7.3))
    for drawing in (pieces, [*pieces, apart]):
        for piece, extents in zip(drawing, reported(drawing, smoothing, 12)[1]):
            np.testing.assert_allclose(extents, np.subtract(piece.corner_hi, piece.corner_lo), rtol=1e-6)


@pytest.mark.parametrize("smoothing", [True, "full_tensor"])
def test_size_report_counts_an_overlap_once(smoothing):
    pieces = [cells((1, 1, 1), (7, 7, 5)), cells((1, 1, 3), (7, 7, 7))]
    split = [cells((1, 1, 1), (7, 7, 4)), cells((1, 1, 4), (7, 7, 7))]
    overlapping, touching = (reported(drawing, smoothing, 8)[0] for drawing in (pieces, split))
    np.testing.assert_allclose(sum(overlapping), sum(touching), rtol=1e-6)
    np.testing.assert_allclose(overlapping[0], overlapping[1], rtol=1e-6)


@pytest.mark.parametrize("number", [np.float32, jnp.float32])
def test_size_report_does_not_depend_on_the_type_of_a_coordinate(number):
    volume, extents = reported([Box((number(H), H, H), (7*H,)*3)], "full_tensor", 8)
    np.testing.assert_allclose(volume, 6**3, rtol=1e-6)
    np.testing.assert_allclose(extents[0], (6*H,)*3, rtol=1e-6)


def graded_slab_grid(*, grade_x=False):
    widths = H*np.array([1., 1., .5, 1.5, 1., 1.])
    return make_nonuniform_grid((6*H, 6*H), widths, H, cpml_layers=0, cpml_axes="",
                                dx_profile=widths if grade_x else None)


@pytest.mark.parametrize("graded", [False, True])
def test_six_fixed_faces_allow_traced_permittivity(graded):
    grid = graded_slab_grid() if graded else uniform(4)
    films = [(cells((-1, -1, z), (5, 5, z + .0625)), 9.) for z in (1.625, 1.875, 2.125)]
    side = cells((-1, -1, -1), (2.25, 5, 5))

    def edge(e):
        return smoothed(grid, [*films, (side, e)], False, background=1.)[1][2, 2, 2]

    value, slope = jax.jit(jax.value_and_grad(edge))(3.)
    thickness = .75 if graded else 1.
    np.testing.assert_allclose([value, slope], [.75*3 + .25*(1 + 8*3/16/thickness), .75], rtol=1e-6)


def test_box_priority_only_in_actual_overlap():
    from rfx.geometry.smoothing import compute_inv_eps_tensor_diag

    grid = uniform(6)
    glass = cells((3.125, 1, 1), (5, 5, 5)), 7.
    for x in (3.125, 3.25):
        vacuum = cells((1, 1, 1), (x, 3.0625, 5)), 1.
        for order, overlap in (([glass, vacuum], (x-3.125)*.5625), ([vacuum, glass], 0.)):
            expected = 1 + 6*(.375 - overlap)
            edge = smoothed(grid, order, False, background=1.)[2][3, 3, 3]
            inverse = compute_inv_eps_tensor_diag(grid, order, dtype=np.float32)[2][3, 3, 3]
            np.testing.assert_allclose([edge, 1/inverse], expected, rtol=1e-6)

    cap = cells((1, 1, 1), (3.25, 3.0625, 3.25)), 1.
    along = smoothed(grid, [glass, cap], False, background=1.)[2][3, 3, 3]
    covered = 3.25 - 6*.125*.5625
    np.testing.assert_allclose(along, 1/(.25/covered + .75/3.25), rtol=1e-6)

    def moving_edge(y):
        other = cells((1, 1, 1), (3.125, y, 5)), 1.
        return smoothed(grid, [glass, other], False, background=1.)[2][3, 3, 3]
    np.testing.assert_allclose(jax.jit(jax.vmap(moving_edge))(jnp.array([3.0625, 3.25])), 3.25, rtol=1e-6)


def test_split_graded_slab_fill_and_material_weights():
    grid = graded_slab_grid()

    def edge(x, eps, sigmas=None):
        pieces = [(cells((-1, -1, 2.1875), (x, 7, 3)), 3.), (cells((x, -1, 2.1875), (7, 7, 3)), eps)]
        result = compute_smoothed_eps_nonuniform(grid, pieces, dtype=np.float32, sigmas=sigmas)
        return (result if sigmas is None else result[1])[1][3, 3, 3]

    np.testing.assert_allclose(jax.jit(lambda x: edge(x, 3.))(3.125), 2.5, rtol=1e-6)
    np.testing.assert_allclose(edge(3.125, math.nextafter(3., 4.)), 2.5, rtol=1e-6)
    value, slope = jax.jit(jax.value_and_grad(lambda e: edge(3.125, e)))(7.)
    np.testing.assert_allclose([value, slope], [3.625, .75*.375], rtol=1e-6)
    weights = [edge(3.125, 7., s) for s in ((1., 0.), (0., 1.))]
    np.testing.assert_allclose(weights, [.75*.625, .75*.375], rtol=1e-6)


def test_split_graded_slab_has_the_same_volume_on_each_component():
    from rfx.model.realization_integrals import quantities

    grid = graded_slab_grid()
    pieces = [(cells((-1, -1, 2.1875), (3.125, 7, 3)), 3.), (cells((3.125, -1, 2.1875), (7, 7, 3)), 7.)]
    report = quantities(grid, create=True)
    report["owners"] = {id(shape): n for n, (shape, _) in enumerate(pieces)}
    compute_smoothed_eps_nonuniform(grid, pieces, dtype=np.float32)
    for n, width in enumerate((3.125, 6 - 3.125)):
        volumes = [report["filled"][n][a]/H**3 for a in range(3)]
        np.testing.assert_allclose(volumes, width*6*(3 - 2.1875), rtol=1e-6)


def test_traced_partner_four_periods_away():
    from rfx.geometry._smoothing_contact import ContactGrid
    from rfx.geometry._smoothing_stack import Stacks
    from rfx.geometry.smoothing import _medium_groups

    grid = uniform(6, periodic_axes="x")
    lattice = ContactGrid(grid, coords_from_uniform_grid(grid))

    def edge(t):
        drawing = [(cells((-26, 1, -1), (-23.75, 3.25, 7)), 3.),
                   (cells((.25, 1, -1), (t, 3.25, 7)), 7.)]
        stacks = Stacks(grid, _medium_groups(drawing, grid), lattice)
        for component in range(3):
            for owner, shift in enumerate((-24*H, 24*H)):
                assert any(p.shift[0] == shift for p in stacks.found[component, owner][0])
        return smoothed(grid, drawing, False, background=1.)[2][0, 3, 3]

    np.testing.assert_allclose([edge(2.), jax.jit(edge)(2.)], 1 + .75*(.75*2 + .25*6), rtol=1e-6)


@pytest.mark.parametrize("smoothing", [True, "full_tensor"])
def test_size_report_splits_only_the_common_thickness(smoothing):
    pieces = [cells((-1, -1, a), (7, 7, b)) for a, b in ((1, 3.25), (3, 5))]
    volumes, _ = reported(pieces, smoothing, 6)
    np.testing.assert_allclose(volumes, [36*(2 + .125), 36*(1.75 + .125)], rtol=1e-6)


def test_graded_box_corner_uses_both_axial_shares():
    grid = graded_slab_grid(grade_x=True)

    def edge(x):
        shape = cells((2.1875, -1, 2.1875), (x, 7, 3))
        return smoothed(grid, [(shape, 9.)], False, background=1.)[1][3, 3, 3]

    np.testing.assert_allclose([edge(x) for x in (2.9999, 3., 3.0001)], [5.4994, 5.5, 5.5006], rtol=1e-6)
    np.testing.assert_allclose(jax.grad(edge)(3.), 8*.75, rtol=1e-6)


def test_graded_corner_beyond_one_axis_has_zero_volume():
    grid = graded_slab_grid(grade_x=True)
    corner = cells((2.4375, .625, 3.), (4., 4., 5.)), 7.
    other = cells((1., 2.5, 1.), (5., 5., 5.)), 3.
    for order in ([corner], [corner, other], [other, corner]):
        edge = smoothed(grid, order, False, background=1.)[1][2, 0, 3]
        np.testing.assert_allclose(edge, 1., rtol=1e-6)


@SMOOTHERS
def test_cylinder_cap_gap_ignores_transverse_precision(full):
    gap = 2.**-19
    for number in (float, np.float32, jnp.float32):
        lower = Cylinder((number(3*H), 3*H, H), 2*H, 4*H)
        upper = Cylinder((3*H, 3*H, (5+gap)*H), 2*H, 4*H)
        edge = smoothed(uniform(6), [(lower, 100.), (upper, 100.)], full, background=1.)[2][3, 3, 3]
        np.testing.assert_allclose(edge, 1/(gap + (1-gap)/100), rtol=1e-6)


def test_distinct_float64_film_faces_beside_a_box():
    width = 2.**-31
    film = cells((-1, -1, 3.125), (7, 7, 3.125 + width))
    side = cells((-1, -1, -1), (3.25, 7, 7))
    with jax.enable_x64():
        edge = compute_smoothed_eps(uniform(6), [(film, 100.), (side, 3.)], dtype=np.float64)[1][3, 3, 3]
        np.testing.assert_allclose(edge, .75*3 + .25*(1 + 99*width), rtol=0, atol=1e-14)
