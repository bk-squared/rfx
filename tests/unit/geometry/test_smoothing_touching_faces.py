"""Smoothed permittivity where faces of two bodies touch, lie level or end where a cell ends.

The reference is the exact mix of an edge's own cell for flat faces: the media act side by side across the edge and
one after the other along it, each with its share of the cell.
"""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx import Box, Cylinder, Sphere
from rfx.geometry.mesh_import import MeshShape
from rfx.geometry.smoothing import compute_smoothed_eps, compute_smoothed_eps_nonuniform
from rfx.grid import Grid
from rfx.model.graded_grid import make_nonuniform_grid

LINE = np.array([1, .5, .5, 1, 1, .5, .5, 1])
HEIGHT = np.array([1, 1, .5, .5, .25, .25, .5, 1, 1])


def _box(low, high, unit):
    return Box(tuple(unit * v for v in low), tuple(unit * v for v in high))


def _cube(cells, unit=1e-3):
    return Grid(10e9, (cells * unit,) * 3, dx=unit, cpml_layers=0)


def _smoothed(grid, bodies):
    smooth = compute_smoothed_eps_nonuniform if hasattr(grid, "dx_arr") else compute_smoothed_eps
    return np.stack([np.asarray(v) for v in smooth(grid, bodies, 1., dtype=jnp.float32)])


def _exact(cells, bodies, component):
    parts, shares = [], []
    for a, width in enumerate(cells):
        node = np.concatenate([[0.], np.cumsum(width)[:-1]])
        before = np.concatenate([width[:1], width[:-1]])
        ends = (node, node + width) if a == component else (node - before / 2, node + width / 2)
        faces = {body[side][a] for body, _ in bodies for side in (0, 1)}
        cuts = [sorted({low, high, *(f for f in faces if low < f < high)}) for low, high in zip(*ends)]
        most = max(map(len, cuts))
        cuts = np.array([cut + [cut[-1]] * (most - len(cut)) for cut in cuts])
        parts.append((cuts[:, 1:] + cuts[:, :-1]) / 2)
        shares.append(np.diff(cuts) / (cuts[:, -1:] - cuts[:, :1]))
    x, y, z = (part.reshape(shape) for part, shape in zip(parts, ((-1, 1, 1), (1, -1, 1), (1, 1, -1))))
    eps = np.ones(tuple(part.size for part in parts))
    for (low, high), medium in bodies:
        here = True
        for a, place in enumerate((x, y, z)):
            here = here & (low[a] <= place) & (place < high[a])
        eps = np.where(here, medium, eps)
    eps = eps.reshape([n for part in parts for n in part.shape])
    across = [a for a in range(3) if a != component]
    letters = "aibjck"
    side = np.einsum(f"{letters},{','.join(letters[2 * a:2 * a + 2] for a in across)}->abc{letters[2 * component + 1]}",
                     eps, *(shares[a] for a in across))
    along = shares[component].reshape([-1 if a == component else 1 for a in range(3)] + [shares[component].shape[1]])
    return 1 / np.sum(along / side, axis=-1)


def _flush_boxes(rng, top):
    """Boxes with faces on quarter cells, most of them made from an earlier one by moving one or two faces."""
    bodies = []
    while len(bodies) < 3:
        if bodies and rng.random() < .75:
            low, high = map(list, bodies[rng.integers(len(bodies))][0])
            for a in rng.choice(3, rng.integers(1, 3), replace=False):
                if rng.random() < .3:
                    low[a], high[a] = high[a], min(top, high[a] + rng.integers(2, 9) / 4)
                else:
                    (low if rng.random() < .5 else high)[a] = rng.integers(int(4 * low[a]), int(4 * high[a]) + 1) / 4
        else:
            low = (rng.integers(0, int(4 * top) - 5, 3) / 4).tolist()
            high = [rng.integers(int(4 * v) + 2, int(4 * top) + 1) / 4 for v in low]
        if all(a < b for a, b in zip(low, high)):
            bodies.append(((tuple(low), tuple(high)), float(rng.choice([1., 2.5, 4., 9., 12.]))))
    return bodies


@pytest.mark.parametrize("graded", (False, True))
def test_flush_boxes_give_the_exact_mix(graded):
    for seed in range(60):
        rng = np.random.default_rng(seed)
        unit = (1e-3, 2e-4, 3e-4, 2.**-10)[seed % 4]
        cells = [LINE, LINE, HEIGHT] if graded else [np.ones(7)] * 3
        grid = (make_nonuniform_grid((LINE.sum() * unit,) * 2, HEIGHT * unit, unit, cpml_layers=0,
                                     dx_profile=LINE * unit, dy_profile=LINE * unit) if graded else _cube(6, unit))
        bodies = _flush_boxes(rng, 6.)
        found = _smoothed(grid, [(_box(low, high, unit), eps) for (low, high), eps in bodies])
        inner = tuple(slice(1, n - 2) for n in found.shape[1:])
        for component in range(3):
            np.testing.assert_allclose(found[component][inner], _exact(cells, bodies, component)[inner], rtol=2e-3,
                                       err_msg=f"seed {seed}, component {component}: {bodies}")


@pytest.mark.parametrize("unit", (2e-4, 1e-3, 3e-4, 1e-4))
def test_a_block_with_flush_sides_does_not_depend_on_the_unit(unit):
    def level(unit):
        return _smoothed(_cube(7, unit), [(_box((1, 1, 2), (4, 5, 5.5), unit), 3.),
                                          (_box((1, 1, 2.5), (3.5, 4.5, 5.5), unit), 12.)])
    np.testing.assert_allclose(level(unit), level(2.**-10), rtol=1e-5)


class _Plate(Box):
    """A Box under another name."""


@pytest.mark.parametrize("kind", (Box, _Plate, "mesh"), ids=("box", "subclass", "mesh"))
@pytest.mark.parametrize("graded", (False, True))
def test_a_rod_that_runs_into_a_later_plate_ends_at_it(graded, kind):
    grid = (make_nonuniform_grid((8e-3,) * 2, np.array([1, 1, .5, .5, .5, .5, 1, 1, 1, 1]) * 1e-3, 1e-3, cpml_layers=0)
            if graded else _cube(8))
    if kind == "mesh":
        solid = pytest.importorskip("trimesh").creation.box(extents=(7e-3, 7e-3, 1.3e-3))
        solid.apply_translation((4e-3, 4e-3, 3.65e-3))
        plate = MeshShape(solid)
    else:
        plate = kind((.5e-3, .5e-3, 3e-3), (7.5e-3, 7.5e-3, 4.3e-3))

    def rod(low, high):
        return Cylinder((4.3e-3, 4.1e-3, (low + high) / 2 * 1e-3), 1.7e-3, (high - low) * 1e-3, "z")
    drawn, cut = (_smoothed(grid, [(rod(.6, end), 9.), (plate, 2.5), (rod(3.6, 7), 9.)]) for end in (3.7, 3))
    np.testing.assert_allclose(drawn, cut, rtol=1e-5)


def test_a_box_that_ends_with_the_cell_fills_it():
    grid = make_nonuniform_grid((6e-3,) * 2, np.array([1, 1, .25, .25, .25, .25, 1, 1]) * 1e-3, 1e-3, cpml_layers=0)
    for low in (1.4999, 1.5):
        found = _smoothed(grid, [(_box((1, 1, low), (5, 5, 3), 1e-3), 9.)])
        np.testing.assert_allclose(found[0, 1, 1:5, 2], (5, 9, 9, 9), rtol=1e-6)


@pytest.mark.parametrize("moved", ("upper", "lower", "side"))
def test_the_gradient_at_a_level_face_is_a_slope_of_the_overlap(moved):
    """Of two level faces the derivative by one is that of the bodies pushed into each other, at every edge."""
    grid = _cube(6)

    def eps(shift):
        with_shift = {name: shift if name == moved else 0. for name in ("upper", "lower", "side")}
        board = Box((.7e-3, .6e-3, .3e-3), (5.2e-3, 5.3e-3, 1.3e-3 + with_shift["lower"]))
        patch = Box((1.6e-3, 1.7e-3, 1.3e-3 - with_shift["upper"]), (4.3e-3, 4.4e-3, 3.4e-3))
        beside = Box((4.3e-3 - with_shift["side"], 1.7e-3, 1.3e-3), (5.2e-3, 4.4e-3, 2.6e-3))
        return jnp.stack(compute_smoothed_eps(grid, [(board, 3.), (patch, 9.), (beside, 5.)], 1., dtype=jnp.float64))
    with jax.enable_x64():
        step = 1e-9
        value, slope = jax.jvp(eps, (jnp.asarray(0.),), (jnp.asarray(1.),))
        overlap = (eps(jnp.asarray(step)) - value) / step
        np.testing.assert_allclose(slope * 1e-3, overlap * 1e-3, atol=2e-5)
        assert moved == "lower" or np.max(np.abs(slope)) > 1e3


@pytest.mark.parametrize("graded", (False, True))
@pytest.mark.parametrize("top", (2.2, 2.6))
def test_a_compiled_call_with_one_moving_face_gives_the_plain_values(graded, top):
    """Two blocks stand on one plane inside a cell, and only the top of the second moves."""
    unit = 1e-3
    grid = make_nonuniform_grid((6 * unit, 6 * unit), unit * HEIGHT, unit, cpml_layers=0) if graded else _cube(6)

    def bodies(end):
        return [(_box((1, 1, 1.7), (3.3, 5, 4), unit), 3.), (Box((3.3 * unit, unit, 1.7 * unit), (5 * unit, 5 * unit, end)), 9.)]

    smooth = compute_smoothed_eps_nonuniform if graded else compute_smoothed_eps
    compiled = jax.jit(lambda end: smooth(grid, bodies(end), 1., dtype=jnp.float32))(jnp.float32(top * unit))
    np.testing.assert_allclose(np.stack([np.asarray(v) for v in compiled]), _smoothed(grid, bodies(top * unit)), rtol=2e-5)


@pytest.mark.parametrize("double", (False, True), ids=("float32", "float64"))
def test_a_compiled_call_gives_the_plain_values_of_two_boxes_of_one_traced_size(double):
    """All faces are formed from one traced number, and both boxes reach into the cells between them."""
    grid, unit = Grid(20e9, (4e-3, 5.5e-3, 5.5e-3), dx=5e-4, cpml_layers=0), 5e-4

    def eps(size, dtype=jnp.float64 if double else jnp.float32):
        half = .28 * 11 * unit * size
        low, high = 5.5 * unit - half, 5.5 * unit + half
        return jnp.stack(compute_smoothed_eps(
            grid, [(Box((3 * unit, low, low), (5 * unit, high, high)), 3.),
                   (Box((3 * unit, low + 7 * unit, low), (5 * unit, high + 7 * unit, high)), 4.)], 1., dtype=dtype))
    with jax.enable_x64(double):
        both = jax.jit(lambda size: jax.jvp(eps, (size,), (jnp.ones_like(size),)))
        for size in (.93, .97, 1.013, 1.021, 1.05, 1.07):
            found, slope = both(jnp.asarray(size))
            np.testing.assert_allclose(found, eps(size), rtol=1e-9 if double else 3e-5)
            if double:
                np.testing.assert_allclose(slope, (eps(size + 1e-6) - eps(size - 1e-6)) / 2e-6, atol=2e-5)


@pytest.mark.parametrize("double, beside", ((False, False), (True, True)), ids=("float32 two rods", "float64 a block beside"))
def test_a_traced_joint_at_the_end_of_a_cell_leaves_the_cell_to_the_rod_that_fills_it(double, beside):
    """The next rod enters the cell by a rounding error only."""
    unit, dtype = 1e-3, jnp.float64 if double else jnp.float32

    def eps(size):
        joint = 2.55 * unit + 1.95 * unit * size
        ends = (.6 * unit, joint, 4.), (joint, 6.6 * unit, 2.2)
        bodies = [(Cylinder((3.75 * unit, 3.09 * unit, (low + high) / 2), 2.08 * unit, high - low, "z"), medium)
                  for low, high, medium in ends]
        if beside:
            bodies.insert(1, (_box((5.65, 4.17, .3), (6.5, 4.67, 6.7), unit), 6.5))
        return jnp.stack(compute_smoothed_eps(_cube(7), bodies, 1., dtype=dtype))
    with jax.enable_x64(double):
        np.testing.assert_allclose(jax.jit(eps)(jnp.asarray(1., dtype)), eps(1.), rtol=1e-6 if double else 2e-4)


def test_a_compiled_call_ends_where_a_board_meets_many_images_of_a_block():
    """For the sign of each end XLA walked 2 to the power of 25 steps: more than 90 s to compile, now 13 s."""
    unit = 1e-3
    grid = Grid(10e9, (9 * unit,) * 3, dx=unit, cpml_layers=0, cpml_axes="", periodic_axes="x")

    def eps(size):
        block = Box((1.2 * unit, 1.3 * unit, 3 * unit), (4.4 * unit * size, 4.6 * unit, 3.6 * unit))
        return jnp.stack(compute_smoothed_eps(grid, [(_box((0, 0, 2), (9, 9, 3), unit), 4.), (block, 9.8)], 1.,
                                              dtype=jnp.float32))
    compiled = jax.jit(eps)
    for size in (1.01, .955, 1.13):
        np.testing.assert_allclose(compiled(jnp.float32(size)), eps(size), rtol=2e-4)


@pytest.mark.parametrize("last, edge, value", [
    ("board", (2, 2, 3, 2), 1.3565835), ("rod", (2, 2, 3, 2), 1.6501), ("block", (1, 4, 2, 3), 1.126),
    ("block below", (1, 2, 4, 3), 1.7343)])
def test_a_body_that_only_touches_a_cell_leaves_it_alone_in_a_compiled_call(last, edge, value):
    """By rounding it held 7e-9 of the cells below it, and the smoothed side of the body there was lost: 1.0 for 1.36."""
    unit = 1e-3

    def eps(size):
        if last == "board":
            bodies = [(_rod(3.5, 3.5, 1.2, 1, 3.7), 4.), (_box((1.5, 1.5, 3), (5.5, 5.5, 4.4 * size), unit), 2.5)]
        elif last == "rod":
            block = Box((1.95 * unit, 2.712 * unit, unit), (3.558 * unit, 4.32 * unit * size, 5 * unit))
            bodies = [(block, 2.5), (_rod(2.733, 3.335, 1.856, 3, 5.438), 4.)]
        elif last == "block":
            bodies = [(_rod(3.5, 3.5, 1, 2, 5), 9.8), (_box((1.5, 2, 4.5), (5, 4.5, 6.5), unit), 4.),
                      (_box((3.5, 2.5, 3.5 * size), (4.5, 6, 6.5), unit), 2.2), (_box((3, 3, 2.5), (4.5, 6.5, 5.5), unit), 6.5)]
        else:
            bodies = [(_rod(3.5, 3.8, 1.5, 1, 3), 12.), (_box((2.5, 4.5, 3), (3.5, 6.5, 6.6 * size), unit), 9.8),
                      (_rod(3.5, 3.5, 1.5, 1.5, 5), 2.2)]
        return jnp.stack(compute_smoothed_eps(_cube(7), bodies, 1., dtype=jnp.float32))
    plain = eps(.97)
    np.testing.assert_allclose(plain[edge], value, rtol=1e-4)
    np.testing.assert_allclose(jax.jit(eps)(jnp.float32(.97)), plain, rtol=2e-4)


def test_a_board_drawn_from_far_below_the_grid_reads_its_top_as_exactly_as_before():
    """The far end, 100,000 cells away, counted as rounding of the near one: 1.36 for 1.01."""
    unit = 1e-3

    def eps(size):
        board = Box((1.5 * unit, 1.5 * unit, -1e5 * unit), ((3.5 + 2 * size) * unit, 5.5 * unit, 3.01 * unit))
        return jnp.stack(compute_smoothed_eps(_cube(7), [(_rod(3.5, 3.5, 1.2, 1.2, 5.2), 4.), (board, 2.5)], 1.,
                                              dtype=jnp.float32))
    np.testing.assert_allclose(jax.jit(eps)(jnp.float32(.97)), eps(.97), rtol=6e-3)


def test_a_patch_on_a_substrate_without_an_end_never_gives_less_than_vacuum():
    """The sum that keeps the slope of a touching face gave -3.1 between a substrate of 4 and a patch of 9.8."""
    unit, far = 1e-3, 1e9

    def eps(size):
        patch = Box((1.2 * unit, 1.5 * unit, 2.3 * unit), (5.1 * size * unit, 5.2 * unit, 2.8 * unit))
        return jnp.stack(compute_smoothed_eps(_cube(7), [(Box((-far,) * 3, (far, far, 2.3 * unit)), 4.), (patch, 9.8)],
                                              1., dtype=jnp.float32))
    compiled = np.asarray(jax.jit(eps)(jnp.float32(.97)))
    assert compiled.min() > .999 and compiled.max() < 9.801


def test_a_body_drawn_a_period_away_between_two_touching_bodies_is_the_one_in_the_cell():
    """The second body ran on through the first one and painted over it: 2.5 instead of 4.0 on this edge (#4020)."""
    unit = 1e-3
    grid = Grid(10e9, (12 * unit, 8 * unit, 4 * unit), dx=unit, cpml_layers=0, periodic_axes="x")
    first, second = (_box((1, 1, 1), (7, 7, 3), unit), 4.), (_box((7, 2, 1), (10, 6, 3), unit), 4.)

    def eps(size, turns):
        x = 12 * turns
        block = Box(((x + 2.5) * unit, 2.5 * unit, unit), ((x + 4) * unit, 4 * size * unit, 3 * unit))
        return jnp.stack(compute_smoothed_eps(grid, [first, (block, 10.), second], 1., dtype=jnp.float32))
    inside = eps(1., 0)
    assert inside[0, 3, 4, 1] == pytest.approx(.5 * (.5 * 10 + .5 * 4) + .5, rel=1e-5)
    for turns in (-1, 1):
        np.testing.assert_allclose(eps(1., turns), inside, rtol=1e-5)
    np.testing.assert_allclose(jax.jit(lambda size: eps(size, 1))(jnp.float32(1.)), inside, rtol=2e-4)


def test_the_top_of_a_rod_that_only_touches_a_cell_keeps_its_slope_in_a_compiled_call():
    """The top is a millionth of a cell above the end of a cell; without the cells it touches the slope is 0 there."""
    def total(top):
        rod = Cylinder((3.5e-3, 3.4e-3, (1e-3 + top) / 2), 1.7e-3, top - 1e-3, "z")
        return sum(jnp.sum(eps) for eps in compute_smoothed_eps(_cube(7), [(rod, 4.)], 1., dtype=jnp.float32))
    rise = (float(total(3.501e-3)) - float(total(3.5e-3))) / 1e-6
    np.testing.assert_allclose(jax.jit(jax.grad(total))(jnp.float32(3.500001e-3)), rise, rtol=.06)


def test_a_compiled_call_ends_where_the_images_of_a_wide_body_cover_a_joint():
    """25 images of the body between the two rods may cover the lower one; each named the end before it twice."""
    unit = 1e-3
    grid = Grid(10e9, (7 * unit,) * 3, dx=unit, cpml_layers=0, cpml_axes="", periodic_axes="xy")
    low, high = (_rod(3.5, 3.5, 1.2, 1, 3.7), 4.), (_rod(3.5, 3.5, 1.2, 3.6, 6), 9.)

    def eps(size):
        between = Sphere((3.5 * unit, 3.5 * unit, 3.4 * unit), 2 * unit * size), 2.5
        return jnp.stack(compute_smoothed_eps(grid, [low, between, high], 1., dtype=jnp.float32))
    np.testing.assert_allclose(jax.jit(eps)(jnp.float32(.97)), eps(.97), rtol=2e-4)


def test_a_rod_that_starts_where_a_cell_does_reads_there_like_an_undivided_one():
    """The joint of two rods lies on the end of a cell that a box beside their rim shares."""
    unit = 1e-3
    box = _box((.8315613868415921, .3, 4.151723769248558), (1.7981549460420625, 6.7, 5.283849507563862), unit)

    def eps(size, pieces):
        rods = [(Cylinder((3.0421051441437097 * unit, (low + high) / 2 * unit, 3.0223000608236226 * unit),
                          1.4040983940583078 * unit * size, (high - low) * unit, "y"), medium)
                for low, high, medium in pieces]
        return jnp.stack(compute_smoothed_eps(_cube(7), [*rods[:-1], (box, 4.02), rods[-1]], 1., dtype=jnp.float32))
    size, two, one = 1.0946920549532826, ((.6, 2.5, 12.), (2.5, 6.6, 6.54)), ((.6, 6.6, 6.54),)
    plain = eps(size, two)
    np.testing.assert_allclose(jax.jit(lambda size: eps(size, two))(jnp.float32(size)), plain, rtol=2e-4)
    np.testing.assert_allclose(plain[:, :, 3:], eps(size, one)[:, :, 3:], rtol=1e-6)


def _rod(x, y, radius, low, high):
    return Cylinder((x * 1e-3, y * 1e-3, (low + high) * 5e-4), radius * 1e-3, (high - low) * 1e-3, "z")


@pytest.mark.parametrize("between", ("pin", "block"))
def test_a_body_beside_the_edge_leaves_two_rods_end_to_end(between):
    """Within the two means of the cell; a pin that touches neither rod changes nothing at their common side."""
    low, high = (_rod(4, 4, 2, 1, 4), 4.), (_rod(4, 4, 2, 4, 7), 9.8)
    if between == "pin":
        pin = _rod(6, 6, .7, .5, 7.5), 2.5
        eps, alone = (_smoothed(_cube(8), bodies)[0, 5, 5, 4] for bodies in ([low, pin, high], [pin, low, high]))
        assert eps == alone and 2.605 < eps < 5.223
    else:
        eps = _smoothed(_cube(8), [low, (_box((5, .5, 2), (7.5, 7.5, 4), 1e-3), 2.5), high])
        assert 2.649 < eps[1, 5, 2, 4] < 5.084


@pytest.mark.parametrize("body,component,edge,limits", (
    (_rod(5.5, 6, 1, 2, 4), 1, (5, 5, 4), (2.70, 4.99)),
    (_rod(4.5, 6, 1.6, 2, 4), 0, (5, 5, 4), (2.44, 4.87)),
    (Sphere((5.5e-3, 5.5e-3, 3e-3), 1.2e-3), 1, (5, 5, 4), (2.73, 4.94))), ids=("rod", "wider rod", "ball"))
def test_a_round_body_covers_only_what_it_holds(body, component, edge, limits):
    """The first rod still shows in this cell beside the round body, so the side of the two rods counts."""
    eps = _smoothed(_cube(8), [(_rod(4, 4, 2, 1, 4), 4.), (body, 2.5), (_rod(4, 4, 2, 4, 7), 9.8)])[component][edge]
    assert limits[0] < eps < limits[1]


@pytest.mark.parametrize("cover", (_rod(4, 4, 2.4, 2, 5), Sphere((4e-3, 4e-3, 3.5e-3), 2.9e-3)), ids=("wider rod", "ball"))
def test_a_round_body_that_holds_the_end_of_a_rod_ends_it(cover):
    """The rod ends inside the cover, so where it ends there does not matter."""
    full, cut = (_smoothed(_cube(9), [(_rod(4, 4, 1.7, 1, top), 4.), (cover, 1.), (_rod(4, 4, 1.7, 5, 8), 9.8)])
                 for top in (5, 4))
    np.testing.assert_allclose(full[:, :, :, 5], cut[:, :, :, 5], rtol=1e-6)


def test_a_long_rod_with_a_plate_through_it_is_two_rods():
    """A short rod inside a long one is read with the part of the long one that the plate leaves in contact with it."""
    plate, short = (_box((1, 1, 4.2), (7, 7, 4.6), 1e-3), 1.), (_rod(4, 4, 1.7, 4.5, 5.2), 2.2)
    long, parts = (_rod(4, 4, 1.7, 1, 8), 12.), [(_rod(4, 4, 1.7, 1, 4.2), 12.), (_rod(4, 4, 1.7, 4.6, 8), 12.)]
    eps, same = (_smoothed(_cube(9), bodies)[0, 5, 4, 5] for bodies in ([long, plate, short], [*parts, plate, short]))
    assert eps == pytest.approx(same, rel=1e-6)
    assert 1.796 < eps < 3.795


@pytest.mark.parametrize("unit", (1e-3, 3e-4, 2e-4))
def test_a_rod_that_ends_where_the_cell_begins_is_not_in_it(unit):
    box, rod = ((2, .5, .5), (4, 4.6, 3.2)), Cylinder((2.6 * unit, 3 * unit, 1.4 * unit), 2.1 * unit, 2.2 * unit, "z")
    eps = _smoothed(_cube(6, unit), [(_box(*box, unit), 4.), (rod, 9.8)])
    assert eps[1, 2, 4, 3] == pytest.approx(_exact([np.ones(6)] * 3, [(box, 4.)], 1)[2, 4, 3], rel=1e-5)
