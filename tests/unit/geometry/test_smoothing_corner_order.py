"""A round body at the common corner of boxes that lie end to end.

An edge there can be layered along two cut axes. The first axis that claims it keeps it, in the order in which its
own component meets the partners, so the order of painting decides the reading. The same drawing with a fixed size
is the reference.
"""
import warnings
from itertools import permutations, product

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx import Box, Cylinder, Sphere
from rfx.geometry.smoothing import compute_smoothed_eps
from rfx.grid import Grid

H = 2.**-10


def _edges(bodies):
    grid = Grid(1e9, (9*H,) * 3, dx=H, cpml_layers=0)
    return jnp.stack(compute_smoothed_eps(grid, bodies, dtype=jnp.float64))


def _three_boxes(order, radius):
    x, z = 4.2, 4.3
    ends = {"A": ((1., 1.), (x, z), 3.), "B": ((1., z), (x, 7.4), 6.), "C": ((x, 1.), (7.4, z), 10.)}
    boxes = [(Box((lo[0]*H, 2.3*H, lo[1]*H), (hi[0]*H, 6.6*H, hi[1]*H)), eps)
             for lo, hi, eps in (ends[k] for k in order)]
    return [(Cylinder((5.1*H, 4.4*H, 5.1*H), radius*H, 7*H, "y"), 2.), *boxes]


@pytest.mark.parametrize("order", ["".join(p) for p in permutations("ABC")])
@jax.enable_x64()
def test_three_boxes_in_every_order_of_painting(order):
    def edges(radius):
        return _edges(_three_boxes(order, radius))

    q, step = 1.13, 1e-6
    value, slope = jax.jit(lambda r: jax.jvp(edges, (r,), (jnp.ones_like(r),)))(jnp.float64(q))
    fixed = np.asarray(edges(q))
    quotient = (np.asarray(edges(q + step)) - np.asarray(edges(q - step))) / (2 * step)
    np.testing.assert_allclose(value, fixed, atol=1e-12 * np.max(fixed), rtol=0, equal_nan=False)
    np.testing.assert_allclose(slope, quotient, atol=1e-6 * np.max(np.abs(quotient)), rtol=0, equal_nan=False)


def _rod_in_one_solid(order):
    """A rod and a box of one medium, painted one after the other: the traced radius moves faces of the box too.

    Which neighbours that box meets, and along which axis first, is then known only in the program.
    """
    x, y, z = 4.5, 5., 4.63
    ends = {"L": ((x, y, 1.34), (7.27, 7.35, z), 6.), "S": ((x, 1.77, z), (7.27, y, 7.24), 4.5),
            "U": ((x, y, z), (7.27, 7.35, 7.24), 6.)}

    def bodies(radius):
        drawn: dict = {k: (Box(tuple(v*H for v in lo), tuple(v*H for v in hi)), eps) for k, (lo, hi, eps) in ends.items()}
        drawn["R"] = (Cylinder((4.98*H, 5.18*H, 4.95*H), radius*H, 6*H, "z"), 6.)
        return [drawn[k] for k in order]
    return bodies


@pytest.mark.parametrize("order", ("LSRU", "RLSU", "USRL", "SLUR"))
@jax.enable_x64()
def test_a_rod_and_a_box_of_one_solid_at_a_corner(order):
    bodies, radius = _rod_in_one_solid(order), 1.99
    fixed = np.asarray(_edges(bodies(radius)))
    traced = np.asarray(jax.jit(lambda q: _edges(bodies(q)))(jnp.float64(radius)))
    np.testing.assert_allclose(traced, fixed, atol=1e-12 * np.max(fixed), rtol=0, equal_nan=False)


@jax.enable_x64()
def test_components_that_meet_their_axes_in_no_common_order():
    """The body at the centre meets x before y for one component and y before x for the two others (rfx-core's drawing)."""
    boxes = [((3.456649, 3.283522, 1.409937), (3.79098, 3.945683, 2.687991), 2.),
             ((1.080111, 1.251853, 1.196978), (3.456649, 3.283522, 2.687991), 10.),
             ((3.79098, .648678, 1.409937), (5.07793, 3.283522, 2.687991), 2.),
             ((3.456649, 1.251853, 1.409937), (3.79098, 3.283522, 2.687991), 2.),
             ((3.456649, .848264, 2.687991), (3.79098, 3.283522, 3.509637), 2.)]
    grid = Grid(1e9, (7*H,) * 3, dx=H, cpml_layers=0)

    def edges(radius):
        rod = Cylinder((4.021344*H, 4.099512*H, 3.122574*H), radius*H, 3*H, "x")
        return jnp.stack(compute_smoothed_eps(grid, [(rod, 2.5), *(
            (Box(tuple(v*H for v in lo), tuple(v*H for v in hi)), eps) for lo, hi, eps in boxes)], dtype=jnp.float64))

    fixed = np.asarray(edges(1.060651))
    traced = np.asarray(jax.jit(edges)(jnp.float64(1.060651)))
    np.testing.assert_allclose(traced, fixed, atol=1e-12 * np.max(fixed), rtol=0, equal_nan=False)


def random_corner(seed, one_solid=False):
    """Three to five of the eight boxes around one point, and a round body near it, in a random order.

    With ``one_solid`` the round body has the medium of the box painted before or after it.
    """
    rng = np.random.default_rng(seed)
    corner = np.where(rng.random(3) < .3, rng.integers(8, 11, 3) / 2, rng.uniform(3.8, 5.2, 3))
    low, high = rng.uniform(.6, 2.4, 3), rng.uniform(6.8, 8.4, 3)
    octants = list(product(range(2), repeat=3))
    while True:
        chosen = [octants[k] for k in rng.choice(8, int(rng.integers(3, 6)), replace=False)]
        if sum(sum(a != b for a, b in zip(p, o)) == 1 for p in chosen for o in chosen) >= 4:
            break
    media = rng.choice([2., 3., 4.5, 6., 10.], len(chosen))
    center = corner + rng.uniform(-1., 1., 3)
    kind, radius, eps = rng.choice(["x", "y", "z", "sphere"]), rng.uniform(.8, 2.2), float(rng.choice([1.5, 2., 6., 12.]))
    order = rng.permutation(len(chosen) + 1)
    if one_solid:
        at = int(np.argmax(order == len(chosen)))
        eps = float(media[order[at - 1 if at else 1]])

    def bodies(q):
        drawn = [(Box(tuple((corner[a] if side else low[a]) * H for a, side in enumerate(octant)),
                      tuple((high[a] if side else corner[a]) * H for a, side in enumerate(octant))), float(medium))
                 for octant, medium in zip(chosen, media)]
        middle = tuple(center * H)
        drawn.append((Sphere(middle, q*H) if kind == "sphere" else Cylinder(middle, q*H, 6*H, str(kind)), eps))
        return [drawn[k] for k in order]
    return bodies, radius


@jax.enable_x64()
def corner_gap(seed, one_solid=False):
    bodies, radius = random_corner(seed, one_solid)
    fixed = np.asarray(_edges(bodies(radius)))
    traced = np.asarray(jax.jit(lambda q: _edges(bodies(q)))(jnp.float64(radius)))
    return np.max(np.abs(traced - fixed)) / np.max(fixed)


@pytest.mark.parametrize("seed", (0, 1, 2, 3, 1007))
def test_random_corners(seed):
    assert corner_gap(seed) < 1e-12


@pytest.mark.parametrize("order", [(0, 1, 2, 3), (2, 0, 1, 3)])
def test_a_traced_rod_in_one_solid_asks_for_no_precision_that_is_off(order):
    """A user in single precision reads no warning about float64 for a drawing that they did not write in it."""
    h, grid = 1e-3, Grid(1e9, (9e-3,) * 3, dx=1e-3, cpml_layers=0)

    def box(low, high, eps):
        return Box(tuple(v * h for v in low), tuple(v * h for v in high)), eps

    def edges(radius):
        bodies = [box((4.5, 5., 1.34), (7.27, 7.35, 4.63), 6.), box((4.5, 1.77, 4.63), (7.27, 5., 7.24), 4.5),
                  (Cylinder((4.98 * h, 5.18 * h, 4.95 * h), radius * h, 6 * h, "z"), 6.),
                  box((4.5, 5., 4.63), (7.27, 7.35, 7.24), 6.)]
        return jnp.stack(compute_smoothed_eps(grid, [bodies[i] for i in order], dtype=jnp.float32))
    with jax.enable_x64(False), warnings.catch_warnings():
        warnings.filterwarnings("error", message="Explicitly requested dtype")
        jax.make_jaxpr(edges)(jnp.float32(1.99))
