"""A rod inside a box of its own medium changes nothing, however its ends are rounded when it is carried on."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx import Box, Cylinder, Sphere
from rfx.geometry.smoothing import _medium_groups, compute_smoothed_eps
from rfx.grid import Grid

H = 2.**-10


def _at(*values):
    return tuple(v * H for v in values)


BOX = Box(_at(0.6197927056666004, 0.4145118043252464, 1.9251913028578664),
          _at(5.391720991670641, 5.658441531219462, 5.627217617894044)), 4.5
ROD = Cylinder(_at(2.7946603109876054, 2.625031252257422, 4.445622680229328), 0.7842629218626127 * H, 3.6 * H, "x"), 4.5
BALL = Sphere(_at(2.767853425316685, 2.7390792940901565, 2.9752425514588055), 2.13586539011879 * H), 2.


@pytest.mark.parametrize("first", [(BOX, ROD), (ROD, BOX)], ids=["box-rod", "rod-box"])
@jax.enable_x64()
def test_a_hidden_rod_leaves_no_trace_beside_another_body(first):
    grid = Grid(1e9, (7 * H,) * 3, dx=H, cpml_layers=0)

    def edges(bodies):
        return jnp.stack(compute_smoothed_eps(grid, bodies, dtype=jnp.float64))

    alone = edges([BOX, BALL])
    np.testing.assert_array_equal(edges([*first, BALL]), alone)
    traced = jax.jit(lambda q: edges([(Cylinder(s.center, s.radius * q, s.height, s.axis), e) if s is ROD[0] else (s, e)
                                      for s, e in (*first, BALL)]))(jnp.float64(1.))
    np.testing.assert_allclose(traced, alone, rtol=1e-12)


@jax.enable_x64()
def test_random_hidden_rods_are_all_left_out():
    grid, kept = Grid(1e9, (7 * H,) * 3, dx=H, cpml_layers=0), []
    for seed in range(60):
        r = np.random.default_rng(seed)
        low, high, axis = r.uniform(.3, 1.5, 3), r.uniform(5., 6.7, 3), int(r.integers(3))
        radius = r.uniform(.3, 1.2)
        center = [r.uniform(lo + 1.3, hi - 1.3) for lo, hi in zip(low, high)]
        length = 2 * r.uniform(.2, .9) * min(center[axis] - low[axis], high[axis] - center[axis])
        bodies = [(Box(_at(*low), _at(*high)), 4.5), (Cylinder(_at(*center), radius * H, length * H, "xyz"[axis]), 4.5)]
        if len(_medium_groups(bodies, grid).declared) != 1:
            kept.append(seed)
    assert not kept, f"{len(kept)} of 60 hidden rods are still read"
