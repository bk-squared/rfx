"""The gradient of a smoothed permittivity by a body whose axis or centre is on a sample, and by a cell width."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx import Box, Cylinder, Sphere
from rfx.geometry.smoothing import compute_smoothed_eps, compute_smoothed_eps_nonuniform
from rfx.grid import Grid
from rfx.model.graded_grid import make_nonuniform_grid


@pytest.mark.parametrize("body", [
    lambda q, h: Cylinder(((3. + q) * h, 3 * h, 3.2 * h), 1.6 * h, 2.4 * h, "z"),
    lambda q, h: Cylinder(((3. + q) * h, 3.2 * h, 3 * h), 1.6 * h, 2.4 * h, "y"),
    lambda q, h: Cylinder((3.2 * h, (3. + q) * h, 3 * h), 1.6 * h, 2.4 * h, "x"),
    lambda q, h: Sphere(((3.5 + q) * h, 3 * h, 3 * h), 1.6 * h)], ids=["rod-z", "rod-y", "rod-x", "ball"])
@jax.enable_x64()
def test_place_gradient_with_a_sample_on_the_axis_or_centre(body):
    """The distance to the axis has no slope there, and no slope is needed: the surface is far from that sample."""
    h = 1e-3
    grid = Grid(10e9, (7 * h,) * 3, dx=h, cpml_layers=0)
    weights = jnp.asarray(np.random.default_rng(0).uniform(size=(3, *grid.shape)))

    def total(q):
        return jnp.sum(weights * jnp.stack(compute_smoothed_eps(grid, [(body(q, h), 4.)], dtype=jnp.float64)))

    step = 1e-6
    slope = (float(total(step)) - float(total(-step))) / (2 * step)
    for read in (jax.grad, jax.jacfwd):
        np.testing.assert_allclose(jax.jit(read(total))(jnp.float64(0.)), slope, rtol=1e-6)


@pytest.mark.parametrize("told", [dict(nominal_h_max=1.3e-3), {}], ids=["largest cell", "no number"])
@pytest.mark.parametrize("layers,walls", [(1, {"x_lo"}), (2, set())], ids=["wall", "joint"])
def test_gradient_by_a_cell_width_beside_a_wall_or_a_joint(layers, walls, told):
    """Nothing told the largest cell of a traced mesh there, and the call stopped with a TypeError (#4020)."""
    h = 1e-3
    bodies = [(Box((h, h, -h), (3 * h, 3 * h, 2 * h)), 7.), (Box((h, h, 2 * h), (3 * h, 3 * h, 4 * h)), 5.)][:layers]

    def total(change):
        cells = h * jnp.stack([jnp.asarray(v, jnp.float32) for v in (1., 1., .75 + change, 1.25 - change, 1., 1.)])
        grid = make_nonuniform_grid((4 * h, 4 * h), cells, h, cpml_layers=0, cpml_axes="", pmc_faces=walls)
        return sum(jnp.sum(e) for e in compute_smoothed_eps_nonuniform(grid, bodies, 1., dtype=jnp.float32, **told))
    step = 2e-3
    slope = (float(total(step)) - float(total(-step))) / (2 * step)
    _, tangent = jax.jvp(total, (jnp.float32(0.),), (jnp.float32(1.),))
    np.testing.assert_allclose(tangent, slope, rtol=1e-2)
