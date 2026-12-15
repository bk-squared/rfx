"""Dielectric contact on the smoother's node and centre lines."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx import Box, Cylinder, Sphere
from rfx.geometry import _smoothing_slabs
from rfx.geometry.node_tensor import compute_node_tensor_eps
from rfx.geometry.rasterize_grid import coords_from_nonuniform_grid, coords_from_uniform_grid
from rfx.geometry.smoothing import (
    _line_interval, compute_smoothed_eps, compute_smoothed_eps_nonuniform,
)
from rfx.grid import Grid
from rfx.model.graded_grid import make_nonuniform_grid


def drawing(offset, inset=0.):
    h = 1.5e-5
    grid = Grid(1e12, (20*h, 20*h, 40*h), dx=h, cpml_layers=0)
    z = coords_from_uniform_grid(grid).z
    low, high = z[7] + offset*h, z[13] + (offset if not inset else -offset)*h
    slab = Box(((4+inset)*h, (4+inset)*h, low), ((16-inset)*h, (16-inset)*h, high))
    hole = Cylinder((10*h, 10*h, (low+high)/2), 2.3*h, high-low+4*h)
    return grid, [(slab, 11.7), (hole, 1.)]


def check_mirror(yee, full, axis, total, indices, period=None):
    def reflect(shift=0):
        reflected = total - indices - shift
        return reflected if period is None else reflected % period

    for diagonal in (yee, full):
        for a, values in enumerate(diagonal):
            data = np.asarray(values)
            np.testing.assert_allclose(data.take(indices, axis), data.take(reflect(a == axis), axis),
                                       rtol=0, atol=1e-6)
    tensors = np.asarray(full.nodes.triplets)
    signs = np.arange(8) ^ (4 >> axis)
    reflection = np.eye(3)
    reflection[axis, axis] = -1
    other = tensors[signs].take(reflect(), axis+1)
    np.testing.assert_allclose(tensors.take(indices, axis+1), reflection @ other @ reflection,
                               atol=1e-6, rtol=0)


@pytest.mark.parametrize('offset', [0., .5], ids=['nodes', 'centres'])
def test_hole_crossing_slab(offset):
    grid, shapes = drawing(offset)
    yee = compute_smoothed_eps(grid, shapes, dtype=np.float32)
    full = compute_node_tensor_eps(grid, shapes)
    check_mirror(yee, full, 2, int(20+2*offset), np.arange(5, 16))
    if offset:
        np.testing.assert_allclose(yee[2][8, 9, 7], 1.699967, atol=1e-6)
    else:
        np.testing.assert_allclose(yee[0][7, 9, 7], 4.207687, atol=1e-6)
        np.testing.assert_allclose(full[0][9, 7, 7], 6.340840, atol=1e-6, rtol=0)
        bare = (11.7+1)/2
        np.testing.assert_allclose(full[0][9, 7, 7], bare, rtol=0,
                                   atol=.00916 + np.spacing(np.float32(bare))/2)
        np.testing.assert_allclose(full[2][8, 8, 7], 11.358387, atol=1e-6)
        assert full[2][8, 8, 6] == 1.


@pytest.mark.parametrize('upper', [False, True])
def test_ordinary_face_derivative(upper):
    h = 2.**-10
    grid = Grid(1e9, (6*h,)*3, dx=h, cpml_layers=0)

    def sample(z):
        low, high = (-1., z) if upper else (z, 1.)
        slab = Box((-1., -1., low), (1., 1., high))
        return compute_smoothed_eps(grid, [(slab, 4.)], dtype=np.float64)[0][3, 3, 3]

    with jax.enable_x64():
        z, step = 3*h, h/1024
        value, derivative = jax.jvp(sample, (z,), (1.,))
        np.testing.assert_allclose(value, 2.5)
        np.testing.assert_allclose(derivative, (3 if upper else -3)/h)
        for delta in (-step, step):
            np.testing.assert_allclose((sample(z+delta) - value)/delta, derivative, rtol=1e-9)


def assert_bytes(expected, actual):
    assert jax.tree.structure(expected) == jax.tree.structure(actual)
    for a, b in zip(jax.tree.leaves(expected), jax.tree.leaves(actual)):
        assert (a.dtype, a.shape, np.asarray(a).tobytes()) == (b.dtype, b.shape, np.asarray(b).tobytes())


@pytest.mark.parametrize('offset', [.25, 1e-9])
def test_off_plane_uses_uncorrected_arithmetic(monkeypatch, offset):
    """The static inset can disappear in float32 even in a permittivity JVP."""
    from rfx.geometry._smoothing_contact import ContactGrid

    grid, shapes = drawing(offset, inset=.25)

    def yee(eps):
        pairs = [(shapes[0][0], eps), shapes[1]]
        return compute_smoothed_eps(grid, pairs, dtype=np.float32)

    def evaluate():
        return (compute_node_tensor_eps(grid, shapes), yee(11.7),
                jax.jvp(yee, (jnp.float32(11.7),), (jnp.float32(1),)))

    with jax.enable_x64(False):
        actual = evaluate()
        monkeypatch.setattr(ContactGrid, 'contact', lambda *args: None)
        assert_bytes(evaluate(), actual)


def test_graded_face_weights():
    h = 2.**-10
    dz = h*np.array([1., 1., .75, 1.25, 1., 1., 1.25, .75, 1., 1.])
    grid = make_nonuniform_grid((10*h, 10*h), dz, h, cpml_layers=0, cpml_axes='')
    z = coords_from_nonuniform_grid(grid).z
    slab = Box((-1., -1., z[3]), (1., 1., z[7]))
    hole = Cylinder((4.5*h, 5*h, z[5]), 1.875*h, 9*h)
    shapes = [(Box((-1.,)*3, (1.,)*3), 2.), (slab, 10.), (hole, 1.)]
    yee = compute_smoothed_eps_nonuniform(grid, shapes, dtype=np.float32)
    full = compute_node_tensor_eps(grid, shapes)
    check_mirror(yee, full, 2, 10, np.arange(2, 9))
    outside = (2*dz[2] + 10*dz[3]) / (dz[2]+dz[3])
    np.testing.assert_allclose(yee[0][4, 3, 3], .375 + .625*outside, rtol=1e-6)


def test_periodic_image_and_slab_halo(monkeypatch):
    h = 2.**-10
    grid = Grid(1e9, (10*h,)*3, dx=h, cpml_layers=0, periodic_axes='x')
    slab = Box((-2*h, -1., -1.), (2*h, 1., 1.))
    hole = Cylinder((0., 4.5*h, 5*h), 1.875*h, 8*h, axis='x')
    shapes = [(slab, 9.), (hole, 1.)]

    def evaluate():
        return compute_smoothed_eps(grid, shapes, dtype=np.float32), compute_node_tensor_eps(grid, shapes)

    yee, full = evaluate()
    check_mirror(yee, full, 0, 0, np.arange(10), period=10)
    np.testing.assert_allclose(yee[1][8, 4, 3], .375 + .625*(1+9)/2, rtol=1e-6)
    monkeypatch.setattr(_smoothing_slabs, 'slab_width', lambda shape: 3)
    assert_bytes((yee, full), evaluate())


def test_sphere_tangent_stays_a_point():
    sphere = Sphere((0., 0., 0.), 1.)
    lo, hi = _line_interval(np, sphere, (1., 0., 0.), (0., 0., 1.), 2.)
    assert lo == hi == 0.


@pytest.mark.parametrize('x,y', [(5., 0.), (3., 4.)])
def test_wall_generator_under_a_cap(x, y):
    """A z-directed line lies on the radial wall. Its two sides are air and glass."""
    h = 2.**-10
    grid = Grid(1e9, (8*h,)*3, dx=h, cpml_layers=0)
    glass = Cylinder(((4-x)*h, (4-y)*h, 4*h), 5*h, 12*h)
    cap = Cylinder((4*h, 4*h, 2.5*h), 10*h, 4*h)
    shapes = [(glass, 9.), (cap, 3.)]
    yee = compute_smoothed_eps(grid, shapes, dtype=np.float32)
    np.testing.assert_allclose(yee[2][4, 4, 4], 1/(.5/3 + .5/5), rtol=1e-6)
