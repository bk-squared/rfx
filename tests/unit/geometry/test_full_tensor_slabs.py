"""Slab boundaries must be invisible in both material operands and fill reports."""
import jax
import numpy as np
import pytest

from rfx import Box, Cylinder, Sphere
from rfx.geometry.node_tensor import compute_node_tensor_eps
from rfx.geometry.smoothing import compute_smoothed_eps, compute_smoothed_eps_nonuniform
from rfx.grid import Grid
from rfx.model.graded_grid import make_nonuniform_grid
from rfx.model.realization_integrals import quantities


SCENES = ('holes', 'box', 'periodic', 'graded', 'mask')


def scene(name):
    if name == 'holes':
        grid = Grid(1e12, (.00336, .00069, .00057), dx=80e-6, cpml_layers=3)
        slab = Box((-.00024, .00024, .00024), (.0036, .00045, .00033))
        holes = [(Cylinder((.00168 + i * .000115, .000345, .000285),
                           29e-6, 180e-6), 1.) for i in range(-12, 13)]
        return grid, [(slab, 11.7), *holes]
    if name == 'periodic':
        grid = Grid(10e9, (.011, .008, .007), dx=.001, cpml_layers=0, periodic_axes='xyz')
        return grid, [(Sphere((.00035, .0077, .00045), .0019), 3.7)]
    if name == 'mask':
        class Left:
            def mask(self, grid):
                return np.broadcast_to((np.arange(grid.shape[0]) < 6)[:, None, None], grid.shape)

        grid = Grid(10e9, (.011, .008, .007), dx=.001, cpml_axes='')
        return grid, [(Left(), 3.7), (Sphere((.0065, .004, .004), .0017), 6.)]
    if name == 'graded':
        dx = np.array([1., 1.25, 1.5, 1.25, 1.] * 2) * .001
        dy = np.array([1., 1.2, 1.4, 1.4, 1.2, 1.]) * .001
        grid = make_nonuniform_grid((dx.sum(), dy.sum()), dy[::-1], .001,
                                    dx_profile=dx, dy_profile=dy, cpml_layers=0, cpml_axes='')
    else:
        grid = Grid(10e9, (.012, .014, .014), dx=.001, cpml_axes='')
    return grid, [(Box((.0023, .002, .0018), (.0067, .0051, .0054)), 9.),
                  (Sphere((.0075, .0042, .0038), .0021), 2.5)]


def operands(name, dtype):
    grid, shapes = scene(name)
    store = quantities(grid, create=True)
    store['owners'] = {id(s): i for i, (s, _) in enumerate(shapes)}
    smoother = compute_smoothed_eps_nonuniform if name == 'graded' else compute_smoothed_eps
    diagonal = smoother(grid, shapes, dtype=dtype)
    first = (store.pop('filled'), store.pop('groups'), store.pop('smoothed_continued'))
    full = compute_node_tensor_eps(grid, shapes, field_dtype=dtype)
    reports = (first, store['filled'], store['groups'], store['smoothed_continued'])
    return (diagonal, full), reports


@pytest.mark.parametrize('name', SCENES)
def test_host_slabs_are_exact(monkeypatch, name):
    from rfx.geometry import _smoothing_slabs as slabs

    with jax.enable_x64():
        monkeypatch.setattr(slabs, 'slab_width', lambda shape: shape[0])
        reference, reports = operands(name, np.float64)
        monkeypatch.setattr(slabs, 'slab_width', lambda shape: 3)
        actual, measured = operands(name, np.float64)
    assert jax.tree.structure(reference) == jax.tree.structure(actual)
    for a, b in zip(jax.tree.leaves(reference), jax.tree.leaves(actual)):
        assert a.dtype == b.dtype
        assert np.array_equal(a, b)
        assert np.asarray(a).tobytes() == np.asarray(b).tobytes()
    assert measured == reports
