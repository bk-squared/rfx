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


SCENES = ('holes', 'box', 'periodic', 'graded', 'mask', 'reused', 'broadcast')


def scene(name):
    if name == 'holes':
        grid = Grid(1e12, (.003, .0006, .0005), dx=80e-6, cpml_layers=3)
        slab = Box((-.0002, .0002, .0002), (.0032, .0004, .0003))
        holes = [(Cylinder((.0015 + i * .0001, .0003, .00025),
                           25e-6, 160e-6), 1.) for i in range(-12, 13)]
        return grid, [(slab, 11.7), *holes]
    if name in ('reused', 'broadcast'):
        grid = Grid(10e9, (.032, .031, .031), dx=.001, cpml_axes='')
        if name == 'reused':
            s = Sphere((.016, .016, .016), .004)
            b = Sphere((.019, .016, .016), .004)
            return grid, [(s, 2.), (s, 3.), (b, 3.), (s, 4.)]

        class Layer:
            def mask(self, grid):
                return (np.arange(grid.shape[2]) < 5)[None, None, :]

        return grid, [(Layer(), 4.)]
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

    def take_report():
        keys = ('filled', 'groups', 'smoothed_continued')
        if name == 'broadcast':
            assert store.keys().isdisjoint(keys)
            return None
        return tuple(store.pop(key) for key in keys)

    smoother = compute_smoothed_eps_nonuniform if name == 'graded' else compute_smoothed_eps
    diagonal = smoother(grid, shapes, dtype=dtype)
    first = take_report()
    full = compute_node_tensor_eps(grid, shapes, field_dtype=dtype)
    assert isinstance(full.nodes.triplets, np.ndarray)
    return (diagonal, full), (first, take_report())


@pytest.mark.parametrize('name', SCENES)
def test_host_slabs_are_exact(monkeypatch, name):
    from rfx.geometry import _smoothing_slabs as slabs

    counts = []
    iterate = slabs.Slabs.__iter__

    def counted(windows):
        count = 0
        for window in iterate(windows):
            count += 1
            yield window
        counts.append(count)

    with jax.enable_x64():
        monkeypatch.setattr(slabs, 'slab_width', lambda shape: shape[0])
        reference, reports = operands(name, np.float64)
        monkeypatch.setattr(slabs, 'slab_width', lambda shape: 3)
        monkeypatch.setattr(slabs.Slabs, '__iter__', counted)
        actual, measured = operands(name, np.float64)
    assert len(counts) == 2 and min(counts) > 1
    assert jax.tree.structure(reference) == jax.tree.structure(actual)
    for a, b in zip(jax.tree.leaves(reference), jax.tree.leaves(actual)):
        assert a.dtype == b.dtype
        assert np.array_equal(a, b)
        assert np.asarray(a).tobytes() == np.asarray(b).tobytes()
    assert measured == reports
