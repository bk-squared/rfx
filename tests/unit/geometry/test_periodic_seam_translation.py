"""Periodic readers agree with whole-cell translations and wide image sums."""

from tests._off_node import is_off_node

import numpy as np
import pytest

from rfx import Box, Cylinder, Sphere
from rfx._internal import _periodic
from rfx.geometry.box_content import _images
from rfx.geometry.cell_table import build_cell_table
from rfx.geometry.conformal_cells import compute_conformal_fractions
from rfx.grid import Grid
from rfx.nonuniform import make_nonuniform_grid
from tests._x64_compat import enable_x64


def _uniform():
    return Grid(20e9, (.012,) * 3, dx=.001, cpml_layers=0, periodic_axes='x')


def _graded(cells):
    return make_nonuniform_grid(
        (.012, .012), cells, .001, cpml_layers=0,
        dx_profile=np.full(12, .001), dy_profile=np.full(12, .001),
        periodic_axes='z', domain=(.012, .012, float(np.sum(cells))))


@pytest.mark.parametrize('clamp', [False, True], ids=['raw', 'SC'])
def test_uniform_whole_cell_translation(clamp):
    """The translated float32 operands agree bitwise despite host-coordinate roundoff."""
    grid = _uniform()
    seam, interior = [compute_conformal_fractions(
        grid, [Sphere((cx, .006, .006), .0008)], clamp=clamp, field_dtype=np.float32)
        for cx in (.0105, .0105 - 3 * grid.dx)]
    for original, translated in zip(seam, interior):
        for a, b in zip(original, translated):
            np.testing.assert_array_equal(a, np.roll(b, 3, axis=0))


def _chord_free(nodes, cells, centre, radius):
    """Independent 1-D chord overlap, including both adjacent images."""
    period = np.sum(cells)
    inside = np.zeros_like(nodes)
    for k in (-1, 0, 1):
        lo, hi = centre - radius + k * period, centre + radius + k * period
        inside += np.maximum(0., np.minimum(nodes + cells, hi) - np.maximum(nodes, lo))
    return 1. - inside / cells


def test_uniform_seam_edge_closed_form():
    """Check the seam-edge fraction before its deliberate float32 cast because 0.70 is not dyadic."""
    grid = _uniform()
    table = build_cell_table(grid, [Sphere((.0105, .006, .006), .0008)])
    row = table.lengths[0][1:grid.nx + 1, 7, 7]
    cells = np.full(grid.nx, grid.dx)
    expected = _chord_free(np.arange(grid.nx) * grid.dx, cells, .0105, .0008)
    np.testing.assert_allclose(row, expected, rtol=0, atol=1e-12)
    assert row[-1] == pytest.approx(.70, rel=0, abs=1e-12)


@pytest.mark.parametrize('centre', [.0101, .0091], ids=['S2', 'beyond-first-cell'])
def test_graded_translation_and_seam_distances(centre):
    """Linear node-SDF interpolation is not the chord overlap on the last edge [9.5, 12] mm straddling the sphere centre at 10.1 mm."""
    cells = .001 * np.array([1., 2., 3., 2., 1.5, 2.5])
    grid = _graded(cells)
    radius = .0012
    seam = build_cell_table(grid, [Sphere((.006, .006, centre), radius)])
    translated_grid = _graded(np.roll(cells, -3))
    interior = build_cell_table(translated_grid, [
        Sphere((.006, .006, centre - np.sum(cells[:3])), radius)])
    physical = tuple(slice(1, n + 1) for n in grid.shape)
    for field in ('lengths', 'areas'):
        for a, b in zip(getattr(seam, field), getattr(interior, field)):
            np.testing.assert_allclose(a[physical], np.roll(b[physical], 3, axis=2),
                                       rtol=0, atol=1e-12)
    expected = [1., 1., 1., 1., .6, .7 / 1.3]
    if centre == .0091:
        nodes = np.r_[0., np.cumsum(cells)[:-1]]
        expected = _chord_free(nodes, cells, centre, radius)
    np.testing.assert_allclose(seam.lengths[2][7, 7, 1:grid.nz + 1], expected,
                               rtol=0, atol=1e-12)


@pytest.mark.parametrize('graded', [False, True], ids=['uniform', 'graded'])
def test_box_content_enumerates_the_sdf_images(graded):
    grid = _graded(.001 * np.array([1., 2., 3., 2., 1.5, 2.5])) if graded else _uniform()
    axis = 2 if graded else 0
    lo, hi = [.004] * 3, [.008] * 3
    lo[axis], hi[axis] = (.007, .0089) if graded else (.0015, .003)
    box = Box(tuple(lo), tuple(hi))
    coords = tuple(np.zeros(1) for _ in range(3))
    visited = []

    def sample(x, y, z, shape, *, xp):
        visited.append(tuple(float(line[0]) for line in (x, y, z)))
        return xp.zeros(1)

    _periodic.periodic_sdf(grid, box, coords, sample, xp=np)
    expected = [(tuple(lo[a] - shift[a] for a in range(3)),
                 tuple(hi[a] - shift[a] for a in range(3))) for shift in visited]
    actual = _images(grid, box, (lo, hi))
    assert set(expected) < set(actual)
    assert len(expected) == 1
    shift = [0.] * 3
    shift[axis] = -grid.domain[axis] if graded else grid.domain[axis]
    extra = (tuple(lo[a] + shift[a] for a in range(3)),
             tuple(hi[a] + shift[a] for a in range(3)))
    assert set(actual) == set(expected) | {extra}


@pytest.mark.parametrize('centre', [.0105, .0015], ids=['high', 'low'])
def test_node_tensor_change_is_confined_to_seam(monkeypatch, centre):
    """One-cell edge supports can touch either side of the seam."""
    from rfx.geometry.node_tensor import compute_node_tensor_eps

    grid = _uniform()
    shapes = [(Sphere((centre, .006, .006), .0008), 4.)]
    actual = compute_node_tensor_eps(grid, shapes)

    def old_ranges(grid, shape):
        return [_periodic._fill_image_range(
            grid, shape, a, padding=.5 * float(grid.cells(a)[0]))
            if 'xyz'[a] in grid.periodic_axes else (0,) for a in range(3)]

    monkeypatch.setattr(_periodic, '_sdf_image_ranges', old_ranges)
    previous = compute_node_tensor_eps(grid, shapes)
    for a, b in zip(actual, previous):
        np.testing.assert_array_equal(np.asarray(a)[1:-1], np.asarray(b)[1:-1])
    for field in ('xi', 'bulk', 'active', 'cross'):
        for a, b in zip(getattr(actual.nodes, field), getattr(previous.nodes, field)):
            np.testing.assert_array_equal(np.asarray(a)[1:-1], np.asarray(b)[1:-1])
    np.testing.assert_array_equal(np.asarray(actual.nodes.triplets)[:, 1:-1],
                                  np.asarray(previous.nodes.triplets)[:, 1:-1])


def _wide_images(monkeypatch):
    """Independent reference: include two whole periods beyond every bound."""
    original = _periodic._fill_image_range

    def wide(grid, shape, axis, **kwargs):
        kwargs['padding'] = 2 * float(grid.domain[axis])
        return original(grid, shape, axis, **kwargs)

    monkeypatch.setattr(_periodic, '_fill_image_range', wide)


def _assert_node_operands(actual, expected, *, roll=0, axis=0):
    for a, b in zip(actual, expected):
        np.testing.assert_allclose(a, np.roll(b, roll, axis=axis), rtol=0, atol=1e-12)
    for field in ('xi', 'cross', 'cross_reverse'):
        values = getattr(actual.nodes, field)
        if values is not None:
            for a, b in zip(values, getattr(expected.nodes, field)):
                spatial_axis = axis + np.ndim(b) - 3
                np.testing.assert_allclose(a, np.roll(b, roll, axis=spatial_axis),
                                           rtol=0, atol=1e-12)
    np.testing.assert_allclose(actual.nodes.triplets,
                               np.roll(expected.nodes.triplets, roll, axis=axis + 1),
                               rtol=0, atol=1e-12)


def test_box_blocker_reach_and_whole_cell_translation(monkeypatch):
    from rfx.geometry.node_tensor import compute_node_tensor_eps

    grid = _uniform()

    def operands(offset):
        return compute_node_tensor_eps(grid, [
            (Box((.0003 + offset, .004, .004), (.003 + offset, .008, .008)), 2.),
            (Sphere((.0097 + offset, .006, .006), .0008), 4.)], field_dtype=np.float64)

    with enable_x64(True):
        actual, translated = operands(0.), operands(.001)
        with monkeypatch.context() as reference:
            _wide_images(reference)
            expected = operands(0.)
        _assert_node_operands(actual, expected)
        _assert_node_operands(translated, actual, roll=1)


@pytest.mark.parametrize('radius', [.0003, .00002], ids=['r0.3mm', 'r0.02mm'])
@pytest.mark.parametrize('reader', ['node', 'kottke'])
def test_anisotropic_normal_reach(monkeypatch, radius, reader):
    from rfx.geometry.node_tensor import compute_node_tensor_eps
    from rfx.geometry.smoothing import compute_smoothed_eps_nonuniform

    dz = .0002
    grid = _graded(np.full(12, dz))
    sphere = Sphere((.0062, .006, grid.domain[2] - 1.05 * dz - radius), radius)
    assert is_off_node(sphere.center[0], grid.cells(0)[0]), "sphere x offset must give seam normals a coarse-axis component"

    def operands():
        if reader == 'node':
            return compute_node_tensor_eps(grid, [(sphere, 4.)], field_dtype=np.float64)
        return compute_smoothed_eps_nonuniform(grid, [(sphere, 4.)], dtype='float32')

    with enable_x64(True):
        actual = operands()
        _wide_images(monkeypatch)
        expected = operands()
        if reader == 'node':
            _assert_node_operands(actual, expected)
        else:
            for a, b in zip(actual, expected):
                np.testing.assert_allclose(a, b, rtol=0, atol=1e-12)


def _spanning(kind, lo, hi):
    """A body along periodic x with one face inside a z cell and, for a Box, another on a y node."""
    if kind == 'box':
        return Box((lo, .003, .0021), (hi, .009, .00775))
    return Cylinder(((lo + hi) / 2, .0061, .0062), .0027, hi - lo, axis='x')


@pytest.mark.parametrize('mode', ['diagonal', 'graded', 'nodes', 'inverse'])
@pytest.mark.parametrize('kind', ['box', 'cylinder'])
@pytest.mark.parametrize('lo,hi', [
    (0., .012), (0., .012 * (1 - 1e-12)), (-.001, .013), (.006, .018), (-1., 1.)],
    ids=['exact', 'summed-cells', 'one-cell-over', 'half-a-period-on', 'wide'])
def test_a_body_spanning_the_period_is_uniform_along_it(mode, kind, lo, hi):
    """The seam between a body's own images is no surface: every row along the period is one row."""
    from rfx.geometry.node_tensor import compute_node_tensor_eps
    from rfx.geometry.smoothing import (
        compute_inv_eps_tensor_diag, compute_smoothed_eps, compute_smoothed_eps_nonuniform)

    pairs = [(_spanning(kind, lo, hi), 11.6964)]
    if mode == 'graded':
        cells = .001 * np.array([1., 1.2, 1., .8, 1., 1., 1.25, .75, 1., 1., 1., 1.])
        grid = make_nonuniform_grid((.012, .012), cells, .001, cpml_layers=0, dx_profile=np.full(12, .001),
                                    dy_profile=np.full(12, .001), periodic_axes='x',
                                    domain=(.012, .012, float(np.sum(cells))))
        rows = compute_smoothed_eps_nonuniform(grid, pairs, dtype=np.float32)
    elif mode == 'nodes':
        rows = compute_node_tensor_eps(_uniform(), pairs).diagonal
    elif mode == 'inverse':
        rows = compute_inv_eps_tensor_diag(_uniform(), dielectric_shapes=pairs, dtype=np.float32)
    else:
        rows = compute_smoothed_eps(_uniform(), pairs, dtype=np.float32)
    for component in map(np.asarray, rows):
        assert np.unique(component).size > 2
        np.testing.assert_array_equal(component[:12], np.broadcast_to(component[5], component[:12].shape))


@pytest.mark.parametrize('nominal', [True, False], ids=['nominal', 'declared-length'])
@pytest.mark.parametrize('trace', ['derivative', 'jit', 'full_tensor'])
def test_a_traced_mesh_keeps_the_seam_closed(trace, nominal):
    """A slab over a periodic y and z cell, with the cells along x traced at their nominal widths."""
    import jax

    from rfx.errors import RfxUnsupported
    from rfx.geometry.node_tensor import compute_node_tensor_eps
    from rfx.geometry.smoothing import compute_smoothed_eps_nonuniform

    cells = .001 * np.array([1., 1.2, 1., .8, 1., 1., 1.25, .75, 1., 1., 1., 1.])
    across = np.full(4, .0011)
    slab = [(Box((.0031, 0., 0.), (.00775, .0044, .0044)), 11.6964)]

    def build(profile):
        grid = make_nonuniform_grid(
            (float(np.sum(cells)), .0044), across, .001, cpml_layers=0, dx_profile=profile, dy_profile=across,
            periodic_axes='yz', domain=(float(np.sum(cells)), .0044, .0044),
            **({'nominal_profiles': {'x': cells}} if nominal and isinstance(profile, jax.core.Tracer) else {}))
        if trace == 'full_tensor':
            return tuple(compute_node_tensor_eps(grid, slab, nominal_h_max=.00125))
        return compute_smoothed_eps_nonuniform(grid, slab, dtype=np.float32, nominal_h_max=.00125)

    if trace == 'full_tensor':
        with pytest.raises(RfxUnsupported, match='traced shape coordinate or mesh'):
            jax.jit(build)(cells)
        return
    values = jax.jit(build)(cells) if trace == 'jit' else jax.jvp(build, (cells,), (np.zeros_like(cells),))[0]
    for traced, plain in zip(values, build(cells), strict=True):
        np.testing.assert_allclose(traced, plain, rtol=0, atol=2e-4)
        np.testing.assert_array_equal(plain[:, :4, :4], np.broadcast_to(plain[:, 1:2, 1:2], plain[:, :4, :4].shape))


def test_a_wide_body_needs_one_image():
    """A 2 m Box over 0.75 mm periods would otherwise be drawn 2,668 times on each periodic axis."""
    grid = Grid(20e9, (.00075, .00075, .012), dx=.00025, cpml_layers=0, periodic_axes='xy')
    ranges = _periodic._sdf_image_ranges(grid, Box((-1., -1., .004), (1., 1., .006)))
    assert [tuple(r) for r in ranges] == [(0,), (0,), (0,)]


def test_a_sphere_wider_than_the_period_keeps_every_image():
    """Its bounds cover the cell from one image, its sections do not."""
    grid = Grid(20e9, (.004, .016, .016), dx=.001, cpml_layers=0, periodic_axes='x')
    centres = [np.asarray(grid.cells(a)).cumsum() - .0005 for a in range(3)]
    mask = np.asarray(_periodic.periodic_mask(grid, Sphere((.0035, .008, .008), .007), centres))
    x, y, z = np.meshgrid(*centres, indexing='ij')
    nearest = np.min([(x - .0035 + k * .004)**2 for k in range(-3, 4)], axis=0)
    np.testing.assert_array_equal(mask, nearest + (y - .008)**2 + (z - .008)**2 < .007**2)


def test_a_rod_through_the_period_has_no_end_when_its_centre_is_traced():
    """Moving the rod along itself changes nothing, and its radius acts the same at the seam as inside."""
    import jax

    from rfx.geometry.smoothing import compute_smoothed_eps

    def epsilon(centre, radius):
        rod = Cylinder((centre, .0065, .006), radius, .012, axis='x')
        return compute_smoothed_eps(_uniform(), [(rod, 4.)], dtype=np.float32)[1]

    values, slope = jax.jvp(epsilon, (.00605, .0023), (0., 1.))
    np.testing.assert_allclose(values, epsilon(.00605, .0023), rtol=0, atol=2e-5)
    assert float(values[0, 6, 8]) == pytest.approx(3.4, abs=1e-3)
    assert float(slope[0, 6, 8]) == pytest.approx(3000., rel=1e-3)
    np.testing.assert_allclose(slope[:12], np.broadcast_to(slope[5], slope[:12].shape), rtol=0, atol=.5)
    along = jax.jvp(epsilon, (.00605, .0023), (1., 0.))[1]
    np.testing.assert_array_equal(along, 0.)


def test_a_sheet_drawn_at_the_far_end_of_a_period_lies_on_the_seam():
    """The traced footprint reader places it on node 0, as the concrete one does."""
    from rfx.geometry.rasterize_grid import coords_from_uniform_grid, sheet_footprint_traced, sheet_spec_from_shape

    grid = _uniform()
    sheet = Box((.012, .003, .003), (.012, .008, .008))
    coords = coords_from_uniform_grid(grid)
    sizes = tuple(np.asarray(grid.cells(a)) for a in range(3))
    traced = np.asarray(sheet_footprint_traced(sheet, coords, 0, sizes, grid=grid))
    concrete = sheet_spec_from_shape(sheet, coords, sizes, name='sheet', lane='uniform', grid=grid)
    np.testing.assert_array_equal(np.flatnonzero(traced.any(axis=(1, 2))), [concrete.plane])
    assert concrete.plane == 0
