"""Bulk media on both sides of a shared face, without time stepping.
The host SDF arithmetic is float64 even though its output is cast to float32."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx import Box, Simulation
from rfx.errors import RfxUnsupported
from rfx.geometry.node_tensor import compute_node_tensor_eps
from rfx.geometry.smoothing import (
    compute_inv_eps_tensor_diag, compute_smoothed_eps, compute_smoothed_eps_nonuniform,
)


@pytest.mark.parametrize("reverse,traced,path", [
    pytest.param(r, t, p, id=f"{'BA' if r else 'AB'}-{'traced' if t else 'host'}-{p}")
    for r in (False, True) for t in (False, True)
    for p in ('uniform', 'graded', 'kottke_pec', 'nodes', 'graded_nodes')
    if r == t or (p in ('nodes', 'graded_nodes') and not t)
])
def test_shared_face_operands(path, traced, reverse):
    """Each medium counts by the part of the edge's cell it fills, on unequal cells too. The 2e-5 traced-float32 bound covers an earlier observed 7.5e-6 relative error from subtracting the +/-0.1 m box corners."""
    graded = path.startswith('graded')
    profiles = dict(dx_profile=np.full(8, .0005), dy_profile=np.full(8, .0005),
                    dz_profile=np.r_[np.full(4, .0004), np.full(4, .0006)]) if graded else {}
    sim = Simulation(domain=(.004, .004, .004), dx=.0005, freq_max=12e9,
                     boundary='pec', cpml_layers=0, **profiles)
    grid = sim.freeze_mesh()
    nodes = np.asarray(sim.realized_geometry().nodes[2])
    widths = np.r_[np.diff(nodes), np.diff(nodes)[-1]]
    faces = [nodes[4], nodes[4]+widths[4]/2, nodes[4]-.1*widths[4]]
    for face in faces:
        def evaluate(z):
            pairs = [(Box((-.1, -.1, -.1), (.1, .1, z)), 3.38),
                     (Box((-.1, -.1, z), (.1, .1, .1)), 10.2)]
            if reverse:
                pairs.reverse()
            if path.endswith('nodes'):
                return compute_node_tensor_eps(grid, pairs).nodes.xi[:3]
            if path == 'kottke_pec':
                return tuple(1/a for a in compute_inv_eps_tensor_diag(grid, dielectric_shapes=pairs, dtype='float32'))
            return (compute_smoothed_eps_nonuniform(grid, pairs, dtype='float32') if graded
                    else compute_smoothed_eps(grid, pairs, dtype='float32'))
        coordinate = jnp.float32(face) if traced else np.float64(face)
        rtol = 2e-5 if coordinate.dtype == np.dtype('float32') else 1e-6
        if traced and path in {'nodes', 'graded_nodes'}:
            with pytest.raises(RfxUnsupported, match="traced shape coordinate"):
                jax.jit(evaluate)(coordinate)
            return
        result = jax.jit(evaluate)(coordinate) if traced else evaluate(coordinate)
        for axis, values in enumerate(result):
            is_node = path.endswith('nodes')
            position = nodes[4] + (widths[4]/2 if axis == 2 and not is_node else 0.)
            length = (widths[4] if axis == 2 and not is_node else
                      (widths[3]+widths[4])/2)
            f = np.clip((position+widths[4]/2-face)/length, 0., 1.)
            expected = 1/(f/10.2+(1-f)/3.38) if axis == 2 else f*10.2+(1-f)*3.38
            if is_node:
                expected = 1/expected
            np.testing.assert_allclose(np.asarray(values)[4, 4, 4], expected, rtol=rtol)


@pytest.mark.parametrize('graded', [False, True])
@pytest.mark.parametrize('traced', [False, True])
def test_mask_only_outside_is_clamped_primal_cell(graded, traced):
    """The low boundary cell owns points clamped from below the grid."""
    profiles = dict(dz_profile=np.r_[np.full(4, .0004), np.full(4, .0006)]) if graded else {}
    sim = Simulation(domain=(.004, .004, .004), dx=.0005, freq_max=12e9,
                     boundary='pec', cpml_layers=0, **profiles)
    grid = sim.freeze_mesh()
    class MaskOnly:
        def __init__(self, enabled):
            self.enabled = enabled
        def mask(self, grid):
            return jnp.broadcast_to((jnp.arange(grid.shape[2]) == 0)[None, None, :], grid.shape) & self.enabled
    def evaluate(enabled):
        shapes = [(MaskOnly(enabled), 10.2),
                  (Box((-.1, -.1, 0.), (.1, .1, .003)), 3.38)]
        return (compute_smoothed_eps_nonuniform(grid, shapes, dtype='float32') if graded
                else compute_smoothed_eps(grid, shapes, dtype='float32'))
    result = jax.jit(evaluate)(True) if traced else evaluate(True)
    np.testing.assert_allclose(np.asarray(result[0])[4, 4, 0], (3.38+10.2)/2, rtol=1e-6)


@pytest.mark.parametrize('path', ['uniform', 'nodes'])
@pytest.mark.parametrize('traced', [False, True], ids=['host', 'traced'])
def test_same_permittivity_mask_body_across_sdf_face(path, traced):
    """Review finding 1: the SDF surface lies inside a homogeneous eps=4 body.
    Tolerance follows host-float64 or traced-float32 SDF arithmetic."""
    sim = Simulation(domain=(.004, .004, .004), dx=.0005, freq_max=12e9,
                     boundary='pec', cpml_layers=0)
    grid = sim.freeze_mesh()

    class MaskAbove:
        def mask(self, grid):
            return np.broadcast_to((np.arange(grid.shape[2]) >= 4)[None, None, :],
                                   grid.shape).copy()

    def evaluate(top):
        pairs = [(Box((-.1, -.1, -.1), (.1, .1, top)), 4.0), (MaskAbove(), 4.0)]
        if path == 'nodes':
            return tuple(1 / a for a in compute_node_tensor_eps(grid, pairs).nodes.xi[:3])
        return compute_smoothed_eps(grid, pairs, dtype='float32')

    coordinate = jnp.float32(.0022) if traced else np.float64(.0022)
    rtol = 2e-5 if coordinate.dtype == np.dtype('float32') else 1e-6
    if traced and path in {'nodes', 'graded_nodes'}:
        with pytest.raises(RfxUnsupported, match="traced shape coordinate"):
            jax.jit(evaluate)(coordinate)
        return
    result = jax.jit(evaluate)(coordinate) if traced else evaluate(coordinate)
    for values in result:
        np.testing.assert_allclose(np.asarray(values)[4, 4, 4], 4.0, rtol=rtol)


@pytest.mark.parametrize('traced', [False, True], ids=['host', 'traced'])
def test_cell_holding_both_walls_reads_content(traced):
    """A cell holding both walls reads its content; other cells keep one wall.
    Tolerance follows the SDF arithmetic dtype (1e-6 for host float64, 2e-5 for traced float32) rather than the returned array dtype."""
    sim = Simulation(domain=(.004, .004, .004), dx=.0005, freq_max=12e9,
                     boundary='pec', cpml_layers=0)
    grid = sim.freeze_mesh()
    nodes = np.asarray(sim.realized_geometry().nodes[2])[:grid.shape[2]]

    def evaluate(faces):
        lower = (Box((-.1, -.1, -.1), (.1, .1, faces[0])), 4.0)
        upper = (Box((-.1, -.1, faces[1]), (.1, .1, .1)), 6.0)
        return tuple(compute_smoothed_eps(grid, pairs, dtype='float32')
                     for pairs in ([lower, upper], [lower], [upper]))

    faces = (jnp.asarray([.00202, .00247], dtype=jnp.float32) if traced
             else np.asarray([.00202, .00247], dtype=np.float64))
    rtol = 2e-5 if faces.dtype == np.dtype('float32') else 1e-6
    combined, lower, upper = jax.jit(evaluate)(faces) if traced else evaluate(faces)
    lo, hi = np.asarray(faces)
    for axis in range(3):
        positions = nodes + (grid.dx / 2 if axis == 2 else 0.)
        near_lower = np.abs(positions - lo) < np.abs(positions - hi)
        distance = np.where(near_lower, positions - lo, hi - positions)
        normal = np.where(near_lower, 1., -1.)
        q = positions + (grid.dx / 2 - distance) * normal
        selected = (np.abs(distance) < grid.dx / 2) & (q > lo) & (q < hi)
        assert np.any(selected)
        expected = np.where(near_lower[None, None, :], np.asarray(lower[axis]),
                            np.asarray(upper[axis]))[..., selected]
        if axis == 2:
            expected[..., np.flatnonzero(selected) == 4] = 1 / (.04/4 + .90 + .06/6)
        actual = np.asarray(combined[axis])[..., selected]
        print(f'GAP traced={traced} axis={axis} z={positions[selected].tolist()} '
              f'actual={actual[4, 4].tolist()} expected={expected[4, 4].tolist()}')
        np.testing.assert_allclose(actual, expected, rtol=rtol)


def test_traced_width_outside_content_keeps_remote_and_periodic_media():
    from rfx.geometry._smoothing_support import normal_support
    from rfx.geometry.outside_content import _outside_pieces, _segment_content
    from rfx.model.graded_grid import make_nonuniform_grid

    mm = 0.001
    profile = np.array([1, 8, .2, .2, .2, .2, .2, .4, .4, .4, .4, .4, 1]) * mm
    grid = make_nonuniform_grid((4 * mm, float(profile.sum())), np.full(4, mm), mm,
                                cpml_layers=0, cpml_axes='', dy_profile=profile,
                                periodic_axes='x',
                                domain=(4 * mm, float(profile.sum()), 4 * mm))

    def evaluate(delta, periodic):
        widths = jnp.asarray(grid.dy_arr).at[1].add(delta).at[2].add(-delta)
        traced_grid = grid._replace(dy_arr=widths)
        if periodic:
            own = Box((0., 4 * mm, 0.), (.5 * mm, 6 * mm, 4 * mm))
            other = Box((3.5 * mm, 4 * mm, 0.), (3.9 * mm, 6 * mm, 4 * mm))
            point, normal, length = (0., 5 * mm, 2 * mm), (-1., 0., 0.), mm
        else:
            own = Box((mm, 4 * mm, 0.), (3 * mm, 5 * mm, 4 * mm))
            other = Box((mm, 8.1 * mm, 0.), (3 * mm, 9 * mm, 4 * mm))
            point, normal, length = (2 * mm, 5 * mm, 2 * mm), (0., 1., 0.), 8 * mm
        groups = {0: (2., [own]), 1: (4., [other])}
        coords = tuple(jnp.asarray(x) for x in point)
        direction = tuple(jnp.asarray(x) for x in normal)
        pieces = _outside_pieces(jnp, groups, 0, coords, jnp.asarray(0.), direction,
                                 normal_support(jnp, length, direction), jnp.asarray(1.), {}, traced_grid,
                                 normal_source=jnp.asarray(0),
                                 normal_image=(0, 0, 0), nominal_h_max=mm)
        return _segment_content(jnp, pieces, pieces.face, jnp.asarray(length / 2)).eps

    remote = jax.jit(lambda d: evaluate(d, False))(jnp.float32(0.))
    periodic = jax.jit(lambda d: evaluate(d, True))(jnp.float32(0.))
    np.testing.assert_allclose(remote, 1 + 3 * (.9 / 4), rtol=2e-5)
    np.testing.assert_allclose(periodic, 1 + 3 * (.4 / .5), rtol=2e-5)


@pytest.mark.parametrize('full', [False, True])
def test_deepest_of_two_overlapping_bodies_supplies_the_face(full):
    """The edge lies in two bodies of one medium, .2 of a cell from a face of one and .4 from one of the other.

    Neither body holds the other. Free space fills .3 by .1 of the edge's cell, where both have ended.
    """
    from rfx.geometry.node_tensor import compute_node_tensor_eps
    from rfx.grid import Grid

    h = 2.**-10
    grid = Grid(1e9, (8*h,)*3, dx=h, cpml_layers=0)
    beside = Box((h, h, h), (4.2*h, 7*h, 7*h))
    below = Box((h, h, h), (7*h, 7*h, 4.4*h))
    for shapes in ([beside, below], [below, beside]):
        pairs = [(shape, 5.) for shape in shapes]
        edges = (compute_node_tensor_eps(grid, pairs).diagonal if full
                 else compute_smoothed_eps(grid, pairs, dtype=np.float32))
        np.testing.assert_allclose(edges[1][4, 3, 4], 5 - 4*.3*.1, rtol=1e-6)


def test_clipped_and_empty_source_intervals_use_signed_distance_face():
    from rfx.geometry._smoothing_support import normal_support
    from rfx.geometry.outside_content import _outside_pieces
    from rfx.grid import Grid

    grid = Grid(domain=(.004, .004, .004), dx=.001, freq_max=10e9, cpml_axes='')
    s = 1 / np.sqrt(2.)
    cases = [(Box((-.001, 0., 0.), (.002, .004, .004)), (1., 0., 0.)),
             (Box((.1e-3 * s, .002 + .6e-3 * s, 0.),
                  (.5e-3 * s, .002 + .9e-3 * s, .004)), (s, s, 0.))]
    point = tuple(np.asarray(v) for v in (0., .002, .002))
    for shape, direction in cases:
        normal = tuple(np.asarray(v) for v in direction)
        pieces = _outside_pieces(np, {0: (4., [shape])}, 0, point,
                                 np.asarray(-.0003), normal, normal_support(np, .001, normal),
                                 np.asarray(1.), {}, grid, normal_source=np.asarray(0),
                                 normal_image=(0, 0, 0))
        np.testing.assert_allclose(pieces.face, .0003, atol=1e-15)


def test_graded_overlap_larger_fill_beats_deeper_sample():
    """Depths .125 and .375 give shares .875 and .625 on opposite sides of unequal cells."""
    from rfx.geometry.node_tensor import _union, node_metrics
    from rfx.geometry.rasterize_grid import coords_from_nonuniform_grid
    from rfx.model.graded_grid import make_nonuniform_grid

    h = 2.**-10
    widths = h*np.array([1., 1., .5, 1.5, 1., 1.])
    grid = make_nonuniform_grid((6*h, 6*h), widths, h, dx_profile=widths, cpml_layers=0, cpml_axes="")
    x, y, z = coords_from_nonuniform_grid(grid)[:3]
    nodes = x[:, None, None], y[None, :, None], z[None, None, :]
    across = Box((2.375*h, -h, -h), (7*h,)*3)
    below = Box((-h,)*3, (7*h, 7*h, 2.875*h))
    for order in ([across, below], [below, across]):
        fill, normal = _union(np, grid, order, nodes, cell=node_metrics(grid)[1])
        np.testing.assert_allclose(fill[3, 3, 3], .875)
        np.testing.assert_allclose(normal[0][3, 3, 3], -1.)
        pairs = [(s, 5.) for s in order]
        full = compute_node_tensor_eps(grid, pairs)
        edge = compute_smoothed_eps_nonuniform(grid, pairs, dtype=np.float32)[1][3, 3, 3]
        np.testing.assert_allclose([edge, full.diagonal[1][3, 3, 3]], 5 - 4*.125*.375, rtol=1e-6)
