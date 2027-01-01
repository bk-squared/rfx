"""The smoother reads the interface rule at boundary edges only, and gets the bits it gets on the whole grid."""

import jax
import numpy as np
import pytest

from rfx import Box, Sphere
from rfx.geometry import _smoothing_media
from rfx.geometry.smoothing import compute_smoothed_eps, compute_smoothed_eps_nonuniform
from rfx.grid import Grid
from rfx.model.graded_grid import make_nonuniform_grid

H = 1e-3
WIDTHS = H * np.array([1., 0.8, 1.2, 0.7, 1.1, 0.9, 1.3, 1.])


def whole_grid(law, geometry, mask, shape):
    return law(*geometry)


def thin_layers():
    """Seven layers thinner than a cell, and a ball that meets them."""
    faces = H * np.array([3.13, 3.42, 3.59, 3.97, 4.21, 4.38, 4.71, 4.9])
    media = 2.3, 9.7, 4.1, 11.3, 3.7, 6.9, 2.9
    layers = [(Box((-H, -H, float(lo)), (9 * H, 9 * H, float(hi))), eps)
              for lo, hi, eps in zip(faces, faces[1:], media)]
    return [*layers, (Sphere((4.1 * H, 3.8 * H, 5.6 * H), 1.7 * H), 5.3)]


def build(graded, sigmas):
    with jax.enable_x64():
        if graded:
            grid = make_nonuniform_grid((8 * H, 8 * H), WIDTHS, H, cpml_layers=0)
            smooth = compute_smoothed_eps_nonuniform
        else:
            grid, smooth = Grid(1e9, (8 * H,) * 3, dx=H, cpml_layers=0), compute_smoothed_eps
        return jax.tree.map(np.asarray, smooth(grid, thin_layers(), dtype=np.float64, sigmas=sigmas))


@pytest.mark.parametrize("sigmas", [None, (0., 0.3, 0., 1.1, 0.2, 0., 0.7, 0.4)], ids=["lossless", "lossy"])
@pytest.mark.parametrize("graded", [False, True], ids=["uniform", "graded"])
def test_boundary_edges_alone_give_the_bits_of_the_whole_grid(graded, sigmas, monkeypatch):
    edges = build(graded, sigmas)
    monkeypatch.setattr(_smoothing_media, "at_marked", whole_grid)
    for got, expected in zip(jax.tree.leaves(edges), jax.tree.leaves(build(graded, sigmas)), strict=True):
        assert np.unique(expected).size > 10
        np.testing.assert_array_equal(got, expected, strict=True)


@pytest.mark.parametrize("count", [0, 1, 2, 30])
def test_the_pieces_of_a_line_add_up_in_one_order_for_any_number_of_marked_samples(count):
    random = np.random.default_rng(1)
    pieces, shape = random.random((12, 4, 5, 6)) / 3, (4, 5, 6)
    mask = np.zeros(shape, dtype=bool)
    mask.flat[random.permutation(mask.size)[:count]] = True
    got = _smoothing_media.at_marked(lambda values: np.sum(values, axis=0), (pieces,), mask, shape)
    np.testing.assert_array_equal(got, np.where(mask, np.sum(pieces, axis=0), 0.), strict=True)
