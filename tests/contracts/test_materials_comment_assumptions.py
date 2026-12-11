import numpy as np
import pytest

from rfx._internal._grid_metric import cells_crossed, distinct_cell_sizes, is_one_cell_size
from rfx.geometry.rasterize_grid import _nearest_plane
from rfx.model.graded_grid import _nearest_on_line, assert_cells_span_declared_profile


def test_declared_span_tolerance_on_both_sides():
    profile = np.array([0.001, 0.002])
    tolerance = 1e-12
    for sign in (-1, 1):
        inside = np.array([profile[0], profile[1] + sign * 0.5 * tolerance, 0.002])
        outside = np.array([profile[0], profile[1] + sign * 1.5 * tolerance, 0.002])
        assert_cells_span_declared_profile(inside, 0, 0, profile)
        with pytest.raises(ValueError, match="realized interior cells span"):
            assert_cells_span_declared_profile(outside, 0, 0, profile)


def test_span_touch_band_on_both_sides():
    cells = np.array([0.001, 0.002])
    tolerance = 1e-3 * min(cells)
    for direction in (-1, 1):
        if direction == 1:
            inside = cells_crossed(cells, 0, cells[0] + 0.5 * tolerance)
            outside = cells_crossed(cells, 0, cells[0] + 1.5 * tolerance)
            np.testing.assert_array_equal(inside, [0.001])
            np.testing.assert_array_equal(outside, cells)
        else:
            inside = cells_crossed(cells, cells[0] - 0.5 * tolerance, sum(cells))
            outside = cells_crossed(cells, cells[0] - 1.5 * tolerance, sum(cells))
            np.testing.assert_array_equal(inside, [0.002])
            np.testing.assert_array_equal(outside, cells)


def test_cell_size_equality_band_on_both_sides():
    width = 0.001
    tolerance = 1e-9 * width
    for sign in (-1, 1):
        inside = [width, width + sign * 0.5 * tolerance]
        outside = [width, width + sign * 1.5 * tolerance]
        assert is_one_cell_size(inside)
        assert len(distinct_cell_sizes(inside)) == 1
        assert not is_one_cell_size(outside)
        assert len(distinct_cell_sizes(outside)) == 2


def test_sheet_and_point_tie_band_agree():
    nodes = np.array([0.0, 0.001, 0.002])
    width = 0.001
    midpoint = 0.0005
    band = 1e-9 * width + min(4 * np.finfo(np.float32).eps * midpoint, 0.5e-3 * width)
    for fraction, expected in ((0.25, 0), (1.0, 1)):
        position = midpoint + fraction * band
        assert _nearest_plane(nodes, position, width) == expected
        assert _nearest_on_line(nodes, np.diff(nodes), position) == expected


def test_volume_and_sheet_footprints_share_node_band():
    from rfx._internal._grid_metric import half_open_volume_mask
    from rfx.geometry.rasterize_grid import _box_axis_closed

    width = 0.001
    face = 0.001
    band = 1e-9 * width + min(4 * np.finfo(np.float32).eps * face, 0.5e-3 * width)
    nodes = np.array([face])
    for fraction, volume, sheet in ((0.5, False, True), (2.0, True, False)):
        high = face + fraction * band
        assert bool(half_open_volume_mask(nodes, 0.0, high, width)[0]) is volume
        low = face + fraction * band
        assert bool(_box_axis_closed(nodes, low, 0.002, width)[0]) is sheet


@pytest.mark.parametrize("component,axis", [("ex", 0), ("ey", 1), ("ez", 2)])
def test_kerr_interpolates_each_yee_component(component, axis):
    import jax.numpy as jnp
    from rfx.core.yee import init_materials, init_state
    from rfx.materials.nonlinear import KerrMaterial, apply_kerr_update

    shape = (5, 5, 5)
    field = jnp.zeros(shape).at[2, 2, 2].set(4.0)
    state = init_state(shape)._replace(**{component: field})
    result = apply_kerr_update(init_materials(shape), state,
                               [(jnp.ones(shape, dtype=bool), KerrMaterial(2.0, 0.25))])
    expected = np.full(shape, 2.0)
    for index in (1, 2):
        cell = [2, 2, 2]
        cell[axis] = index
        expected[tuple(cell)] = 3.0
    np.testing.assert_allclose(result.eps_r, expected, rtol=0, atol=1e-6)
