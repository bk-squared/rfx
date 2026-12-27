"""Manufactured foil thickness and dielectric spacing in the sheet model."""
import warnings

import jax
import numpy as np
import pytest

from rfx import Box, PCBLayer, Simulation, Stackup, Via
from rfx.errors import AccuracyWarning

UM = 1.e-6
TOL = 1.e-12


def _bounds(stack):
    return np.array([(b.corner_lo[2], b.corner_hi[2]) for b, _ in stack.to_shapes()])


@pytest.mark.parametrize("foil_um", [0., 17.5, 35., 70.])
def test_four_planes_keep_all_three_dielectric_thicknesses(foil_um):
    stack = Stackup.standard_4layer(copper_thickness=foil_um*UM)
    expected = np.array([[-700, -700], [-700, -500], [-500, -500],
                         [-500, 500], [500, 500], [500, 700], [700, 700]]) * UM
    np.testing.assert_allclose(_bounds(stack), expected, atol=TOL, rtol=0)
    assert [mat for _, mat in stack.to_shapes()] == ["copper", "fr4"] * 3 + ["copper"]
    for name, expected_row in zip(("prepreg_bottom", "inner2", "core", "inner1", "prepreg_top"),
                                  expected[1:6]):
        np.testing.assert_allclose(stack.get_layer_z(name), expected_row, atol=TOL, rtol=0)
    assert stack.total_thickness == pytest.approx((1400 + 4*foil_um)*UM, abs=TOL)
    np.testing.assert_allclose(stack.get_layer_z("inner2", manufactured=True),
                               [(-500-foil_um)*UM, -500*UM], atol=TOL, rtol=0)
    np.testing.assert_allclose(stack.get_layer_z("top", manufactured=True),
                               [(700+foil_um)*UM, (700+2*foil_um)*UM], atol=TOL, rtol=0)


def test_zero_inner_foil_matches_the_same_model_with_physical_outer_foils():
    stack = Stackup.standard_4layer()
    control = Stackup([PCBLayer(0., layer.material, layer.name)
                       if layer.name in {"inner1", "inner2"} else layer
                       for layer in stack.layers])
    assert control.total_thickness == pytest.approx(1470*UM, abs=TOL)
    np.testing.assert_allclose(_bounds(stack), _bounds(control), atol=TOL, rtol=0)


def test_two_outer_foils_keep_the_original_interfaces():
    board = Stackup.standard_2layer()
    np.testing.assert_allclose(_bounds(board),
                               np.array([[-800, -800], [-800, 800], [800, 800]]) * UM,
                               atol=TOL, rtol=0)
    assert board.total_thickness == pytest.approx(1670*UM, abs=TOL)


def test_distinct_laminates_and_drawn_air_survive_reversal():
    layers = [PCBLayer(10*UM, "copper"), PCBLayer(130*UM, "prepreg"),
              PCBLayer(75*UM, "aluminum"), PCBLayer(60*UM, "air"),
              PCBLayer(390*UM, "fr4"), PCBLayer(30*UM, "copper")]
    expected = np.array([[-300, -300], [-300, -170], [-170, -170],
                         [-170, -110], [-110, 280], [280, 280]]) * UM
    stack = Stackup(layers)
    np.testing.assert_allclose(_bounds(stack), expected, atol=TOL, rtol=0)
    assert [m for _, m in stack.to_shapes()] == [
        "copper", "fr4", "aluminum", "air", "fr4", "copper"]
    np.testing.assert_allclose(_bounds(Stackup(layers[::-1])),
                               -expected[::-1, ::-1], atol=TOL, rtol=0)


def test_realized_automatic_column_has_no_series_air():
    w, z0 = .010, .006
    with jax.enable_x64(), warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        sim = Simulation(domain=(w, w, 2*z0), freq_max=10.e9,
                         precision="float64", boundary="pec")
        for box, material in Stackup.standard_4layer().to_shapes((w/2, w/2), (w, w)):
            lo, hi = (tuple(np.add(p, (0., 0., z0))) for p in
                      (box.corner_lo, box.corner_hi))
            sim.add(Box(lo, hi), material=material)
        sim.add_source((w/2, w/2, .001), "ex")
        sim.add_probe((w/2, w/2, .001), "ex")
        grid = sim.freeze_mesh()
        sim.preflight()
        record = sim.realized_geometry()
        sim.run(n_steps=1, skip_preflight=True)
        cells = np.asarray(grid.cells(2))
        nodes = np.r_[0., np.cumsum(cells[:-1])]
        eps = np.asarray(record.materials.eps_r)
        planes = sorted(int(s.plane) for s in record.sheets if int(s.normal_axis) == 2)
        np.testing.assert_allclose(nodes[planes], z0 + np.array([-700, -500, 500, 700])*UM,
                                   atol=TOL, rtol=0)
        col = eps[eps.shape[0]//2, eps.shape[1]//2]
        for i, j, um in zip(planes, planes[1:], [200, 1000, 200]):
            thickness = um*UM
            assert nodes[j] - nodes[i] == pytest.approx(thickness, abs=TOL)
            assert np.all(cells[i:j] > 0)
            np.testing.assert_allclose(col[i:j], 4.4, rtol=0, atol=1.e-12)
            series = np.sum(cells[i:j] / col[i:j])
            assert (thickness / 4.4) / series == pytest.approx(1., abs=1.e-10)
    messages = [str(w.message) for w in seen if issubclass(w.category, AccuracyWarning)]
    assert any("inner plane between matching laminates" in t for t in messages)
    assert not any("therefore buried half a cell" in t for t in messages)


@pytest.mark.parametrize("name, lower, upper", [
    ("prepreg_bottom", -700, -500),
    ("core", -500, 500),
    ("prepreg_top", 500, 700),
])
def test_dielectric_intervals_give_a_continuous_via(name, lower, upper):
    stack = Stackup.standard_4layer()
    w, z0 = .010, .006
    sim = Simulation(domain=(w, w, 2*z0), freq_max=10.e9, boundary="pec", snap="declared")
    planes = []
    for box, mat in stack.to_shapes((w/2, w/2), (.006, .006)):
        lo, hi = (tuple(np.add(p, (0., 0., z0))) for p in
                  (box.corner_lo, box.corner_hi))
        if mat == "copper":
            planes.append(lo[2])
        sim.add(Box(lo, hi), material=mat)
    a, b = stack.get_layer_z(name)
    via = Via(center=(w/2, w/2), drill_radius=.0005, pad_radius=.001,
              layers=[(z0+a, z0+b)])
    parts = via.to_shapes()
    barrel = parts[0][0]
    ends = [barrel.corner_lo[2], barrel.corner_hi[2]]
    expected = z0 + np.array([lower, upper])*UM
    np.testing.assert_allclose(ends, expected, rtol=0, atol=TOL)
    for end in ends:
        assert min(abs(end - z) for z in planes) <= TOL
    for shape, mat in parts:
        sim.add(shape, material=mat)
    sim.add_source((.001, .001, .001), "ex")
    sim.add_probe((.001, .001, .001), "ex")
    sim.preflight()
    grid = sim.freeze_mesh()
    mask = np.asarray(sim.conductor_mask())
    i, j = [grid.index_of(2, z) for z in expected]
    assert j - i >= 3
    np.testing.assert_allclose([grid.node_of(2, k) for k in (i, j)], expected,
                               atol=TOL, rtol=0)
    x, y = grid.index_of(0, w/2), grid.index_of(1, w/2)
    assert np.all(mask[x, y, i:j])
    outside = grid.index_of(0, .007)
    assert not np.any(mask[outside, y, i+1:j])
    column = np.asarray(sim.realized_geometry().materials.eps_r)[outside, y, i+1:j]
    np.testing.assert_allclose(column, 4.4, atol=1.e-6, rtol=0)
