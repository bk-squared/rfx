"""Admission, realized sizes and update operands for smoothed wire feeds."""
from dataclasses import replace
import math

import numpy as np
import pytest

from rfx import Box, Simulation
from rfx.boundaries.spec import BoundarySpec
from rfx.probes.sparam_driver import compute_lumped_wire_s_matrix_via_scan
from rfx.stepping import graded_loop, uniform_loop
from tests.contracts.run_forward_census import build_p_wire_radius_smooth
from tests.contracts.test_wire_radius_smoothing import D, _stop_before_steps
from tests.unit.ports.test_wire_port_radius import HEIGHT, RADIUS, _plates


def _operands(sim, smoothing, monkeypatch):
    """Keep the runner's assembled operands only after step setup accepts them."""
    class Ready(Exception):
        pass

    module, name = ((graded_loop, "_build_nu_scan") if sim._uses_nonuniform_mesh
                    else (uniform_loop, "_build_step_setup"))
    setup = getattr(module, name)

    def capture(grid, materials, *args, **kwargs):
        setup(grid, materials, *args, **kwargs)
        raise Ready(grid, materials.components)

    with monkeypatch.context() as patch, pytest.raises(Ready) as ready:
        patch.setattr(module, name, capture)
        sim.run(n_steps=1, compute_s_params=False, skip_preflight=True,
                subpixel_smoothing=smoothing)
    return ready.value.args


@pytest.mark.parametrize("radius", (1e-4, None))
def test_finding_1_graded_scan_refuses_kottke_pec(radius, monkeypatch):
    sim = build_p_wire_radius_smooth("graded")
    sim._ports[0] = replace(sim._ports[0], radius=radius)
    sim.add(Box((.022, .004, .0033), (.026, .008, .0084)), material="pec")
    _stop_before_steps(monkeypatch)
    with pytest.raises(NotImplementedError, match="subpixel_smoothing='kottke_pec'.*non-uniform"):
        compute_lumped_wire_s_matrix_via_scan(
            sim, [5e9], n_steps=150, skip_preflight=True, subpixel_smoothing="kottke_pec")


def _plate_edges(grid):
    i, j = grid.pad_x_lo + 8, grid.pad_y_lo + 8
    for k in range(grid.pad_z_lo, grid.pad_z_lo + 3):
        yield i, j, k
        yield i + 1, j, k
        yield i - 1, j, k
        yield i, j + 1, k
        yield i, j - 1, k


@pytest.mark.parametrize("lane", ("uniform", "graded"))
def test_finding_2_planar_face_keeps_diagonal_ez(lane, monkeypatch):
    def scene():
        sim = _plates(D, lane)
        sim.add_material("block", eps_r=4.)
        sim.add(Box((.0045, .002, -HEIGHT), (.006, .006, 2*HEIGHT)), material="block")
        return sim

    _, diagonal = _operands(scene(), True, monkeypatch)
    grid, full = _operands(scene(), "full_tensor", monkeypatch)
    nodes = full.tensor.node_smoothing
    reverse = nodes.cross if nodes.cross_reverse is None else nodes.cross_reverse
    for edge in _plate_edges(grid):
        i, j, k = edge
        for pair in (1, 2):
            for end in (0, 1):
                assert np.all(np.asarray(reverse[pair])[:, end, i, j, k + end] == 0)
        reference = float(diagonal.tensor.eps[2][edge])
        if i == grid.pad_x_lo + 9:
            assert bool(nodes.active[2][edge])
            assert reference == pytest.approx(2.75, abs=4*np.spacing(np.float32(2.5)))
        tol = 4*np.spacing(np.float32(full.eps[2][edge]))
        assert abs(float(full.tensor.eps[2][edge]) - reference) <= tol
    for axis in (0, 1):
        np.testing.assert_array_equal(full.mu_update[axis], diagonal.mu_update[axis])


def test_finding_3_five_unloaded_ulps_are_refused(monkeypatch):
    d = 2.**-11
    sim = Simulation(freq_max=30e9, domain=(16*d, 16*d, 3*d), dx=d, cpml_layers=12,
                     boundary=BoundarySpec(x="cpml", y="cpml", z="pec"))
    sim.add_port((8*d, 8*d, 0.), "ez", extent=3*d, radius=.1*d)
    sim.add_material("block", eps_r=6.)
    sim.add(Box((4*d, 4*d, -3*d), ((9 + 2.**-22)*d, 12*d, 6*d)), material="block")
    _stop_before_steps(monkeypatch)
    with pytest.raises(NotImplementedError, match=r"stamped ez edge .*the permittivity "
                       r"3\.50000119, while the radius stamp assumes the plain 3\.5\."):
        sim.run(n_steps=1, compute_s_params=False, skip_preflight=True, subpixel_smoothing=True)


def _sizes(sim, smoothing):
    sim.add_source((.002, .002, .002), "ez")
    result = sim.run(n_steps=1, compute_s_params=False, skip_preflight=True,
                     subpixel_smoothing=smoothing)
    table = result.realized_geometry.realization_table
    return table, [str(f) for f in table.findings if getattr(f, "code", None) == "realization"
                   and getattr(f, "loc", None) == "geometry[0]"]


def test_finding_4_graded_box_uses_inside_half_cells():
    d = 2.**-10
    widths = np.r_[np.full(4, d), np.full(8, 1.25*d)]

    def scene(profile):
        sim = Simulation(freq_max=10e9, domain=(14*d, 72*d, 72*d), dx=d, boundary="pec",
                         dx_profile=profile, dy_profile=np.full(72, d), dz_profile=np.full(72, d))
        sim.add_material("block", eps_r=4.)
        sim.add(Box((4*d,)*3, (9*d, 68*d, 68*d)), material="block")
        return sim

    with pytest.raises(ValueError, match=r"dx_profile\[-1\].*must equal boundary"):
        _sizes(scene(widths), "full_tensor")
    table, findings = _sizes(scene(np.r_[widths[:-2], 1.5*d, d]), "full_tensor")
    assert findings == []
    np.testing.assert_allclose(table.row("geometry[0]").filled_extents_m,
                               (5*d, 64*d, 64*d), rtol=1e-6, atol=0)


def test_finding_5_disjoint_boxes_are_filled_to_their_drawn_size():
    """A box of 4.9d on cells of 1.25d: each edge takes the share of its own cells that the box fills."""
    d = 2.**-10
    widths = d*np.r_[np.ones(4), np.full(4, 1.25), np.ones(11)]
    sim = Simulation(freq_max=10e9, domain=(20*d,)*3, dx=d, boundary="pec",
                     dx_profile=widths)
    sim.add_material("block", eps_r=4.4)
    sim.add(Box((4.05*d, 4*d, 4*d), (8.95*d, 16*d, 16*d)), material="block")
    sim.add(Box((12*d, 4*d, 4*d), (16*d, 8*d, 8*d)), material="block")
    table, findings = _sizes(sim, True)
    assert findings == []
    np.testing.assert_allclose(table.row("geometry[0]").filled_extents_m, (4.9*d, 12*d, 12*d), rtol=1e-6, atol=0)
    assert table.row("geometry[1]").filled_extents_m is not None


def test_finding_5_one_cell_box_has_no_size_warning():
    d = 2.**-10
    sim = Simulation(freq_max=10e9, domain=(12*d,)*3, dx=d, boundary="pec")
    sim.add_material("block", eps_r=4.)
    sim.add(Box((4*d,)*3, (8*d, 8*d, 5*d)), material="block")
    table, findings = _sizes(sim, "full_tensor")
    assert findings == []
    np.testing.assert_allclose(table.row("geometry[0]").filled_extents_m,
                               (4*d, 4*d, d), rtol=1e-6, atol=0)


def test_finding_6_remote_box_changes_material_outside_feed(monkeypatch):
    """The air feed retains its operands, while the scattering problem changes."""
    _, plain = _operands(build_p_wire_radius_smooth("graded"), False, monkeypatch)
    grid, smooth = _operands(build_p_wire_radius_smooth("graded"), True, monkeypatch)
    from rfx.model.graded_grid import position_to_index
    i, j, k = position_to_index(grid, (.011, .009, .0057))
    for di, dj in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)):
        edges = (i + di, j + dj, slice(k, k + 2))
        np.testing.assert_array_equal(smooth.tensor.eps[2][edges], plain.eps_update[2][edges])
    for axis in (0, 1):
        np.testing.assert_array_equal(smooth.mu_update[axis], plain.mu_update[axis])
    face = position_to_index(grid, (.014, .009, .0057))
    assert abs(float(smooth.tensor.eps[2][face]) - float(plain.eps_update[2][face])) > .1


@pytest.mark.parametrize("lane", ("uniform", "graded"))
@pytest.mark.parametrize("smoothing", (True, "full_tensor"))
def test_finding_7_radius_electric_and_magnetic_increments(lane, smoothing, monkeypatch):
    def scene(radius):
        sim = _plates(D, lane, radius=radius)
        sim.add_material("fill", eps_r=4.)
        sim.add(Box((-.008, -.008, -HEIGHT), (.016, .016, 2*HEIGHT)), material="fill")
        return sim

    _, bare = _operands(scene(None), smoothing, monkeypatch)
    grid, pin = _operands(scene(RADIUS), smoothing, monkeypatch)
    electric = np.zeros(grid.shape)
    hx, hy = np.zeros(grid.shape), np.zeros(grid.shape)
    i, j = grid.pad_x_lo + 8, grid.pad_y_lo + 8
    z = slice(grid.pad_z_lo, grid.pad_z_lo + 3)
    electric[[i-1, i+1], j, z] = 4./4
    electric[i, [j-1, j+1], z] = 4./4
    delta = (2/math.pi) * math.log(math.exp(-np.euler_gamma)*D/(math.sqrt(8)*RADIUS))
    hx[i, j-1:j+1, z] = delta
    hy[i-1:i+1, j, z] = delta
    np.testing.assert_allclose(pin.tensor.eps[2] - bare.tensor.eps[2], electric,
                               rtol=0, atol=4*np.spacing(np.float32(4.)))
    for axis, expected in enumerate((hx, hy)):
        np.testing.assert_allclose(pin.mu_update[axis] - bare.mu_update[axis], expected,
                                   rtol=0, atol=4*np.spacing(np.float32(1. + delta)))
