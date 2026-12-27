"""Placement and fields on fixed active CPML faces across allocations."""

import numpy as np
import pytest

from rfx import Box, Simulation
from rfx.boundaries.spec import Boundary, BoundarySpec
from rfx.sources.tfsf import tfsf_from_declaration, tfsf_injection_planes


def pair(low, high):
    return Boundary(lo="cpml", hi="cpml", lo_thickness=low, hi_thickness=high)


def prepared(sim):
    grid = sim.freeze_mesh()
    cfg, _ = tfsf_from_declaration(sim._tfsf, grid, sim._freq_max, n_steps=32, dtype="float32")
    assert sim.tfsf_box_indices() == tfsf_injection_planes(cfg)
    return grid, cfg


@pytest.mark.parametrize("direction", ["+x", "-x"])
@pytest.mark.parametrize("angle", [0., 30.])
@pytest.mark.parametrize("lo,hi", [(6, 10), (10, 6)])
def test_unequal_pads_preserve_physical_endpoints(lo, hi, angle, direction):
    spec = BoundarySpec(x=pair(lo, hi), y="periodic", z="periodic")
    for budget in (10, 20):
        sim = Simulation(freq_max=10e9, domain=(.064, .004, .004), dx=.001,
                         cpml_layers=budget, boundary=spec)
        sim.add_tfsf_source(f0=6e9, margin=4, direction=direction, angle_deg=angle)
        grid, cfg = prepared(sim)
        assert (grid.nx, grid.pad_x_lo, grid.pad_x_hi) == (81, lo, hi)
        assert (cfg.x_lo, cfg.x_hi) == (lo + 4, lo + 60)
        np.testing.assert_allclose([grid.node_of("x", i) for i in (cfg.x_lo, cfg.x_hi)],
                                   [.004, .060], rtol=0, atol=1.e-15)
        if angle:
            start, src = cfg.i0_x, cfg.src_x
        else:
            start, src = cfg.i0, cfg.src_idx
        if direction == "+x":
            assert src < start
        else:
            assert src > start + 57


def test_graded_query_and_auxiliary_cells_follow_the_selected_grid():
    profile = np.r_[np.full(10, .001), np.full(55, .0008), np.full(10, .001)]
    sim = Simulation(freq_max=10e9, domain=(.064, .006, .006), dx=.001,
                     dx_profile=profile, cpml_layers=20,
                     boundary=BoundarySpec(x=pair(6, 10), y="pmc", z="pec"))
    sim.add_tfsf_source(f0=6e9, polarization="ez", margin=4, direction="-x")
    grid, cfg = prepared(sim)
    assert grid.nx == 92
    assert (cfg.x_lo, cfg.x_hi) == (10, 77)
    np.testing.assert_allclose(cfg.primal_widths[cfg.i0-1:cfg.i0+69],
                               grid.cells("x")[9:79], rtol=0, atol=0)


def test_six_different_closed_box_pads():
    spec = BoundarySpec(x=pair(6, 7), y=pair(8, 9), z=pair(10, 11))
    for budget in (11, 19):
        sim = Simulation(freq_max=10e9, dx=.001, domain=(.032, .030, .028),
                         boundary=spec, cpml_layers=budget)
        sim.add(Box((.012, .006, .012), (.016, .010, .016)), material="pec")
        sim.add_tfsf_source(f0=6e9, closed_box=True, margin=3)
        grid, cfg = prepared(sim)
        assert grid.shape == (46, 48, 50)
        assert tfsf_injection_planes(cfg) == {"x": (9, 35), "y": (11, 35), "z": (13, 35)}


@pytest.mark.parametrize("angle", [-30., 30.])
def test_open_oblique_high_correction_clears_the_pad(angle):
    spec = BoundarySpec(x=pair(6, 10), y=pair(9, 7), z="periodic")
    sim = Simulation(freq_max=10e9, dx=.001, domain=(.032, .040, .004),
                     boundary=spec, cpml_layers=16)
    sim.add_tfsf_source(f0=6e9, angle_deg=angle, method="methodB", margin=1)
    grid, cfg = prepared(sim)
    assert grid.shape[:2] == (49, 57)
    assert tfsf_injection_planes(cfg) == {"x": (7, 37), "y": (10, 48)}
    assert cfg.x_hi + 1 == grid.nx - grid.pad_x_hi - 1
    assert cfg.y_hi + 1 == grid.ny - grid.pad_y_hi - 1


@pytest.mark.parametrize("direction,screen", [("+x", .012), ("-x", .072)])
def test_screen_stays_between_the_drive_and_the_receiver(direction, screen):
    records = []
    for budget in (8, 24):
        spec = BoundarySpec(x=pair(8, 8), y="periodic", z="periodic")
        sim = Simulation(domain=(.084, .004, .004), dx=.001, freq_max=10e9,
                         boundary=spec, cpml_layers=budget)
        sim.add(Box((screen, 0., 0.), (screen, .004, .004)), material="pec")
        sim.add_tfsf_source(f0=6e9, margin=3, direction=direction, polarization="ez")
        for x in (.008 if direction == "+x" else .076, .042):
            sim.add_probe((x, .002, .002), "ez")
        assert sim.tfsf_box_indices() == {"x": (11, 89)}
        for entry in (sim.run, sim.forward):
            fields = np.asarray(entry(n_steps=850).time_series)
            assert np.isfinite(fields).all()
            assert np.max(np.abs(fields[:, 0])) > .1
            assert np.max(np.abs(fields[:, 1])) < .01
            records.append(fields)
    scale = np.max(np.abs(records[0]), axis=0).astype(np.float32)
    for record in records[1:]:
        assert np.all(np.max(np.abs(record-records[0]), axis=0) <= 9*np.spacing(scale))
