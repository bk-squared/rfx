"""The default microstrip load is the declared one on even and graded meshes."""

import numpy as np
import pytest

from rfx import Simulation
from rfx.core.yee import init_materials
from rfx.sources.msl_port import (MSLPort, _axis_cell_size, _axis_dual_size,
                                  compute_msl_mode_profile, setup_msl_port)


def grow(d, ratio, far, cap=np.inf):
    out = []
    while sum(out) < far:
        d = min(ratio * d, cap)
        out.append(d)
    return out


@pytest.mark.parametrize("w,h,eps,z0,n,m,ratio,cap", [
    (51e-6, 75e-6, 12.9, 47.6, 8, 12, 1.0, np.inf),
    (51e-6, 75e-6, 12.9, 47.6, 12, 6, 1.3, 44e-6),
    (51e-6, 75e-6, 12.9, 47.6, 24, 12, 1.3, 44e-6),
    (593e-6, 254e-6, 3.66, 50.0, 12, 5, 1.4, np.inf),
])
@pytest.mark.parametrize("mode", ["laplace", "uniform"])
def test_resistance_between_ground_and_strip(w, h, eps, z0, n, m, ratio, cap, mode):
    side = grow(w / n, ratio, 6 * h, cap)
    y0 = sum(side)
    dy = np.array(side[::-1] + [w / n] * n + side)
    dz = np.array([h / m] * m + grow(h / m, ratio, 5 * h, cap))
    sim = Simulation(freq_max=60e9, domain=(2e-4, dy.sum(), dz.sum()), dx=5e-6,
                     dy_profile=dy, dz_profile=dz, cpml_layers=8,
                     boundary=dict(x="cpml", y="cpml", z=dict(lo="pec", hi="cpml")))
    grid = sim._build_nonuniform_grid()
    port = MSLPort(1e-4, y0, y0 + w, 0., h, "+x", z0, None)
    profile = compute_msl_mode_profile(grid, port, eps) if mode == "laplace" else None
    setup_msl_port(grid, port, init_materials(grid.shape), mode_profile=profile)
    columns = {}
    for (i, j, k), (sigma, field) in port._drive_stamps.items():
        d = _axis_cell_size(grid, "z", k)
        r, v = columns.get(j, (0., 0.))
        columns[j] = (r + d / (sigma * _axis_dual_size(grid, "x", i) * _axis_dual_size(grid, "y", j)), v + field * d)
    resistance, volts = np.array(list(columns.values())).T
    assert len(columns) == n + 1
    assert 1 / np.sum(1 / resistance) == pytest.approx(z0, rel=1e-5)
    np.testing.assert_allclose(volts, 1.0, rtol=1e-6)


@pytest.mark.parametrize("mode", ["laplace", "uniform"])
def test_graded_half_strip_with_unequal_dual_areas(mode):
    dx = np.array([1., 1., 1., 1., 1., .8, 1.2]) * .001
    dz = np.array([.8, 1.2, 1., 1., 1., 1.]) * .001
    sim = Simulation(5e9, (.0062, .024, .006), dx=.001, snap="declared",
                     dx_profile=dx, dz_profile=dz, cpml_layers=4,
                     boundary=dict(x=dict(lo="cpml", hi="pmc"), y="cpml", z="pec"))
    grid = sim._build_nonuniform_grid()
    port = MSLPort(.012, .005, .0074, 0., .002, "-y", 50., None)
    profile = compute_msl_mode_profile(grid, port, 3.) if mode == "laplace" else None
    setup_msl_port(grid, port, init_materials(grid.shape), mode_profile=profile)
    wall = grid.shape[0] - 1
    widths = {wall - 2: .0009, wall - 1: .001, wall: .0012}
    resistance = {i: 0. for i in widths}
    voltage = {i: 0. for i in widths}
    for (i, _, k), (sigma, field) in port._drive_stamps.items():
        resistance[i] += dz[k] / (sigma * widths[i] * .001)
        voltage[i] += field * dz[k]
    np.testing.assert_allclose(list(voltage.values()), 1., rtol=1e-6)
    np.testing.assert_allclose(list(resistance.values()), 5 * 50., rtol=1e-6)
