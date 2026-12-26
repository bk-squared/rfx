"""The feed profile of a microstrip port is symmetric about the strip, whatever its width in cells."""
import numpy as np
import pytest

import rfx
from rfx.boundaries.spec import Boundary, BoundarySpec
from rfx.sources.msl_port import compute_msl_mode_profile, msl_port_from_entry

MM = 1e-3


@pytest.mark.parametrize("cells", [4.0, 4.1, 4.15, 4.25, 4.3, 5.9])
def test_profile_is_symmetric_about_the_strip(cells):
    sim = rfx.Simulation(
        domain=(16 * MM, 12 * MM, 5 * MM), dx=0.5 * MM, freq_max=10e9, cpml_layers=6, snap="declared",
        boundary=BoundarySpec(x="cpml", y="cpml", z=Boundary(lo="pec", hi="cpml")))
    sim.add_material("board", eps_r=4.4)
    sim.add(rfx.Box((0, 0, 0), (16 * MM, 12 * MM, 1 * MM)), material="board")
    half = 0.25 * cells * MM
    sim.add(rfx.Box((2 * MM, 6 * MM - half, 1 * MM), (14 * MM, 6 * MM + half, 1 * MM)), material="pec")
    sim.add_msl_port((2 * MM, 6 * MM, 0), width=2 * half, height=1 * MM, direction="+x", eps_r_sub=4.4)
    grid = sim._build_realized_grid()
    profile = compute_msl_mode_profile(grid, msl_port_from_entry(sim._resolve_msl_probe_entries(grid)[0]), 4.4)
    ez = np.asarray(profile["ez_profile"])
    lead, count = profile["trace_j_lo"] - profile["j_grid_lo"], profile["trace_j_hi"] - profile["trace_j_lo"] + 1
    assert len(ez) == 2 * lead + count
    np.testing.assert_allclose(ez, ez[::-1], rtol=1e-9)
    np.testing.assert_allclose(ez[lead:lead + count].sum(axis=1) * 0.5 * MM, 1.0, rtol=1e-9)
