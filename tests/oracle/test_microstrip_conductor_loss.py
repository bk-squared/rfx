"""Conductor loss of a solid microstrip strip, against the static current of its section."""
import numpy as np
import pytest

import rfx
from rfx import Box, Simulation
from rfx.boundaries.spec import Boundary, BoundarySpec

pytestmark = pytest.mark.slow

H = 0.254e-3
DX = H / 3
RS, F0 = 0.1, 3.5e9
LINE_IMPEDANCE = 44.5
REFERENCE_DB_PER_M = 10.55


def power_drop_db(lossy, into_absorber=False):
    """Drop of the power along the line over 70 cells of the strip, which runs into the absorber.

    The metal inside the absorber is lossless, or lossy as the rest of the strip.
    """
    lx, ly, lz = 213 * DX, 35 * DX, 24 * DX
    x0, x1, y0, y1 = 65 * DX, 148 * DX, 14 * DX, 21 * DX
    sim = Simulation(freq_max=5e9, domain=(lx, ly, lz), dx=DX, cpml_layers=8, snap="declared",
                     boundary=BoundarySpec(x="cpml", y="cpml", z=Boundary(lo="pec", hi="cpml")))
    sim.add_material("substrate", eps_r=3.66)
    sim.add(Box((0, 0, 0), (lx, ly, H)), material="substrate")
    strip = Box((x0, y0, H), (lx if into_absorber else x1, y1, H + DX))
    sim.add(Box((0, y0, H), (x0, y1, H + DX)), material="pec")
    sim.add(strip, material="pec")
    if not into_absorber:
        sim.add(Box((x1, y0, H), (lx, y1, H + DX)), material="pec")
    if lossy:
        sim.add_wall_loss(shape=strip, sigma_bulk=np.pi * F0 * 4e-7 * np.pi / RS ** 2, f0=F0)
    sim.add_msl_port(position=(24 * DX, ly / 2, 0.0), width=y1 - y0, height=H, direction="+x",
                     impedance=LINE_IMPEDANCE)
    for cell in (70, 140):
        sim.add_flux_monitor(axis="x", coordinate=cell * DX, freqs=np.array([F0]), name=str(cell))
    result = sim.run(n_steps=15000, compute_s_params=False, skip_preflight=True)
    start, end = (float(rfx.flux_spectrum(result.flux_monitors[name])[0]) for name in ("70", "140"))
    return 10 * np.log10(start / end)


@pytest.mark.parametrize("into_absorber", (False, True))
def test_loss_per_length_matches_the_static_current_of_the_strip(into_absorber):
    """The reference is Rs times the integral of the squared static surface current of the perfect strip. It agrees
    with Wheeler's incremental-inductance rule within 1.3 %. On these cells the same integral is 10.27 dB/m. What the
    perfect strip radiates is taken off. rfx 2.3.1 reads 0.67 of the reference: the outer edges counted twice."""
    per_metre = (power_drop_db(True, into_absorber) - power_drop_db(False)) / (70 * DX)
    print(per_metre)
    assert per_metre == pytest.approx(REFERENCE_DB_PER_M, rel=0.05)
