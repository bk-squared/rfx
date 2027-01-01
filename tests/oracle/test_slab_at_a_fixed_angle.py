"""R and T of a lossy slab at one set angle, TE and TM, against the closed form (#1422).

A tilted Bloch wave keeps its transverse momentum, so only the bin f0 lies at angle_deg.
On this 1 mm mesh the largest power error over 8 to 13 GHz was 0.0079; TE and TM differ by 0.063 at 30 degrees.
"""

import numpy as np
import pytest

from rfx import Box, Simulation, flux_spectrum, subtract_flux_monitors
from rfx.core.yee import EPS_0
from rfx.grid import C0

EPS_R, SIGMA, THICKNESS, F0 = 2.2, 1e-3, 10e-3, 8e9


def _closed_form(angle, polarization):
    sine = np.sin(np.radians(angle))
    eps = EPS_R - 1j * SIGMA / (2 * np.pi * F0 * EPS_0)
    air, slab = np.sqrt(1 - sine**2), np.sqrt(eps - sine**2)
    inside = slab / eps if polarization == "p" else slab
    r = (air - inside) / (air + inside)
    phase = np.exp(-2j * np.pi * F0 * slab * THICKNESS / C0)
    turns = 1 - (r * phase)**2
    return abs(r * (1 - phase**2) / turns)**2, abs((1 - r**2) * phase / turns)**2


def _monitors(angle, polarization, phi, slab):
    sim = Simulation(freq_max=14e9, domain=(.070, .004, .004), dx=1e-3, cpml_layers=20,
                     boundary=dict(x="cpml", y="periodic", z="periodic"))
    if slab:
        sim.add_material("slab", eps_r=EPS_R, sigma=SIGMA)
        sim.add(Box((.030, 0., 0.), (.040, .004, .004)), material="slab")
    sim.add_tfsf_source(f0=F0, bandwidth=.05, polarization=polarization, angle_deg=angle, phi_deg=phi)
    for name, x in (("front", .020), ("back", .050)):
        sim.add_flux_monitor(axis="x", coordinate=x, freqs=[F0], name=name)
    return sim.run(n_steps=7000).flux_monitors


@pytest.mark.parametrize("polarization,phi", [("ez", 0.), ("p", 0.), ("s", 25.), ("p", 130.)])
@pytest.mark.parametrize("angle", [30., 60.])
def test_the_carrier_bin_reads_the_set_angle(angle, polarization, phi):
    empty, slab = (_monitors(angle, polarization, phi, k) for k in (False, True))

    def power(monitor):
        return float(flux_spectrum(monitor)[0])

    incident = power(empty["front"])
    np.testing.assert_allclose(power(empty["back"]) / incident, 1., rtol=2.3e-3)
    reflected = -power(subtract_flux_monitors(slab["front"], empty["front"])) / incident
    through = power(slab["back"]) / power(empty["back"])
    np.testing.assert_allclose((reflected, through), _closed_form(angle, polarization), atol=.01, rtol=0.)
