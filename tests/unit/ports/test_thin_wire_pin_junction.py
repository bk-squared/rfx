"""A wire that leaves the top of a port's pin at a right angle, in a closed metal box."""

import numpy as np
import pytest

from rfx import GaussianPulse, PolylineWire, Simulation
from rfx.sources.wire_radius import LATTICE_RADIUS

MM = 1e-3


def _reactance(cell, pin):
    """Ohm at 3 GHz: pin 1 mm high over the floor, wire 11 mm long with a radius of 0.04 mm."""
    sim = Simulation(12e9, (16 * MM, 8 * MM, 6 * MM), dx=cell, boundary="pec")
    sim.add(PolylineWire(((2 * MM, 4 * MM, MM), (13 * MM, 4 * MM, MM)), .04 * MM), material="pec")
    sim.add_port((2 * MM, 4 * MM, 0.), "ez", impedance=50., extent=MM, radius=pin,
                 waveform=GaussianPulse(f0=7e9, bandwidth=.8))
    result = sim.run(n_steps=int(6e-9 / sim._build_grid().dt), compute_s_params=True,
                     s_param_freqs=np.array([3e9]), skip_preflight=True)
    assert np.max(result.settling_db) < -40
    s = complex(np.asarray(result.s_params)[0, 0, 0])
    return (50 * (1 + s) / (1 - s)).imag


def test_a_pin_of_the_lattice_radius_is_the_pin_without_a_radius():
    """That radius needs no correction, so the wire joined to the pin must not see which of the two was declared."""
    cell = .5 * MM
    assert _reactance(cell, LATTICE_RADIUS * cell) == pytest.approx(_reactance(cell, None), rel=1e-5)


def test_the_reactance_on_a_coarse_mesh_is_near_that_of_finer_meshes():
    """With 0.5 / 0.333 / 0.25 mm cells it is -245.95 / -248.15 / -249.14 ohm and goes to -251 ohm.

    Without the wire's own storage beside the pin the coarse mesh gave -245.06 ohm, 1.6 % from the finest.
    """
    coarse, middle, fine = (_reactance(cell, .04 * MM) for cell in (.5 * MM, MM / 3, .25 * MM))
    assert abs(coarse / fine - 1) < .0145
    assert abs(middle / fine - 1) < abs(coarse / fine - 1) / 2
