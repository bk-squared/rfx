"""The load that ends a coaxial port's own line absorbs what the device sends back.

Two pins of different length send different waves back into the same line. The
load answers both with one reflection, so it is the ratio of the differences of
the two outgoing and the two returning waves, with no reference to a drawn
impedance. Without the magnetic wall behind the resistor, and with the resistor
on the low corners of the cells, the same line returned 0.35 near 12 GHz.
"""
import math

import numpy as np

from rfx import Simulation
from rfx.sources.sources import GaussianPulse

MM = 1e-3
FREQS = np.arange(4e9, 16.1e9, 2e9)


def _waves(pin):
    sim = Simulation(freq_max=16e9, domain=(10 * MM, 10 * MM, 45 * MM), dx=0.5 * MM,
                     boundary="cpml", cpml_layers=6, snap="declared")
    sim.add_coaxial_port((5 * MM, 5 * MM, 40 * MM), face="bottom", pin_length=pin * MM,
                         freq_min=2e9, waveform=GaussianPulse(f0=9e9, bandwidth=0.9))
    steps = math.ceil(4e-9 / float(sim._build_grid().dt))
    result = sim.run(n_steps=steps, compute_s_params=True, s_param_freqs=FREQS,
                     skip_preflight=True)
    (metadata,) = result.coax_port_metadata.values()
    return np.asarray(metadata["forward_voltage"]), np.asarray(metadata["backward_voltage"])


def test_the_ports_own_load_returns_little_of_the_wave():
    (out_a, back_a), (out_b, back_b) = _waves(1.0), _waves(3.0)
    assert np.min(np.abs(back_a - back_b) / np.abs(out_a)) > 0.1
    reflection = np.abs((out_a - out_b) / (back_a - back_b))
    print("load reflection", dict(zip((FREQS / 1e9).tolist(), reflection.round(4).tolist())))
    assert np.max(reflection) <= 0.03
