"""First reactance zero of a centre-fed 15.5 mm dipole with a 0.5 mm feed gap."""

import numpy as np
import pytest

from rfx import GaussianPulse, PolylineWire, Simulation


@pytest.mark.slow_physics
@pytest.mark.parametrize("radius,reference", [(25e-6, 9.20e9), (10e-6, 9.28e9)])
def test_dipole_resonance(radius, reference):
    sim = Simulation(freq_max=20e9, dx=.0005, domain=(.016, .016, .0315),
                     boundary="cpml", cpml_layers=8)
    for lo, hi in ((.008, .0155), (.016, .0235)):
        sim.add(PolylineWire(((.008, .008, lo), (.008, .008, hi)), radius), material="pec")
    sim.add_port(position=(.008, .008, .0155), component="ez", impedance=50.,
                 waveform=GaussianPulse(f0=16.8e9, bandwidth=.8), extent=.0005, radius=radius)
    assert sim._build_grid().shape == (49, 49, 80)
    freq = np.linspace(7e9, 12e9, 251)
    result = sim.run(n_steps=6300, compute_s_params=True, s_param_freqs=freq, skip_preflight=True)
    s = np.asarray(result.s_params)[0, 0]
    x = (50 * (1+s) / (1-s)).imag
    i, = np.flatnonzero(np.diff(np.signbit(x)))
    resonance = freq[i] - x[i] * (freq[i+1] - freq[i]) / (x[i+1] - x[i])
    assert abs(resonance / reference - 1) < .01
