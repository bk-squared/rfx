"""The named liquid resolves to the 20 °C microwave dispersion."""

import numpy as np

from rfx import Simulation
from rfx.measurement.echo_bound import _response


def test_water_20c_complex_response():
    """Kaatze Table III, compared at fixed frequencies with positive loss."""
    sim = Simulation(domain=(.012,)*3, dx=.001, freq_max=12.e9, boundary="pec")
    medium = sim._resolve_material("water_20c")
    assert medium.sigma == 0.
    pole, = medium.debye_poles
    frequencies = np.array([0., .915, 2.45, 5.8, 10., 20., 30., 40., 60.])*1.e9
    eps = medium.eps_r + _response(pole, frequencies, False)
    np.testing.assert_allclose(eps.real, [80.21, 79.994576, 78.692542, 72.433862,
                                         61.036308, 36.903030, 23.740840, 17.018905,
                                         11.146685], rtol=0., atol=2.e-5)
    np.testing.assert_allclose(-eps.imag, [0., 4.003300, 10.531612, 22.797135,
                                          32.602434, 36.819008, 32.006218, 26.862113,
                                          19.572237], rtol=0., atol=2.e-5)
