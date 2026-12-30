"""Two modes of one waveguide port carry power in the same unit."""
import warnings

import numpy as np
import pytest

from rfx import Box, Simulation

FREQS = np.linspace(16e9, 18e9, 5)


@pytest.fixture(scope="module")
def post():
    """A lossless post off the axis of a 20 x 4 mm guide couples TE10 and TE20."""
    found = {}
    for reading in (False, "flux"):
        sim = Simulation(freq_max=20e9, domain=(0.080, 0.020, 0.004), dx=1e-3, cpml_layers=20,
                         boundary={"x": "cpml", "y": "pec", "z": "pec"})
        sim.add_material("post", eps_r=6.0)
        sim.add(Box((0.038, 0.004, 0.0), (0.042, 0.008, 0.004)), material="post")
        for x, direction in ((0.020, "+x"), (0.060, "-x")):
            sim.add_waveguide_port(x, direction=direction, n_modes=2, freqs=FREQS, f0=17e9, name=direction)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = sim.compute_waveguide_s_matrix(num_periods=250, normalize=reading)
        found[reading] = np.asarray(result.s_params), [str(w.message) for w in caught]
    return found


def test_two_modes_give_a_lossless_reciprocal_matrix(post):
    s, said = post[False]
    coupled = np.abs(s[1, 0]).max()
    assert coupled > 0.1, "the post must couple the two modes"
    np.testing.assert_allclose((np.abs(s) ** 2).sum(axis=0), 1.0, atol=5e-3)
    np.testing.assert_allclose(s, s.transpose(1, 0, 2), atol=5e-3)
    assert not [text for text in said if "reciproc" in text or "passiv" in text]


def test_the_default_reading_equals_the_flux_reading(post):
    np.testing.assert_allclose(np.abs(post[False][0]), np.abs(post["flux"][0]), atol=5e-3)


def test_a_step_between_two_guide_widths_is_lossless_and_reciprocal():
    freqs = np.linspace(9.5e9, 12e9, 4)
    sim = Simulation(freq_max=13e9, domain=(0.080, 0.024, 0.010), dx=1e-3, cpml_layers=20,
                     boundary={"x": "cpml", "y": "pec", "z": "pec"})
    for low, high in ((0.0, 0.003), (0.021, 0.024)):
        sim.add(Box((0.040, low, 0.0), (0.080, high, 0.010)), material="pec")
    sim.add_waveguide_port(0.020, direction="+x", freqs=freqs, f0=10.75e9, name="wide")
    sim.add_waveguide_port(0.060, direction="-x", y_range=(0.003, 0.021), freqs=freqs, f0=10.75e9, name="narrow")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        s = np.asarray(sim.compute_waveguide_s_matrix(num_periods=200).s_params)
    print("column power", (np.abs(s) ** 2).sum(axis=0), "S21/S12", s[1, 0] / s[0, 1])
    np.testing.assert_allclose((np.abs(s) ** 2).sum(axis=0), 1.0, atol=1e-2)
    np.testing.assert_allclose(s[1, 0], s[0, 1], atol=1e-2)
