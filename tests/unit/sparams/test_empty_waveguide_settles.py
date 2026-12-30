"""The usual first test of a waveguide port: an empty guide, whose reflection is rounding."""
import warnings

import numpy as np

from rfx import Box, Simulation

FREQS = np.linspace(9e9, 11e9, 41)


def _guide(slab=None, num_periods=100):
    sim = Simulation(freq_max=12e9, domain=(0.10, 0.02286, 0.01016), dx=1.27e-3, cpml_layers=26,
                     boundary={"x": "cpml", "y": "pec", "z": "pec"})
    if slab:
        sim.add_material("slab", eps_r=slab)
        sim.add(Box((0.04, 0, 0), (0.04752, 0.02286, 0.01016)), material="slab")
    for x, direction in ((0.024, "+x"), (0.076, "-x")):
        sim.add_waveguide_port(x, direction=direction, freqs=FREQS, f0=9.75e9, name=direction)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = sim.compute_waveguide_s_matrix(num_periods=num_periods)
    return result, [str(w.message) for w in caught if "settling" in str(w.message)]


def test_an_empty_guide_passes_and_a_slab_with_a_null_keeps_its_own_scale():
    empty, said = _guide()
    assert np.abs(empty.s_params[0, 0]).max() < 1e-5
    assert not said and [row["status"] for row in empty.settling_witness] == ["pass", "pass"], said
    assert np.max(empty.settling_db) < -40

    slab, _ = _guide(4.0)
    reflection = np.abs(slab.s_params[0, 0])
    null = int(reflection.argmin())
    assert reflection[null] < 1e-2 < 0.4 < reflection.max()
    row = slab.settling_witness[0]
    assert row["kappa_per_bin"][null] > 1 / reflection[null]
