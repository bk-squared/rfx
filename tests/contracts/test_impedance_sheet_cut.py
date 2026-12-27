"""A cut in the drawing of an impedance sheet does not change what passes it."""
import jax.numpy as jnp
import numpy as np
import pytest

from rfx import Box, Simulation
from rfx.boundaries.spec import BoundarySpec

COPPER = 5.8e7


def _passed(spans, component, walls, sigma=(COPPER,)):
    sim = Simulation(domain=(.012,) * 3, dx=.001, freq_max=12e9, cpml_layers=8, snap="declared",
                     boundary=BoundarySpec(x=walls, y="pec", z="cpml"))
    for n, (lo, hi) in enumerate(spans):
        sim.add_thin_conductor(Box((lo * 1e-3, 0., .006), (hi * 1e-3, .012, .006)),
                               surface_impedance_f0=8e9, sigma_bulk=sigma[n % len(sigma)])
    for x in (.005, .006):
        sim.add_source((x, .006, .005), component, amplitude_kind="field",
                       waveform=lambda t: jnp.where(t < 1e-12, 1., 0.))
        sim.add_probe((x, .006, .007), component)
    return np.asarray(sim.run(n_steps=24, skip_preflight=True).time_series)


@pytest.mark.parametrize("walls", ["pec", "periodic"])
@pytest.mark.parametrize("component", ["ex", "ey"])
def test_a_cut_sheet_passes_what_the_whole_sheet_passes(component, walls):
    whole = _passed([(0, 12)], component, walls)
    assert np.all(whole[2] > 0)
    for spans in ([(0, 6), (6, 12)], [(6, 12), (0, 6)], [(0, 6.5), (6.5, 12)],
                  [(n, n + 1) for n in range(12)]):
        np.testing.assert_array_equal(_passed(spans, component, walls), whole)


def test_a_real_second_layer_halves_the_field_and_each_side_keeps_its_own_metal():
    whole = _passed([(0, 12)], "ex", "pec")[2]
    np.testing.assert_allclose(_passed([(0, 12), (0, 6), (6, 12)], "ex", "pec")[2], whole / 2, rtol=2e-6)
    np.testing.assert_allclose(_passed([(0, 6), (6, 12)], "ex", "pec", (COPPER, COPPER / 4))[2],
                               whole * [1, 2], rtol=2e-6)
