"""TE slab power at the propagating angle of each fixed-k_t frequency bin."""

import numpy as np
import pytest

from scripts.validation.oblique_slab_airy import (
    FREQS, THICKNESS, airy, powers, scene, steps,
)

DX = 5e-4


@pytest.fixture(scope="module")
def spectra():
    sim = scene(DX, True)
    grid = sim._build_grid()
    occupied = np.asarray(sim._assemble_materials(grid)[0].eps_r) > 1
    assert np.all(occupied == occupied[:, :1, :1])
    assert np.count_nonzero(occupied[:, 0, 0]) == round(THICKNESS / grid.dx)
    empty = scene(DX, False).run(n_steps=steps(DX))
    slab = sim.run(n_steps=steps(DX))
    r, t, _ = powers(empty, slab)
    _, r_ref, t_ref = airy(FREQS)
    return (r, r_ref), (t, t_ref)


@pytest.mark.parametrize("channel", [0, 1], ids=["reflection", "transmission"])
def test_power_vs_airy(spectra, channel):
    actual, reference = spectra[channel]
    use = reference > 10**(-20 / 10)
    assert use.any() and np.isfinite(actual).all() and np.all(actual[use] > 0)
    np.testing.assert_allclose(10 * np.log10(actual[use] / reference[use]), 0., atol=2., rtol=0.)


def _nulls(power):
    """The 50 MHz bin spacing is below 1% even at the lowest frequency."""
    minima = (power[1:-1] < power[:-2]) & (power[1:-1] <= power[2:])
    return FREQS[1:-1][minima]


def test_reflection_null_frequencies(spectra):
    actual, reference = map(_nulls, spectra[0])
    assert len(reference) > 0 and len(actual) == len(reference)
    np.testing.assert_allclose(actual, reference, rtol=.01, atol=0.)
