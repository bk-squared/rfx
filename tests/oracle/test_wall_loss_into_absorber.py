"""Lossy metal that runs into the absorber keeps its loss, and the absorber keeps absorbing (#2527)."""
import numpy as np
import pytest

import rfx
from rfx import ModulatedGaussian, Simulation
from rfx.boundaries.spec import BoundarySpec

WIDTH, HEIGHT, LENGTH = 22.86e-3, 10.16e-3, 203.2e-3
C0, MU0 = 299792458., 4e-7 * np.pi
F0, RS = 10e9, 2.
FREQS = np.array([8e9, 9e9, 10e9, 11e9, 12e9])
PLANES = 76.2e-3, 177.8e-3


def closed_form():
    """Attenuation of TE10 in a rectangular guide with walls of resistance RS, in Np/m (Pozar, eq. 3.96)."""
    k = 2 * np.pi * FREQS / C0
    beta = np.sqrt(k ** 2 - (np.pi / WIDTH) ** 2)
    eta = MU0 * C0
    return RS / (WIDTH ** 3 * HEIGHT * beta * k * eta) * (2 * HEIGHT * np.pi ** 2 + WIDTH ** 3 * k ** 2)


def attenuation(cells, graded):
    """From the power through two planes. The record lets the slow waves near cutoff (6.56 GHz) leave or decay."""
    dx = WIDTH / cells
    sim = Simulation(freq_max=13e9, domain=(LENGTH, WIDTH, HEIGHT), dx=dx, cpml_layers=10,
                     boundary=BoundarySpec(x="cpml", y="pec", z="pec"),
                     **(dict(dx_profile=np.full(round(LENGTH / dx), dx)) if graded else {}))
    sim.add_wall_loss(faces=("y_lo", "y_hi", "z_lo", "z_hi"), sigma_bulk=np.pi * F0 * MU0 / RS ** 2, f0=F0)
    for k in range(round(HEIGHT / dx)):
        sim.add_source((25.4e-3, 4 * WIDTH / 9, (k + .5) * dx), "ez", amplitude_kind="field",
                       waveform=ModulatedGaussian(f0=F0, bandwidth=.4))
    for name, x in zip("ab", PLANES):
        sim.add_flux_monitor(axis="x", coordinate=x, freqs=FREQS, name=name)
    result = sim.run(n_steps=int(18e-9 * C0 * 3 ** .5 / dx), compute_s_params=False, skip_preflight=True)
    first, second = (np.asarray(rfx.flux_spectrum(result.flux_monitors[name]), float) for name in "ab")
    return np.log(first / second) / 2 / (PLANES[1] - PLANES[0])


@pytest.mark.parametrize("cells, graded, bar", (
    (9, False, .02), (9, True, .02), (18, False, .01), pytest.param(36, False, .01, marks=pytest.mark.slow)))
def test_a_lossy_guide_with_absorbing_ends_has_the_closed_form_attenuation(cells, graded, bar):
    ratio = attenuation(cells, graded) / closed_form()
    print("cells", cells, "graded" if graded else "uniform", np.round(ratio, 4))
    assert np.max(np.abs(ratio - 1)) < bar
