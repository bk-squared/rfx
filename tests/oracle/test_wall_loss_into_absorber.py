"""Lossy metal that runs into the absorber keeps its loss, and the absorber keeps absorbing (#2527)."""
import numpy as np
import pytest

import rfx
from rfx import GaussianPulse, Simulation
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


def attenuation(cells, lossy=True, graded=False):
    dx = WIDTH / cells
    sim = Simulation(freq_max=13e9, domain=(LENGTH, WIDTH, HEIGHT), dx=dx, cpml_layers=10,
                     boundary=BoundarySpec(x="cpml", y="pec", z="pec"),
                     **(dict(dx_profile=np.full(round(LENGTH / dx), dx)) if graded else {}))
    if lossy:
        sim.add_wall_loss(faces=("y_lo", "y_hi", "z_lo", "z_hi"), sigma_bulk=np.pi * F0 * MU0 / RS ** 2, f0=F0)
    for k in range(round(HEIGHT / dx)):
        sim.add_source((25.4e-3, 4 * WIDTH / 9, (k + .5) * dx), "ez", amplitude_kind="field",
                       waveform=GaussianPulse(f0=10e9, bandwidth=.5))
    for name, x in zip("ab", PLANES):
        sim.add_flux_monitor(axis="x", coordinate=x, freqs=FREQS, name=name)
    result = sim.run(n_steps=int(6e-9 * C0 * 3 ** .5 / dx), compute_s_params=False, skip_preflight=True)
    first, second = (np.asarray(rfx.flux_spectrum(result.flux_monitors[name]), float) for name in "ab")
    return np.log(first / second) / 2 / (PLANES[1] - PLANES[0])


@pytest.mark.parametrize("graded", (False, True), ids=("uniform", "graded"))
def test_a_lossy_guide_with_absorbing_ends_has_the_closed_form_attenuation(graded):
    errors = []
    for cells in (9, 18, 36)[:2 if graded else 3]:
        read = attenuation(cells, graded=graded) - attenuation(cells, lossy=False, graded=graded)
        errors.append(read / closed_form() - 1)
        print("cells", cells, "graded" if graded else "uniform", np.round(errors[-1], 4))
    assert np.max(np.abs(errors[-1])) < .05
    assert all(np.max(np.abs(fine)) < np.max(np.abs(coarse)) for coarse, fine in zip(errors, errors[1:]))
