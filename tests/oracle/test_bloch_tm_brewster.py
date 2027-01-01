"""A 10 mm slab under an xy TM wave: the Brewster null, and both waves against the closed form of a slab."""
import numpy as np
import pytest

from rfx import Box, Simulation

CUTOFF, CARRIER = 4e9, 4.5e9


def slab(freqs, eps_r=4., thickness=.010):
    """|r|, |t| of a slab for E in the plane of incidence at the fixed transverse wave number of the cell."""
    k0, across = 2*np.pi*freqs/299792458., 2*np.pi*CUTOFF/299792458.
    outside, inside = np.sqrt(k0**2 - across**2), np.sqrt(eps_r*k0**2 - across**2)
    step = (inside/eps_r - outside) / (inside/eps_r + outside)
    turn = np.exp(-2j*inside*thickness)
    return abs(step*(1 - turn)/(1 - step**2*turn)), abs((1 - step**2)/(1 - step**2*turn))


@pytest.mark.slow
@pytest.mark.parametrize("direction", ["+x", "-x"])
def test_tm_slab_and_its_brewster_null(direction):
    target = CUTOFF / np.sin(np.arctan(2.))
    freqs = target * np.linspace(.98, 1.02, 81)
    before, behind = (.012, .058) if direction == "+x" else (.058, .012)

    def spectra(loaded):
        sim = Simulation(freq_max=8e9, domain=(.070, .002, .002), dx=.001,
                         cpml_layers=20, boundary=dict(x="cpml", y="periodic", z="periodic"))
        if loaded:
            sim.add_material("glass", eps_r=4.)
            sim.add(Box((.030, 0., 0.), (.040, .002, .002)), material="glass")
        sim.add_tfsf_source(f0=CARRIER, bandwidth=.04, polarization="p", direction=direction,
                            angle_deg=float(np.degrees(np.arcsin(CUTOFF/CARRIER))))
        for x in (before, behind):
            sim.add_probe((x, 0., 0.), "ey")
        grid = sim.freeze_mesh()
        i, j = (grid.index_of(0, x) for x in (.030, .040))
        assert grid.node_of(0, j) - grid.node_of(0, i) == pytest.approx(.010)
        n = round(20e-9/grid.dt)
        out = sim.run(n_steps=n, compute_s_params=False)
        t = np.arange(n)*float(out.dt)
        taper = np.cos(.5*np.pi*np.clip((t-16e-9)/4e-9, 0., 1.))**2
        return (np.exp(-2j*np.pi*freqs[:, None]*t) @ (taper[:, None]*np.asarray(out.time_series))).T

    air, glass = spectra(False), spectra(True)
    assert np.min(abs(air)) > 1e-4*np.max(abs(air)) > 0
    reflection, transmission = abs((glass[0] - air[0]) / air[0]), abs(glass[1] / air[1])
    r, t = slab(freqs)
    print(direction, "worst |r|", np.max(abs(reflection - r)), "worst |t|", np.max(abs(transmission - t)))
    k = np.argmin(reflection)
    assert abs(freqs[k]/target - 1) <= .01
    assert reflection[k] <= .1
    assert min(reflection[0], reflection[-1]) > .05
    np.testing.assert_allclose(reflection, r, atol=.03)
    np.testing.assert_allclose(transmission, t, atol=.03)
