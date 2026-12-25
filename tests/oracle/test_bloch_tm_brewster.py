"""The xy TM null is distinct from an interference zero of a 10 mm slab."""
import numpy as np
import pytest

from rfx import Box, Simulation


@pytest.mark.slow
def test_tm_brewster_null():
    cutoff = 4e9
    carrier = 4.5e9
    target = cutoff / np.sin(np.arctan(2.))
    freqs = target * np.linspace(.98, 1.02, 81)

    def spectrum(loaded):
        sim = Simulation(freq_max=8e9, domain=(.070, .002, .002), dx=.001,
                         cpml_layers=20, boundary=dict(x="cpml", y="periodic", z="periodic"))
        if loaded:
            sim.add_material("glass", eps_r=4.)
            sim.add(Box((.030, 0., 0.), (.040, .002, .002)), material="glass")
        sim.add_tfsf_source(f0=carrier, bandwidth=.04, polarization="p",
                            angle_deg=float(np.degrees(np.arcsin(cutoff/carrier))))
        sim.add_probe((.012, 0., 0.), "ey")
        grid = sim.freeze_mesh()
        i, j = (grid.index_of(0, x) for x in (.030, .040))
        assert grid.node_of(0, j) - grid.node_of(0, i) == pytest.approx(.010)
        n = round(20e-9/grid.dt)
        out = sim.run(n_steps=n, compute_s_params=False)
        t = np.arange(n)*float(out.dt)
        taper = np.cos(.5*np.pi*np.clip((t-16e-9)/4e-9, 0., 1.))**2
        return np.exp(-2j*np.pi*freqs[:, None]*t) @ (taper*np.asarray(out.time_series)[:, 0])

    air = spectrum(False)
    assert np.min(abs(air)) > 1e-4*np.max(abs(air)) > 0
    reflection = abs((spectrum(True) - air) / air)
    k = np.argmin(reflection)
    assert abs(freqs[k]/target - 1) <= .01
    assert reflection[k] <= .1
    assert min(reflection[0], reflection[-1]) > .05
