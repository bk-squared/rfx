"""The energy that ends an ``until_decay`` run is formed with the permittivity that steps each edge.

A closed lossless box keeps its energy once the source is off. Any other value on a smoothed or cut edge
makes the measured energy breathe with the field at that edge.
"""
import numpy as np
import pytest

import rfx.stepping.uniform_loop as uniform_loop
from rfx import GaussianPulse, Simulation, Sphere

MM = 1e-3
CASES = {
    "smoothed": ("dielectric", dict(subpixel_smoothing=True), 1e-5),
    "smoothed beside metal": ("dielectric", dict(subpixel_smoothing="kottke_pec"), 1e-5),
    "conformal metal": ("pec", dict(conformal_pec=True), 1e-5),
    "full tensor, diagonal part only": ("dielectric", dict(subpixel_smoothing="full_tensor"), .04),
}


@pytest.mark.parametrize("case", CASES)
def test_the_energy_of_a_closed_lossless_box_stays_level(monkeypatch, case):
    material, option, allowed = CASES[case]
    rows = []
    original = uniform_loop.make_decay_stop

    def recorded(*args, **kwargs):
        rule, measure = original(*args, **kwargs)

        def read(carry, count):
            rows.append((count >= rule.n_end, measure(carry, count)))
            return rows[-1][1]
        return rule, read

    monkeypatch.setattr(uniform_loop, "make_decay_stop", recorded)
    sim = Simulation(freq_max=12e9, domain=(14 * MM,) * 3, dx=MM, boundary="pec")
    sim.add_material("dielectric", eps_r=9.)
    sim.add(Sphere((7.3 * MM, 6.8 * MM, 7.1 * MM), 4.2 * MM), material=material)
    sim.add_source((2 * MM, 2 * MM, 2 * MM), "ez", waveform=GaussianPulse(f0=9e9, bandwidth=.8), amplitude_kind="current")
    sim.add_probe((12 * MM, 12 * MM, 12 * MM), "ez")
    sim.run(until_decay=1e-3, decay_max_steps=1500, skip_preflight=True, compute_s_params=False, **option)
    after = np.array([w for off, w in rows if off])
    assert after.size > 10 and after.max() / after.min() - 1 < allowed, after.max() / after.min() - 1
