"""The H row outside a perfectly conducting high face stays zero, so a GPU step leaves its factor out."""

import numpy as np
import pytest

from rfx import Box, Simulation
from rfx.backend import backend_class
from rfx.boundaries.spec import Boundary, BoundarySpec
from rfx.stepping import uniform_setup

H, N = 1e-3, 12
SIDE = N * H


def scene(name):
    options = {"boundary": "pec"}
    if name == "absorber":
        options = {"boundary": "cpml", "cpml_layers": 4}
    if name == "magnetic":
        options = {"boundary": BoundarySpec(x=Boundary(lo="pec", hi="pmc"), y="pec", z="pec")}
    sim = Simulation(freq_max=15e9, domain=(SIDE,) * 3, dx=H, **options)
    sim.add_material("d", eps_r=2.75, sigma=.02)
    sim.add(Box((SIDE * .3, SIDE * .3, SIDE * .3), (SIDE, SIDE * .7, SIDE)), material="d")
    if name == "sheet":
        sim.add_thin_conductor(Box((0, 0, 8 * H), (SIDE, SIDE, 8 * H)))
    if name == "loss":
        sim.add_wall_loss(sigma_bulk=5.8e5, f0=8e9, faces=("x_hi", "y_hi", "z_hi"))
    sim.add_source((SIDE - 2 * H, SIDE - 2 * H, SIDE - H), "ez")
    sim.add_probe((SIDE * .9, SIDE * .8, SIDE * .9), "ey")
    return sim


@pytest.mark.parametrize("name, kept", [
    ("absorber", ""), ("closed", ""), ("sheet", ""), ("magnetic", "x"), ("loss", "xyz"),
])
def test_a_gpu_step_without_the_factor_gives_the_same_bits(monkeypatch, name, kept):
    seen = []
    original = uniform_setup._fed_high_rows

    def capture(ctx):
        fed = original(ctx)
        seen.append("".join(axis for axis, keep in zip("xyz", fed) if keep))
        return fed

    monkeypatch.setattr(uniform_setup, "_fed_high_rows", capture)
    results = []
    for platform in ("cpu", "gpu"):
        monkeypatch.setattr(uniform_setup, "backend_class", lambda: backend_class(platform))
        results.append(scene(name).run(n_steps=150, compute_s_params=False))
    assert seen == ["xyz"] * (len(seen) // 2) + [kept] * (len(seen) // 2) and seen
    cpu, gpu = results
    assert np.max(np.abs(cpu.time_series)) > 0
    np.testing.assert_array_equal(cpu.time_series, gpu.time_series)
    for component in ("ex", "ey", "ez", "hx", "hy", "hz"):
        np.testing.assert_array_equal(getattr(cpu.state, component), getattr(gpu.state, component))
