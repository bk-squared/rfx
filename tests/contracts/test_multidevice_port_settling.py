"""A run on several devices judges its S-matrix by the records of its ports, as one device does."""
import warnings

import numpy as np
import pytest

from rfx import Box, GaussianPulse, Simulation
from rfx.boundaries.spec import Boundary, BoundarySpec
from tests._multi_device_scene import host_devices

MM = 1e-3
BINS = np.linspace(6e9, 10e9, 9)


def strip_resonator(kind):
    """A strip over a ground plane, coupled over 1 mm gaps to its feeds."""
    sim = Simulation(12e9, (30 * MM, 14 * MM, 8 * MM), dx=MM, cpml_layers=6,
                     boundary=BoundarySpec(x="cpml", y="cpml", z=Boundary("pec", "cpml")))
    height = 2 * MM if kind == "wire" else MM
    for lo, hi in ((2, 6), (7, 23), (24, 28)):
        sim.add(Box((lo * MM, 5 * MM, height), (hi * MM, 9 * MM, height + MM)), material="pec")
    extent = {"extent": height} if kind == "wire" else {}
    for x in ((4,) if kind == "single" else (4, 26)):
        sim.add_port((x * MM, 7 * MM, 0.), "ez", impedance=50.,
                     waveform=GaussianPulse(f0=8e9, bandwidth=.8), **extent)
    sim.add_probe((3 * MM, 7 * MM, 5 * MM), "ez")
    return sim


def solve(kind, devices, steps):
    options = {"s_param_n_steps": steps // 2} if kind == "single" else {}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = strip_resonator(kind).run(
            n_steps=steps, compute_s_params=True, s_param_freqs=BINS, devices=devices,
            skip_preflight=True, **options)
    return result, sorted(str(w.message) for w in caught if "settling" in str(w.message).lower())


@pytest.mark.parametrize("count", [2, 3])
@pytest.mark.parametrize("kind,steps,status", [
    ("lumped", 800, "fail"), ("single", 1600, "fail"), ("wire", 450, "undetermined")])
def test_port_settling_verdict_equals_one_device(kind, steps, status, count):
    devices = host_devices(count)
    one, warned_one = solve(kind, None, steps)
    many, warned_many = solve(kind, devices, steps)
    np.testing.assert_allclose(many.s_params, one.s_params, rtol=0, atol=1e-5)
    assert one.settling_witness["status"] == status
    assert many.settling_witness["status"] == status
    assert many.settling_db == pytest.approx(one.settling_db, abs=1e-2, nan_ok=True)
    assert len(many.settling_witness["per_drive"]) == len(one.settling_witness["per_drive"])
    assert len(warned_many) == len(warned_one) > 0
