"""Two arms of a loaded elbow, driven one at a time, give the same signed field on its symmetry plane."""

import numpy as np
import pytest

import rfx
from rfx.boundaries.spec import Boundary, BoundarySpec


FREQS = np.array([9.0, 10.0, 11.0]) * 1e9


def _sample(n, plane, graded, drive):
    def xyz(x, y, z):
        return (x, y, z) if plane == "xy" else (x, z, y)

    h = 0.002 / n
    lead = Boundary(lo="cpml", hi="pec")
    faces = BoundarySpec(**{axis: lead if axis in plane else "pec" for axis in "xyz"})
    widths = {"dz_profile": np.full(4 * n, h)} if graded else {}
    sim = rfx.Simulation(domain=xyz(.060, .060, .008), freq_max=11.5e9, dx=h,
                         boundary=faces, cpml_layers=10, **widths)
    sim.add(rfx.Box((0., 0., 0.), xyz(.036, .036, .008)), material="pec")
    sim.add_material("load", eps_r=2.1, sigma=.4)
    sim.add(rfx.Box(xyz(.042, .042, 0.), xyz(.054, .054, .008)), material="load")
    for i, axis in enumerate(plane):
        mode = (0, 1) if plane == "xz" and i == 0 else (1, 0)
        sign = -1.0 if axis == "z" else 1.0
        sim.add_waveguide_port(
            .010, direction="+" + axis, name=axis, mode=mode,
            amplitude=sign if drive == i else 0.0, bandwidth=.4, f0=10e9,
            freqs=FREQS, ref_offset=3 * n, probe_offset=9 * n,
            **{plane[1 - i] + "_range": (.036, .060)},
        )
    for u, v in [(.044, .044), (.048, .048), (.052, .052), (.028, .048), (.048, .028)]:
        sim.add_probe(xyz(u, v, .004), "ez" if plane == "xy" else "ey")
    if graded:
        result = sim.run(n_steps=1600 * n, compute_s_params=False)
    else:
        result = sim.forward(n_steps=1600 * n, checkpoint=False)
    return np.asarray(result.time_series, dtype=float)[:, :3], float(result.dt)


@pytest.mark.parametrize("n,plane,graded", [
    (1, "xy", False), (1, "xz", False), (2, "xy", False), (2, "xy", True),
])
def test_loaded_elbow_signed_fields(n, plane, graded):
    x, dt = _sample(n, plane, graded, 0)
    other, dt_other = _sample(n, plane, graded, 1)
    assert dt == dt_other
    assert x.shape == other.shape == (1600 * n, 3)
    assert np.isfinite(x).all() and np.isfinite(other).all()
    peak = np.max(np.abs(x), axis=0)
    assert np.all(peak > 0.0)
    assert np.all(np.max(np.abs(x - other), axis=0) <= 1e-4 * peak)
    times = (np.arange(len(x)) + 1) * dt
    transform = np.exp(-2j * np.pi * FREQS[:, None] * times)
    a, b = transform @ x, transform @ other
    denom = 4 * np.sum(np.abs(a) ** 2, axis=1)
    assert np.isfinite(denom).all() and np.all(denom > 0)
    for phase in np.deg2rad([0., 30., 180.]):
        ratio = np.sum(np.abs(a + np.exp(1j * phase) * b) ** 2, axis=1) / denom
        np.testing.assert_allclose(ratio, np.cos(phase / 2) ** 2, rtol=0, atol=1e-4)
