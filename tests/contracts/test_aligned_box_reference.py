"""The support of a magnetic face includes both surfaces of a solid."""

import numpy as np
import pytest

from rfx import Box, GaussianPulse, Simulation
from rfx.model.realization_reference_area import drawn_open_fractions

H = .001


def metal(size, lo, hi):
    s = Simulation(domain=tuple(n*H for n in size), dx=H, freq_max=12e9, boundary="pec")
    solid = Box(tuple(n*H for n in lo), tuple(n*H for n in hi))
    s.add(solid, material="pec")
    s.add_source((2*H,)*3, "ez", amplitude_kind="field",
                 waveform=GaussianPulse(f0=8.e9, bandwidth=.5))
    s.add_probe((2*H, 3*H, 2*H), "ez")
    return s


@pytest.mark.parametrize("size,lo,hi", [
    ((16,)*3, (3,)*3, (13,)*3),
    ((16,)*3, (3.2,)*3, (13.2,)*3),
    ((16,)*3, (5,)*3, (11,)*3),
    ((32,)*3, (5,)*3, (11,)*3),
    ((24,24,9), (0,0,6), (24,24,9)),
    ((24,24,26), (0,0,20), (24,24,26)),
])
def test_strict_solid_box_reference(size, lo, hi):
    result = metal(size, lo, hi).run(n_steps=10, conformal_pec=True)
    row = result.realized_geometry.realization_table.row("geometry[0]")
    assert row.declared_area_m2 > 0.
    assert row.realized_area_m2 == pytest.approx(row.declared_area_m2, rel=2.e-6)


def test_union_count_and_first_air_face():
    g = metal((16,)*3, (3,)*3, (13,)*3).run(n_steps=2, conformal_pec=True).grid
    left = Box((.003,)*3, (.008,.013,.013))
    right = Box((.008,.003,.003), (.013,)*3)
    for a in range(3):
        free = drawn_open_fractions(g, [left, right], a)
        f = np.moveaxis(free, a, 0)[:, :16, :16]
        assert np.sum(1-f) == pytest.approx(1100.)
        np.testing.assert_allclose(f[:, 6, 6], [1]*3 + [0]*11 + [1]*3, atol=1.e-12)
    moved = Box((.0031,.003,.003), (.013,.013,.013))
    assert drawn_open_fractions(g, [moved], 0)[3, 6, 6] == 1.


def test_strict_staircase_rejects_actual_size_error():
    with pytest.raises(ValueError, match="geometry"):
        metal((16,)*3, (3,)*3, (13.2,13,13)).run(n_steps=10, conformal_pec=False)


@pytest.mark.parametrize("axis", range(3))
def test_strict_box_on_high_periodic_face(axis):
    boundary = dict.fromkeys("xyz", "pec")
    boundary["xyz"[axis]] = "periodic"
    sim = Simulation(domain=(.016,) * 3, dx=H, freq_max=12e9, boundary=boundary)
    lo, hi = [.001] * 3, [.015] * 3
    lo[axis], hi[axis] = .005, .016
    box = Box(tuple(lo), tuple(hi))
    sim.add(box, material="pec")
    sim.add_source((.002,) * 3, "ez", amplitude_kind="field")
    sim.add_probe((.002,) * 3, "ez")
    result = sim.run(n_steps=2, conformal_pec=True)
    row = result.realized_geometry.realization_table.row("geometry[0]")
    assert row.realized_area_m2 == pytest.approx(row.declared_area_m2, rel=2.e-6)
    free = drawn_open_fractions(result.grid, [box], axis)
    assert np.sum(1 - np.take(free, 0, axis=axis)) == pytest.approx(14 * 14)
    hi[axis], lo[axis] = .002, 0.
    union = drawn_open_fractions(result.grid, [box, Box(tuple(lo), tuple(hi))], axis)
    assert np.sum(1 - union) == pytest.approx(14 * 14 * 14)


def test_periodic_box_images_share_partial_faces_once():
    sim = Simulation(domain=(.016,) * 3, dx=H, freq_max=12e9,
                     boundary=dict(x="periodic", y="periodic", z="pec"))
    grid = sim.freeze_mesh()
    high = Box((.010, .0155, .003), (.016, .0165, .009))
    low = Box((0., 0., .003), (.002, .0005, .009))
    free = drawn_open_fractions(grid, [high, low], 0)
    np.testing.assert_allclose(free[0, [0, -1], 4], [.5, .5], atol=1.e-12)
    assert np.sum(1 - free[0]) == pytest.approx(6.)
