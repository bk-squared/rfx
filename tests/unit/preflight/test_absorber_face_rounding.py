"""A body face a rounding residue past the absorber boundary ends on it (#3644)."""

import numpy as np
import pytest

from rfx import Box, Simulation
from rfx._internal._grid_metric import node_tie_tol

DX = 0.5e-3
LX, LY, LZ = 0.03, 37e-3, 0.004
RAMP = DX * 0.8 ** np.arange(1, 4)
GRADED = np.concatenate([RAMP[::-1], np.full(20, DX), RAMP])


def _intrusions(sim):
    findings = sim.preflight(strict=False)
    assert not [m for m in findings if "cannot be assembled" in m]
    return [m for m in findings if "extends into CPML" in m]


def _sim(lo, hi, dy_profile=None):
    ly = LY if dy_profile is None else float(np.sum(dy_profile))
    kwargs = {} if dy_profile is None else {"dy_profile": dy_profile}
    sim = Simulation(freq_max=10e9, domain=(LX, ly, LZ), dx=DX, cpml_layers=8,
                     boundary="cpml", **kwargs)
    sim.add_material("sub", eps_r=3.55)
    sim.add(Box(lo, hi), material="sub")
    sim.add_source((LX / 2, ly / 2, 0.003), "ez")
    return sim


def _residue_cases():
    hi_y = 1 * 1e-3 + 36 * 1e-3
    lo_x = 10 * 1e-3 - (1 * 1e-3 + 9 * 1e-3)
    graded_ly = float(np.sum(GRADED))
    graded_hi = float(np.nextafter(graded_ly, np.inf))
    return [
        pytest.param((0.0, 0.0, 0.0), (LX, hi_y, 0.0015), None, hi_y - LY, id="y-hi-sum"),
        pytest.param((lo_x, 0.0, 0.0), (LX, 0.01, 0.0015), None, -lo_x, id="x-lo-difference"),
        pytest.param((0.0, 0.0, 0.0), (LX, graded_hi, 0.0015), GRADED, graded_hi - graded_ly,
                     id="graded-y-hi"),
    ]


@pytest.mark.parametrize("lo, hi, profile, residue", _residue_cases())
def test_face_a_rounding_residue_past_the_boundary_is_on_it(lo, hi, profile, residue):
    assert 0.0 < residue < 1e-15
    assert _intrusions(_sim(lo, hi, profile)) == []


@pytest.mark.parametrize("over", [1e-6, 5e-6, 0.25e-3, 1.5e-3])
def test_overshoot_beyond_the_node_band_still_warns(over):
    assert over > 10 * node_tie_tol(LY, DX)
    hits = _intrusions(_sim((0.0, 0.0, 0.0), (LX, LY + over, 0.0015)))
    assert len(hits) == 1
    assert "y-hi absorber boundary" in hits[0]


def test_graded_face_overshoot_beyond_its_cell_band_still_warns():
    ly = float(np.sum(GRADED))
    hits = _intrusions(_sim((0.0, 0.0, 0.0), (LX, ly + 0.05 * GRADED[-1], 0.0015), GRADED))
    assert len(hits) == 1
    assert "y-hi absorber boundary" in hits[0]
