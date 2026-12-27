"""A body whose faces sit on graded nodes is scored against the cells it spans."""
from __future__ import annotations

import warnings

import numpy as np
import pytest

import rfx
from rfx.boundaries.spec import Boundary, BoundarySpec
from rfx.preflight.mesh import _local_cell

BOARD = 4e-3


def _resolution_findings(dz, lo, hi, z_lo):
    sim = rfx.Simulation(domain=(BOARD, BOARD, float(np.sum(dz))), dx=float(dz.max()), freq_max=6e9,
                         boundary=BoundarySpec(x="cpml", y="cpml", z=Boundary(lo=z_lo, hi="cpml")),
                         cpml_layers=8, dz_profile=dz)
    sim.add_material("d", eps_r=4.0)
    sim.add(rfx.Box((0.0, 0.0, lo), (BOARD, BOARD, hi)), material="d")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        issues = sim.preflight()
    return [str(issue) for issue in issues if "'d' z-extent" in str(issue) and "below 1 cell" in str(issue)]


def _three_steps():
    return np.r_[np.full(10, 0.2e-3), np.full(3, 0.1e-3), np.full(10, 0.2e-3)]


@pytest.mark.parametrize("z_lo", ["pec", "cpml"])
def test_one_cell_body_on_overshooting_nodes_is_one_cell(z_lo):
    dz = _three_steps()
    nodes = np.concatenate([[0.0], np.cumsum(dz)])
    assert nodes[10] != 2.0e-3 and nodes[10] > 2.0e-3
    assert _local_cell(dz, 2.0e-3, 2.1e-3, 0.2e-3) == 0.1e-3
    assert _resolution_findings(dz, 2.0e-3, 2.1e-3, z_lo) == []


def test_body_thinner_than_its_cell_still_warns():
    dz = _three_steps()
    findings = _resolution_findings(dz, 2.0e-3, 2.05e-3, "pec")
    assert len(findings) == 1 and "0.5 cells" in findings[0]


def _ulp_short_case():
    for below in range(4, 40):
        dz = np.r_[np.full(below, 0.21e-3), [63.5e-6], np.full(8, 0.21e-3)]
        lo = float(np.cumsum(dz)[below - 1])
        hi = lo + 63.5e-6
        c1, c2 = rfx.Box((0.0, 0.0, lo), (BOARD, BOARD, hi)).bounding_box()
        if abs(c2[2] - c1[2]) < 63.5e-6:
            return dz, lo, hi
    return None


def test_one_cell_body_whose_extent_rounds_below_its_cell():
    case = _ulp_short_case()
    assert case is not None
    dz, lo, hi = case
    assert abs(hi - lo) < 63.5e-6
    assert _local_cell(dz, lo, hi, 0.21e-3) == 63.5e-6
    assert _resolution_findings(dz, lo, hi, "pec") == []
