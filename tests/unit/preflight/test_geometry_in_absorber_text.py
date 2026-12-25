"""What ``geometry_in_absorber`` says of a body past the face is what the run builds.

A solid body builds the arrays of the body ending on the face. A PEC wire and a
conductor that a port ends on keep their drawn part.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

from rfx import Box, Cylinder, PolylineWire, Simulation

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from _conductor_continuation_contract import assembled_arrays  # noqa: E402

DX = 0.5e-3
LX, LY, LZ = 0.012, 0.012, 0.004
CROSS = 3 * DX


def _sim(kind, over):
    sim = Simulation(freq_max=10e9, domain=(LX, LY, LZ), dx=DX, cpml_layers=8, boundary="cpml")
    sim.add_material("diel", eps_r=3.55, sigma=0.05, mu_r=2.2)
    y0, y1 = LY - 0.004, LY + over
    box = Box((0.004, y0, 0.0015), (0.008, y1, 0.002))
    if kind == "wire":
        sim.add(PolylineWire(points=((0.006, y0, 0.002), (0.006, y1, 0.002)), radius=0.0), material="pec")
    elif kind == "cylinder":
        sim.add(Cylinder((0.006, (y0 + y1) / 2, 0.002), 0.001, y1 - y0, "y"), material="diel")
    else:
        sim.add(box, material="diel" if kind == "dielectric box" else "pec")
    if kind == "PEC box, port ends on it":
        sim.add_port(position=(0.006, y0, 0.001), component="ez", impedance=50.0, terminates=(box,))
    return sim


@pytest.mark.parametrize("kind", ["dielectric box", "PEC box", "cylinder"])
def test_a_solid_body_past_the_face_builds_the_body_ending_on_it(kind):
    crossing, flush = (assembled_arrays(_sim(kind, over))[1] for over in (CROSS, 0.0))
    assert crossing.keys() == flush.keys()
    differing = [name for name in flush if not np.array_equal(crossing[name], flush[name])]
    assert differing == [], differing


@pytest.mark.parametrize("kind", ["wire", "PEC box, port ends on it"])
def test_a_wire_and_a_port_ended_conductor_keep_their_drawn_part(kind):
    crossing, flush = (assembled_arrays(_sim(kind, over))[1] for over in (CROSS, 0.0))
    assert not np.array_equal(crossing["edge_y"], flush["edge_y"])


def test_the_warning_says_so_once():
    sim = _sim("dielectric box", CROSS)
    sim.add_source((0.006, LY / 2, 0.0025), "ez", amplitude_kind="current")
    findings = [str(issue) for issue in sim.preflight(strict=False)
                if issue.code == "geometry_in_absorber"]
    assert len(findings) == 1, findings
    assert "CPML layers do not hold the body as drawn" in findings[0], findings[0]
    assert "physically meaningless" not in findings[0], findings[0]
