"""The preflight line on the loss at a round or slanted edge of a resistive film."""

from dataclasses import dataclass
import re
from typing import Any
import warnings

import numpy as np
import pytest

from rfx import Box, Cylinder, Simulation

CODE = "film_edge_loss"
MID = 0.01
Z = 0.005
A = 4e-3
T = 1e-5


@dataclass(frozen=True)
class Drawn:
    """A flat shape given by a rule on (u, v) about the middle of the plane."""

    inside: Any
    half: tuple
    area: float

    def bounding_box(self):
        return ((MID - self.half[0], MID - self.half[1], Z), (MID + self.half[0], MID + self.half[1], Z))

    def footprint_area(self, normal):
        return self.area if normal == 2 else None

    def mask_on_coords(self, x, y, z):
        u, v = np.asarray(x)[:, None, None] - MID, np.asarray(y)[None, :, None] - MID
        return self.inside(u, v) & (np.abs(np.asarray(z)[None, None, :] - Z) <= 1e-9)


def turned(angle, long, wide):
    """A rectangle turned in its plane."""
    c, s = np.cos(angle), np.sin(angle)
    half = (0.5 * (long * c + wide * s), 0.5 * (long * s + wide * c))
    return Drawn(lambda u, v: (abs(c * u + s * v) <= long / 2) & (abs(c * v - s * u) <= wide / 2),
                 half, long * wide)


DISC = Cylinder((MID, MID, Z), A, 0.0)
SQUARE = turned(np.pi / 4, 7e-3, 7e-3)
RING = Drawn(lambda u, v: (np.hypot(u, v) <= A) & (np.hypot(u, v) >= 3e-3), (A, A), np.pi * (A**2 - 9e-6))
STRIP = turned(np.pi / 6, 16e-3, 2e-3)
CUT = Drawn(lambda u, v: (abs(u) <= A) & (abs(v) <= A) & (u + v <= 7e-3), (A, A), 63.5e-6)
STEPS = Drawn(lambda u, v: (abs(u) <= A) & (abs(v) <= A) & ((u <= 0) | (v <= 0)), (A, A), 48e-6)


def squares(u, v):
    return (abs(abs(u) - 2e-3) <= 1.5e-3) & (abs(abs(v) - 2e-3) <= 1.5e-3)


SQUARES = Drawn(squares, (3.5e-3, 3.5e-3), 36e-6)
BETWEEN_LINES = Drawn(lambda u, v: (abs(u) <= 3.275e-3) & (abs(v) <= 3.275e-3), (3.275e-3, 3.275e-3), 6.55e-3**2)


def findings(shape, resistance, cell, *more, freq_max=4e9, domain=(2 * MID, 2 * MID, 2 * Z), substrate=None, mu_r=1.0):
    sim = Simulation(freq_max=freq_max, domain=domain, dx=cell, boundary="pec", snap="declared")
    if substrate:
        sim.add_material("below", eps_r=substrate, mu_r=mu_r)
        sim.add(Box((0, 0, 0), (2 * MID, 2 * MID, Z)), material="below")
    sim.add_thin_conductor(shape, sigma_bulk=1 / (resistance * T), thickness=T)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for other in more:
            sim.add_thin_conductor(other, sigma_bulk=1e5, thickness=T)
        return sim.preflight(check_ntff=False, check_resolution=False).by_code(CODE)


def percent(found):
    """Upper values at low frequency and at the highest frequency, and that frequency in GHz."""
    issue, = found
    assert issue.severity == "warning"
    return tuple(float(v) for v in re.search(
        r"up to about (\d+)% too much at low frequency and up to about (\d+)% at ([\d.]+) GHz", str(issue)).groups())


@pytest.mark.parametrize("shape", (DISC, SQUARE), ids=("disc", "turned_square"))
def test_the_estimate_falls_in_proportion_to_the_cell(shape):
    coarse, fine = (percent(findings(shape, 150.0, cell))[0] for cell in (A / 8, A / 16))
    assert 40 <= coarse <= 56
    assert fine == pytest.approx(coarse / 2, rel=0.08)


def test_the_number_covers_the_whole_band():
    """A film of high sheet resistance has its largest excess far below freq_max."""
    low, high, frequency = percent(findings(DISC, 1000.0, A / 8))
    assert high < low / 2 and frequency == 4.0
    issue, = findings(DISC, 1000.0, A / 16, freq_max=8e9)
    assert "at 5.95 GHz, and not estimated above that" in str(issue)
    assert findings(DISC, 1000.0, A / 40) == []


def test_a_dielectric_lowers_the_frequency_the_number_holds_to():
    on_ceramic = findings(DISC, 1000.0, A / 8, freq_max=8e9, substrate=4.0)
    assert "at 2.98 GHz, and not estimated above that" in str(on_ceramic[0])


def test_the_film_normal_does_not_matter():
    turned_disc = Cylinder((Z, MID, MID), A, 0.0, axis="x")
    assert percent(findings(turned_disc, 150.0, A / 8, domain=(2 * Z, 2 * MID, 2 * MID))) == percent(
        findings(DISC, 150.0, A / 8))


@pytest.mark.parametrize("shape,resistance,cell,more,reason", (
    (RING, 150.0, 0.25e-3, (), "a hole"),
    (STRIP, 150.0, 0.125e-3, (), "a narrow part"),
    (DISC, 150.0, 1e-3, (), "only 4.0 cells"),
    (DISC, 1.0, 0.5e-3, (), "conducts so well"),
    (DISC, 150.0, 0.5e-3, (Box((MID, MID + 3e-3, Z), (MID + 2e-3, MID + 8e-3, Z)),), "touches a conductor"),
    (DISC, 150.0, 0.5e-3, (Box((MID, MID - 1e-3, Z - 2e-3), (MID, MID + 1e-3, Z + 2e-3)),), "touches a conductor"),
), ids=("ring", "strip", "coarse", "good_conductor", "contact", "contact_with_a_film_across"))
def test_a_film_outside_the_table_gets_no_number(shape, resistance, cell, more, reason):
    issue, = findings(shape, resistance, cell, *more)
    assert "not estimated" in str(issue) and reason in str(issue)
    assert "too much" not in str(issue)


@pytest.mark.parametrize("mu_r", (4.0, 0.8))
def test_a_magnetic_substrate_gets_no_number(mu_r):
    issue, = findings(DISC, 150.0, A / 8, substrate=1.0, mu_r=mu_r)
    assert "not estimated, because a magnetic material" in str(issue)


def test_a_film_across_that_stays_clear_changes_nothing():
    clear = Box((MID, MID - 1e-3, Z + 1e-3), (MID, MID + 1e-3, Z + 3e-3))
    assert percent(findings(DISC, 150.0, A / 8, clear)) == percent(findings(DISC, 150.0, A / 8))


@pytest.mark.parametrize("shape,more", (
    (Box((MID - A, MID - A, Z), (MID + A, MID + A, Z)), ()),
    (STEPS, ()),
    (CUT, ()),
    (SQUARES, ()),
    (BETWEEN_LINES, ()),
    (DISC, (Drawn(lambda u, v: np.hypot(u, v) >= 3e-3, (8e-3, 8e-3), 256e-6 - np.pi * 9e-6),)),
), ids=("box", "edges_along_the_mesh", "one_cut_corner", "squares_on_mesh_lines", "square_between_mesh_lines", "rim_in_metal"))
def test_a_film_without_a_free_staircased_edge_is_silent(shape, more):
    assert findings(shape, 150.0, 0.5e-3, *more) == []
