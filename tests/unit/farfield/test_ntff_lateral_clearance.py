"""Regression coverage for NTFF clearance from lateral PEC-sheet edges.

These tests exercise only the public ``Simulation`` construction and preflight
API.  They deliberately keep the source farther from the relevant NTFF face
than the PEC sheet edge so a warning cannot be attributed to the source.

Ownership (#931 §1.3): the plate really is a sheet, so it is DECLARED one —
a zero-thickness Box on the z = 50 mm node plane. It used to be drawn one cell
thick, which the contract reads as a volume with walls on both bounding
planes. Every distance this file gates is measured to the z = 50 mm face or to
a lateral edge, and none of them moves under the sheet declaration: that is
why this fixture is the cheap regression case for re-pointing the clearance
check at realized wall planes rather than the declared bounding box.
"""

from __future__ import annotations

from rfx import Box, Simulation


FREQ = 10e9
DOMAIN = (0.120, 0.120, 0.120)
SHEET_LO = (0.040, 0.040, 0.050)
SHEET_HI = (0.080, 0.080, 0.050)
SOURCE = (0.060, 0.060, 0.056)


def _preflight_with_ntff(corner_lo, corner_hi):
    sim = Simulation(
        snap="declared",
        freq_max=FREQ,
        domain=DOMAIN,
        dx=2e-3,
        boundary="cpml",
        cpml_layers=4,
    )
    sim.add(Box(SHEET_LO, SHEET_HI), material="pec")
    sim.add_source(SOURCE, "ez")
    sim.add_ntff_box(corner_lo, corner_hi, freqs=(FREQ,))
    return sim.preflight()


def _strong_ntff_clearance_issues(report):
    return [
        issue
        for issue in report
        if getattr(issue, "code", None) == "ntff_near_field"
        and "below λ/4" in issue
    ]


def test_ntff_lateral_face_warns_near_pec_sheet_edge():
    """x_hi is 4 mm from the sheet edge but 24 mm from the source."""
    report = _preflight_with_ntff(
        corner_lo=(0.020, 0.020, 0.025),
        corner_hi=(0.084, 0.100, 0.085),
    )

    issues = _strong_ntff_clearance_issues(report)
    assert any("NTFF face x_hi" in issue and "geometry 'pec'" in issue
               for issue in issues), (
        "expected x_hi clearance warning anchored on the lateral PEC edge; "
        f"got: {issues!r}"
    )


def test_ntff_box_clear_of_every_pec_edge_has_no_clearance_warning():
    """Every box face is at least 20 mm (> λ/2) from the PEC sheet."""
    report = _preflight_with_ntff(
        corner_lo=(0.020, 0.020, 0.025),
        corner_hi=(0.100, 0.100, 0.085),
    )

    issues = [
        issue
        for issue in report
        if getattr(issue, "code", None) == "ntff_near_field"
    ]
    assert issues == [], f"expected no NTFF clearance warning; got: {issues!r}"


def test_ntff_z_face_warns_near_pec_sheet_broad_side():
    """Control: z_lo is 4 mm below the sheet's broad side (z = 50 mm)."""
    report = _preflight_with_ntff(
        corner_lo=(0.020, 0.020, 0.046),
        corner_hi=(0.100, 0.100, 0.085),
    )

    issues = _strong_ntff_clearance_issues(report)
    assert any("NTFF face z_lo" in issue and "geometry 'pec'" in issue
               for issue in issues), (
        "expected z_lo clearance warning anchored on the PEC broad side; "
        f"got: {issues!r}"
    )


def test_the_plate_realizes_on_the_plane_it_was_drawn_on():
    """Build-time (no solve) ownership check: one sheet, one wall plane at
    z = 50 mm, no cell — the geometry every clearance number above is
    measured against."""
    from tests._realized_geometry import (
        assert_sheet_planes, assert_wall_planes, realized)

    sim = Simulation(freq_max=FREQ, domain=DOMAIN, dx=2e-3,
                     boundary="cpml", cpml_layers=4)
    sim.add(Box(SHEET_LO, SHEET_HI), material="pec")
    assert realized(sim).pec_mask is None, "a sheet owns no cell"
    assert_sheet_planes(sim, 2, expected_m=(SHEET_LO[2],), what="the plate")
    assert_wall_planes(sim, 2, expected_m=(SHEET_LO[2],), what="the plate")


def _bodies_outside(board_hi, box_hi, material="board"):
    sim = Simulation(freq_max=FREQ, domain=DOMAIN, dx=2e-3, boundary="cpml", cpml_layers=4)
    sim.add_material("board", eps_r=4.0)
    sim.add_material("foam", eps_r=1.0)
    sim.add(Box((0.040, 0.040, 0.050), (board_hi, 0.080, 0.056)), material=material)
    sim.add_source((0.060, 0.060, 0.060), "ex")
    sim.add_ntff_box((0.030, 0.030, 0.030), (box_hi, 0.090, 0.090), freqs=(FREQ,))
    return [str(issue) for issue in sim.preflight() if issue.code == "ntff_body_outside"]


def test_a_dielectric_that_leaves_the_far_field_box_is_named_with_its_face():
    found = _bodies_outside(board_hi=0.120, box_hi=0.090)
    assert len(found) == 1 and "'board' reaches beyond the far-field box at x_hi." in found[0]


def test_a_body_inside_or_flush_with_the_box_or_of_vacuum_is_not_named():
    assert _bodies_outside(board_hi=0.080, box_hi=0.090) == []
    assert _bodies_outside(board_hi=0.090, box_hi=0.090) == []
    assert _bodies_outside(board_hi=0.120, box_hi=0.090, material="foam") == []
