"""Run delivers report warnings once and keeps informational findings in the report."""

import contextlib
import io
import re
import warnings

import pytest

from rfx import Box, Simulation
from rfx.errors import AccuracyWarning
from rfx.preflight._common import PreflightIssue


INFO_SCENES = ("sheet_plane_realized", "dc_film_pec_face")
SCENES = (*INFO_SCENES, "no_info", "unknown_severity")


def scene(name):
    """Copy the realized-edges cube; put a DC footprint on its PEC face.

    The sheet is the one of test_preflight_reads_realized_edges.py's
    test_sheet_plane_reported_is_the_plane_zeroed_and_its_normal_edge_lives.
    The DC declaration copies test_dc_film_cell_centre_footprint.py's
    _realized with a Box on z=0, exercising the face branch rather than its
    interior footprint.
    """
    sim = Simulation(freq_max=10e9, domain=(.01, .01, .01), dx=.001,
                     boundary="pec", snap="declared")
    if name == "sheet_plane_realized":
        sim.add(Box((.002, .002, .0043), (.008, .008, .0043)), material="pec")
    elif name == "dc_film_pec_face":
        sim.add_thin_conductor(Box((.002, .002, 0), (.008, .008, 0)),
                               sigma_bulk=100., thickness=35e-6)
    else:
        assert name in ("no_info", "unknown_severity")
    sim.add_source((.005, .005, .006), "ez", amplitude_kind="current")
    return sim


def identity(issue):
    return issue.code, str(issue)


def capture_scene(name, monkeypatch):
    """Capture only run's warnings; its delivery flags are read after run() returns."""
    sim = scene(name)
    if name == "unknown_severity":
        implementation = sim._preflight_impl

        def planted(**kwargs):
            report = implementation(**kwargs)
            report.append(PreflightIssue("future severity must remain visible",
                                         code="future_severity", severity="future"))
            return report

        monkeypatch.setattr(sim, "_preflight_impl", planted)

    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        report = sim.preflight()

    observed = []
    gate = sim._run_preflight_gate

    def observe(issues, **kwargs):
        observed.append(issues)
        return gate(issues, **kwargs)

    monkeypatch.setattr(sim, "_run_preflight_gate", observe)
    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        sim.run(n_steps=1, compute_s_params=False)
    assert len(observed) == 1
    return report, observed[0], caught


def preflight_advisories(caught):
    return [w for w in caught if issubclass(w.category, AccuracyWarning)
            and str(w.message).startswith("[run] preflight found ")]


def check_scene(name, captured):
    """Check C1–C4 against the independent public report and run's emitted warnings."""
    report, run_report, caught = captured
    assert report.errors == run_report.errors == []
    assert [identity(i) for i in run_report.warnings] == [identity(i) for i in report.warnings]
    assert [identity(i) for i in run_report.infos] == [identity(i) for i in report.infos]
    assert [i.code for i in report.infos] == ([name] if name in INFO_SCENES else [])
    for item in report.infos:
        assert all(str(item) not in str(w.message) for w in caught), f"C3: info {item.code} emitted"
    assert all(getattr(w.message, "severity", None) != "info" for w in caught), "C3: info emitted"

    delivered = {identity(i) for i in run_report.warnings
                 if getattr(i, "_realization_delivered", False)}
    expected = [identity(i) for i in report.warnings if identity(i) not in delivered]
    advisories = preflight_advisories(caught)
    assert len(advisories) == int(bool(expected)), "C1: advisory presence differs"
    if advisories:
        header, *messages = str(advisories[0].message).split("\n  - ")
        count = int(re.search(r"found (\d+) advisory issue", header).group(1))
        codes = {str(i): i.code for i in report}
        actual = [(codes.get(message), message) for message in messages]
        assert actual == expected, "C1: advisory items differ by code, message or order"
        assert count == len(expected), "C1: advisory count differs"
    for item in report.warnings:
        if identity(item) in delivered:
            hits = [w for w in caught if getattr(w.message, "code", None) == item.code
                    and str(w.message) == str(item)]
            assert len(hits) == 1, f"C2: {item.code} realization delivery count differs"
            assert hits[0].message.source == item.source, f"C2: {item.code} delivery source differs"
    if not report.warnings:
        assert not advisories, "C4: warning-free report emitted a preflight advisory"
    if name == "sheet_plane_realized":
        assert delivered and expected and report.infos, "mixed-delivery scene drifted"
    if name == "unknown_severity":
        assert expected == [("future_severity", "future severity must remain visible")]


@pytest.mark.parametrize("name", SCENES)
def test_run_preflight_gate_matches_report(name, monkeypatch):
    check_scene(name, capture_scene(name, monkeypatch))
