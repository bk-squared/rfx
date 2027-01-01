"""Programmatic consumers of numerical findings."""
import json
import pickle

import pytest

from rfx.preflight._common import (
    PreflightConfigError, PreflightErrorWarning, PreflightIssue, PreflightReport, PreflightWarning,
)
from rfx.preflight.findings import Quantity, measured


def test_run_budget_has_no_part_and_keeps_integer_precision():
    needed = 2**54 + 1
    message = measured("Need {memory} bytes", memory=Quantity(needed, "byte", 4096),
                       steps=Quantity(45, "step"))
    finding = PreflightIssue(message, code="budget")
    record = json.loads(PreflightReport([finding]).to_json())["issues"][0]
    assert record["subjects"] == [] and record["subject_names"] == {}
    assert record["values"] == {
        "memory": {"value": needed, "unit": "byte", "limit": 4096},
        "steps": {"value": 45, "unit": "step", "limit": None},
    }


@pytest.mark.parametrize("kind", [PreflightWarning, PreflightErrorWarning, PreflightConfigError])
def test_wire_end_and_raw_distance_survive_capture(kind):
    message = measured("End {end} gap {gap:mm|.2f} mm exceeds {gap.limit:mm|.2f} mm",
                       end="+z", gap=Quantity(.001234, "m", .001))
    event = kind(message, code="wire", subjects=("port[0]",))
    diagnostic = pickle.loads(pickle.dumps(event.diagnostic))
    assert diagnostic.message == "End +z gap 1.23 mm exceeds 1.00 mm"
    assert diagnostic.values == {"end": "+z", "gap": .001234}
    record = PreflightIssue(diagnostic, subjects=event.subjects).to_dict()
    assert record["severity"] == ("warning" if kind is PreflightWarning else "error")
    assert record["values"] == {
        "end": {"value": "+z", "unit": None, "limit": None},
        "gap": {"value": .001234, "unit": "m", "limit": .001},
    }
    if isinstance(event, PreflightWarning):
        assert event.to_dict()["values"] == record["values"]


def test_nonfinite_observation_is_valid_strict_json():
    issue = PreflightIssue(measured("Invalid {x}", x=Quantity(float("inf"), "m", 0)))
    assert json.loads(json.dumps(issue.to_dict(), allow_nan=False))["values"]["x"]["value"] == "inf"


def test_invalid_observations_are_refused():
    with pytest.raises(TypeError):
        measured("Gap {gap}", gap=.1)
    with pytest.raises(ValueError):
        measured("End {end}", end="+z")
    with pytest.raises(ValueError):
        Quantity(1, "m", (2, 1))
