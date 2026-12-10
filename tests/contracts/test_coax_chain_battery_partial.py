"""The C20 re-measure keeps historical measurements and refuses their use as current evidence."""
import copy
import json
from types import SimpleNamespace

import pytest

from tests import _chain_battery_drift as drift


def test_partial_assembly_preserves_every_carried_value(tmp_path, monkeypatch):
    driver = drift.load_driver("scripts/diagnostics/coax_chain_battery_measure.py")
    stored_path = drift.REPO / driver.ARTIFACT
    stored = json.loads(stored_path.read_text())
    fresh = copy.deepcopy(stored)
    fresh["solves"] = {k: v for k, v in fresh["solves"].items()
                       if k in driver.C20_SOLVE_KEYS}
    for key in driver.C20_SOLVE_KEYS:
        (tmp_path / f"solve_{key}.json").write_text("{}")
    monkeypatch.setattr(driver, "_assemble_new_records", lambda args, out: fresh)
    target = tmp_path / "assembled" / "fixture.json"
    driver.stage_assemble(SimpleNamespace(stored_fixture=str(stored_path)), tmp_path, target)
    assembled = json.loads(target.read_text())
    marked = []
    for section in ("solves", "ladder", "adfd", "record_length_invariance", "controls"):
        for key, entry in assembled[section].items():
            if section == "solves" and key in driver.C20_SOLVE_KEYS:
                assert entry == stored[section][key]
                continue
            if section == "ladder" and key in ("thru", "bead"):
                assert entry == stored[section][key]
                continue
            marked.append(f"{section}/{key}")
            marker = entry.pop("stale_under_c20")
            assert marker == driver.STALE_C20
            original = copy.deepcopy(stored[section][key])
            original.pop("stale_under_c20", None)
            assert json.dumps(entry, indent=1).encode() == json.dumps(original, indent=1).encode()
    for section in ("pilot", "identity", "plane", "line_witnesses"):
        assert assembled[section].pop("stale_under_c20") == driver.STALE_C20
        original = copy.deepcopy(stored[section])
        original.pop("stale_under_c20", None)
        assert json.dumps(assembled[section], indent=1).encode() == json.dumps(original, indent=1).encode()
        marked.append(section)
    print(f"dry assemble: six solves + two ladders unchanged; {len(marked)} stale entries; "
          "all carried values byte-identical after removing only the marker")


def test_stale_entry_is_refused_and_incomplete_assembly_cannot_write(tmp_path):
    driver = drift.load_driver("scripts/diagnostics/coax_chain_battery_measure.py")
    with pytest.raises(ValueError, match="stale under C20"):
        driver.require_current({"stale_under_c20": driver.STALE_C20}, "open_rung4")
    (tmp_path / "historical.json").write_text(json.dumps({"stale_under_c20": driver.STALE_C20}))
    with pytest.raises(ValueError, match="stale under C20"):
        driver._load_stage(tmp_path, "historical.json")
    with pytest.raises(ValueError, match="missing="):
        driver.stage_assemble(SimpleNamespace(), tmp_path, tmp_path / "fixture.json")
    assert not (tmp_path / "fixture.json").exists()
