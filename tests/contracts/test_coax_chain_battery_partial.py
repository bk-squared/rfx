"""Only the physically remeasured stages can be read as current records."""
import json

import pytest

from tests import _chain_battery_drift as drift
from tests import _coax_chain_battery as battery


def test_only_remeasured_thru_and_bead_records_are_current():
    stored = json.loads((drift.REPO / "tests/fixtures/coax_chain_battery/fixture.json").read_text())
    current = {("solves", f"{dut}_rung{rung}") for dut in ("thru", "bead") for rung in (4, 6, 9)}
    current.update({("ladder", "thru"), ("ladder", "bead")})
    stages = {(section, key): entry
              for section in ("solves", "ladder", "adfd", "record_length_invariance", "controls")
              for key, entry in stored[section].items()}
    stages.update({(key, key): stored[key] for key in ("pilot", "identity", "plane", "line_witnesses")})
    assert current <= stages.keys()
    for stage, entry in stages.items():
        name = "/".join(stage)
        if stage in current:
            battery.require_current(entry, name)
        else:
            with pytest.raises(ValueError, match="stale under C20"):
                battery.require_current(entry, name)
