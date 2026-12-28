"""merge_test_durations rounds prices to two significant figures and never to zero."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys

import pytest

pytestmark = pytest.mark.tooling

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("merge_test_durations", ROOT / "scripts/ci/merge_test_durations.py")
merge = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(merge)


@pytest.mark.parametrize(("seconds", "price"), [
    (1234.567, 1200.0), (12.3456, 12.0), (0.98765, 0.99), (0.0123456, 0.012),
    (0.000123, 0.00012), (2.0e-7, 2.0e-7), (0.0, 0.0), (95.0, 95.0), (99.6, 100.0),
])
def test_round_price_keeps_two_significant_figures(seconds, price):
    assert merge.round_price(seconds) == price


def test_merged_file_holds_rounded_prices_and_later_inputs_win(tmp_path):
    a, b, out = tmp_path / "a.json", tmp_path / "b.json", tmp_path / "out.json"
    empty = tmp_path / "empty.json"
    a.write_text(json.dumps({"t.py::z": 0, "t.py::x": 0.0004567, "t.py::y": 3.14159}))
    b.write_text(json.dumps({"t.py::y": 27.777}))
    empty.write_text("{}")
    assert merge.main(["merge", str(out), str(a), str(b), str(empty)]) == 0
    assert list(json.loads(out.read_text()).items()) == [
        ("t.py::x", 0.00046), ("t.py::y", 28.0), ("t.py::z", 0.0),
    ]


def test_refresh_combines_grouped_prices_with_flat_measurements_in_nodeid_order(tmp_path):
    seed = tmp_path / ".test_durations_weekly"
    shard = tmp_path / "shard.json"
    flat = tmp_path / "expanded.json"
    seed.write_text('{"b.py":{"TestGrid::test_run":{"[x::y]": 2, "[z]": 4}}}')
    shard.write_text('{"a.py::test_one": 0, "b.py::TestGrid::test_run[x::y]": 3.14}')
    merge.main(["merge", str(seed), str(seed), str(shard)])
    assert json.loads(seed.read_text())["b.py"]["TestGrid::test_run"] == {"[x::y]": 3.1, "[z]": 4}
    merge.main(["merge", "--expand", str(seed), str(flat)])
    assert list(json.loads(flat.read_text()).items()) == [
        ("a.py::test_one", 0), ("b.py::TestGrid::test_run[x::y]", 3.1), ("b.py::TestGrid::test_run[z]", 4),
    ]


@pytest.mark.parametrize("seconds", [
    True, False, None, "3.14", -1, float("nan"), float("inf"), -float("inf"),
    pytest.param(10**400, id="conversion-overflow"),
    pytest.param(sys.float_info.max, id="rounding-overflow"),
])
def test_invalid_later_duration_leaves_destination_unchanged(tmp_path, seconds):
    a, b, out = tmp_path / "a.json", tmp_path / "b.json", tmp_path / "out.json"
    a.write_text(json.dumps({"t.py::x": 3.14}))
    b.write_text(json.dumps({"t.py::x": seconds}))
    original = b'{"t.py::old": 42}\n'
    out.write_bytes(original)
    with pytest.raises(SystemExit, match="invalid seconds for 't.py::x'"):
        merge.main(["merge", str(out), str(a), str(b)])
    assert out.read_bytes() == original
