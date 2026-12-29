#!/usr/bin/env python3
"""Merge per-shard pytest-split duration files into one .test_durations.

Usage: python scripts/ci/merge_test_durations.py OUT_PATH SHARD_JSON [SHARD_JSON ...]

       python scripts/ci/merge_test_durations.py --expand INPUT [OUTPUT]

Inputs can be flat pytest-split maps or grouped repository files. Merging into
.test_durations or .test_durations_weekly groups by file, test and parameter.
Expand to flat JSON before pytest-split, in place if OUTPUT is omitted.
Seconds must be nonnegative numbers, finite before and after rounding.
The output holds exactly the union of the measured nodeids (later inputs win on
duplicates), sorted, so the committed file lists what the lanes actually run
and nothing that no longer exists. Prices are rounded to two significant figures
(``round_price``): a re-measurement then rewrites only the tests whose price really
moved, and no positive price becomes 0, which pytest-split would place at no cost.

It prints each input's test count and summed seconds. Compare each shard's sum with the pytest
session time its job log reports (the ``= ... in Ns =`` line): a shard well short of it has lost
a phase, most often a setup or teardown over 600 s, which ``--store-durations`` does not store.
"""
import json
import math
import sys
from pathlib import Path


def round_price(seconds: float) -> float:
    """Two significant figures; a positive price stays positive."""
    if isinstance(seconds, bool) or not isinstance(seconds, (int, float)):
        raise ValueError("seconds must be a number")
    if seconds < 0 or not math.isfinite(seconds):
        raise ValueError("seconds must be finite and nonnegative")
    price = float(f"{seconds:.2g}")
    if not math.isfinite(price):
        raise ValueError("rounded seconds overflow")
    return price


def load_durations(path: Path) -> dict[str, float]:
    """Read a flat artifact or restore the sorted nodeids of a grouped file."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a duration map")
    if not any(isinstance(value, dict) for value in data.values()):
        return data
    prices = {}
    for filename, tests in data.items():
        if "::" in filename or not isinstance(tests, dict) or not tests:
            raise ValueError(f"{path}: invalid group for {filename!r}")
        for test, cases in tests.items():
            if "[" in test or not isinstance(cases, dict) or not cases:
                raise ValueError(f"{path}: invalid cases for {test!r}")
            for suffix, seconds in cases.items():
                if suffix and not suffix.startswith("["):
                    raise ValueError(f"{path}: invalid parameter suffix {suffix!r}")
                nodeid = f"{filename}::{test}{suffix}" if test or suffix else filename
                prices[nodeid] = seconds
    return dict(sorted(prices.items()))


def grouped(prices: dict[str, float]) -> dict[str, dict[str, dict[str, float]]]:
    result: dict[str, dict[str, dict[str, float]]] = {}
    for nodeid, seconds in prices.items():
        filename, separator, rest = nodeid.partition("::")
        if separator and not rest:
            raise ValueError(f"empty test name in {nodeid!r}")
        test, bracket, parameter = rest.partition("[")
        result.setdefault(filename, {}).setdefault(test, {})[bracket + parameter] = seconds
    return result


def main(argv: list[str]) -> int:
    if argv[1:2] == ["--expand"]:
        if len(argv) not in (3, 4):
            print(__doc__)
            return 2
        prices = load_durations(Path(argv[2]))
        for seconds in prices.values():
            round_price(seconds)
        Path(argv[-1]).write_text(json.dumps(prices, indent=4) + "\n", encoding="utf-8")
        return 0
    if len(argv) < 3:
        print(__doc__)
        return 2
    out, inputs = argv[1], argv[2:]
    merged: dict[str, float] = {}
    for path in inputs:
        part = load_durations(Path(path))
        for nodeid, seconds in part.items():
            try:
                merged[nodeid] = round_price(seconds)
            except (ValueError, OverflowError) as exc:
                raise SystemExit(f"{path}: invalid seconds for {nodeid!r}: {exc}") from None
        print(f"{path}: {len(part)} tests, {sum(part.values()):.1f} s")
    compact = Path(out).name in (".test_durations", ".test_durations_weekly")
    text = json.dumps(grouped(merged) if compact else merged, indent=0 if compact else 4, sort_keys=True)
    Path(out).write_text(text + "\n", encoding="utf-8")
    total = sum(merged.values())
    print(f"{out}: {len(merged)} tests, {total:.0f} s total, from {len(inputs)} files")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
