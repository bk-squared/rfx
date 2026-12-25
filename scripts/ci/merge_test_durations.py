#!/usr/bin/env python3
"""Merge per-shard pytest-split duration files into one .test_durations.

Usage: python scripts/ci/merge_test_durations.py OUT_PATH SHARD_JSON [SHARD_JSON ...]

Every input is a {nodeid: seconds} map written by ``pytest --store-durations``.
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


def main(argv: list[str]) -> int:
    if len(argv) < 3:
        print(__doc__)
        return 2
    out, inputs = argv[1], argv[2:]
    merged: dict[str, float] = {}
    for path in inputs:
        with open(path) as f:
            part = json.load(f)
        if not isinstance(part, dict):
            raise SystemExit(f"{path}: not a nodeid->seconds map")
        for nodeid, seconds in part.items():
            try:
                merged[nodeid] = round_price(seconds)
            except (ValueError, OverflowError) as exc:
                raise SystemExit(f"{path}: invalid seconds for {nodeid!r}: {exc}") from None
        print(f"{path}: {len(part)} tests, {sum(part.values()):.1f} s")
    with open(out, "w") as f:
        json.dump(dict(sorted(merged.items())), f, indent=4, sort_keys=True)
        f.write("\n")
    total = sum(merged.values())
    print(f"{out}: {len(merged)} tests, {total:.0f} s total, from {len(inputs)} files")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
