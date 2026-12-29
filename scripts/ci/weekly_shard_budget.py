"""Report weekly shard wall time and test ids without recorded durations."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

if __name__ == "__main__" and not __package__:
    from merge_test_durations import load_durations, round_price
else:
    from scripts.ci.merge_test_durations import load_durations, round_price

# pytest-split 0.11 drops a setup or teardown phase longer than this from a stored price.
SETUP_TEARDOWN_LIMIT_S = 600


def valid_duration(value: object) -> bool:
    if not isinstance(value, (int, float)):
        return False
    try:
        round_price(value)
    except (ValueError, OverflowError):
        return False
    return True


def parse_phase(line: bytes) -> tuple[str, str, float]:
    row = json.loads(line)
    if not isinstance(row, list) or len(row) != 3:
        raise ValueError("expected [nodeid, phase, duration]")
    nodeid, when, seconds = row
    if not isinstance(nodeid, str) or not nodeid:
        raise ValueError("invalid nodeid")
    if when not in ("setup", "call", "teardown"):
        raise ValueError("unknown phase")
    if not valid_duration(seconds):
        raise ValueError("invalid duration")
    return nodeid, when, seconds


def durations_from_log(path: Path) -> dict[str, float]:
    """Rebuild pytest-split prices, isolating damage to individual log rows."""
    durations: dict[str, float] = {}
    pending_setup: dict[str, float] = {}
    skipped = 0
    examples = []
    with path.open("rb") as log:
        for number, line in enumerate(log, 1):
            try:
                nodeid, when, seconds = parse_phase(line)
                if when == "setup":
                    pending_setup[nodeid] = seconds
                    continue
                setup = pending_setup.pop(nodeid, None)
                total = durations.get(nodeid, 0.0)
                if setup is not None and setup <= SETUP_TEARDOWN_LIMIT_S:
                    total += setup
                if when == "call" or seconds <= SETUP_TEARDOWN_LIMIT_S:
                    total += seconds
                elif setup is None or setup > SETUP_TEARDOWN_LIMIT_S:
                    continue
                if not valid_duration(total):
                    raise ValueError("duration sum overflow")
                durations[nodeid] = total
            except ValueError as error:
                skipped += 1
                if len(examples) < 3:
                    examples.append(f"line {number}: {error}")
    if skipped:
        print(f"skipped {skipped} invalid duration rows ({', '.join(examples)})")
    return durations


def fresh_durations(
    measured: dict[str, float], recorded: dict[str, float], log: Path | None
) -> dict[str, float] | None:
    """Keep valid changes and recover only the IDs with unusable measurements."""
    invalid = {key for key, value in measured.items() if not valid_duration(value)}
    if not invalid and measured == recorded:
        print("pytest stored no durations: the session did not reach its end")
        return None
    fresh = {k: v for k, v in measured.items() if k not in invalid and recorded.get(k) != v}
    if invalid:
        prices = durations_from_log(log) if log and log.exists() else {}
        recovered = sorted(invalid.intersection(prices))
        omitted = sorted(invalid.difference(prices))
        fresh.update((key, prices[key]) for key in recovered)
        print(f"invalid durations recovered ({len(recovered)}): {recovered}")
        print(f"invalid durations omitted ({len(omitted)}): {omitted}")
    return fresh


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=float, required=True)
    parser.add_argument("--limit-minutes", type=float, required=True)
    parser.add_argument("--fraction", type=float, required=True)
    parser.add_argument("--measured", type=Path, required=True)
    parser.add_argument("--recorded", type=Path, required=True)
    parser.add_argument(
        "--prune",
        action="store_true",
        help="keep only fresh or recovered durations in the upload, or an empty map if none survive",
    )
    parser.add_argument(
        "--log",
        type=Path,
        help="conftest's RFX_DURATIONS_LOG file; recover missing or invalid measurements",
    )
    args = parser.parse_args()

    if args.prune and args.measured.exists() and args.measured.samefile(args.recorded):
        parser.error("--prune needs separate measured and recorded files")

    elapsed = time.time() - args.start
    limit = args.limit_minutes * 60
    print(
        f"shard wall time: {elapsed / 60:.1f} min of a {args.limit_minutes:g} min "
        f"limit ({elapsed / limit * 100:.1f} %)"
    )
    recorded = load_durations(args.recorded)
    ran = None
    try:
        measured = json.loads(args.measured.read_text(encoding="utf-8"))
        if not isinstance(measured, dict):
            raise ValueError("expected a duration map")
    except FileNotFoundError:
        print("measured durations file missing")
    except ValueError:
        print("measured durations file unreadable")
    else:
        ran = fresh_durations(measured, recorded, args.log)
    if ran is None and args.log and args.log.exists():
        ran = durations_from_log(args.log)
        print(f"read {len(ran)} tests from the per-test log {args.log}")
    if ran is None:
        print("tests this shard measured: unknown (no per-test log either)")
        unpriced = "unknown"
    else:
        print(f"tests this shard measured: {len(ran)}")
        unpriced = len(ran.keys() - recorded.keys())
    if args.prune and (ran is not None or args.measured.exists()):
        args.measured.write_text(
            json.dumps(ran or {}, sort_keys=True, indent=4), encoding="utf-8"
        )
    print(f"tests this shard ran with no recorded duration: {unpriced}")

    if elapsed > args.fraction * limit:
        print(
            f"FAIL: shard used more than {args.fraction * 100:g} % of its job limit "
            "— add a weekly shard or regenerate .test_durations (scripts/ci/DURATIONS.md)"
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
