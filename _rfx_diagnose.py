"""Start the environment checker even when the simulator cannot import.

The import-failure report mirrors the header and summary format in rfx.diagnostics.
"""

from __future__ import annotations


def main(argv: list[str] | None = None) -> int:
    """Report package import failures; otherwise run the existing diagnostics."""
    try:
        from rfx.diagnostics import main as diagnose
    except ImportError as exc:
        print("rfx environment diagnostics")
        print("=" * 60)
        print(f"  [FAIL] import rfx: could not import rfx: {exc!r}")
        print("=" * 60)
        print("Summary: 1 critical check(s) failed.")
        return 1
    return diagnose(argv)


if __name__ == "__main__":
    raise SystemExit(main())
