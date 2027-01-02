"""Record weekly CPU device gaps and run the uncovered three-device tests."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

import pytest
import yaml

THREE = re.compile(
    r"host_platform_device_count=3\b|\b(?:three|3)\s+(?:(?:forced|virtual|CPU|host|JAX)\s+)*devices\b",
    re.IGNORECASE,
)


class Results:
    def __init__(self) -> None:
        self.skipped: set[str] = set()
        self.ran: set[str] = set()

    def pytest_runtest_logreport(self, report: pytest.TestReport) -> None:
        if report.skipped and not hasattr(report, "wasxfail"):
            if isinstance(report.longrepr, tuple) and THREE.search(report.longrepr[2]):
                self.skipped.add(report.nodeid)
        elif report.when == "call":
            self.ran.add(report.nodeid)


class Receipt(Results):
    def pytest_sessionfinish(self) -> None:
        path = Path(os.environ["RFX_DEVICE_LOG"])
        ids = self.skipped if path.name.startswith("slow-") else self.ran
        with path.open("a", encoding="utf8") as stream:
            print(json.dumps(sorted(ids)), file=stream)


def pytest_configure(config: pytest.Config) -> None:
    if os.environ.get("PYTEST_PLUGINS") == __name__:
        del os.environ["PYTEST_PLUGINS"]
    if "PYTEST_CURRENT_TEST" not in os.environ:
        config.pluginmanager.register(Receipt())


def uncovered(directory: Path, jobs: dict) -> list[str]:
    def read(name: str) -> set[str]:
        lines = (directory / f"{name}.jsonl").read_text(encoding="utf8").splitlines()
        if not lines:
            raise ValueError(f"Empty device receipt for {name}")
        return {node for line in lines for node in json.loads(line)}

    skipped: set[str] = set()
    for group in jobs["slow-tests"]["strategy"]["matrix"]["group"]:
        skipped.update(read(f"slow-{group}"))
    ran = read("three-device")
    for row in jobs["device-coverage"]["strategy"]["matrix"]["include"]:
        ran.update(read(row["selection"]))
    missing = sorted(skipped - ran)
    print(f"Three-device skips: {len(skipped)}, covered: {len(skipped & ran)}, remaining: {len(missing)}")
    return missing


def main() -> int:
    jobs = yaml.safe_load(Path(".github/workflows/validation.yml").read_text())["jobs"]
    missing = uncovered(Path("device-reports"), jobs)
    if not missing:
        return 0
    result = Results()
    code = pytest.main(["-v", "-ra", "-p", "no:cacheprovider", "-o", "addopts=", *missing], plugins=[result])
    if code:
        return code
    if result.ran != set(missing):
        print("Three-device selection did not run as requested:", sorted(set(missing) ^ result.ran))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
