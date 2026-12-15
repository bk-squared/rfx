"""Accept only a clean pip check or rfx's deliberate JAX cap violations."""

import re
import sys
import tomllib
from pathlib import Path

from packaging.requirements import Requirement
from packaging.version import Version


def expected_report(status: int, lines: list[str]) -> bool:
    if status == 0:
        return lines == ["No broken requirements found."]
    if status != 1 or not lines:
        return False

    project = tomllib.loads(Path("pyproject.toml").read_text())["project"]
    bounds = {r.name: r for r in map(Requirement, project["dependencies"]) if r.name in {"jax", "jaxlib"}}
    for line in lines:
        match = re.fullmatch(r"(\S+) (\S+) has requirement (\S+), but you have (\S+) (\S+)\.", line)
        if not match:
            return False
        package, release, requirement, wheel, installed = match.groups()
        bound = bounds.pop(wheel, None)
        if package != project["name"] or Version(release) != Version(project["version"]):
            return False
        if bound is None or Requirement(requirement) != bound:
            return False
        version = Version(installed)
        violated = [s.operator for s in bound.specifier if version not in s]
        if violated != ["<"]:
            return False
    return True


if __name__ == "__main__":
    status = int(sys.argv[1])
    report = Path("pip-check.txt").read_text()
    print(report, end="")
    if not expected_report(status, report.splitlines()):
        sys.exit(f"Unexpected pip check report (status {status})")
