"""The console diagnostic reports broken JAX without changing package imports."""

from importlib.metadata import EntryPoint
import json
import os
from pathlib import Path
import subprocess
import sys
import tomllib

import pytest


@pytest.mark.parametrize("broken_package", ["absent", "jax", "jaxlib"])
def test_diagnose_reports_missing_jax(broken_package):
    """Load the declared console entry point in a child with broken JAX."""
    root = Path(__file__).resolve().parents[2]
    setup = """
from importlib.util import find_spec
assert find_spec("jax") is None
try:
    import rfx
except ModuleNotFoundError as exc:
    assert exc.name == "jax"
else:
    raise AssertionError("import rfx accepted missing JAX")
""" if broken_package == "absent" else f"""
import jax
import jaxlib
{broken_package}.__version__ = "0.6.2"
"""
    invocation = """
from importlib.metadata import EntryPoint
from pathlib import Path
import tomllib

project = tomllib.loads(Path("pyproject.toml").read_text())
target = project["project"]["scripts"]["rfx-diagnose"]
raise SystemExit(EntryPoint("rfx-diagnose", target, "console_scripts").load()())
"""
    command = [sys.executable]
    if broken_package == "absent":
        command.append("-S")
    command.extend(["-c", setup + invocation])
    result = subprocess.run(
        command, cwd=root, env=dict(os.environ, PYTHONPATH=str(root)),
        text=True, capture_output=True, timeout=60,
    )
    print("DIAGNOSE_COMMAND=" + json.dumps(command), file=sys.stderr)
    print("DIAGNOSE_RETURN_CODE=" + str(result.returncode), file=sys.stderr)
    print(result.stdout, end="", file=sys.stderr)
    print(result.stderr, end="", file=sys.stderr)
    assert result.returncode == 1
    assert "rfx environment diagnostics" in result.stdout
    assert "[FAIL]" in result.stdout
    assert "jax" in result.stdout
    assert "critical check(s) failed" in result.stdout
    assert "Traceback" not in result.stderr
    if broken_package != "absent":
        assert f"{broken_package} 0.6.2" in result.stdout
        assert "rfx runtime floor" in result.stdout


def test_diagnose_module_reports_missing_jax():
    root = Path(__file__).resolve().parents[2]
    result = subprocess.run(
        [sys.executable, "-S", "-m", "_rfx_diagnose"],
        cwd=root, env=dict(os.environ, PYTHONPATH=str(root)),
        text=True, capture_output=True, timeout=60,
    )
    assert result.returncode == 1
    assert "[FAIL]" in result.stdout and "jax" in result.stdout
    assert "critical check(s) failed" in result.stdout
    assert "Traceback" not in result.stderr


def test_diagnose_delegates_healthy_entry_point(monkeypatch):
    """The declared bootstrap preserves the existing checker's call and result."""
    from rfx import diagnostics

    calls = []

    def existing_main(argv):
        calls.append(argv)
        return 7

    monkeypatch.setattr(diagnostics, "main", existing_main)
    root = Path(__file__).resolve().parents[2]
    project = tomllib.loads((root / "pyproject.toml").read_text())
    target = project["project"]["scripts"]["rfx-diagnose"]
    diagnose = EntryPoint("rfx-diagnose", target, "console_scripts").load()
    arguments = []
    assert diagnose(arguments) == 7
    assert calls == [arguments]


def test_diagnose_entry_module_is_included_in_build_configuration():
    """The declared console module exists and is explicitly shipped by setuptools."""
    root = Path(__file__).resolve().parents[2]
    project = tomllib.loads((root / "pyproject.toml").read_text())
    target = project["project"]["scripts"]["rfx-diagnose"]
    module, _ = target.split(":")
    assert (root / Path(*module.split("."))).with_suffix(".py").is_file()
    assert module in project["tool"]["setuptools"]["py-modules"]
