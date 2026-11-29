"""The console diagnostic reports broken JAX without changing package imports."""

from importlib.metadata import EntryPoint
import json
import os
from pathlib import Path
import subprocess
import sys
import tomllib
import zipfile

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


def test_wheel_diagnose_reports_missing_jax(tmp_path):
    """The built wheel's own entry metadata resolves without site packages."""
    root = Path(__file__).resolve().parents[2]
    built = subprocess.run(
        [sys.executable, "-m", "build", "--wheel", "--no-isolation",
         "--outdir", str(tmp_path / "wheel")],
        cwd=root, text=True, capture_output=True, timeout=120,
    )
    assert built.returncode == 0, built.stdout + built.stderr
    wheels = list((tmp_path / "wheel").glob("*.whl"))
    assert len(wheels) == 1
    installed = tmp_path / "installed"
    with zipfile.ZipFile(wheels[0]) as wheel:
        wheel.extractall(installed)
    command = [sys.executable, "-S", "-c", """
from importlib.metadata import distribution
from importlib.util import find_spec
assert find_spec("jax") is None
entry = next(entry for entry in distribution("rfx-fdtd").entry_points
             if entry.group == "console_scripts" and entry.name == "rfx-diagnose")
raise SystemExit(entry.load()())
"""]
    result = subprocess.run(
        command, cwd=tmp_path, env=dict(os.environ, PYTHONPATH=str(installed)),
        text=True, capture_output=True, timeout=30,
    )
    print("WHEEL_DIAGNOSE_COMMAND=" + json.dumps(command), file=sys.stderr)
    print(result.stdout, end="", file=sys.stderr)
    print(result.stderr, end="", file=sys.stderr)
    assert result.returncode == 1
    assert "rfx environment diagnostics" in result.stdout
    assert "[FAIL] import rfx:" in result.stdout
    assert "No module named 'jax'" in result.stdout
    assert "critical check(s) failed" in result.stdout
    assert "Traceback" not in result.stderr
