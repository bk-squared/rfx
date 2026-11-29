"""Apply each advisory-policy mutation in process and require its contract pin to fail."""

import inspect
import sys

import pytest

from tests.contracts.test_run_preflight_gate_matches_report import (
    INFO_SCENES, capture_scene, check_scene,
)


def mutate(monkeypatch, expression):
    """Replace only the gate's advisory selection, retaining its public callers."""
    from rfx.api import _execute
    from rfx.preflight import _impl

    original = _impl.run_preflight_gate
    source = inspect.getsource(original)
    assert source.count("warns = issues.warnings") == 1
    namespace = dict(original.__globals__)
    exec(compile(source.replace("warns = issues.warnings", "warns = " + expression),
                 original.__code__.co_filename, "exec"), namespace)
    changed = namespace[original.__name__]
    assert _execute.run_preflight_gate is original
    monkeypatch.setattr(_impl, "run_preflight_gate", changed)
    monkeypatch.setattr(_execute, "run_preflight_gate", changed)


@pytest.mark.parametrize("name", INFO_SCENES)
def test_m1_every_non_error_is_advisory(monkeypatch, name):
    mutate(monkeypatch, '[i for i in issues if getattr(i, "severity", "warning") != "error"]')
    captured = capture_scene(name, monkeypatch)
    with pytest.raises(AssertionError, match="C3: info"):
        check_scene(name, captured)
    print(f"MUTATION m1 scene={name} C3 red", file=sys.stderr)


def test_m2_only_warning_severity(monkeypatch):
    mutate(monkeypatch, '[i for i in issues if getattr(i, "severity", "warning") == "warning"]')
    captured = capture_scene("unknown_severity", monkeypatch)
    with pytest.raises(AssertionError, match="C1:"):
        check_scene("unknown_severity", captured)
    print("MUTATION m2 scene=unknown_severity C1 red", file=sys.stderr)
