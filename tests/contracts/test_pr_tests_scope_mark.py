"""The merge train lands a PR alone only when its head pr-tests run was the full suite.

It reads the commit status `pr-tests-scope` on the head (description `full` or `reduced`); a missing or
`reduced` mark sends the PR to a batch, whose run is always full.
"""
import os
import shutil
import stat
import subprocess
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
PR_TESTS = ROOT / ".github" / "workflows" / "pr-tests.yml"


def _changes_job():
    return yaml.safe_load(PR_TESTS.read_text())["jobs"]["changes"]


def _mark_step():
    steps = [s for s in _changes_job()["steps"] if "pr-tests-scope" in str(s.get("run", ""))]
    assert len(steps) == 1, steps
    return steps[0]


def _run_mark(tmp_path, code_changed, test_only, gh_rc=0):
    bindir = tmp_path / "bin"
    bindir.mkdir()
    calls = tmp_path / "calls.txt"
    gh = bindir / "gh"
    gh.write_text(f'#!/bin/sh\nprintf "%s\\n" "$@" >> "{calls}"\nexit {gh_rc}\n')
    gh.chmod(gh.stat().st_mode | stat.S_IEXEC)
    env = {
        "PATH": f"{bindir}{os.pathsep}{os.environ['PATH']}",
        "GITHUB_REPOSITORY": "owner/repo",
        "HEAD_SHA": "abc123",
        "CODE_CHANGED": code_changed,
        "TEST_ONLY": test_only,
        "GH_TOKEN": "x",
    }
    result = subprocess.run(["bash", "-e", "-c", _mark_step()["run"]], env=env, capture_output=True, text=True)
    return result, calls.read_text().splitlines() if calls.exists() else []


@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
@pytest.mark.parametrize("code_changed,test_only,scope", [
    ("true", "false", "full"),
    ("true", "", "full"),
    ("true", "true", "reduced"),
    ("false", "false", "reduced"),
    ("false", "", "reduced"),
])
def test_the_head_status_names_the_scope_the_shards_ran(tmp_path, code_changed, test_only, scope):
    result, args = _run_mark(tmp_path, code_changed, test_only)
    assert result.returncode == 0, result.stderr
    assert args[:2] == ["api", "repos/owner/repo/statuses/abc123"], args
    assert "context=pr-tests-scope" in args
    assert "state=success" in args
    assert f"description={scope}" in args


@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
def test_a_failed_status_write_does_not_fail_the_required_changes_job(tmp_path):
    result, args = _run_mark(tmp_path, "true", "true", gh_rc=1)
    assert result.returncode == 0, result.stderr
    assert "pr-tests-scope not set" in result.stdout


def test_the_mark_is_written_on_pull_request_heads_with_status_permission():
    step = _mark_step()
    assert step["if"] == "github.event_name == 'pull_request'"
    assert step["env"]["HEAD_SHA"] == "${{ github.event.pull_request.head.sha }}"
    assert step["env"]["CODE_CHANGED"] == "${{ steps.classify.outputs.code_changed }}"
    assert step["env"]["TEST_ONLY"] == "${{ steps.classify.outputs.test_only }}"
    assert _changes_job()["permissions"] == {"contents": "read", "statuses": "write"}


def test_the_mark_step_cannot_fail_the_required_changes_job():
    step = _mark_step()
    assert step["continue-on-error"] is True
    assert step["timeout-minutes"] == 1


def test_reduced_means_exactly_the_shard_branches_that_skip_the_full_suite():
    steps = yaml.safe_load(PR_TESTS.read_text())["jobs"]["fast-suite"]["steps"]
    branches = {s["name"].split(" — ")[0].split(",")[0]: s["if"] for s in steps if "needs.changes.outputs" in str(s.get("if", ""))}
    full = [cond for name, cond in branches.items() if name.startswith("Fast suite")]
    reduced = [cond for name, cond in branches.items() if not name.startswith("Fast suite")]
    assert full == ["needs.changes.outputs.code_changed != 'false' && (needs.changes.outputs.code_changed != 'true' "
                    "|| needs.changes.outputs.test_only != 'true')"], branches
    assert sorted(reduced) == sorted([
        "needs.changes.outputs.code_changed == 'false'",
        "needs.changes.outputs.code_changed == 'true' && needs.changes.outputs.test_only == 'true'",
    ]), branches
    assert '[ "$CODE_CHANGED" = false ] || [ "$TEST_ONLY" = true ]' in _mark_step()["run"]
