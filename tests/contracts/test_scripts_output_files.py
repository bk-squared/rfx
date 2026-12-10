"""Freeze tracked scripts output paths; new logs, arrays and JSON need review.

Existing evidence stays beside its readers. JSON is deliberately classified by
suffix, including configuration JSON, so a differently named result cannot evade
this contract. This checks the git index and skips exports without git metadata.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

from tests._git_tracked import git_available

REPO = Path(__file__).resolve().parents[2]
OUTPUT_SUFFIXES = {".log", ".out", ".txt", ".npz", ".json"}
ALLOWED_OUTPUTS = frozenset("""\
scripts/ci/file_size_baseline.json
scripts/ci/layer_baseline.json
scripts/ci/plan_read_baseline.json
scripts/requirements-public-docs.txt
""".splitlines())


def _tracked_outputs(repo: Path) -> set[str]:
    result = subprocess.run(
        ["git", "ls-files", "-z", "--", "scripts/"],
        cwd=repo, capture_output=True, text=True, check=True,
    )
    return {
        path for path in result.stdout.split("\0")
        if Path(path).suffix.lower() in OUTPUT_SUFFIXES
    }


def _check_outputs(repo: Path) -> None:
    actual = _tracked_outputs(repo)
    added = sorted(actual - ALLOWED_OUTPUTS)
    missing = sorted(ALLOWED_OUTPUTS - actual)
    assert not added and not missing, (
        f"scripts output closed list changed: added={added}, missing={missing}. "
        "Keep new run outputs out of scripts/; review survivor removals."
    )


pytestmark = pytest.mark.skipif(
    not git_available(REPO), reason="tracked outputs require a git checkout",
)


def test_scripts_output_files_are_a_closed_list() -> None:
    _check_outputs(REPO)


@pytest.mark.parametrize("path", [
    "scripts/__b10_mutant__.log",
])
def test_new_tracked_output_fails(path: str, tmp_path: Path, monkeypatch) -> None:
    """Mutate a private copy of the real index without changing the worktree."""
    index = subprocess.run(
        ["git", "rev-parse", "--git-path", "index"], cwd=REPO,
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    scratch_index = tmp_path / "index"
    shutil.copyfile(REPO / index, scratch_index)
    monkeypatch.setenv("GIT_INDEX_FILE", os.fspath(scratch_index))
    blob = subprocess.run(
        ["git", "hash-object", "-w", "--stdin"], cwd=REPO, input="mutation\n",
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    subprocess.run(
        ["git", "update-index", "--add", "--cacheinfo", f"100644,{blob},{path}"],
        cwd=REPO, capture_output=True, text=True, check=True,
    )
    assert path in _tracked_outputs(REPO)
    with pytest.raises(AssertionError, match="added=.*__b10_mutant"):
        _check_outputs(REPO)
