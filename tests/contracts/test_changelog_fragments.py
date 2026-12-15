"""The changelog-fragment assembler and its CI gate do what they claim (#934).

``CHANGELOG.md`` was the repo's main merge-conflict source. The fix is
mechanical -- one fragment file per PR, assembled at release -- and so is
everything that can go wrong with it: a fragment silently dropped, entries
written in the wrong order, ``--dry-run`` writing anyway, a release cutting
into the wrong heading, a gate that passes a PR with no entry. All of those are
cheap to pin, so they are pinned here rather than trusted.

The tests never touch the repo's own ``CHANGELOG.md`` or ``changelog.d/``: the
assembler runs against a synthetic copy in ``tmp_path`` and the checker against
a git repository this file builds. No network, no package import.
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
from pathlib import Path

import pytest

from tests._git_tracked import git_available
from tests._changelog_context import allow_topic_fragments

MISSING_HEADING_PREFIX = "Fixed — headline (#12)"

MISSING_HEADLINE = "### Fixed — "

MISMATCHED_NUMBER_HEADING = "### Fixed — headline (#13)"

MISMATCHED_TYPE_HEADING = "### Added — headline (#12)"

ASCII_HYPHEN_HEADING = "### Fixed - headline (#12)"

LEADING_ZERO_FRAGMENT_NUMBER = "0012.fixed.md"

MISSING_FRAGMENT_TYPE = "12.md"

NON_MARKDOWN_FRAGMENT = "12.fixed.txt"

UNKNOWN_FRAGMENT_TYPE = "12.wrong.md"

MISSING_FRAGMENT_NUMBER = "abc.fixed.md"

REPO = Path(__file__).resolve().parents[2]
ASSEMBLER_PATH = REPO / "scripts" / "changelog" / "assemble.py"
CHECKER_PATH = REPO / "scripts" / "ci" / "check_changelog_fragment.py"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


assemble = _load("_test_changelog_assemble", ASSEMBLER_PATH)
checker = _load("_test_changelog_checker", CHECKER_PATH)

TOPIC_TEXT = "### Fixed — correct the value (#PR)\n\n- Keep the result finite.\n"


@pytest.mark.parametrize("topic", ["abc", "fix-123", "a" * 60])
def test_topic_fragment_validates(topic):
    assemble.validate_topic_fragment_text(f"{topic}.fixed.md", TOPIC_TEXT)


@pytest.mark.parametrize("name", [
    "ab.fixed.md", "a" * 61 + ".fixed.md", "123.fixed.md", "Abc.fixed.md",
    "abc_def.fixed.md", "abc.unknown.md",
])
def test_invalid_topic_name_fails(name):
    with pytest.raises(assemble.FragmentError):
        assemble.validate_topic_fragment_text(name, TOPIC_TEXT)


@pytest.mark.parametrize("text", [
    "### Fixed — correct the value\n\n- (#PR) belongs in the heading.\n",
    "### Fixed — correct the value (#77)\n",
    "### Fixed - correct the value (#PR)\n",
    "### Added — correct the value (#PR)\n",
    "### Fixed — correct the value (#PR)\n\n## Forged section\n",
    "\n### Fixed — correct the value (#PR)\n",
    "",
])
def test_invalid_topic_text_fails(text):
    with pytest.raises(assemble.FragmentError):
        assemble.validate_topic_fragment_text("correct-value.fixed.md", text)


def test_iter_fragments_and_validate_all_refuse_topics(workspace):
    directory = workspace / "changelog.d"
    (directory / "correct-value.fixed.md").write_text(TOPIC_TEXT, encoding="utf-8")
    with pytest.raises(assemble.FragmentError, match="only the train may land it"):
        assemble.iter_fragments(directory)
    problems = assemble.validate_all(directory)
    assert len(problems) == 1
    assert "changelog.d/<topic>.<type>.md" in problems[0]
    assert "only the train may land it" in problems[0]
    assert assemble.main(["--changelog", str(workspace / "CHANGELOG.md"),
                          "--fragments", str(directory), "--release", "2.0.0"]) == 1
    assert (directory / "correct-value.fixed.md").read_text(encoding="utf-8") == TOPIC_TEXT
    assert (workspace / "CHANGELOG.md").read_text(encoding="utf-8") == SYNTHETIC


@pytest.mark.parametrize("event,base,context,accepted", [
    (None, None, None, False), ("", None, None, False),
    (None, None, "pre-landing", True), ("", None, "pre-landing", True),
    (None, None, "other", False),
    ("push", "main", "pre-landing", False),
    ("merge_group", "main", "pre-landing", False),
    ("workflow_dispatch", "main", "pre-landing", False),
    ("pull_request", "main", None, True), ("pull_request", "feature/base", None, True),
    ("pull_request", "release", "pre-landing", False),
    ("pull_request", "release/2.0", "pre-landing", False),
    ("pull_request", "release-next", "pre-landing", False),
])
def test_checkout_topic_policy(workspace, monkeypatch, event, base, context, accepted):
    for name, value in (("GITHUB_EVENT_NAME", event), ("GITHUB_BASE_REF", base),
                        ("RFX_CHANGELOG_CONTEXT", context)):
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)
    (workspace / "changelog.d" / "correct-value.fixed.md").write_text(TOPIC_TEXT, encoding="utf-8")
    assert (validate_checkout_fragments(workspace / "changelog.d") == []) is accepted


@pytest.mark.parametrize("labels,accepted", [([], True), (["merge-train"], True),
                                            (["merge-train-batch"], False)])
def test_topic_fragment_pr_policy(git_repo, monkeypatch, capsys, labels, accepted):
    base = _git(git_repo, "rev-parse", "HEAD")
    (git_repo / "rfx/simulation.py").write_text("x = 2\n", encoding="utf-8")
    (git_repo / "changelog.d/correct-value.fixed.md").write_text(TOPIC_TEXT, encoding="utf-8")
    head = _commit(git_repo, "Add a topic fragment")
    failures = _run_check(git_repo, base, head, labels=labels)
    assert (failures == []) is accepted
    if not accepted:
        assert "only the train may land it" in failures[0]
    monkeypatch.setenv("PR_LABELS_JSON", json.dumps(labels))
    assert checker.main(["--repo", str(git_repo), "--base", base, "--head", head]) == int(not accepted)
    assert (capsys.readouterr().err == "") is accepted


@pytest.mark.parametrize("reference", ["", "(#77)"])
def test_pr_topic_requires_literal_placeholder(git_repo, reference):
    base = _git(git_repo, "rev-parse", "HEAD")
    (git_repo / "changelog.d/correct-value.fixed.md").write_text(
        f"### Fixed — correct the value {reference}\n", encoding="utf-8")
    head = _commit(git_repo, "Add an invalid topic fragment")
    failures = _run_check(git_repo, base, head)
    assert len(failures) == 1
    assert "heading must reference (#PR)" in failures[0]

SYNTHETIC = """# Changelog

Preamble that must survive byte-identical.

## [Unreleased — 2.0.0]

### Fixed — an entry that was already here (#700)

- Its bullet.

## [1.8.0] - 2026-09-06

### Added — a released entry (#1)

- Released bullet.
"""


def _fragment(number: int, kind: str, heading_word: str) -> str:
    return (
        f"### {heading_word} — headline number {number} (#{number})\n"
        f"\n"
        f"- bullet for {number}.\n"
    )


@pytest.fixture()
def workspace(tmp_path: Path) -> Path:
    changelog = tmp_path / "CHANGELOG.md"
    changelog.write_text(SYNTHETIC, encoding="utf-8")
    (tmp_path / "changelog.d").mkdir()
    return tmp_path


def _write_fragments(root: Path, specs) -> None:
    for number, kind, word in specs:
        (root / "changelog.d" / f"{number}.{kind}.md").write_text(
            _fragment(number, kind, word), encoding="utf-8"
        )


def test_unreleased_inserts_newest_first_and_deletes_fragments(workspace: Path):
    _write_fragments(workspace, [(5, "added", "Added"),
                                 (100, "fixed", "Fixed"),
                                 (42, "breaking", "BREAKING")])
    rc = assemble.main(["--changelog", str(workspace / "CHANGELOG.md"),
                        "--fragments", str(workspace / "changelog.d")])
    assert rc == 0

    text = (workspace / "CHANGELOG.md").read_text(encoding="utf-8")
    lines = text.split("\n")
    heading = lines.index("## [Unreleased — 2.0.0]")
    assert lines[heading + 1] == ""
    assert lines[heading + 2] == "### Fixed — headline number 100 (#100)"
    order = [lines.index(f"### {word} — headline number {n} (#{n})")
             for n, word in ((100, "Fixed"), (42, "BREAKING"), (5, "Added"))]
    assert order == sorted(order)
    assert lines.index("### Fixed — an entry that was already here (#700)") > order[-1]
    assert "## [1.8.0] - 2026-09-06" in text
    assert text.startswith("# Changelog\n\nPreamble that must survive byte-identical.\n")
    assert list((workspace / "changelog.d").iterdir()) == []


def test_unreleased_leaves_every_other_byte_untouched(workspace: Path):
    _write_fragments(workspace, [(7, "changed", "Changed")])
    assemble.main(["--changelog", str(workspace / "CHANGELOG.md"),
                   "--fragments", str(workspace / "changelog.d")])
    after = (workspace / "CHANGELOG.md").read_text(encoding="utf-8")
    inserted = "\n### Changed — headline number 7 (#7)\n\n- bullet for 7.\n"
    assert after.replace(inserted, "", 1) == SYNTHETIC


def test_release_renames_the_heading_and_opens_a_fresh_one(workspace: Path):
    _write_fragments(workspace, [(9, "fixed", "Fixed")])
    rc = assemble.main(["--changelog", str(workspace / "CHANGELOG.md"),
                        "--fragments", str(workspace / "changelog.d"),
                        "--release", "2.0.0", "--date", "2026-09-18"])
    assert rc == 0
    lines = (workspace / "CHANGELOG.md").read_text(encoding="utf-8").split("\n")
    fresh = lines.index("## [Unreleased]")
    cut = lines.index("## [2.0.0] - 2026-09-18")
    assert cut == fresh + 2 and lines[fresh + 1] == ""
    entry = lines.index("### Fixed — headline number 9 (#9)")
    assert entry > cut
    assert "## [Unreleased — 2.0.0]" not in "\n".join(lines)
    assert list((workspace / "changelog.d").iterdir()) == []


def test_release_rejects_a_bad_version_or_date(workspace: Path):
    _write_fragments(workspace, [(9, "fixed", "Fixed")])
    with pytest.raises(assemble.FragmentError):
        assemble.cut_release(SYNTHETIC, "2.0", "2026-09-18")
    with pytest.raises(assemble.FragmentError):
        assemble.cut_release(SYNTHETIC, "2.0.0", "18-09-2026")


def test_dry_run_prints_the_diff_and_touches_nothing(workspace: Path, capsys):
    _write_fragments(workspace, [(11, "removed", "Removed")])
    before = (workspace / "CHANGELOG.md").read_text(encoding="utf-8")
    rc = assemble.main(["--changelog", str(workspace / "CHANGELOG.md"),
                        "--fragments", str(workspace / "changelog.d"),
                        "--dry-run"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "+### Removed — headline number 11 (#11)" in out
    assert (workspace / "CHANGELOG.md").read_text(encoding="utf-8") == before
    assert (workspace / "changelog.d" / "11.removed.md").exists()


def test_check_accepts_valid_fragments(workspace: Path):
    _write_fragments(workspace, [(3, "deprecated", "Deprecated")])
    rc = assemble.main(["--changelog", str(workspace / "CHANGELOG.md"),
                        "--fragments", str(workspace / "changelog.d"), "--check"])
    assert rc == 0


@pytest.mark.parametrize("flags,accepted", [
    (["--check", "--allow-topic"], True),
    (["--check"], False),
    ([], False),
    (["--allow-topic"], False),
    (["--dry-run", "--allow-topic"], False),
    (["--release", "2.0.0"], False),
    (["--release", "2.0.0", "--allow-topic"], False),
    (["--release", "2.0.0", "--check", "--allow-topic"], False),
])
def test_cli_topic_validation_is_check_only(workspace, capsys, flags, accepted):
    directory = workspace / "changelog.d"
    _write_fragments(workspace, [(3, "fixed", "Fixed")])
    (directory / "correct-value.fixed.md").write_text(TOPIC_TEXT, encoding="utf-8")
    before = {path.name: path.read_bytes() for path in directory.iterdir()}
    assert assemble.main([
        "--changelog", str(workspace / "CHANGELOG.md"), "--fragments", str(directory), *flags,
    ]) == int(not accepted)
    output = capsys.readouterr()
    if accepted:
        assert output.out == "changelog fragments OK (2 pending)\n"
        assert output.err == ""
    else:
        assert "only the train may land it" in output.err
    assert {path.name: path.read_bytes() for path in directory.iterdir()} == before
    assert (workspace / "CHANGELOG.md").read_text(encoding="utf-8") == SYNTHETIC


@pytest.mark.parametrize("name,text", [
    ("correct-value.fixed.md", "### Fixed — value (#77)\n"),
    ("correct-value.fixed.md", "### Fixed — value\n\n- Body (#PR).\n"),
    ("correct-value.fixed.md", "### Added — value (#PR)\n"),
    ("correct-value.fixed.md", "### Fixed - value (#PR)\n"),
    ("correct-value.fixed.md", "### Fixed — value (#PR)\n\n## Forged section\n"),
    ("ab.fixed.md", TOPIC_TEXT),
    ("correct-value.unknown.md", TOPIC_TEXT),
    ("correct-value.fixed.txt", TOPIC_TEXT),
    ("12.fixed.md", TOPIC_TEXT),
])
def test_check_allow_topic_still_validates_fragments(workspace, name, text):
    directory = workspace / "changelog.d"
    (directory / name).write_text(text, encoding="utf-8")
    assert assemble.main([
        "--changelog", str(workspace / "CHANGELOG.md"), "--fragments", str(directory),
        "--check", "--allow-topic",
    ]) == 1


@pytest.mark.parametrize("name", [
    MISSING_FRAGMENT_NUMBER,
    UNKNOWN_FRAGMENT_TYPE,
    NON_MARKDOWN_FRAGMENT,
    MISSING_FRAGMENT_TYPE,
    LEADING_ZERO_FRAGMENT_NUMBER,
])
def test_check_rejects_malformed_names(workspace: Path, name: str):
    (workspace / "changelog.d" / name).write_text(
        "### Fixed — headline (#12)\n", encoding="utf-8")
    rc = assemble.main(["--changelog", str(workspace / "CHANGELOG.md"),
                        "--fragments", str(workspace / "changelog.d"), "--check"])
    assert rc == 1


@pytest.mark.parametrize("first", [
    ASCII_HYPHEN_HEADING,
    MISMATCHED_TYPE_HEADING,
    MISMATCHED_NUMBER_HEADING,
    MISSING_HEADLINE,
    MISSING_HEADING_PREFIX,
])
def test_check_rejects_malformed_first_lines(workspace: Path, first: str):
    (workspace / "changelog.d" / "12.fixed.md").write_text(
        first + "\n\n- bullet.\n", encoding="utf-8")
    rc = assemble.main(["--changelog", str(workspace / "CHANGELOG.md"),
                        "--fragments", str(workspace / "changelog.d"), "--check"])
    assert rc == 1


def test_a_heading_may_reference_more_than_one_number(workspace: Path):
    (workspace / "changelog.d" / "12.fixed.md").write_text(
        "### Fixed — headline (#12, #34)\n\n- bullet.\n", encoding="utf-8")
    rc = assemble.main(["--changelog", str(workspace / "CHANGELOG.md"),
                        "--fragments", str(workspace / "changelog.d"), "--check"])
    assert rc == 0


def test_readme_is_not_a_fragment(workspace: Path):
    (workspace / "changelog.d" / "README.md").write_text("# docs\n", encoding="utf-8")
    assert assemble.iter_fragments(workspace / "changelog.d") == []
    rc = assemble.main(["--changelog", str(workspace / "CHANGELOG.md"),
                        "--fragments", str(workspace / "changelog.d"), "--check"])
    assert rc == 0


def test_refuses_a_changelog_without_an_unreleased_heading(workspace: Path):
    (workspace / "CHANGELOG.md").write_text(
        "# Changelog\n\n## [1.8.0] - 2026-09-06\n", encoding="utf-8")
    _write_fragments(workspace, [(8, "fixed", "Fixed")])
    rc = assemble.main(["--changelog", str(workspace / "CHANGELOG.md"),
                        "--fragments", str(workspace / "changelog.d")])
    assert rc == 1
    assert (workspace / "changelog.d" / "8.fixed.md").exists()


def validate_checkout_fragments(fragment_dir: Path) -> list[str]:
    """Validate topic fragments only in an explicit pre-landing context."""
    return assemble.validate_all(fragment_dir, allow_topic=allow_topic_fragments())


def test_the_repo_changelog_and_fragments_are_currently_valid():
    """The live directory passes its own gate."""
    assert validate_checkout_fragments(REPO / "changelog.d") == []
    lines = (REPO / "CHANGELOG.md").read_text(encoding="utf-8").split("\n")
    assert assemble.find_unreleased_index(lines) >= 0


def test_a_fragment_body_may_not_forge_a_section_heading(workspace: Path):
    """A `## ` line in a body would split the Unreleased block once assembled."""
    (workspace / "changelog.d" / "12.fixed.md").write_text(
        "### Fixed \u2014 headline (#12)\n\n## [1.8.0] - 2026-09-06\n\n- bullet.\n",
        encoding="utf-8")
    rc = assemble.main(["--changelog", str(workspace / "CHANGELOG.md"),
                        "--fragments", str(workspace / "changelog.d"), "--check"])
    assert rc == 1
    with pytest.raises(assemble.FragmentError, match="line 3"):
        assemble.validate_fragment_text(
            "12.fixed.md", "### Fixed \u2014 h (#12)\n\n## [1.8.0] - 2026-09-06\n")


def test_a_fragment_body_may_use_deeper_headings(workspace: Path):
    (workspace / "changelog.d" / "12.fixed.md").write_text(
        "### Fixed \u2014 headline (#12)\n\n#### Detail\n\n- bullet.\n",
        encoding="utf-8")
    rc = assemble.main(["--changelog", str(workspace / "CHANGELOG.md"),
                        "--fragments", str(workspace / "changelog.d"), "--check"])
    assert rc == 0


def test_same_number_fragments_have_a_deterministic_order(workspace: Path):
    _write_fragments(workspace, [(12, "fixed", "Fixed"), (12, "added", "Added")])
    order = [path.name for path in assemble.iter_fragments(workspace / "changelog.d")]
    assert order == ["12.added.md", "12.fixed.md"]


def test_release_refuses_an_empty_unreleased_section(workspace: Path, capsys):
    (workspace / "CHANGELOG.md").write_text(
        "# Changelog\n\n## [Unreleased]\n\n## [1.8.0] - 2026-09-06\n\n- old.\n",
        encoding="utf-8")
    rc = assemble.main(["--changelog", str(workspace / "CHANGELOG.md"),
                        "--fragments", str(workspace / "changelog.d"),
                        "--release", "2.0.0", "--date", "2026-09-18"])
    assert rc == 1
    assert "Unreleased section is empty" in capsys.readouterr().err
    assert "## [2.0.0]" not in (workspace / "CHANGELOG.md").read_text(encoding="utf-8")


def test_release_and_unreleased_are_mutually_exclusive(workspace: Path):
    with pytest.raises(SystemExit):
        assemble.main(["--changelog", str(workspace / "CHANGELOG.md"),
                       "--fragments", str(workspace / "changelog.d"),
                       "--unreleased", "--release", "2.0.0"])


def test_a_crlf_changelog_is_not_rewritten_wholesale(workspace: Path):
    changelog = workspace / "CHANGELOG.md"
    changelog.write_bytes(SYNTHETIC.replace("\n", "\r\n").encode("utf-8"))
    _write_fragments(workspace, [(7, "changed", "Changed")])
    assemble.main(["--changelog", str(changelog),
                   "--fragments", str(workspace / "changelog.d")])
    raw = changelog.read_bytes().decode("utf-8")
    assert "\r\n" in raw
    assert raw.replace("\r\n", "") .count("\n") == 0
    inserted = "\r\n### Changed \u2014 headline number 7 (#7)\r\n\r\n- bullet for 7.\r\n"
    assert raw.replace(inserted, "", 1) == SYNTHETIC.replace("\n", "\r\n")


def test_parse_labels_reads_the_json_array():
    assert checker.parse_labels('["release", "lane:ci-infra"]') == ["release", "lane:ci-infra"]
    assert checker.parse_labels("") == []
    assert checker.parse_labels("[]") == []
    with pytest.raises(ValueError):
        checker.parse_labels("release")
    with pytest.raises(ValueError):
        checker.parse_labels('{"name": "release"}')


def test_a_label_containing_a_comma_is_not_the_release_label(git_repo: Path):
    """`pre,release` split on ',' used to yield a 'release' element."""
    base = _git(git_repo, "rev-parse", "HEAD")
    (git_repo / "CHANGELOG.md").write_text(SYNTHETIC + "\nmore\n", encoding="utf-8")
    head = _commit(git_repo, "edit changelog")
    labels = checker.parse_labels('["pre,release"]')
    assert labels == ["pre,release"]
    failures = _run_check(git_repo, base, head, labels=labels)
    assert len(failures) == 1 and "without the 'release' label" in failures[0]


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", *args], cwd=repo, capture_output=True,
                          text=True, check=True).stdout.strip()


@pytest.fixture()
def git_repo(tmp_path: Path) -> Path:
    if not git_available():
        pytest.skip("git unavailable")
    repo = tmp_path / "repo"
    (repo / "rfx").mkdir(parents=True)
    (repo / "docs").mkdir()
    (repo / "changelog.d").mkdir()
    (repo / "CHANGELOG.md").write_text(SYNTHETIC, encoding="utf-8")
    (repo / "rfx" / "simulation.py").write_text("x = 1\n", encoding="utf-8")
    (repo / "docs" / "guide.md").write_text("doc\n", encoding="utf-8")
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "config", "user.email", "t@example.invalid")
    _git(repo, "config", "user.name", "test")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "base")
    return repo


def _commit(repo: Path, message: str) -> str:
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", message)
    return _git(repo, "rev-parse", "HEAD")


def _run_check(repo: Path, base: str, head: str, labels=(), pr_number="77"):
    return checker.check(base, head, list(labels), repo, pr_number,
                         allow_topic="merge-train-batch" not in labels)


def test_package_change_without_a_fragment_fails(git_repo: Path):
    base = _git(git_repo, "rev-parse", "HEAD")
    (git_repo / "rfx" / "simulation.py").write_text("x = 2\n", encoding="utf-8")
    head = _commit(git_repo, "touch rfx")
    failures = _run_check(git_repo, base, head)
    assert len(failures) == 1
    assert "adds no changelog fragment" in failures[0]
    assert "changelog.d/77.fixed.md" in failures[0]


def test_package_change_with_a_fragment_passes(git_repo: Path):
    base = _git(git_repo, "rev-parse", "HEAD")
    (git_repo / "rfx" / "simulation.py").write_text("x = 2\n", encoding="utf-8")
    (git_repo / "changelog.d" / "77.fixed.md").write_text(
        _fragment(77, "fixed", "Fixed"), encoding="utf-8")
    head = _commit(git_repo, "touch rfx with fragment")
    assert _run_check(git_repo, base, head) == []


@pytest.mark.parametrize("sibling", [False, True])
def test_nested_fragment_cannot_be_assembled(git_repo: Path, sibling):
    base = _git(git_repo, "rev-parse", "HEAD")
    (git_repo / "rfx/simulation.py").write_text("x = 2\n", encoding="utf-8")
    nested = git_repo / "changelog.d/sub/77.fixed.md"
    nested.parent.mkdir()
    nested.write_text(_fragment(77, "fixed", "Fixed"), encoding="utf-8")
    if sibling:
        (git_repo / "changelog.d/78.fixed.md").write_text(_fragment(78, "fixed", "Fixed"), encoding="utf-8")
    head = _commit(git_repo, "add a nested entry")
    failures = _run_check(git_repo, base, head)
    assert any("changelog.d/sub/77.fixed.md" in f and "changelog.d/77.fixed.md" in f for f in failures)
    assert any("adds no changelog fragment" in f for f in failures) == (not sibling)


def test_a_modified_fragment_does_not_satisfy_the_rule(git_repo: Path):
    """Only an ADDED fragment counts -- editing someone else's is not an entry."""
    (git_repo / "changelog.d" / "50.fixed.md").write_text(
        _fragment(50, "fixed", "Fixed"), encoding="utf-8")
    base = _commit(git_repo, "pre-existing fragment")
    (git_repo / "rfx" / "simulation.py").write_text("x = 3\n", encoding="utf-8")
    (git_repo / "changelog.d" / "50.fixed.md").write_text(
        _fragment(50, "fixed", "Fixed") + "- edited.\n", encoding="utf-8")
    head = _commit(git_repo, "edit an existing fragment")
    failures = _run_check(git_repo, base, head)
    assert len(failures) == 1 and "adds no changelog fragment" in failures[0]


def test_changelog_edit_without_the_release_label_fails(git_repo: Path):
    base = _git(git_repo, "rev-parse", "HEAD")
    (git_repo / "CHANGELOG.md").write_text(SYNTHETIC + "\nmore\n", encoding="utf-8")
    head = _commit(git_repo, "edit changelog")
    failures = _run_check(git_repo, base, head)
    assert len(failures) == 1
    assert "without the 'release' label" in failures[0]


def test_changelog_edit_with_the_release_label_passes(git_repo: Path):
    base = _git(git_repo, "rev-parse", "HEAD")
    (git_repo / "CHANGELOG.md").write_text(SYNTHETIC + "\nmore\n", encoding="utf-8")
    head = _commit(git_repo, "release assembly")
    assert _run_check(git_repo, base, head, labels=["release"]) == []


@pytest.fixture()
def release_diff(git_repo: Path):
    (git_repo / "rfx/__init__.py").write_text(
        '__version__ = "2.0.0rc3"\n\nvalue = 1\n', encoding="utf-8")
    (git_repo / "changelog.d/50.fixed.md").write_text(
        "### Fixed — correct the value (#50)\n\n- Correct the value.\n", encoding="utf-8")
    base = _commit(git_repo, "before release")
    (git_repo / "rfx/__init__.py").write_text(
        '__version__ = "2.0.0"\n\nvalue = 1\n', encoding="utf-8")
    (git_repo / "CHANGELOG.md").write_text(SYNTHETIC + "\nassembled\n", encoding="utf-8")
    (git_repo / "changelog.d/50.fixed.md").unlink()
    return git_repo, base, _commit(git_repo, "release")


def test_release_version_only_with_assembly_and_deletions_passes(release_diff):
    repo, base, head = release_diff
    assert _run_check(repo, base, head, labels=["release"]) == []


def test_release_version_only_without_label_fails_both_rules(release_diff):
    repo, base, head = release_diff
    failures = _run_check(repo, base, head)
    assert len(failures) == 2
    assert "without the 'release' label" in failures[0]
    assert "adds no changelog fragment" in failures[1]


def test_release_version_and_other_init_line_needs_fragment(release_diff):
    repo, base, _ = release_diff
    (repo / "rfx/__init__.py").write_text(
        '__version__ = "2.0.0"\n\nvalue = 2\n', encoding="utf-8")
    head = _commit(repo, "change another init line")
    failures = _run_check(repo, base, head, labels=["release"])
    assert len(failures) == 1
    assert "adds no changelog fragment" in failures[0]


def test_release_version_and_other_package_file_needs_fragment(release_diff):
    repo, base, _ = release_diff
    (repo / "rfx/simulation.py").write_text("x = 2\n", encoding="utf-8")
    head = _commit(repo, "change another package file")
    failures = _run_check(repo, base, head, labels=["release"])
    assert len(failures) == 1
    assert "adds no changelog fragment" in failures[0]


@pytest.mark.parametrize("operation", ["add", "delete", "rename-in", "rename-out"])
def test_release_init_must_be_modified_not_added_deleted_or_renamed(git_repo, operation):
    text = '__version__ = "2.0.0"\n'
    source = git_repo / ("docs/version.py" if operation == "rename-in" else "rfx/__init__.py")
    if operation != "add":
        source.write_text(text, encoding="utf-8")
        base = _commit(git_repo, "version file before release")
    else:
        base = _git(git_repo, "rev-parse", "HEAD")
    if operation == "add":
        source.write_text(text, encoding="utf-8")
    elif operation == "delete":
        source.unlink()
    else:
        destination = "rfx/__init__.py" if operation == "rename-in" else "docs/version.py"
        _git(git_repo, "mv", str(source.relative_to(git_repo)), destination)
    head = _commit(git_repo, operation)
    failures = _run_check(git_repo, base, head, labels=["release"])
    assert len(failures) == 1
    assert "adds no changelog fragment" in failures[0]


@pytest.mark.parametrize("old,new", [
    ('__version__ = "2.0.0rc3"\n\n', '__version__ = "2.0.0"\n \n\n'),
    ('__version__ = "2.0.0rc3"', '__version__ = "2.0.0"'),
])
def test_release_version_diff_ignores_blank_lines_and_missing_newline(git_repo, old, new):
    path = git_repo / "rfx/__init__.py"
    path.write_text(old, encoding="utf-8")
    base = _commit(git_repo, "old version")
    path.write_text(new, encoding="utf-8")
    head = _commit(git_repo, "new version")
    assert _run_check(git_repo, base, head, labels=["release"]) == []


@pytest.mark.parametrize("old,new", [
    ('__version__ = "2.0.0rc3"\nvalue = 1\n', '__version__ = "2.0.0"\n'),
    ("__version__ = '2.0.0rc3'\n", '__version__ = "2.0.0"\n'),
    ('__version__ = "2.0.0rc3"\n', '__version__ = "2.0.0"  # release\n'),
    ('__version__ = "2.0.0rc3"\n', ' __version__ = "2.0.0"\n'),
])
def test_release_requires_exact_version_lines_on_both_sides(git_repo, old, new):
    path = git_repo / "rfx/__init__.py"
    path.write_text(old, encoding="utf-8")
    base = _commit(git_repo, "old init")
    path.write_text(new, encoding="utf-8")
    head = _commit(git_repo, "new init")
    failures = _run_check(git_repo, base, head, labels=["release"])
    assert len(failures) == 1
    assert "adds no changelog fragment" in failures[0]


def test_docs_only_change_without_a_fragment_passes(git_repo: Path):
    base = _git(git_repo, "rev-parse", "HEAD")
    (git_repo / "docs" / "guide.md").write_text("doc edited\n", encoding="utf-8")
    head = _commit(git_repo, "docs only")
    assert _run_check(git_repo, base, head) == []


def test_a_malformed_added_fragment_fails(git_repo: Path):
    base = _git(git_repo, "rev-parse", "HEAD")
    (git_repo / "rfx" / "simulation.py").write_text("x = 4\n", encoding="utf-8")
    (git_repo / "changelog.d" / "77.fixed.md").write_text(
        "### Fixed - ASCII hyphen (#77)\n\n- bullet.\n", encoding="utf-8")
    head = _commit(git_repo, "malformed fragment")
    failures = _run_check(git_repo, base, head)
    assert len(failures) == 1 and "em dash" in failures[0]


def test_a_deleted_fragment_is_not_validated(git_repo: Path):
    """A release PR removes fragments; the gate must not read them at head."""
    (git_repo / "changelog.d" / "50.fixed.md").write_text(
        _fragment(50, "fixed", "Fixed"), encoding="utf-8")
    base = _commit(git_repo, "pre-existing fragment")
    (git_repo / "changelog.d" / "50.fixed.md").unlink()
    (git_repo / "CHANGELOG.md").write_text(SYNTHETIC + "\nassembled\n", encoding="utf-8")
    head = _commit(git_repo, "assemble")
    assert _run_check(git_repo, base, head, labels=["release"]) == []


def test_the_checker_cli_exits_nonzero_on_failure(git_repo: Path, monkeypatch):
    base = _git(git_repo, "rev-parse", "HEAD")
    (git_repo / "rfx" / "simulation.py").write_text("x = 5\n", encoding="utf-8")
    head = _commit(git_repo, "touch rfx")
    monkeypatch.setenv("PR_LABELS_JSON", "[]")
    monkeypatch.setenv("PR_NUMBER", "77")
    rc = checker.main(["--base", base, "--head", head, "--repo", str(git_repo)])
    assert rc == 1


def test_the_workflow_invokes_the_checker_with_both_shas():
    workflow = (REPO / ".github" / "workflows" / "changelog-fragment.yml").read_text(
        encoding="utf-8")
    assert "fetch-depth: 0" in workflow
    assert "timeout-minutes: 5" in workflow
    assert "scripts/ci/check_changelog_fragment.py" in workflow
    assert "github.event.pull_request.base.sha" in workflow
    assert "github.event.pull_request.head.sha" in workflow
    assert "PR_LABELS" in workflow and "PR_NUMBER" in workflow


def test_renaming_a_file_out_of_the_package_still_owes_a_fragment(git_repo: Path):
    base = _git(git_repo, "rev-parse", "HEAD")
    _git(git_repo, "mv", "rfx/simulation.py", "docs/simulation.py")
    head = _commit(git_repo, "move a module out of rfx/")
    statuses = _git(git_repo, "diff", "--name-status", f"{base}...{head}")
    assert statuses.startswith("R")
    failures = _run_check(git_repo, base, head)
    assert len(failures) == 1 and "adds no changelog fragment" in failures[0]


@pytest.mark.parametrize("quote", ["true", "false"])
@pytest.mark.parametrize("name,move", [("café.py", False),
                                       ("\N{HANGUL SYLLABLE HAN}\N{HANGUL SYLLABLE GEUL}.py", True)])
def test_non_ascii_package_changes_owe_a_fragment(git_repo: Path, quote, name, move):
    _git(git_repo, "config", "core.quotePath", quote)
    module = git_repo / "rfx" / name
    module.write_text("x = 1\n", encoding="utf-8")
    base = _commit(git_repo, "add module")
    if move:
        _git(git_repo, "mv", f"rfx/{name}", "docs/moved.py")
    else:
        module.write_text("x = 2\n", encoding="utf-8")
    head = _commit(git_repo, "change module")
    failures = _run_check(git_repo, base, head)
    assert len(failures) == 1 and "adds no changelog fragment" in failures[0]


def test_renaming_a_file_into_the_package_owes_a_fragment(git_repo: Path):
    base = _git(git_repo, "rev-parse", "HEAD")
    _git(git_repo, "mv", "docs/guide.md", "rfx/guide.md")
    head = _commit(git_repo, "move a file into rfx/")
    failures = _run_check(git_repo, base, head)
    assert len(failures) == 1 and "adds no changelog fragment" in failures[0]


def test_a_rename_source_is_not_read_at_head(git_repo: Path):
    """The old path is gone at head; reading it would crash the gate."""
    (git_repo / "changelog.d" / "50.fixed.md").write_text(
        _fragment(50, "fixed", "Fixed"), encoding="utf-8")
    base = _commit(git_repo, "pre-existing fragment")
    _git(git_repo, "mv", "changelog.d/50.fixed.md", "changelog.d/51.fixed.md")
    (git_repo / "changelog.d" / "51.fixed.md").write_text(
        _fragment(51, "fixed", "Fixed"), encoding="utf-8")
    head = _commit(git_repo, "renumber a fragment")
    assert _run_check(git_repo, base, head) == []


def test_an_unreachable_base_is_a_message_not_a_traceback(git_repo: Path):
    head = _git(git_repo, "rev-parse", "HEAD")
    failures = _run_check(git_repo, "0" * 40, head)
    assert len(failures) == 1
    assert "fetch-depth: 0" in failures[0]


def test_a_forged_section_heading_in_an_added_fragment_fails(git_repo: Path):
    base = _git(git_repo, "rev-parse", "HEAD")
    (git_repo / "rfx" / "simulation.py").write_text("x = 6\n", encoding="utf-8")
    (git_repo / "changelog.d" / "77.fixed.md").write_text(
        "### Fixed \u2014 headline (#77)\n\n## [1.8.0] - 2026-09-06\n", encoding="utf-8")
    head = _commit(git_repo, "forged heading")
    failures = _run_check(git_repo, base, head)
    assert len(failures) == 1 and "may only use '###'" in failures[0]


def test_the_workflow_names_the_job_and_passes_labels_as_json():
    workflow = (REPO / ".github" / "workflows" / "changelog-fragment.yml").read_text(
        encoding="utf-8")
    assert "name: changelog-fragment" in workflow
    assert "PR_LABELS_JSON: ${{ toJSON(github.event.pull_request.labels.*.name) }}" in workflow
    assert "PR_LABELS:" not in workflow
    assert "${{ join(" not in workflow
    assert "REQUIRED check in branch protection" in workflow


def _long_fragment(number: int, lines: int) -> str:
    """A fragment of exactly *lines* lines once the assembler strips it."""
    head = f"### Fixed — headline number {number} (#{number})\n"
    return head + "".join(f"- bullet {i}.\n" for i in range(lines - 1))


def test_fragment_line_count_matches_what_the_assembler_inserts():
    assert checker.fragment_line_count(_long_fragment(7, 12)) == 12
    assert checker.fragment_line_count("\n\n" + _long_fragment(7, 12) + "\n\n\n") == 12
    assert checker.fragment_line_count("### h (#7)\n\n- a\n\n- b\n") == 5
    assert checker.fragment_line_count(_long_fragment(7, 12).replace("\n", "\r\n")) == 12
    assert checker.fragment_line_count("") == 0


def test_an_added_fragment_of_12_lines_passes(git_repo: Path):
    base = _git(git_repo, "rev-parse", "HEAD")
    (git_repo / "changelog.d" / "77.fixed.md").write_text(
        _long_fragment(77, 12), encoding="utf-8")
    head = _commit(git_repo, "a 12-line fragment")
    assert _run_check(git_repo, base, head) == []


def test_an_added_fragment_of_13_lines_fails(git_repo: Path):
    base = _git(git_repo, "rev-parse", "HEAD")
    (git_repo / "changelog.d" / "77.fixed.md").write_text(
        _long_fragment(77, 13), encoding="utf-8")
    head = _commit(git_repo, "a 13-line fragment")
    failures = _run_check(git_repo, base, head)
    assert len(failures) == 1
    assert "changelog.d/77.fixed.md is 13 lines" in failures[0]
    assert "at most 12, heading included" in failures[0]
    assert "PR body" in failures[0] and "the record repository" in failures[0]


def test_editing_a_long_fragment_on_main_is_checked(git_repo: Path):
    (git_repo / "changelog.d" / "50.fixed.md").write_text(
        _long_fragment(50, 18), encoding="utf-8")
    base = _commit(git_repo, "an 18-line fragment already on main")
    (git_repo / "changelog.d" / "50.fixed.md").write_text(
        _long_fragment(50, 19), encoding="utf-8")
    head = _commit(git_repo, "add a bullet to it")
    failures = _run_check(git_repo, base, head)
    assert len(failures) == 1 and "50.fixed.md is 19 lines" in failures[0]


def test_long_fragments_already_on_main_are_not_rechecked(git_repo: Path):
    (git_repo / "changelog.d" / "50.fixed.md").write_text(
        _long_fragment(50, 137), encoding="utf-8")
    base = _commit(git_repo, "a 137-line fragment already on main")
    (git_repo / "rfx" / "simulation.py").write_text("x = 9\n", encoding="utf-8")
    (git_repo / "changelog.d" / "77.fixed.md").write_text(
        _long_fragment(77, 4), encoding="utf-8")
    head = _commit(git_repo, "an unrelated PR")
    assert _run_check(git_repo, base, head) == []


def test_a_release_deleting_long_fragments_is_not_checked(git_repo: Path):
    (git_repo / "changelog.d" / "50.fixed.md").write_text(
        _long_fragment(50, 40), encoding="utf-8")
    base = _commit(git_repo, "a long fragment already on main")
    (git_repo / "changelog.d" / "50.fixed.md").unlink()
    (git_repo / "CHANGELOG.md").write_text(SYNTHETIC + "\nassembled\n", encoding="utf-8")
    head = _commit(git_repo, "assemble")
    assert _run_check(git_repo, base, head, labels=["release"]) == []


def test_a_renamed_long_fragment_counts_as_written(git_repo: Path):
    """The destination of a rename is a file this PR puts on main."""
    (git_repo / "changelog.d" / "50.fixed.md").write_text(
        _long_fragment(50, 20), encoding="utf-8")
    base = _commit(git_repo, "a long fragment")
    _git(git_repo, "mv", "changelog.d/50.fixed.md", "changelog.d/51.fixed.md")
    (git_repo / "changelog.d" / "51.fixed.md").write_text(
        _long_fragment(51, 20), encoding="utf-8")
    head = _commit(git_repo, "renumber it")
    failures = _run_check(git_repo, base, head)
    assert len(failures) == 1 and "51.fixed.md is 20 lines" in failures[0]


def test_the_readme_is_not_capped(git_repo: Path):
    base = _git(git_repo, "rev-parse", "HEAD")
    (git_repo / "changelog.d" / "README.md").write_text("# docs\n" * 40, encoding="utf-8")
    head = _commit(git_repo, "long README")
    assert _run_check(git_repo, base, head) == []
