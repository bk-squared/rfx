"""Literal reader selection and the required not-code workflow execution contract."""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
from pathlib import Path
import subprocess
import sys

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "ci"))
SPEC = importlib.util.spec_from_file_location("select_notcode_tests", ROOT / "scripts/ci/select_notcode_tests.py")
selector = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(selector)

READERS = [
    ("docs/public/run/memory-and-speed.mdx", "tests/unit/autodiff/test_ad_diagnostics.py"),
    ("docs/public/run/memory-and-speed.mdx", "tests/unit/autodiff/test_estimate_ad_memory.py"),
    ("docs/guides/sparameter_support_matrix.json", "tests/unit/autodiff/test_ad_surface_contract.py"),
    ("docs/guides/sparameter_support_matrix.json", "tests/unit/sparams/test_sparameter_support_contract.py"),
    ("docs/guides/known_limitations.md", "tests/unit/preflight/test_thin_conductor_thickness.py"),
]


@pytest.mark.parametrize("path,reader", READERS)
def test_real_readers(path, reader):
    assert reader in selector.select_tests([path], ROOT)


@pytest.mark.parametrize("name", ["test_public_docs_block_runner.py", "test_public_docs_bundle.py", "test_public_docs_code_quotes.py"])
def test_dynamic_readers_live_in_contracts(name):
    assert (ROOT / "tests/contracts" / name).is_file()
    assert not (ROOT / "tests/unit/docs" / name).exists()


def test_synthetic_literals_and_directories(tmp_path):
    """Docstrings, code constants and directory-prefix siblings cannot select tests."""
    for path in ("docs/guide.md", "docs/sibling.md", "rfx/core.py"):
        file = tmp_path / path
        file.parent.mkdir(parents=True, exist_ok=True)
        file.touch()
    tests = tmp_path / "tests/unit"
    tests.mkdir(parents=True)
    sources = {
        "test_file.py": 'PATH = "./docs/guide.md"',
        "test_directory.py": 'PATH = "docs/"',
        "test_bare_directory.py": 'PATH = "docs"',
        "test_docstring.py": '\"\"\"docs/guide.md\"\"\"\nclass Reader:\n    \"\"\"docs/guide.md\"\"\"\n    def read(self):\n        \"\"\"docs/guide.md\"\"\"',
        "test_code.py": 'PATH = "rfx/core.py"',
        "test_parts.py": 'PARTS = ("docs", "guide.md")',
        "test_invalid.py": 'TEXT = "x" * 10000',
    }
    for name, source in sources.items():
        (tests / name).write_text(source)
    contracts = tmp_path / "tests/contracts"
    contracts.mkdir()
    (contracts / "test_contract.py").write_text('PATH = "docs/guide.md"')
    assert selector.select_tests(["docs/guide.md"], tmp_path) == [
        "tests/unit/test_directory.py", "tests/unit/test_file.py",
    ]
    assert selector.select_tests(["docs-other/guide.md", "rfx/core.py"], tmp_path) == []
    assert selector.select_tests([], tmp_path) == []


@pytest.mark.parametrize("changed,expected", [
    ("docs/guide.md", ["tests/unit/test_file.py"]),
    ("docs/deleted/page.md", ["tests/unit/test_directory.py"]),
    ("docs/guidebook.md", []),
    ("etc/passwd", []),
    ("rfx/missing.py", []),
])
def test_absent_path_readers(tmp_path, changed, expected):
    """Deleted or renamed readers select by exact path or ancestor, excluding siblings and invalid paths."""
    tests = tmp_path / "tests/unit"
    tests.mkdir(parents=True)
    sources = {
        "test_file.py": 'PATH = "./docs/guide.md"',
        "test_directory.py": 'PATH = "docs/deleted/"',
        "test_sibling.py": 'PATH = "docs/gui"',
        "test_invalid.py": 'PATHS = (".", "..", "../docs/guide.md", "/docs/guide.md", "/etc/passwd", "rfx/missing.py")',
    }
    for name, source in sources.items():
        (tests / name).write_text(source)
    assert not (tmp_path / "docs").exists()
    assert selector.select_tests([changed], tmp_path) == expected


def notcode_step():
    """Read the single required shard step that executes the not-code branch."""
    workflow = yaml.safe_load((ROOT / ".github/workflows/pr-tests.yml").read_text())
    steps = workflow["jobs"]["fast-suite"]["steps"]
    return next(step for step in steps if step.get("if") == "needs.changes.outputs.code_changed == 'false'")


def test_workflow_and_classifier_wiring():
    workflow = yaml.safe_load((ROOT / ".github/workflows/pr-tests.yml").read_text())
    assert workflow["jobs"]["changes"]["outputs"]["notcode_tests"] == "${{ steps.classify.outputs.notcode_tests }}"
    step = notcode_step()
    assert step["env"]["NOTCODE_TESTS"] == "${{ needs.changes.outputs.notcode_tests }}"
    calls = [line.strip() for line in step["run"].splitlines() if "python -m pytest" in line and "--collect-only" not in line]
    assert len(calls) == 1
    assert '"${selected_files[@]}"' in calls[0]
    assert "--strict-markers" in calls[0] and "-p no:cacheprovider" in calls[0]
    assert "-ra" in calls[0]
    arguments = calls[0].split()[3:]
    assert "-m" not in arguments and "-o" not in arguments
    assert "addopts" not in calls[0]
    assert "JAX_COMPILATION_CACHE_DIR" not in step["env"]
    assert "JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS" not in step["env"]
    script = (ROOT / "scripts/ci/classify_changes.sh").read_text()
    assert '"$here/select_notcode_tests.py" --stdin --null < "$changed_file"' in script
    assert 'echo "notcode_tests=$notcode_tests" >> "$GITHUB_OUTPUT"' in script
    assert selector.is_code_path("scripts/ci/select_notcode_tests.py")


@pytest.mark.parametrize("branch", ["not-code", "test-only"])
@pytest.mark.parametrize("collection,collect_status,count,group,status,expected,runs", [
    ("24/30 tests collected (some deselected) in 0.01s", 0, 24, 2, 0, 0, True),
    ("24 tests collected in 0.51s", 0, 24, 2, 0, 0, True),
    ("24/30 tests collected", 0, 24, 20, 5, 0, True),
    ("24/30 tests collected", 0, 24, 1, 1, 1, True),
    ("24/30 tests collected", 0, 24, 1, 2, 2, True),
    ("3/30 tests collected", 0, 3, 1, 0, 0, True),
    ("3/30 tests collected", 0, 3, 2, 0, 0, False),
    ("0/30 tests collected", 0, 0, 1, 5, 0, True),
    ("24/30 tests collected", 0, 24, 1, 0, 0, False),
    ("no tests collected (5 deselected)", 5, 0, 1, 5, 0, True),
    ("no tests collected (5 deselected)", 5, 0, 2, 5, 0, False),
    ("collection failed", 2, 0, 1, 0, 2, False),
])
def test_notcode_branch_execution(tmp_path, branch, collection, collect_status, count, group, status, expected, runs):
    """Execute the real shell branch with a recording pytest to check shards and exits."""
    fake = tmp_path / "pytest_stub.py"
    record = tmp_path / "calls.jsonl"
    fake.write_text(
        'import json, os, sys\n'
        'from pathlib import Path\n'
        'args = sys.argv[1:]\n'
        'with Path(os.environ["CALLS"]).open("a") as stream:\n'
        '    stream.write(json.dumps(args) + "\\n")\n'
        'if "--collect-only" in args:\n'
        '    print(os.environ["COLLECTION"])\n'
        '    sys.exit(int(os.environ["COLLECT_STATUS"]))\n'
        'sys.exit(int(os.environ["STATUS"]))\n'
    )
    if branch == "not-code":
        script = notcode_step()["run"]
    else:
        workflow = yaml.safe_load((ROOT / ".github/workflows/pr-tests.yml").read_text())
        script = next(step["run"] for step in workflow["jobs"]["fast-suite"]["steps"]
                      if step.get("name", "").startswith("Test-only head"))
    script = script.replace("python -m pytest", f'"{sys.executable}" "{fake}"')
    result = subprocess.run(["bash", "-e", "-c", script], text=True, capture_output=True, env={
        **os.environ, "NOTCODE_CONTRACTS": "none", "NOTCODE_TESTS": "tests/unit/test_reader.py" if (count != 24 or group != 1 or status != 0) else "",
        "SELECTED_TESTS": "tests/unit/test_reader.py" if (count != 24 or group != 1 or status != 0) else "",
        "SHARD_GROUP": str(group), "RUNNER_TEMP": str(tmp_path),
        "CALLS": str(record), "COLLECTION": collection, "COLLECT_STATUS": str(collect_status), "STATUS": str(status),
    })
    assert result.returncode == expected, result.stdout + result.stderr
    calls = [json.loads(line) for line in record.read_text().splitlines()] if record.exists() else []
    executions = [call for call in calls if "--collect-only" not in call]
    assert bool(executions) is runs
    if executions:
        assert executions[0][-1] == "tests/unit/test_reader.py"
        assert "--strict-markers" in executions[0]
        assert "-ra" in executions[0]
        assert "-m" not in executions[0] and "-o" not in executions[0]
        assert ("--splits" in executions[0]) is (count >= 20)


def test_cli_reads_null_separated_paths():
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts/ci/select_notcode_tests.py"), "--stdin", "--null"],
        input="./docs/guides/sparameter_support_matrix.json\0docs/missing page.md\0",
        text=True, capture_output=True, cwd=ROOT, check=True,
    )
    assert {
        "tests/unit/autodiff/test_ad_surface_contract.py",
        "tests/unit/sparams/test_sparameter_support_contract.py",
    } <= set(result.stdout.splitlines())


def test_classifier_emits_the_selection(tmp_path):
    """A successful docs diff emits its verdict and the same path list's readers."""
    git = tmp_path / "git"
    git.write_text('#!/bin/sh\nprintf "docs/guides/sparameter_support_matrix.json\\000"\n')
    git.chmod(0o755)
    output = tmp_path / "output"
    result = subprocess.run(["bash", str(ROOT / "scripts/ci/classify_changes.sh")],
        cwd=ROOT, text=True, capture_output=True, env={
            **os.environ, "PATH": str(tmp_path) + os.pathsep + os.environ["PATH"],
            "PYTHON": sys.executable, "TMPDIR": str(tmp_path),
            "GITHUB_OUTPUT": str(output), "EVENT_NAME": "pull_request",
            "BASE_SHA": "base", "HEAD_SHA": "head", "GITHUB_HEAD_REF": "feature/docs",
        }, check=True)
    lines = output.read_text().splitlines()
    assert "code_changed=false" in lines
    assert any(line.startswith("notcode_contracts=") for line in lines)
    selection = next(line for line in lines if line.startswith("notcode_tests="))
    assert {
        "tests/unit/autodiff/test_ad_surface_contract.py",
        "tests/unit/sparams/test_sparameter_support_contract.py",
    } <= set(selection.removeprefix("notcode_tests=").split())
    assert selection in result.stdout


@pytest.mark.parametrize("source,changed,expected", [
    ('ROOT / "scripts" / "ci" / "x.py"', "scripts/ci/x.py", ["tests/test_reader.py"]),
    ('ROOT / "scripts" / "ci" / "x.py"', "scripts/other.py", []),
    ('ROOT / "scripts"', "scripts/other.py", ["tests/test_reader.py"]),
    ('data["scripts"]', "scripts/a.py", []),
    ('PATH = "docs"', "docs/a.md", []),
    ('PATH = "docs"', "docs", ["tests/test_reader.py"]),
    ('os.path.join(ROOT, "docs", "a.md")', "docs/a.md", ["tests/test_reader.py"]),
    ('os.path.join(ROOT, "docs", "a.md")', "docs/other.md", []),
    ('Path("docs") / "a.md"', "docs/a.md", ["tests/test_reader.py"]),
    ('pathlib.Path("docs") / "a.md"', "docs/other.md", []),
    ('PurePosixPath("docs") / "a.md"', "docs/a.md", ["tests/test_reader.py"]),
    ('ROOT / "docs" / "guide"', "docs/guide/a.md", ["tests/test_reader.py"]),
    ('ROOT / "docs/guide" / "a.md"', "docs/guide/other.md", []),
    ('pathlib.Path("docs") / "a.md"', "docs/a.md", ["tests/test_reader.py"]),
])
def test_joined_and_single_component_readers(tmp_path, source, changed, expected):
    """Join operands are consumed once and single components match only exactly."""
    tests = tmp_path / "tests"
    tests.mkdir()
    (tests / "test_reader.py").write_text(source)
    assert selector.select_tests([changed], tmp_path) == expected


@pytest.mark.parametrize("statement", [
    "import tests.unit.helper", "from tests.unit.helper import PATH",
    "from tests.unit import helper", "import helper", "from helper import PATH",
    "from . import helper", "from .helper import PATH",
])
def test_helper_imports_propagate_transitively(tmp_path, statement):
    """Absolute, top-level and relative helper imports propagate through a second helper."""
    tests = tmp_path / "tests/unit"
    tests.mkdir(parents=True)
    (tests / "helper.py").write_text('PATH = "docs/a.md"')
    (tests / "bridge.py").write_text(statement)
    (tests / "test_user.py").write_text("from . import bridge")
    (tests / "test_unrelated.py").write_text("import unrelated")
    assert selector.select_tests(["docs/a.md"], tmp_path) == ["tests/unit/test_user.py"]


def test_scan_is_cached_but_changed_checks_are_fresh(tmp_path, monkeypatch):
    """One scan per root serves different diffs, including absent changed paths."""
    tests = tmp_path / "tests"
    tests.mkdir()
    (tests / "conftest.py").write_text('PATH = "docs/a.md"')
    (tests / "test_user.py").write_text("import conftest")
    assert selector.select_tests(["docs/other.md"], tmp_path) == []
    def unexpected_parse(*args, **kwargs):
        raise AssertionError("The cached tree was parsed again")
    with monkeypatch.context() as patch:
        patch.setattr(selector.ast, "parse", unexpected_parse)
        selected = selector.select_tests(["docs/a.md"], tmp_path)
    assert selected == ["tests/test_user.py"]


def test_real_helper_importers():
    selected = selector.select_tests(["scripts/showcase/_record.py"], ROOT)
    assert {
        "tests/unit/showcase/test_lens_band.py",
        "tests/unit/showcase/test_lens_graded_mesh.py",
        "tests/unit/showcase/test_lens_resolve_subset.py",
    } <= set(selected)


def test_script_change_excludes_unrelated_join_parts():
    selected = selector.select_tests(["scripts/ci/check_comment_content.py"], ROOT)
    assert not set(selected) & {
        "tests/unit/cli/test_cli_smoke.py",
        "tests/unit/ports/test_msl_port_preflight.py",
        "tests/unit/runners/test_decay_flux_convergence.py",
        "tests/unit/sparams/test_coax_conductor_geometry.py",
        "tests/unit/sparams/test_coax_msl_transition.py",
        "tests/unit/sparams/test_mixed_refplane_measurement.py",
        "tests/unit/sparams/test_msl_ladder_standoff.py",
        "tests/unit/sparams/test_msl_null_reliability_mask.py",
        "tests/unit/sparams/test_msl_z0_bias_floor_sweep_realized_anchor.py",
        "tests/unit/sparams/test_sparam_driver_dump_parity.py",
        "tests/unit/sparams/test_waveguide_s21_phase_residual.py",
    }


def test_literal_paths_interface(tmp_path):
    """The public literal reader preserves deleted joins and excludes their bare parts."""
    assert selector.literal_paths('ROOT / "docs" / "guide"', tmp_path, ["docs/guide/a.md"]) == {"docs/guide"}


def test_suffix_reader_and_its_importer(tmp_path):
    tests = tmp_path / "tests/unit"
    tests.mkdir(parents=True)
    (tests / "guide_test.py").write_text('PATH = "docs/guide.md"')
    (tests / "test_user.py").write_text("from .guide_test import PATH")
    (tests / "other_test.py").write_text('PATH = "docs/other.md"')
    assert selector.select_tests(["docs/guide.md"], tmp_path) == [
        "tests/unit/guide_test.py", "tests/unit/test_user.py",
    ]


def test_package_helpers_and_cycles(tmp_path):
    """Package initializers are helpers and cyclic imports reach a fixed point."""
    tests = tmp_path / "tests/unit"
    tests.mkdir(parents=True)
    (tests / "__init__.py").write_text('from . import bridge\nPATH = "docs/a.md"')
    (tests / "bridge.py").write_text("import tests.unit")
    (tests / "test_user.py").write_text("from . import bridge")
    assert selector.select_tests(["docs/a.md"], tmp_path) == ["tests/unit/test_user.py"]


def test_test_only_selects_changed_files_and_literal_contract_readers(tmp_path):
    sources = {
        "tests/unit/test_changed.py": "",
        "tests/contracts/test_exact.py": 'PATH = "tests/unit/test_changed.py"',
        "tests/contracts/test_parent.py": 'PATH = ROOT / "tests" / "unit"',
        "tests/contracts/test_deleted.py": 'PATH = "tests/unit/test_deleted.py"',
        "tests/contracts/test_sibling.py": 'PATH = "tests/other"',
        "tests/unit/test_reader.py": 'PATH = "tests/unit/test_changed.py"',
    }
    for path, source in sources.items():
        file = tmp_path / path
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(source)
    assert selector.select_test_only([
        "tests/unit/test_changed.py", "tests/unit/test_deleted.py", "docs/a.md",
    ], tmp_path) == [
        "tests/contracts/test_deleted.py", "tests/contracts/test_exact.py",
        "tests/contracts/test_parent.py", "tests/unit/test_changed.py",
    ]


@pytest.mark.parametrize("change", ["edit", "rename", "delete"])
def test_test_only_selects_direct_importers_of_both_diff_names(tmp_path, change):
    old, new = "tests/unit/test_scene.py", "tests/unit/test_renamed.py"
    files = {
        "tests/contracts/test_carry.py": "from tests.unit.test_scene import build",
        "tests/contracts/test_indirect.py": "from .test_carry import build",
        "tests/contracts/test_reader.py": f"PATH = {old!r}",
        "tests/contracts/literal_test.py": f"PATH = {old!r}",
        "tests/unit/reader_test.py": "from .test_scene import build",
        "tests/unit/test_alias.py": "import tests.unit.test_scene as scene",
        "tests/unit/test_relative.py": "from . import test_scene",
        "tests/unit/test_other.py": "from tests.other.test_scene import build",
    }
    expected = {
        "tests/contracts/test_carry.py", "tests/contracts/test_reader.py",
        "tests/unit/test_alias.py", "tests/unit/test_relative.py",
        "tests/contracts/literal_test.py", "tests/unit/reader_test.py",
    }
    paths = [old]
    if change == "edit":
        files[old] = ""
        expected.add(old)
    elif change == "rename":
        paths.append(new)
        files[new] = ""
        files["tests/unit/test_new_user.py"] = "from tests.unit import test_renamed as scene"
        expected.update((new, "tests/unit/test_new_user.py"))
    for name, source in files.items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source)
    assert selector.select_test_only(paths, tmp_path) == sorted(expected)
    if change == "edit":
        subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
        subprocess.run(["git", "add", "tests"], cwd=tmp_path, check=True)
        tree = subprocess.check_output(["git", "write-tree"], cwd=tmp_path, text=True).strip()
        assert selector.select_test_only(paths, tmp_path, tree) == sorted(expected)


@pytest.mark.parametrize("paths,event,head_ref,reduced", [
    (["tests/contracts/test_notcode_test_selector.py"], "pull_request", "feature/tests", True),
    (["tests/deleted/test_removed.py"], "pull_request", "feature/tests", True),
    (["tests/unit/guide_test.py"], "pull_request", "feature/tests", False),
    (["tests/unit/test_a.py", "tests/conftest.py"], "pull_request", "feature/tests", False),
    (["tests/unit/test_a.py", "docs/public/run/memory-and-speed.mdx"], "pull_request", "feature/tests", False),
    (["tests/unit/test_a.py", "docs/guides/sparameter_support_matrix.json"], "pull_request", "feature/tests", False),
    (["tests/unit/test_a.py", "pyproject.toml"], "pull_request", "feature/tests", False),
    (["tests/unit/test_a.py"], "pull_request", "merge-train/batch", False),
    (["docs/index.md"], "pull_request", "merge-train/batch", False),
    (["docs/index.md"], "merge_group", "feature/docs", False),
    (["tests/unit/test_a.py"], "merge_group", "feature/tests", False),
    (["tests/unit/test_a.py"], "pull_request", "", False),
])
def test_test_only_classifier_policy(tmp_path, paths, event, head_ref, reduced):
    git = tmp_path / "git"
    git.write_text(
        f'#!{sys.executable}\nimport os, sys\n'
        f'if sys.argv[1] == "diff":\n    sys.stdout.write({chr(0).join(paths) + chr(0)!r})\n'
        f'else:\n    os.execv({shutil.which("git")!r}, ["git", *sys.argv[1:]])\n'
    )
    git.chmod(0o755)
    output = tmp_path / "output"
    result = subprocess.run(["bash", str(ROOT / "scripts/ci/classify_changes.sh")],
        cwd=ROOT, text=True, capture_output=True, check=True, env={
            **os.environ, "PATH": str(tmp_path) + os.pathsep + os.environ["PATH"],
            "PYTHON": sys.executable, "GITHUB_OUTPUT": str(output),
            "EVENT_NAME": event, "BASE_SHA": "origin/main", "HEAD_SHA": "HEAD",
            "GITHUB_HEAD_REF": head_ref,
        })
    lines = output.read_text().splitlines()
    assert ("test_only=true" in lines) is reduced, result.stdout
    assert "code_changed=true" in lines
    if reduced:
        selected = next(line.removeprefix("selected_tests=") for line in lines if line.startswith("selected_tests="))
        assert (paths[0] in selected.split()) is ("deleted" not in paths[0])
        assert "branch=test-only" in result.stdout
    else:
        assert "branch=full" in result.stdout


@pytest.mark.parametrize("path", [
    "tests/conftest.py", "tests/helper.py", "tests/__init__.py", "tests/data.json",
    "rfx/test_a.py", "validation/test_a.py", "examples/test_a.py",
    "tests/test_a.py ", "pyproject.toml", "docs/conftest.py",
])
def test_test_only_rejects_other_observable_paths(path):
    from changed_paths import test_only_changed
    assert not test_only_changed(["tests/test_changed.py", path])


@pytest.mark.parametrize("stage", ["classifier", "selector"])
def test_test_only_errors_fail_open(tmp_path, stage):
    git = tmp_path / "git"
    git.write_text('#!/bin/sh\nprintf "tests/test_changed.py\\000"\n')
    git.chmod(0o755)
    python = tmp_path / "python"
    python.write_text(
        '#!/bin/sh\n'
        + ('case "$1" in *select_notcode_tests.py) exit 2;; esac\n' if stage == "selector"
           else 'case " $* " in *" --test-only "*) exit 2;; esac\n')
        + 'echo true\n'
    )
    python.chmod(0o755)
    output = tmp_path / "output"
    result = subprocess.run(["bash", str(ROOT / "scripts/ci/classify_changes.sh")],
        cwd=ROOT, text=True, capture_output=True, check=True, env={
            **os.environ, "PATH": str(tmp_path) + os.pathsep + os.environ["PATH"],
            "PYTHON": str(python), "GITHUB_OUTPUT": str(output),
            "EVENT_NAME": "pull_request", "BASE_SHA": "base", "HEAD_SHA": "head",
            "GITHUB_HEAD_REF": "feature/tests",
        })
    assert output.read_text().strip() == "code_changed=true"
    assert "branch=full" in result.stdout


def write_map(root, files):
    blobs = {
        path.relative_to(root).as_posix(): subprocess.check_output(
            ["git", "hash-object", str(path)], cwd=root, text=True
        ).strip()
        for path in (root / "tests/contracts").rglob("*.py")
    }
    (root / ".contract_readers.json").write_text(json.dumps({
        "version": 4, "dependencies": {name: {} for name in files},
        "files": files, "blobs": blobs, "rfx_commit": "unrelated",
    }))


def test_contract_modes_and_stale_blobs(tmp_path):
    contracts = tmp_path / "tests/contracts"
    contracts.mkdir(parents=True)
    mode = "tests/contracts/test_mode.py"
    stale = "tests/contracts/test_stale.py"
    (tmp_path / mode).write_text('def check(script): return os.access(ROOT / "scripts" / "ci" / script, os.X_OK)')
    (tmp_path / stale).write_text("VALUE = 1")
    write_map(tmp_path, {mode: [], stale: ["scripts/"]})
    assert selector.select_contracts(["scripts/ci/docs_hygiene.sh"], tmp_path) == [mode, stale]
    assert selector.select_contracts(["scripts/other.sh"], tmp_path) == [stale]
    (tmp_path / stale).write_text("VALUE = 2")
    assert selector.select_contracts(["scripts/other.sh"], tmp_path) is None


def test_runtime_existence_checks_survive_unrelated_measured_reads(tmp_path):
    contracts = tmp_path / "tests/contracts"
    contracts.mkdir(parents=True)
    files = {}
    for name, predicate, reads in [
        ("dynamic", "(Path(folder) / leaf).is_file()", ["other.txt"]),
        ("empty", "os.path.exists(os.path.join(folder, leaf))", []),
        ("literal", 'Path("docs/page.md").is_file()', ["docs/page.md"]),
        ("control", 'Path("docs/other.md").exists()', ["docs/other.md"]),
        ("joined", 'os.path.exists(os.path.join("docs", "other.md"))', []),
    ]:
        file = contracts / f"test_{name}.py"
        file.write_text(
            'import os\nfrom pathlib import Path\n'
            'def test_page():\n    folder, leaf = "docs", "page.md"\n'
            f'    assert {predicate}\n'
        )
        files[file.relative_to(tmp_path).as_posix()] = reads
    write_map(tmp_path, files)
    dynamic = ["tests/contracts/test_dynamic.py", "tests/contracts/test_empty.py"]
    assert selector.select_contracts(["docs/page.md"], tmp_path) == [
        *dynamic, "tests/contracts/test_literal.py",
    ]
    assert selector.select_contracts(["docs/other.md"], tmp_path) == [
        "tests/contracts/test_control.py", *dynamic, "tests/contracts/test_joined.py",
    ]
    assert selector.select_contracts(["uncovered.md"], tmp_path) is None


def test_measured_contract_readers(tmp_path):
    files = {
        "tests/contracts/test_page.py": ["docs/page.md"],
        "tests/contracts/test_tree.py": ["docs/sub/"],
        "tests/contracts/test_root.py": ["./"],
        "tests/contracts/test_empty.py": [],
    }
    new = "tests/contracts/more/test_new.py"
    for name in [*files, new]:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    write_map(tmp_path, files)
    page = tmp_path / "docs/page.md"
    page.parent.mkdir()
    page.touch()
    expected = [new, "tests/contracts/test_page.py", "tests/contracts/test_root.py"]
    assert selector.select_contracts(["docs/page.md"], tmp_path) == expected
    (tmp_path / "alias").symlink_to("docs")
    assert selector.select_contracts(["alias/page.md"], tmp_path) == expected
    page.rename(page.with_name("renamed.md"))
    assert selector.select_contracts(["docs/page.md"], tmp_path) == expected
    assert selector.select_contracts(["docs/sub/new/page.md"], tmp_path) == [
        new, "tests/contracts/test_root.py", "tests/contracts/test_tree.py",
    ]
    assert selector.select_contracts(["docs/subset/a.md"], tmp_path) is None
    assert selector.select_contracts(["docs/page.md", "uncovered.md"], tmp_path) is None
    (tmp_path / "tests/contracts/test_added.py").touch()
    assert selector.select_contracts(["docs/page.md"], tmp_path) is None


@pytest.mark.parametrize("contents", [
    None, "{", '{"version":1,"files":{"x":42}}', '{"version":2,"files":{},"blobs":{}}',
])
def test_unusable_contract_map_runs_all(tmp_path, contents):
    if contents is not None:
        (tmp_path / ".contract_readers.json").write_text(contents)
    assert selector.select_contracts(["docs/a.md"], tmp_path) is None


@pytest.mark.parametrize("change", ["old-version", "missing-row", "bad-blob", "new-conftest"])
def test_invalidated_reader_map_runs_all_for_covered_path(tmp_path, change):
    name = "tests/contracts/test_reader.py"
    (tmp_path / name).parent.mkdir(parents=True)
    other = "tests/contracts/test_other.py"
    (tmp_path / name).touch()
    (tmp_path / other).touch()
    write_map(tmp_path, {name: ["docs/a.md"], other: []})
    assert selector.select_contracts(["docs/a.md"], tmp_path) == [name]
    path = tmp_path / ".contract_readers.json"
    data = json.loads(path.read_text())
    if change == "old-version":
        data["version"] = 3
    elif change == "missing-row":
        del data["dependencies"][other]
    elif change == "bad-blob":
        data["dependencies"][other] = {"helper": "bad"}
    else:
        (tmp_path / "tests/conftest.py").touch()
    path.write_text(json.dumps(data))
    assert selector.select_contracts(["docs/a.md"], tmp_path) is None


@pytest.mark.parametrize("count,group,status,expected", [
    (0, 1, 0, 0), (19, 1, 0, 0), (19, 2, 0, 0), (20, 2, 0, 0),
    (21, 20, 5, 0), (1, 1, 1, 1), (20, 7, 2, 2),
])
def test_contract_shard_execution(count, group, status, expected):
    paths = [f"tests/contracts/test_{i}.py" for i in range(count)]
    script = 'pytest() { printf "%s\\n" "$@"\n return "$STATUS"\n}\n' + notcode_step()["run"]
    result = subprocess.run(["bash", "-e", "-c", script], text=True, capture_output=True, env={
        **os.environ, "SHARD_GROUP": str(group), "STATUS": str(status),
        "NOTCODE_CONTRACTS": " ".join(paths) or "none", "NOTCODE_TESTS": "",
    })
    assert result.returncode == expected, result.stderr
    args = result.stdout.splitlines()[1:]
    if not count or (count < 20 and group != 1):
        assert not args
        return
    assert args[:count] == paths
    assert args[count:] == [
        "-q", "-ra", "-p", "no:cacheprovider", "-o", "addopts=", "-m",
        "not gpu and not slow and not slow_physics and not docs_consistency", "--strict-markers",
    ] + (["--splits", "20", "--group", str(group)] if count >= 20 else [])


@pytest.mark.parametrize("readers,expected", [
    (None, "all"), (["docs/index.md"], "tests/contracts/test_page.py"), ([], "all"),
])
def test_classifier_contract_output(tmp_path, readers, expected):
    ci = tmp_path / "scripts/ci"
    ci.mkdir(parents=True)
    for name in ("changed_paths.py", "select_notcode_tests.py", "classify_changes.sh"):
        shutil.copy(ROOT / "scripts/ci" / name, ci)
    contract = "tests/contracts/test_page.py"
    (tmp_path / contract).parent.mkdir(parents=True)
    (tmp_path / contract).touch()
    if readers is not None:
        write_map(tmp_path, {contract: readers})
    git = tmp_path / "git"
    git.write_text('#!/bin/sh\nif [ "$1" = diff ]; then printf "docs/index.md\\000"; fi\n')
    git.chmod(0o755)
    output = tmp_path / "output"
    subprocess.run(["bash", str(ci / "classify_changes.sh")], check=True, cwd=tmp_path, env={
        **os.environ, "PATH": str(tmp_path) + os.pathsep + os.environ["PATH"],
        "PYTHON": sys.executable, "GITHUB_OUTPUT": str(output), "EVENT_NAME": "pull_request",
        "BASE_SHA": "base", "HEAD_SHA": "head", "GITHUB_HEAD_REF": "feature/docs",
    })
    assert {f"notcode_contracts={expected}", "code_changed=false"} <= set(output.read_text().splitlines())
