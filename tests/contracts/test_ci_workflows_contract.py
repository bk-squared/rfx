"""What CI runs, and the promise that you can run it yourself.

Two failures on one pull request on 2026-09-18 could not be reproduced locally:
the only copy of each command was inline shell inside a workflow yaml. The
remedy is that every gate lives in a script -- so these tests pin that the
workflows call the scripts, that the scripts exist and are executable, and that
`scripts/ci/local.sh` still runs the same list the runbook tells authors to run.

The other half is the path-aware lane. `pr-tests.yml` must keep reporting the
contexts the `main` ruleset requires (`guards-and-preflight`, `fast-suite (1)`
through `(20)`) on every event, while running only contracts in the shards when
the diff is not code. That is a shape a later edit can break silently -- a
renamed job leaves a required context permanently unreported and no pull request
can merge again -- so the shape is pinned here rather than discovered on a
Friday.
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest
import yaml
from packaging.requirements import Requirement

REPO = Path(__file__).resolve().parents[2]
WORKFLOW_DIR = REPO / ".github" / "workflows"
PR_TESTS = WORKFLOW_DIR / "pr-tests.yml"
LINT = WORKFLOW_DIR / "lint.yml"
LOCAL_SH = REPO / "scripts" / "ci" / "local.sh"
RUNBOOK = REPO / "docs" / "agent" / "agent-runbook.mdx"
CLASSIFY_SH = REPO / "scripts" / "ci" / "classify_changes.sh"

_SPEC = importlib.util.spec_from_file_location(
    "changed_paths", REPO / "scripts" / "ci" / "changed_paths.py"
)
assert _SPEC is not None and _SPEC.loader is not None
changed_paths = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = changed_paths
_SPEC.loader.exec_module(changed_paths)

HEAVY_JOBS = ("guards-and-preflight", "fast-suite")


def test_non_required_mypy_uses_the_lint_lane_setup_and_one_script_call() -> None:
    workflow = load(WORKFLOW_DIR / "mypy.yml")
    lint = load(LINT)
    for key in (True, "on", "concurrency", "permissions"):
        assert workflow.get(key) == lint.get(key)
    assert list(workflow["jobs"]) == ["mypy"]
    steps = workflow["jobs"]["mypy"]["steps"]
    assert steps[:2] == lint["jobs"]["ruff"]["steps"][:2]
    assert run_blocks(workflow) == [
        'pip install -e ".[dev]" "jax==0.10.2" "jaxlib==0.10.2" "mypy==1.20.2"',
        "python scripts/ci/check_mypy_count.py",
    ]
    assert "check_mypy_count.py" not in LOCAL_SH.read_text()


def workflow_files() -> list[Path]:
    return sorted([*WORKFLOW_DIR.glob("*.yml"), *WORKFLOW_DIR.glob("*.yaml")])


def load(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def run_blocks(node: object) -> list[str]:
    """Every `run:` script anywhere in a workflow document."""
    found: list[str] = []
    if isinstance(node, dict):
        for key, value in node.items():
            if key == "run" and isinstance(value, str):
                found.append(value)
            else:
                found += run_blocks(value)
    elif isinstance(node, list):
        for item in node:
            found += run_blocks(item)
    return found


def test_the_workflow_directory_is_not_empty() -> None:
    """A glob that silently matches nothing would make every test below vacuous."""
    assert len(workflow_files()) >= 5, [p.name for p in workflow_files()]


@pytest.mark.parametrize(
    "path", workflow_files(), ids=lambda p: p.name
)
def test_every_workflow_parses(path: Path) -> None:
    data = load(path)
    assert isinstance(data, dict), f"{path.name} is not a mapping"
    assert data.get("jobs"), f"{path.name} declares no jobs"


SAFE_RUN_CONTEXTS = ("matrix.", "needs.", "steps.", "env.", "runner.", "job.", "strategy.")

_EXPRESSION = re.compile(r"\$\{\{(.+?)\}\}", re.DOTALL)


def _unsafe_expressions(block: str) -> list[str]:
    bad = []
    for match in _EXPRESSION.finditer(block):
        body = match.group(1).strip()
        if not body.startswith(SAFE_RUN_CONTEXTS):
            bad.append(match.group(0))
    return bad


@pytest.mark.parametrize("path", workflow_files(), ids=lambda p: p.name)
def test_no_event_data_is_interpolated_into_a_run_block(path: Path) -> None:
    """A PR body, title or branch name is attacker-controlled text.

    ``${{ }}`` inside a ``run:`` block splices it into the shell before the
    shell ever sees a quote, which is a script injection. Event data reaches a
    script through ``env:`` instead, where it is only ever a variable.

    The rule is written as an allowlist of contexts the workflow generates for
    itself (``matrix.group``, a previous step's output) rather than a blocklist
    of ``github.event.*``: a context added to GitHub Actions next year is
    forbidden here until someone decides it is safe.
    """
    offenders = {
        expression
        for block in run_blocks(load(path))
        for expression in _unsafe_expressions(block)
    }
    assert not offenders, (
        f"{path.name}: pass these through `env:` instead of interpolating them "
        f"into `run:` — {sorted(offenders)}"
    )


def test_the_required_job_names_still_exist() -> None:
    """The `main` ruleset requires these contexts BY NAME.

    A rename leaves every required check permanently unreported and blocks every
    merge until someone edits the ruleset. What the ruleset requires IS readable
    from the repository -- `gh api repos/bk-squared/rfx/rules/branches/main` --
    but nothing reads it back against this file at pull-request time, so the
    names are pinned here instead.
    """
    jobs = load(PR_TESTS)["jobs"]
    for name in HEAVY_JOBS:
        assert name in jobs, f"pr-tests.yml no longer defines a `{name}` job"


def test_the_fast_suite_still_reports_twenty_groups_under_the_protected_names() -> None:
    fast = load(PR_TESTS)["jobs"]["fast-suite"]
    assert fast["strategy"]["matrix"]["group"] == list(range(1, 21))
    assert fast["name"] == "fast-suite (${{ matrix.group }})"


def test_fast_suite_and_duration_regeneration_use_the_same_groups() -> None:
    fast = load(PR_TESTS)["jobs"]["fast-suite"]
    regen = load(WORKFLOW_DIR / "regen-durations.yml")["jobs"]["fast"]
    assert fast["strategy"]["matrix"]["group"] == regen["strategy"]["matrix"]["group"]
    for job, blocks in ((fast, run_blocks(_physics_suite_step(fast))),
                        (regen, run_blocks(regen))):
        splits = re.findall(r"--splits\s+(\d+)", "\n".join(blocks))
        assert splits == [str(len(job["strategy"]["matrix"]["group"]))]
        assert "--group ${{ matrix.group }}" in "\n".join(blocks)


def test_split_jobs_expand_their_prices_before_seeding_or_selecting(tmp_path: Path) -> None:
    jobs = {
        "pr-tests.yml": ("fast-suite",),
        "regen-durations.yml": ("fast", "slow", "readers"),
        "validation.yml": ("slow-tests", "latest-jax"),
    }
    commands = set()
    for workflow, names in jobs.items():
        config = load(WORKFLOW_DIR / workflow)
        for name in names:
            steps = config["jobs"][name]["steps"]
            first = next(i for i, s in enumerate(steps) if "--splits" in s.get("run", ""))
            seed = ".test_durations_weekly" if name in ("slow", "slow-tests") else ".test_durations"
            expand, = [s for s in steps[:first] if "--expand" in s.get("run", "")]
            assert "if" not in expand and "continue-on-error" not in expand
            commands.add((expand["run"], seed))

    (tmp_path / "scripts").symlink_to(REPO / "scripts", target_is_directory=True)
    for command, seed in commands:
        path = tmp_path / seed
        path.write_text('{"a.py": {"test_grid": {"[x]": 1.2, "[y]": 3.4}}}')
        python, *args = shlex.split(command)
        assert python == "python"
        subprocess.run([sys.executable, *args], cwd=tmp_path, check=True)
        assert json.loads(path.read_text()) == {"a.py::test_grid[x]": 1.2, "a.py::test_grid[y]": 3.4}


def test_duration_regeneration_splits_with_the_prices_the_fast_suite_splits_with() -> None:
    """Equal group counts are not enough: each regen job must hold its fast-suite shard's tests.

    A test can reuse programs an earlier test of the same job compiled into the JAX disk cache, so
    its price can depend on its neighbours. fast-suite splits with `.test_durations`; a regen job
    split by other prices (an empty file splits by test count) measures other neighbours, and on
    2026-10-28 priced heavy distributed tests at about half their fast-suite time.
    """
    fast = "\n".join(run_blocks(_physics_suite_step(load(PR_TESTS)["jobs"]["fast-suite"])))
    assert "--durations-path" not in fast, "fast-suite no longer splits with .test_durations"
    regen = load(WORKFLOW_DIR / "regen-durations.yml")["jobs"]["fast"]
    (block,) = [b.replace("${{ matrix.group }}", "N") for b in run_blocks(regen) if "--store-durations" in b]
    words = shlex.split(block)
    path = words[words.index("--durations-path") + 1]
    seed = re.search(rf"(?:^|\s)cp\s+\.test_durations\s+{re.escape(path)}\s", block)
    assert seed and seed.start() < block.index("pytest "), (
        f"regen fast does not copy .test_durations to {path} before pytest: it splits with other prices"
    )
    assert "--clean-durations" in words, "regen fast would upload the seeded prices as measurements"


@pytest.mark.parametrize("lane", ["fast", "slow"])
def test_duration_upload_requires_a_successful_seed_and_a_real_change(tmp_path, lane):
    steps = load(WORKFLOW_DIR / "regen-durations.yml")["jobs"][lane]["steps"]
    measure, compare, upload = steps[-3:]
    seed = ".test_durations" if lane == "fast" else ".test_durations_weekly"
    (tmp_path / seed).write_text('{"case": 1}')
    candidate = tmp_path / upload["with"]["path"].replace("${{ matrix.group }}", "1")
    runner = tmp_path / "runner"
    env = {"PATH": os.environ["PATH"], "RUNNER_TEMP": str(runner)}

    def run(step, setup=""):
        command = step["run"].replace("${{ matrix.group }}", "1")
        return subprocess.run(["bash", "-e", "-c", setup + command], cwd=tmp_path, env=env).returncode

    unchanged = "pytest() { return 1; }\n"
    assert run(measure, unchanged) != 0
    runner.mkdir()
    assert run(measure, unchanged) == 0
    assert run(compare) != 0
    changed = """pytest() {
        while [ "$#" -gt 1 ]; do
            if [ "$1" = --durations-path ]; then
                echo '{"case": 2}' > "$2"
                return 1
            fi
            shift
        done
        return 1
    }
    """
    assert run(measure, changed) == 0
    assert candidate.read_text().strip() == '{"case": 2}'
    assert run(compare) == 0
    runner.rename(tmp_path / "unavailable")
    assert run(compare) != 0


def test_the_fast_suite_uses_only_python_311_on_both_events() -> None:
    matrix = load(PR_TESTS)["jobs"]["fast-suite"]["strategy"]["matrix"]
    assert matrix == {"python-version": ["3.11"], "group": list(range(1, 21))}


@pytest.mark.parametrize("path", workflow_files(), ids=lambda p: p.name)
def test_enabled_workflow_python_versions_exclude_310(path: Path) -> None:
    def check(node):
        if isinstance(node, dict):
            for key, value in node.items():
                if key == "python-version":
                    assert not re.search(r"(?<![0-9])3[.]10(?![0-9])", str(value)), (
                        f"{path.name}: unsupported python-version {value!r} (#1429)"
                    )
                check(value)
        elif isinstance(node, list):
            for value in node:
                check(value)
    check(load(path))


JAX_PINS = {"jax": "==0.10.2", "jaxlib": "==0.10.2"}


@pytest.mark.parametrize(
    ("workflow", "job_name", "python_version", "extras", "expected_pins"),
    [
        ("pr-tests.yml", "fast-suite", "3.11", "dev,cad", JAX_PINS),
        ("pr-tests.yml", "guards-and-preflight", "3.11", "dev", JAX_PINS),
        ("validation.yml", "slow-tests", "3.11", "dev", JAX_PINS),
        ("validation.yml", "three-device", "3.11", "dev", JAX_PINS),
        ("validation.yml", "device-coverage", "3.11", "dev", JAX_PINS),
        ("validation.yml", "device-recovery", "3.11", "dev", JAX_PINS),
        ("validation.yml", "docs-blocks", "3.11", "dev,cad,visualization", JAX_PINS),
        ("regen-durations.yml", "fast", "3.11", "dev,cad", JAX_PINS),
        ("regen-durations.yml", "slow", "3.11", "dev", JAX_PINS),
    ],
    ids=["required-fast", "guards", "weekly-slow", "weekly-three-device", "weekly-device-coverage", "weekly-device-recovery", "weekly-docs-blocks", "durations-fast", "durations-slow"],
)
def test_cpu_suite_python_and_jax_pins(
    workflow: str, job_name: str, python_version: str, extras: str, expected_pins: dict,
) -> None:
    """Pins must constrain the actual package install, including both JAX wheels.

    Both pins must be unconditional arguments to the package install: a pin
    only in a comment or a version-print step cannot satisfy this.
    """
    steps = load(WORKFLOW_DIR / workflow)["jobs"][job_name]["steps"]
    versions = [
        step.get("with", {}).get("python-version") for step in steps
        if str(step.get("uses", "")).startswith("actions/setup-python@")
    ]
    if workflow == "validation.yml":
        assert versions == ["${{ inputs.release_sha && '3.12' || '3.11' }}"]
        pinned, = [step for step in steps if "pip install" in step.get("run", "")]
        assert pinned["if"] == "${{ !inputs.release_sha }}"
        release, = [step for step in steps if step.get("run") == "bash scripts/ci/install_supported_jax.sh"]
        assert release["if"] == "${{ inputs.release_sha != '' }}"
        assert release["env"]["RELEASE_SHA"] == "${{ inputs.release_sha }}"
        assert steps.index(release) < next(i for i, step in enumerate(steps) if "pytest" in step.get("run", "")
                                           or "weekly_devices" in step.get("run", ""))
    else:
        assert versions == ["${{ matrix.python-version }}" if job_name == "fast-suite" else python_version]
    installs = [step["run"] for step in steps if "pip install" in step.get("run", "")]
    assert len(installs) == 1, installs
    args = shlex.split(installs[0], comments=True)
    assert args[:4] == ["pip", "install", "-e", f".[{extras}]"], installs[0]
    requirements = [Requirement(arg) for arg in args[4:]]
    assert all(requirement.marker is None for requirement in requirements), installs[0]
    assert len(requirements) == len(expected_pins), installs[0]
    assert {r.name: str(r.specifier) for r in requirements} == expected_pins, installs[0]


def test_weekly_docs_blocks_are_strict_and_reported() -> None:
    jobs = load(WORKFLOW_DIR / "validation.yml")["jobs"]
    assert "docs-blocks" in jobs
    assert "docs-blocks" in jobs["notify"]["needs"]
    runs = [shlex.split(run, comments=True) for run in run_blocks(jobs["docs-blocks"])]
    runner = [args for args in runs
              if args[:2] == ["python", "scripts/docs/check_public_docs_blocks.py"]]
    assert len(runner) == 1, runs
    assert "--strict" in runner[0]


def _check_latest_jax_install(step: str, tmp_path: Path) -> None:
    (tmp_path / "scripts").symlink_to(REPO / "scripts", target_is_directory=True)
    (tmp_path / "pyproject.toml").symlink_to(REPO / "pyproject.toml")
    stub = """
    pip() {
        if [[ $1 == install ]]; then return 0; fi
        [[ $* == check ]] || return 2
        printf '%s' "$REPORT"
        if [[ $UNREADABLE == yes ]]; then mv pip-check.txt saved-report; fi
        return "$STATUS"
    }
    """
    clean = "No broken requirements found.\n"
    project = tomllib.loads((REPO / "pyproject.toml").read_text())["project"]
    dist = f"{project['name']} {project['version']}"
    jax = f"{dist} has requirement jax<0.11.2,>=0.10.2, but you have jax 0.12.1.\n"
    jaxlib = jax.replace("jax", "jaxlib")
    other = "jax 0.12.1 has requirement ml_dtypes>=0.6, but you have ml_dtypes 0.5.0.\n"
    for status, report, unreadable, accepted in (
        (0, clean, False, True),
        (1, jax, False, True),
        (1, jaxlib, False, True),
        (1, jax + jaxlib, False, True),
        (1, other, False, False),
        (1, jax + other, False, False),
        (1, jax + jax, False, False),
        (1, jax.replace("0.11.2", "0.11.1"), False, False),
        (1, f"{dist} has requirement numpy<3, but you have numpy 3.0.0.\n", False, False),
        (1, f"{dist} requires h5py, which is not installed.\n", False, False),
        (1, jax.replace("0.12.1", "0.9.0"), False, False),
        (1, jax.replace("have jax", "have jaxlib"), False, False),
        (1, "", False, False),
        (0, "", False, False),
        (2, jax, False, False),
        (1, clean, False, False),
        (0, jax, False, False),
        (0, clean, True, False),
    ):
        result = subprocess.run(
            ["bash", "-e", "-c", stub + step], cwd=tmp_path, text=True, capture_output=True,
            env={**os.environ, "PATH": f"{Path(sys.executable).parent}:{os.environ['PATH']}",
                 "STATUS": str(status), "REPORT": report, "UNREADABLE": "yes" if unreadable else "no"},
        )
        assert (result.returncode == 0) == accepted, (status, report, unreadable, result)


def test_weekly_jax_choices_follow_the_original_run(tmp_path: Path) -> None:
    """The same run keeps its wheels after a delay, a year boundary or a retry."""
    steps = load(WORKFLOW_DIR / "validation.yml")["jobs"]["latest-jax"]["steps"]
    select, = [step for step in steps if step.get("id") == "wheels"]
    output = tmp_path / "outputs"
    receipt = tmp_path / "repos/project/solver/actions/runs/123"
    receipt.parent.mkdir(parents=True)
    env = {**os.environ, "GITHUB_API_URL": tmp_path.as_uri(), "GITHUB_REPOSITORY": "project/solver",
           "GITHUB_RUN_ID": "123", "GITHUB_OUTPUT": str(output),
           "PATH": f"{Path(sys.executable).parent}:{os.environ['PATH']}"}

    def choose(event: str, attempt: str = "1") -> subprocess.CompletedProcess:
        output.write_text("")
        return subprocess.run(["bash", "-e", "-c", select["run"]], cwd=REPO, capture_output=True,
                              env={**env, "GITHUB_EVENT_NAME": event, "GITHUB_RUN_ATTEMPT": attempt})

    choose("workflow_dispatch").check_returncode()
    assert output.read_text().strip() == "mode=newest"
    for created, attempt, expected in (
        ("2026-12-28T16:00:49Z", "1", "supported"),
        ("2027-01-04T06:00:00Z", "1", "newest"),
        ("2027-01-12T01:10:18Z", "1", "supported"),
        ("2027-01-12T01:10:18Z", "2", "supported"),
        ("2027-01-18T06:00:00Z", "1", "newest"),
    ):
        receipt.write_text(json.dumps({"created_at": created, "run_started_at": "2027-01-18T06:00:00Z"}))
        choose("schedule", attempt).check_returncode()
        assert output.read_text().strip() == f"mode={expected}"
    receipt.write_text("{}")
    assert choose("schedule").returncode != 0 and not output.read_text()


def test_the_weekly_latest_jax_job_runs_python_312_on_jax_011(tmp_path: Path) -> None:
    """The supported install must stay intact on its weeks. Only newest weeks can cross the cap."""
    jobs = load(WORKFLOW_DIR / "validation.yml")["jobs"]
    assert jobs["latest-jax"]["if"] == "${{ !inputs.release_sha || inputs.only_latest_jax }}"
    steps = jobs["latest-jax"]["steps"]
    versions = [step.get("with", {}).get("python-version") for step in steps
                if str(step.get("uses", "")).startswith("actions/setup-python@")]
    assert versions == ["3.12"]
    installs = [step["run"] for step in steps if "pip install" in step.get("run", "")]
    assert len(installs) == 2, installs
    assert shlex.split(installs[0], comments=True) == ["pip", "install", "-e", ".[dev]"], installs[0]
    over = shlex.split(installs[1].splitlines()[0])
    assert over[:3] == ["pip", "install", "-U"] and "--no-deps" not in over, installs[1]
    pins = {r.name: str(r.specifier) for r in map(Requirement, over[3:])}
    assert pins == {"jax": ">=0.11", "jaxlib": ">=0.11"}, installs[1]
    _check_latest_jax_install(installs[1], tmp_path)
    upgrade, = [step for step in steps if step.get("run") == installs[1]]
    assert upgrade["if"] == "${{ steps.wheels.outputs.mode == 'newest' }}"
    supported, = [step for step in steps if step.get("run") == "python -m pip check"]
    assert supported["if"] == "${{ steps.wheels.outputs.mode == 'supported' }}"
    record, = [s for s in steps if s.get("name", "").startswith("Record the resolved")]
    assert "if" not in record and record["env"]["JAX_MODE"] == "${{ steps.wheels.outputs.mode }}"
    assert record["run"] == 'python scripts/ci/record_jax.py "$JAX_MODE"'
    assert steps.index(upgrade) < steps.index(record) and steps.index(supported) < steps.index(record)
    reported = subprocess.check_output([sys.executable, "scripts/ci/record_jax.py", "newest"], cwd=REPO, text=True)
    for package in ("python", "jax", "jaxlib", "numpy"):
        assert re.search(rf"\b{package} \d+\.\d+", reported), reported
    cpu = [s for s in steps if s.get("name", "") == "Record the runner CPU"]
    assert len(cpu) == 1 and "if" not in cpu[0], cpu
    assert "model name" in cpu[0]["run"] and "avx512f" in cpu[0]["run"], cpu[0]["run"]
    cap = [i for i, s in enumerate(steps) if s.get("name", "").startswith("Cap XLA's CPU instruction set at AVX2")]
    assert len(cap) == 1 and "if" not in steps[cap[0]], cap
    assert steps[cap[0]]["run"] == "bash scripts/ci/cap_xla_cpu.sh"
    cap_run = (REPO / "scripts/ci/cap_xla_cpu.sh").read_text()
    assert "sitecustomize.py" in cap_run and '_cap = "--xla_cpu_max_isa=AVX2"' in cap_run, cap_run
    assert cap[0] < next(i for i, s in enumerate(steps) if "pytest " in str(s.get("run", "")))
    tests = [str(step["run"]) for step in steps if "pytest " in str(step.get("run", ""))]
    assert len(tests) == 1, tests
    assert tests[0].split()[1:3] == ["tests/unit/autodiff", "tests/contracts"], tests[0]
    assert re.findall(r"--splits\s+(\d+)", tests[0]) == [str(len(jobs["latest-jax"]["strategy"]["matrix"]["group"]))]
    assert "--group ${{ matrix.group }}" in tests[0]
    assert "latest-jax" in jobs["notify"]["needs"]


def test_fast_suite_records_the_resolved_versions() -> None:
    steps = load(PR_TESTS)["jobs"]["fast-suite"]["steps"]
    records = [s for s in steps if s.get("name", "").startswith("Record the resolved JAX/numpy versions")]
    assert len(records) == 1
    assert "if" not in records[0]
    for package in ("jax", "jaxlib", "numpy"):
        assert f"{package}.__version__" in records[0]["run"]


def test_the_changes_job_exists_and_publishes_the_verdict() -> None:
    jobs = load(PR_TESTS)["jobs"]
    assert "changes" in jobs, "pr-tests.yml has no `changes` job"
    outputs = jobs["changes"].get("outputs") or {}
    assert "code_changed" in outputs, outputs
    assert "steps.classify.outputs.code_changed" in outputs["code_changed"]


def test_the_changes_job_checks_out_full_history() -> None:
    """A shallow clone cannot find the merge base the diff is taken from."""
    steps = load(PR_TESTS)["jobs"]["changes"]["steps"]
    checkout = [s for s in steps if str(s.get("uses", "")).startswith("actions/checkout")]
    assert checkout, "the changes job does not check out the repository"
    assert checkout[0].get("with", {}).get("fetch-depth") == 0


def test_the_changes_job_delegates_to_the_tested_script() -> None:
    blocks = run_blocks(load(PR_TESTS)["jobs"]["changes"])
    assert any("scripts/ci/classify_changes.sh" in b for b in blocks), blocks


@pytest.mark.parametrize("job", HEAVY_JOBS)
def test_the_heavy_jobs_wait_for_the_verdict(job: str) -> None:
    needs = load(PR_TESTS)["jobs"][job].get("needs")
    needs = [needs] if isinstance(needs, str) else list(needs or [])
    assert "changes" in needs, f"`{job}` does not depend on `changes`"


WORK_IF = "needs.changes.outputs.code_changed != 'false'"
FAST_IF = WORK_IF + " && (needs.changes.outputs.code_changed != 'true' || needs.changes.outputs.test_only != 'true')"
TEST_ONLY_IF = "needs.changes.outputs.code_changed == 'true' && needs.changes.outputs.test_only == 'true'"
SKIP_IF = "needs.changes.outputs.code_changed == 'false'"


def _fast_suite_test_steps(fast: dict) -> list[dict]:
    return [
        step for step in fast["steps"]
        if re.search(r"(?m)^\s*(?:python -m )?pytest(?:\s|$)", step.get("run", ""))
    ]


def _physics_suite_step(fast: dict) -> dict:
    steps = [step for step in _fast_suite_test_steps(fast) if step.get("if") == FAST_IF]
    assert len(steps) == 1, steps
    return steps[0]

SHARED_SETUP = ("actions/setup-python", "pip install -e")


def _is_shared_setup(step: dict) -> bool:
    text = f"{step.get('uses', '')} {step.get('run', '')}"
    return any(marker in text for marker in SHARED_SETUP)


RUNNER_SETUP = ("sysctl -w vm.max_map_count",)


def _is_runner_setup(job: str, step: dict) -> bool:
    """The runner kernel setting costs a fraction of a second, so it is not work the verdict exists to skip."""
    lines = [line.strip() for line in str(step.get("run", "")).splitlines() if line.strip()]
    return (job == "guards-and-preflight"
            and any(marker in line for line in lines for marker in RUNNER_SETUP)
            and all(line.startswith(("sysctl ", "sudo sysctl ")) for line in lines))


BOTH_BRANCH_GATES = {"guards-and-preflight": (
    "scripts/ci/check_data_budget.py", "scripts/ci/check_file_size_ratchet.py",
    "scripts/ci/check_layer_structure.py",
)}


def _is_both_branch_gate(job: str, step: dict) -> bool:
    """Gates about the diff must run on both branches because a not-code diff is exactly what they judge."""
    run = str(step.get("run", ""))
    return any(script in run for script in BOTH_BRANCH_GATES.get(job, ()))


def _is_diagnostic_upload(step: dict) -> bool:
    """An artifact upload that must run when the shard FAILS (its whole point:
    the shard's collected test list, to replay a CI-only failure). It runs no
    tests, so `if: always()` cannot spend the time the verdict exists to save."""
    return (str(step.get("uses", "")).startswith("actions/upload-artifact")
            and step.get("if") == "always()" and "run" not in step
            and step.get("continue-on-error") is True)


@pytest.mark.parametrize("job", HEAVY_JOBS)
def test_the_first_step_is_the_checkout(job: str) -> None:
    """Every test below reasons about "the steps after checkout"."""
    first = load(PR_TESTS)["jobs"][job]["steps"][0]
    assert str(first.get("uses", "")).startswith("actions/checkout"), first


@pytest.mark.parametrize("job", HEAVY_JOBS)
def test_every_step_after_checkout_is_gated_on_the_verdict(job: str) -> None:  # noqa: D401
    """The JOB always runs; only its steps are conditional.

    GitHub's "Troubleshooting required status checks" says a job skipped by a
    conditional reports Success, so a job-level `if:` would satisfy the required
    context too. Step level is still what this repo uses: a skipped job shows no
    steps and no reason, and an ungated step that runs the fast suite would spend
    the half hour the gate exists to save.

    In fast-suite three test steps select not-code, test-only or full work; every other
    step is shared by both branches. The other job keeps its setup exceptions.

    The `steps[1:]` slice is only meaningful if step 0 really is the checkout, so
    this asserts it here rather than trusting a sibling test to have run: a step
    inserted above the checkout would otherwise slip out of the scan.
    """
    steps = load(PR_TESTS)["jobs"][job]["steps"]
    assert str(steps[0].get("uses", "")).startswith("actions/checkout"), (
        f"`{job}` step 0 is not the checkout, so everything below scans the "
        f"wrong steps: {steps[0]}"
    )
    if job == "fast-suite":
        test_steps = _fast_suite_test_steps({"steps": steps})
        assert len(test_steps) == 3, test_steps
        contracts = [step for step in test_steps if "pytest tests/contracts " in step["run"]]
        assert len(contracts) == 1, contracts
        assert contracts[0].get("if") == SKIP_IF
        physics = [step for step in test_steps if step.get("if") != TEST_ONLY_IF and step is not contracts[0]]
        assert physics[0].get("if") == FAST_IF
        for step in steps[1:]:
            if step not in test_steps and not _is_diagnostic_upload(step):
                assert "if" not in step, step
        assert not any("Nothing to run" in step.get("name", "") for step in steps)
        return
    ungated = [
        step.get("name", step.get("uses", "?"))
        for step in steps[1:]
        if not str(step.get("if", "")).strip()
        and not _is_shared_setup(step)
        and not _is_runner_setup(job, step)
        and not _is_both_branch_gate(job, step)
    ]
    assert not ungated, f"`{job}` steps run regardless of the verdict: {ungated}"


@pytest.mark.parametrize("job", HEAVY_JOBS)
def test_work_steps_skip_only_on_the_one_known_value(job: str) -> None:
    """`!= 'false'`, never `== 'true'`.

    A third value -- an empty output because the classify step died after its
    checkout, or a refactor that renames the output -- makes `== 'true'` skip
    EVERY step including the one that explains itself, and the job goes green in
    silence having run nothing. `!= 'false'` degrades the other way: anything
    unexpected runs the full lane. Only the single value the classifier is known
    to emit for "nothing to see" skips anything.
    """
    steps = load(PR_TESTS)["jobs"][job]["steps"]
    wrong = [
        (step.get("name", "?"), step["if"])
        for step in steps
        if str(step.get("if", "")).strip()
        and str(step["if"]).strip() not in (WORK_IF, SKIP_IF, FAST_IF, TEST_ONLY_IF)
        and not _is_diagnostic_upload(step)
        and not (job == "guards-and-preflight" and (
            "scripts/ci/check_data_budget.py" in step.get("run", "")
            or step.get("name") == "Data budget already passed on the PR"
        ))
    ]
    assert not wrong, (
        f"`{job}`: a step gates on something other than {WORK_IF!r} (do the work) "
        f"or {SKIP_IF!r} (the skip path): {wrong}"
    )


@pytest.mark.parametrize("job", ("guards-and-preflight",))
def test_a_skipped_job_says_why_in_its_log(job: str) -> None:
    """A green job that did nothing has to explain itself, or it reads as a pass."""
    steps = load(PR_TESTS)["jobs"][job]["steps"]
    explainers = [step for step in steps if str(step.get("if", "")).strip() == SKIP_IF]
    assert len(explainers) == 1, f"`{job}` has {len(explainers)} explanation steps"
    assert "scripts/ci/changed_paths.py" in str(explainers[0].get("run", ""))


GUARD_PYTEST_FLAGS = (
    '-o addopts=""',
    '-m "not gpu and not docs_consistency"',
    "--strict-markers",
)
CONTRACT_PYTEST_FLAGS = (
    '-o addopts=""',
    '-m "not gpu and not slow and not slow_physics and not docs_consistency"',
    "--strict-markers",
)


_NODE_ID = re.compile(r'"[^"]*/[^"]*::[^"]*"')


def _gate_pytest_steps() -> list[dict]:
    """Steps in `guards-and-preflight` that run pytest over a COLLECTION.

    A step targeting one nodeid is a tripwire on a single named test, not a gate
    over a collection, so the marker filter cannot hide anything inside it. The
    two that run a directory or a file list are the required gates.
    """
    steps = load(PR_TESTS)["jobs"]["guards-and-preflight"]["steps"]
    return [
        step
        for step in steps
        if "python -m pytest" in str(step.get("run", ""))
        and not _NODE_ID.search(str(step.get("run", "")))
    ]


def test_both_branches_have_a_gate_that_runs_pytest() -> None:
    """One for the not-code branch, one for the code branch."""
    steps = _gate_pytest_steps()
    assert len(steps) == 2, [s.get("name") for s in steps]
    conditions = {str(step.get("if", "")).strip() for step in steps}
    assert conditions == {WORK_IF, SKIP_IF}, conditions


@pytest.mark.parametrize(
    "condition,flags", [(WORK_IF, GUARD_PYTEST_FLAGS), (SKIP_IF, CONTRACT_PYTEST_FLAGS)],
    ids=["guard-suite", "contract-shards"],
)
def test_every_required_gate_overrides_the_marker_filter(
    condition: str, flags: tuple[str, ...]
) -> None:
    """The unit guard suite and contract shards pin their own collection flags."""
    steps = (
        _gate_pytest_steps()
        if condition == WORK_IF
        else _fast_suite_test_steps(load(PR_TESTS)["jobs"]["fast-suite"])
    )
    gates = [step for step in steps if step.get("if") == condition]
    assert len(gates) == 1, gates
    gate = gates[0]
    missing = [flag for flag in flags if flag not in gate["run"]]
    assert not missing, f"{gate['name']}: missing required pytest flags {missing}"


def test_every_required_gate_has_a_collect_count_floor() -> None:
    """The other way a gate goes quiet: it collects nothing and passes.

    A path that stopped matching, or a conftest that errors into an empty
    collection, exits 0 from pytest. The floor makes that a failure.
    """
    for step in _gate_pytest_steps():
        run = str(step.get("run", ""))
        assert "--collect-only" in run, f"{step.get('name')!r} has no collect count"
        assert re.search(r'-lt\s+"?\d+', run), (
            f"{step.get('name')!r} counts but never compares the count: {run}"
        )


def test_collection_floors_count_only_successfully_collected_items(tmp_path):
    docs = load(WORKFLOW_DIR / "docs-consistency.yml")["jobs"]["docs-consistency"]
    steps = _gate_pytest_steps() + [s for s in docs["steps"] if "--collect-only" in s.get("run", "")]
    assert len(steps) == 3
    commands = r"""
    python() {
        if [ "$1" != -m ]; then "$PYTHON" "$@"; return; fi
        if [[ "$*" != *--collect-only* ]]; then echo second-run; return 0; fi
        for ((i=0; i<COUNT; i++)); do echo "tests/demo.py::test_$i"; done
        echo 'warning from tests/other.py::test_case'
        if [ -f "$RUNNER_TEMP/nodes" ]; then
            cp "$RUNNER_TEMP/nodes" "$RFX_GATE_COLLECTION_DIR/1.json"
        fi
        return "$STATUS"
    }
    """
    for step in steps:
        floor = {WORK_IF: 100, SKIP_IF: 500, None: 50}[step.get("if")]
        for count, status, expected in [(floor, 0, 0), (floor - 1, 0, 1), (floor, 2, 2), (0, 0, 1)]:
            directory = tmp_path / f"{floor}-{count}-{status}"
            directory.mkdir()
            if count:
                nodes = [f"tests/demo.py::test_{i}" for i in range(count)]
                (directory / "nodes").write_text(json.dumps(nodes), encoding="utf-8")
            result = subprocess.run(
                ["bash", "-e", "-c", commands + step["run"]], cwd=REPO,
                env=dict(os.environ, RUNNER_TEMP=str(directory), COUNT=str(count),
                         STATUS=str(status), PYTHON=sys.executable),
                capture_output=True, text=True,
            )
            assert result.returncode == expected, (floor, count, status, result)
            assert ("second-run" in result.stdout) == (expected == 0 and floor != 500)


def test_the_contract_tests_run_when_the_diff_is_not_code() -> None:
    """The gates that watch `docs/` and `scripts/` must survive a docs diff.

    Much of `tests/contracts/` asserts on `docs/`, `scripts/`,
    `.github/workflows/`, `CHANGELOG.md` and `README.md` -- the paths the
    classifier calls not-code. Skipping them on a docs-only PR disarms exactly
    the gates that guard docs: a later PR could shrink the ruff scope pinned by
    `test_the_lint_scope_covers_this_gates_own_script`, and the test forbidding
    it would never run.
    """
    jobs = load(PR_TESTS)["jobs"]
    fast = jobs["fast-suite"]
    contracts = [
        step for step in _fast_suite_test_steps(fast)
        if step.get("if") == SKIP_IF
    ]
    assert len(contracts) == 1, contracts
    assert contracts[0]["env"]["NOTCODE_CONTRACTS"] == "${{ needs.changes.outputs.notcode_contracts }}"
    suite = contracts[0]["run"]
    assert "pytest tests/contracts " in suite
    contract_call = next(line for line in suite.splitlines() if "pytest tests/contracts " in line)
    assert "--collect-only" not in contract_call
    assert "--ignore" not in contract_call
    assert re.findall(r"--splits\s+(\d+)", contract_call) == ["20"]
    assert "--group ${{ matrix.group }}" in suite
    assert fast["strategy"]["matrix"]["group"] == list(range(1, 21))

    floors = [
        step for step in jobs["guards-and-preflight"]["steps"]
        if step.get("if") == SKIP_IF
    ]
    assert len(floors) == 1, floors
    floor = floors[0]["run"]
    collect_calls = [line for line in floor.splitlines() if "python -m pytest" in line]
    assert len(collect_calls) == 1, collect_calls
    for required in ("--collect-only", "tests/contracts", *CONTRACT_PYTEST_FLAGS[:2]):
        assert required in collect_calls[0], collect_calls[0]
    assert re.search(r'if \[ "\$collected" -lt 500 \]; then\s+.*?\bexit 1\s+fi',
                     floor, re.DOTALL), floor
    assert "pytest tests/contracts" not in floor


def test_notcode_contract_filter_matches_code_fast_suite_addopts() -> None:
    """Every not-code contract gate uses the same marker filter as the code fast suite."""
    with (REPO / "pyproject.toml").open("rb") as config:
        addopts = tomllib.load(config)["tool"]["pytest"]["ini_options"]["addopts"]
    default_args = shlex.split(addopts)
    assert default_args.count("-m") == 1, default_args
    default_filter = default_args[default_args.index("-m") + 1].split()

    workflow = load(PR_TESTS)
    fast = workflow["jobs"]["fast-suite"]
    code_step = _physics_suite_step(fast)
    code_args = shlex.split(code_step["run"].replace("\\\n", ""))
    overrides = [
        arg for arg in code_args
        if arg.startswith(("-m", "-o", "-c", "-k")) or arg.split("=", 1)[0] in {
            "--override-ini", "--override_ini", "--config-file", "PYTEST_ADDOPTS",
        }
    ]
    for scope, config in (("workflow", workflow), ("job", fast), ("step", code_step)):
        if "PYTEST_ADDOPTS" in config.get("env", {}):
            overrides.append(f"{scope} env PYTEST_ADDOPTS")
    assert not overrides, overrides

    sources = {
        "contract collect-count floor": [
            step["run"] for step in _gate_pytest_steps() if step.get("if") == SKIP_IF
        ],
        "contract shards": [
            step["run"] for step in _fast_suite_test_steps(fast) if step.get("if") == SKIP_IF
        ],
        "measurement": [
            block for block in run_blocks(load(WORKFLOW_DIR / "regen-durations.yml")["jobs"]["readers"])
            if "pytest tests/contracts" in block
        ],
        "local contract gate": [LOCAL_SH.read_text(encoding="utf-8")],
    }
    for gate, scripts in sources.items():
        assert len(scripts) == 1, (gate, scripts)
        calls = [
            line.split("pytest ", 1)[1]
            for line in scripts[0].replace("\\\n", "").splitlines()
            if "pytest " in line and "tests/contracts" in line
            and not line.lstrip().startswith("#")
        ]
        assert len(calls) == 1, (gate, calls)
        args = shlex.split(calls[0])
        assert args.count("-m") == 1, (gate, args)
        marker = args[args.index("-m") + 1]
        assert marker.split() == default_filter, (gate, marker, " ".join(default_filter))


def test_the_contract_tests_run_when_the_diff_is_code() -> None:
    """On the code branch the twenty shards collect the whole tree, contracts included.
    The uploaded test list and the real run cannot drift apart."""
    fast = load(PR_TESTS)["jobs"]["fast-suite"]
    step = _physics_suite_step(fast)
    assert step["env"]["PYTHONPATH"] == "${{ github.workspace }}/scripts/ci"
    suite = step["run"]
    assert "--splits" in suite, "the fast-suite job no longer runs a sharded pytest"
    lines = [line.strip() for line in suite.splitlines() if line.strip()]
    sets = [line for line in lines if line.startswith("set -- ")]
    assert len(sets) == 1 and "--splits 20 --group ${{ matrix.group }}" in sets[0], sets
    assert "-p rfx_gate_memory" in sets[0], sets
    calls = [line for line in lines if re.match(r"(?:python -m )?pytest\s", line)]
    assert len(calls) == 2, calls
    assert re.fullmatch(r'pytest --collect-only -q "\$@" > "\$RUNNER_TEMP/[\w.-]+"(?: \|\| .*)?', calls[0]), calls
    assert calls[1] == 'pytest -q -ra "$@"', calls
    assert "tests/contracts" not in suite, (
        "the sharded suite now names tests/contracts explicitly -- check it is "
        f"not being ignored: {suite}"
    )
    assert "--ignore" not in suite, (
        "the sharded suite must collect the whole test tree"
    )


def test_the_setup_steps_the_skip_path_needs_are_not_themselves_skipped() -> None:
    """Running the contracts on the false branch needs a Python and the package."""
    steps = load(PR_TESTS)["jobs"]["guards-and-preflight"]["steps"]
    shared = [step for step in steps if _is_shared_setup(step)]
    assert len(shared) == 2, [s.get("name") for s in shared]
    for step in shared:
        assert not str(step.get("if", "")).strip(), (
            f"{step.get('name')!r} is gated, so the not-code branch cannot run "
            "the contract tests"
        )


def test_the_workflow_asks_for_changes_to_be_a_required_check() -> None:
    """`needs: changes` is a hole unless `changes` is required.

    A `changes` job that dies of a runner fault leaves both heavy jobs SKIPPED by
    dependency, and a skipped job does not fail a required context -- so a merge
    would go through having run no tests. The `main` ruleset has required
    `changes` since 2026-09-19, and the job is a checkout and a stdlib script, so
    keeping it costs nothing. This pins the reason in the workflow, so a later
    edit cannot quietly drop it; the runbook's copy is the next test.
    """
    text = PR_TESTS.read_text(encoding="utf-8")
    assert "`changes` MUST BE A REQUIRED CHECK" in text


@pytest.mark.docs_consistency
def test_the_runbook_says_changes_must_be_a_required_check() -> None:
    runbook = RUNBOOK.read_text(encoding="utf-8")
    assert "`changes` must be a required check too" in runbook


DATA_BUDGET_CALL = 'python scripts/ci/check_data_budget.py --base "$BASE_SHA" --head "$HEAD_SHA"'


def _data_budget_steps(job: str) -> list[dict]:
    steps = load(PR_TESTS)["jobs"][job]["steps"]
    return [s for s in steps if "scripts/ci/check_data_budget.py" in str(s.get("run", ""))]


def test_the_data_budget_runs_once_on_both_branches() -> None:
    """In `guards-and-preflight`, on both verdicts except the merge queue.

    A PR that adds records under docs/ or scripts/ is a not-code diff, so a
    step gated on the code branch would never see the case it exists for. It
    lives in an existing required job because a new check context binds only
    once it is added to the ruleset.
    """
    steps = _data_budget_steps("guards-and-preflight")
    assert len(steps) == 1, [s.get("name") for s in steps]
    assert steps[0]["if"] == "github.event_name != 'merge_group'"
    explainers = [s for s in load(PR_TESTS)["jobs"]["guards-and-preflight"]["steps"]
                  if s.get("name") == "Data budget already passed on the PR"]
    assert len(explainers) == 1
    assert explainers[0]["if"] == "github.event_name == 'merge_group'"
    assert explainers[0]["run"] == "echo 'PR-level gate, passed on the PR'"
    assert not _data_budget_steps("fast-suite")


def test_the_data_budget_reads_both_shas_through_env_and_labels_live() -> None:
    """The shas through `env:`; the labels from the API, not the payload.

    This workflow does not re-run on `labeled`, so a label counts only by
    re-running the failed job, and a re-run replays the original payload. A
    label applied after the push is visible only to a live read.
    """
    step = _data_budget_steps("guards-and-preflight")[0]
    env = step.get("env") or {}
    assert env.get("BASE_SHA") == "${{ github.event.pull_request.base.sha }}"
    assert env.get("HEAD_SHA") == "${{ github.event.pull_request.head.sha }}"
    assert "GH_TOKEN" in env and "PR_NUMBER" in env
    run = str(step.get("run", ""))
    assert '--base "$BASE_SHA" --head "$HEAD_SHA"' in run
    assert "gh pr view" in run and "PR_LABELS_JSON" in run
    assert "labels.*.name" not in str(step), "labels taken from the event payload"


def test_the_data_budget_reports_and_its_job_still_gates() -> None:
    """A red data budget shows red on its step and leaves the required job to the tests (2026-12-10).

    The step alone carries `continue-on-error`; on the job it would turn every
    red guard test green. `|| true` after the python call would hide the red
    step itself, and a `|| echo '["data-budget-exception"]'` fallback on the
    label read grants the exception whenever the API call fails. The python
    call is the step's last command, so its exit status is the step's.
    A job-level conditional that skips the job reports Success to a required context.
    """
    job = load(PR_TESTS)["jobs"]["guards-and-preflight"]
    step = _data_budget_steps("guards-and-preflight")[0]
    assert "continue-on-error" not in job, job.get("continue-on-error")
    assert step.get("continue-on-error") is True, step.get("continue-on-error")
    assert "if" not in job, job.get("if")
    run = str(step.get("run", ""))
    assert "||" not in run, run
    assert "set +e" not in run, run
    assert "data-budget-exception" not in run, run
    lines = [line.strip() for line in run.splitlines() if line.strip()]
    assert lines[-1] == DATA_BUDGET_CALL, lines[-1]


def test_guards_and_preflight_can_diff_and_read_labels() -> None:
    """Full history for the merge base; `pull-requests: read` for the labels."""
    job = load(PR_TESTS)["jobs"]["guards-and-preflight"]
    checkout = job["steps"][0]
    assert (checkout.get("with") or {}).get("fetch-depth") == 0, checkout
    assert (job.get("permissions") or {}).get("pull-requests") == "read", job.get("permissions")
    assert (job.get("permissions") or {}).get("contents") == "read", job.get("permissions")


def test_only_pull_requests_and_merge_groups_trigger_the_lane() -> None:
    triggers = load(PR_TESTS).get("on", load(PR_TESTS).get(True))
    assert set(triggers) == {"pull_request", "merge_group"}
    assert triggers["merge_group"] == {"types": ["checks_requested"]}


@pytest.mark.parametrize(
    "script",
    ["lint.sh", "docs_hygiene.sh", "local.sh", "classify_changes.sh", "changed_paths.py",
     "resolve_baselines.py"],
)
def test_the_ci_scripts_exist_and_are_executable(script: str) -> None:
    path = REPO / "scripts" / "ci" / script
    assert path.is_file(), f"missing {path}"
    assert os.access(path, os.X_OK), f"{path} is not executable (chmod +x)"


@pytest.mark.parametrize(
    ("missing", "label"),
    [("docs/agent", "docs/agent/"), ("examples", "rfx/ and examples/")],
)
def test_docs_hygiene_rejects_incomplete_scan(tmp_path, missing, label):
    script = Path("scripts/ci/docs_hygiene.sh")
    (tmp_path / script.parent).mkdir(parents=True)
    shutil.copy(REPO / script, tmp_path / script)
    for folder in ("docs/agent", "rfx", "examples"):
        if folder != missing:
            (tmp_path / folder).mkdir(parents=True)

    result = subprocess.run(
        ["bash", str(script)], cwd=tmp_path, capture_output=True, text=True,
    )
    assert result.returncode != 0
    assert missing in result.stderr
    assert f"{label} clean" not in result.stdout


def test_the_lint_workflow_calls_the_scripts_rather_than_inlining_them() -> None:
    blocks = run_blocks(load(LINT))
    assert any("scripts/ci/lint.sh" in b for b in blocks), blocks
    assert any("scripts/ci/docs_hygiene.sh" in b for b in blocks), blocks
    joined = "\n".join(blocks)
    assert "ruff check" not in joined, "the ruff line is inline again"
    assert "grep -rn" not in joined, "the hygiene grep is inline again"


def test_the_lint_workflow_still_declares_both_jobs() -> None:
    jobs = load(LINT)["jobs"]
    assert "ruff" in jobs and "agent-docs-hygiene" in jobs, list(jobs)


_RUNBOOK_SENTENCE = "`scripts/ci/local.sh` runs, in order:"


def _local_sh_steps() -> list[str]:
    match = re.search(r"^STEP_NAMES=\(([^)]*)\)", LOCAL_SH.read_text(encoding="utf-8"), re.M)
    assert match, "scripts/ci/local.sh no longer declares STEP_NAMES=(...)"
    return match.group(1).split()


def _runbook_steps() -> list[str]:
    for line in RUNBOOK.read_text(encoding="utf-8").splitlines():
        if line.startswith(_RUNBOOK_SENTENCE):
            tail = line[len(_RUNBOOK_SENTENCE):].strip().rstrip(".")
            return [part.strip() for part in tail.split(",") if part.strip()]
    raise AssertionError(
        f"the runbook has no line starting {_RUNBOOK_SENTENCE!r} — authors are "
        "told to run a list that no longer exists"
    )


@pytest.mark.docs_consistency
def test_local_sh_preserves_the_runbook_baseline_before_selected_tests() -> None:
    assert _local_sh_steps() == [*_runbook_steps(), "selected-tests"]


def test_local_sh_runs_the_real_entry_points() -> None:
    """Not a re-implementation: the same files CI calls."""
    text = LOCAL_SH.read_text(encoding="utf-8")
    for entry_point in (
        "scripts/ci/lint.sh",
        "scripts/ci/docs_hygiene.sh",
        "scripts/ci/check_known_limitations.py",
        "scripts/ci/check_changelog_fragment.py",
        "scripts/ci/check_data_budget.py",
        "scripts/ci/check_pr_body.py --file",
        "scripts/check_api_reference.py",
        "pytest tests/contracts",
        "scripts/ci/select_gate_tests.py",
    ):
        assert entry_point in text, f"scripts/ci/local.sh no longer runs {entry_point}"


def test_local_sh_runs_the_changelog_gate_ci_runs_not_a_lookalike() -> None:
    """`assemble.py --check` answers a different question.

    It validates fragment names and headings. It never notices a MISSING fragment
    on a change under `rfx/`, nor a `CHANGELOG.md` edit without the `release`
    label -- and those two are the whole of what `changelog-fragment.yml`
    enforces. Running only the lookalike locally is how a red CI check surprises
    someone who ran the local gate first.
    """
    local = LOCAL_SH.read_text(encoding="utf-8")
    workflow_scripts = "\n".join(run_blocks(load(WORKFLOW_DIR / "changelog-fragment.yml")))
    assert "scripts/ci/check_changelog_fragment.py" in workflow_scripts
    assert "scripts/ci/check_changelog_fragment.py" in local, (
        "local.sh does not run the script the changelog-fragment workflow runs"
    )
    assert "--base" in local and "--head" in local


def test_local_changelog_checks_use_pre_landing_context() -> None:
    local = LOCAL_SH.read_text(encoding="utf-8")
    export = re.search(r"^export RFX_CHANGELOG_CONTEXT=pre-landing$", local, re.MULTILINE)
    assert export is not None
    assert export.start() < local.index("begin 0\n")
    assert re.search(
        r'^"\$PYTHON" scripts/changelog/assemble\.py --check --allow-topic \|\| fail$',
        local, re.MULTILINE,
    )


def test_every_local_step_can_pick_its_interpreter() -> None:
    """One `PYTHON=` covers the whole run, ruff included.

    `scripts/ci/lint.sh` called a bare `ruff`, which usually lives only in the
    project venv -- so `local.sh` failed at step 1 for anyone who had not
    activated it, which is exactly the "you cannot run what CI runs" problem
    these scripts exist to remove.
    """
    lint = (REPO / "scripts" / "ci" / "lint.sh").read_text(encoding="utf-8")
    ruff_lines = [
        line for line in lint.splitlines()
        if "ruff check" in line and not line.lstrip().startswith("#")
    ]
    assert len(ruff_lines) == 1, ruff_lines
    assert '"$PYTHON" -m ruff check' in ruff_lines[0], (
        f"lint.sh depends on a bare `ruff` on PATH: {ruff_lines[0].strip()!r}"
    )
    assert 'PYTHON="${PYTHON:-python3}"' in lint

    local = LOCAL_SH.read_text(encoding="utf-8")
    assert 'export PYTHON="${PYTHON:-python3}"' in local, (
        "local.sh does not export PYTHON, so the scripts it calls ignore it"
    )


@pytest.mark.docs_consistency
def test_the_runbook_tells_authors_to_run_it_before_every_push() -> None:
    text = RUNBOOK.read_text(encoding="utf-8")
    assert "run `scripts/ci/local.sh` before every push" in text


@pytest.mark.parametrize(
    ("paths", "expected"),
    [
        ([], False),
        (["docs/agent/agent-runbook.mdx", "docs/guides/support_matrix.md"], False),
        (["scripts/dev/prune_worktrees.py", "scripts/ci/check_pr_body.py"], False),
        ([".github/workflows/lint.yml", ".github/pull_request_template.md"], False),
        (["changelog.d/1112.ci.md", "README.md", "CHANGELOG.md"], False),
        (["rfx/core/yee.py"], True),
        (["docs/guides/known_limitations.md", "tests/contracts/test_x.py"], True),
        (["validation/crossval/manifest.json"], True),
        (["examples/waveguide/msl.py"], True),
        (["pyproject.toml"], True),
        (["setup.cfg"], True),
        ([".test_durations"], True),
        ([".test_durations_weekly"], True),
        (["conftest.py"], True),
        ([".github/workflows/pr-tests.yml"], True),
        (["scripts/ci/merge_test_durations.py"], True),
        (["scripts/ci/changed_paths.py"], True),
        (["scripts/ci/classify_changes.sh"], True),
    ],
    ids=[
        "empty", "docs-only", "scripts-only", "other-workflows", "changelog-and-readme",
        "one-rfx-file", "docs-plus-one-test", "validation", "examples", "pyproject",
        "setup-cfg", "durations", "weekly-durations", "root-conftest", "the-lane-itself", "duration-loader", "the-classifier",
        "the-classifier-shell",
    ],
)
def test_code_changed(paths: list[str], expected: bool) -> None:
    assert changed_paths.code_changed(paths) is expected


def test_a_directory_that_merely_starts_with_a_code_prefix_is_not_code() -> None:
    """`rfx/` is a prefix of `rfx-notes/` only if you forget the slash."""
    assert changed_paths.code_changed(["rfx-notes/scratch.md"]) is False
    assert changed_paths.code_changed(["testsuite-design.md"]) is False
    assert changed_paths.code_changed(["docs/setup.md"]) is False


def test_paths_are_normalised_before_they_are_classified() -> None:
    assert changed_paths.code_changed(["./rfx/core/yee.py"]) is True
    assert changed_paths.code_changed(["  rfx/core/yee.py  "]) is True
    assert changed_paths.code_changed([""]) is False


def test_a_nested_conftest_or_durations_file_counts() -> None:
    BASENAME_CONFTEST_PATH = "gallery-deploy/conftest.py"
    assert not any(BASENAME_CONFTEST_PATH.startswith(directory) for directory in changed_paths.CODE_DIRECTORIES), 'The basename witness must be outside the code directories.'
    assert changed_paths.code_changed([BASENAME_CONFTEST_PATH]) is True
    assert changed_paths.code_changed([".contract_readers.json"]) is True
    assert changed_paths.code_changed(["gallery-deploy/.test_durations"]) is True
    assert changed_paths.code_changed(["gallery-deploy/.test_durations_weekly"]) is True


def test_matching_paths_names_what_forced_the_verdict() -> None:
    paths = ["docs/a.md", "rfx/core/yee.py", "scripts/x.py"]
    assert changed_paths.matching_paths(paths) == ["rfx/core/yee.py"]


def test_the_classifier_cli_prints_true_or_false() -> None:
    def verdict(*args: str) -> str:
        result = subprocess.run(
            [sys.executable, str(REPO / "scripts" / "ci" / "changed_paths.py"), *args],
            capture_output=True, text=True, timeout=60, check=True,
        )
        return result.stdout.strip()

    assert verdict("docs/agent/agent-runbook.mdx") == "false"
    assert verdict("rfx/core/yee.py") == "true"
    assert verdict() == "false"


def _classify(env: dict[str, str], tmp_path: Path) -> tuple[str, str]:
    output = tmp_path / "github_output"
    output.touch()
    result = subprocess.run(
        ["bash", str(CLASSIFY_SH)],
        cwd=REPO,
        env={
            "PATH": os.environ.get("PATH", ""),
            "HOME": os.environ.get("HOME", "/tmp"),
            "GITHUB_OUTPUT": str(output),
            "TMPDIR": str(tmp_path),
            **env,
        },
        capture_output=True, text=True, timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return output.read_text(encoding="utf-8").strip(), result.stdout


def test_a_push_to_main_is_never_skipped(tmp_path: Path) -> None:
    """Legacy push inputs still fail open; pr-tests no longer subscribes to push."""
    written, log = _classify({"EVENT_NAME": "push"}, tmp_path)
    assert written == "code_changed=true", log


def test_a_diff_that_cannot_be_computed_runs_everything(tmp_path: Path) -> None:
    written, log = _classify(
        {"EVENT_NAME": "pull_request", "BASE_SHA": "not-a-sha", "HEAD_SHA": "HEAD"},
        tmp_path,
    )
    assert written == "code_changed=true", log


def test_a_missing_base_sha_runs_everything(tmp_path: Path) -> None:
    written, log = _classify({"EVENT_NAME": "pull_request"}, tmp_path)
    assert written == "code_changed=true", log


def _git(repo: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", *args],
        cwd=repo,
        capture_output=True, text=True, timeout=60,
        env={
            "PATH": os.environ.get("PATH", ""),
            "HOME": str(repo),
            "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.invalid",
            "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@example.invalid",
            "GIT_CONFIG_GLOBAL": str(repo / "gitconfig"),
            "GIT_CONFIG_SYSTEM": "/dev/null",
        },
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return result.stdout.strip()


def _repo_with_a_rename(tmp_path: Path) -> tuple[Path, str, str]:
    """A repo where `rfx/mod.py` was renamed to `docs/mod.py`, nothing else."""
    repo = tmp_path / "repo"
    (repo / "rfx").mkdir(parents=True)
    (repo / "docs").mkdir()
    (repo / "rfx" / "mod.py").write_text("x = 1\n" * 40, encoding="utf-8")
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "base")
    base = _git(repo, "rev-parse", "HEAD")
    _git(repo, "mv", "rfx/mod.py", "docs/mod.py")
    _git(repo, "commit", "-qm", "move it out of the package")
    return repo, base, _git(repo, "rev-parse", "HEAD")


def test_a_rename_out_of_the_package_is_seen_as_a_code_change(tmp_path: Path) -> None:
    """`git mv rfx/mod.py docs/mod.py` deletes a module the suite imports.

    `git diff --name-only` reports a rename as its DESTINATION only, so without
    `--no-renames` this diff reads as `docs/mod.py` alone -- a docs-only change
    -- and the suite that just lost a module would not run. Git only calls it a
    rename when similarity detection fires, which is why the fixture moves a file
    big enough to be detected.
    """
    repo, base, head = _repo_with_a_rename(tmp_path)

    naive = _git(repo, "diff", "--name-only", f"{base}...{head}").split()
    assert naive == ["docs/mod.py"], naive
    assert changed_paths.code_changed(naive) is False

    both = _git(repo, "diff", "--name-only", "--no-renames", f"{base}...{head}").split()
    assert sorted(both) == ["docs/mod.py", "rfx/mod.py"], both
    assert changed_paths.code_changed(both) is True

    output = tmp_path / "github_output"
    output.touch()
    result = subprocess.run(
        ["bash", str(CLASSIFY_SH)],
        cwd=repo,
        env={
            "PATH": os.environ.get("PATH", ""),
            "HOME": str(repo),
            "GITHUB_OUTPUT": str(output),
            "EVENT_NAME": "pull_request",
            "BASE_SHA": base,
            "HEAD_SHA": head,
        },
        capture_output=True, text=True, timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert output.read_text(encoding="utf-8").strip() == "code_changed=true", result.stdout


def test_the_classifier_shell_asks_git_for_both_rename_endpoints() -> None:
    """Pinned in the file too: each flag is one word and easy to drop."""
    text = CLASSIFY_SH.read_text(encoding="utf-8")
    invocation = re.compile(r"(?:^\s*|!\s*)git diff\b")
    diffs = [
        line for line in text.splitlines()
        if invocation.search(line) and not line.lstrip().startswith("#")
    ]
    assert len(diffs) == 2, f"expected the push diff and the PR diff, got {diffs}"
    for line in diffs:
        assert "--no-renames" in line, f"rename endpoints would be lost: {line.strip()}"
        assert " -z " in line, f"a quoted path would be misread: {line.strip()}"
    assert "--stdin --null" in text, "the classifier is not told the paths are NUL-separated"


def test_a_path_containing_a_quote_survives_the_pipe(tmp_path: Path) -> None:
    """`git diff --name-only` C-quotes an awkward name; `-z` does not.

    A file at `rfx/od"d.py` comes back from a plain `--name-only` as the literal
    seven-plus characters `"rfx/od\\"d.py"`, quotes included. That does not start
    with `rfx/`, so the module that changed reads as not-code and the suite does
    not run. With `-z` the name arrives verbatim.
    """
    repo = tmp_path / "quoted"
    (repo / "rfx").mkdir(parents=True)
    _git(repo, "init", "-q", "-b", "main")
    (repo / "rfx" / "ok.py").write_text("x = 1\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "base")
    base = _git(repo, "rev-parse", "HEAD")

    awkward = 'rfx/od"d.py'
    (repo / awkward).write_text("y = 2\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "add an awkward name")
    head = _git(repo, "rev-parse", "HEAD")

    quoted = _git(repo, "diff", "--name-only", f"{base}...{head}").split("\n")
    assert quoted == ['"rfx/od\\"d.py"'], quoted
    assert changed_paths.code_changed(quoted) is False

    raw = subprocess.run(
        ["git", "diff", "-z", "--name-only", "--no-renames", f"{base}...{head}"],
        cwd=repo, capture_output=True, timeout=60, check=True,
        env={"PATH": os.environ.get("PATH", ""), "HOME": str(repo),
             "GIT_CONFIG_GLOBAL": str(repo / "gitconfig"),
             "GIT_CONFIG_SYSTEM": "/dev/null"},
    ).stdout.decode("utf-8")
    assert [f for f in raw.split("\0") if f] == [awkward]
    assert changed_paths.code_changed([f for f in raw.split("\0") if f]) is True

    output = tmp_path / "github_output"
    output.touch()
    result = subprocess.run(
        ["bash", str(CLASSIFY_SH)],
        cwd=repo,
        env={
            "PATH": os.environ.get("PATH", ""), "HOME": str(repo),
            "GITHUB_OUTPUT": str(output), "EVENT_NAME": "pull_request",
            "BASE_SHA": base, "HEAD_SHA": head,
        },
        capture_output=True, text=True, timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert output.read_text(encoding="utf-8").strip() == "code_changed=true", result.stdout


def test_the_classifier_cli_reads_nul_separated_paths() -> None:
    script = REPO / "scripts" / "ci" / "changed_paths.py"

    def verdict(blob: str) -> str:
        return subprocess.run(
            [sys.executable, str(script), "--stdin", "--null"],
            input=blob, capture_output=True, text=True, timeout=60, check=True,
        ).stdout.strip()

    assert verdict("docs/a.md\0docs/b.md\0") == "false"
    assert verdict('rfx/od"d.py\0') == "true"
    assert verdict("docs/two\nlines.md\0rfx/mod.py\0") == "true"
    assert verdict("docs/two\nlines.md\0") == "false"


@pytest.mark.parametrize(
    "path",
    ["requirements.txt", "requirements-dev.txt", "MANIFEST.in", "pytest.ini", "tox.ini",
     "setup.py", "setup.cfg"],
)
def test_build_configuration_is_code_even_before_it_exists(path: str) -> None:
    """None of these are in the tree today; only `pyproject.toml` is.

    They are classified in advance because the failure is silent: someone adds a
    `requirements.txt`, the dependency set moves out from under the shards, and
    nothing says so. Listing them costs a line each.
    """
    assert changed_paths.code_changed([path]) is True


def test_a_requirements_file_that_is_not_the_build_is_not_code() -> None:
    """Root-scoped on purpose: the docs build has its own."""
    assert changed_paths.code_changed(["docs/requirements.txt"]) is False


@pytest.mark.parametrize("filename,contexts", [
    ("lint.yml", {"ruff"}),
    ("pr-tests.yml", {"changes", "guards-and-preflight", "fast-suite (${{ matrix.group }})"}),
    ("pr-body.yml", {"pr-body-contract"}),
    ("changelog-fragment.yml", {"changelog-fragment"}),
    ("docs-consistency.yml", {"docs-consistency"}),
    ("public-docs-source.yml", {"public-docs-source", "api-reference"}),
])
def test_required_and_companion_workflows_run_on_merge_group(filename, contexts):
    workflow = load(WORKFLOW_DIR / filename)
    triggers = workflow.get("on", workflow.get(True))
    assert triggers["merge_group"] == {"types": ["checks_requested"]}
    assert "pull_request" in triggers
    jobs = workflow["jobs"]
    assert contexts <= {job.get("name", key) for key, job in jobs.items()}
    assert all("if" not in job for job in jobs.values())
    group = "${{ github.workflow }}-${{ github.event.pull_request.number || github.ref }}"
    if filename in {"pr-body.yml", "changelog-fragment.yml"}:
        actions = "github.event.action == 'labeled' || github.event.action == 'unlabeled'"
        if filename == "pr-body.yml":
            actions += " || github.event.action == 'edited'"
        group += "${{ (" + actions + ") && format('-{0}', github.run_id) || '' }}"
    assert workflow["concurrency"] == {
        "group": group,
        "cancel-in-progress": "${{ github.event_name == 'pull_request' }}",
    }


def test_classifier_receives_merge_group_shas():
    steps = load(PR_TESTS)["jobs"]["changes"]["steps"]
    classify = next(s for s in steps if s.get("id") == "classify")
    assert "if" not in classify
    for side in ("base", "head"):
        assert classify["env"][f"{side.upper()}_SHA"] == (
            "${{ github.event.pull_request." + side + ".sha || "
            "github.event.merge_group." + side + "_sha }}"
        )


@pytest.mark.parametrize("base,head", [("HEAD", "HEAD"), ("not-a-sha", "HEAD"), ("", "")])
def test_merge_group_runs_everything_even_for_empty_or_unknown_diff(tmp_path, base, head):
    written, log = _classify(
        {"EVENT_NAME": "merge_group", "BASE_SHA": base, "HEAD_SHA": head}, tmp_path,
    )
    assert written == "code_changed=true", log
    assert "merge group always runs the full lane" in log


@pytest.mark.parametrize("workflow,jobs", [
    (PR_TESTS, ("guards-and-preflight", "fast-suite")),
    (WORKFLOW_DIR / "validation.yml", ("slow-tests", "three-device", "latest-jax")),
    (WORKFLOW_DIR / "regen-durations.yml", ("fast", "slow", "readers")),
])
def test_test_jobs_raise_the_mapping_limit_before_pytest(workflow, jobs) -> None:
    """A pytest process must not start under the default 65,530 mappings.

    JAX keeps each compiled program mapped until its test module ends; on
    2026-10-07 a compile-heavy module took one process to 65,521 mappings and it
    died inside the compiler. The step has to come before the first pytest call.
    """
    for job in jobs:
        steps = load(workflow)["jobs"][job]["steps"]
        runs = [str(step.get("run", "")) for step in steps]
        raise_at = next((i for i, run in enumerate(runs)
                         if "sysctl -w vm.max_map_count=" in run), None)
        first_pytest = next(i for i, run in enumerate(runs) if "pytest" in run)
        assert raise_at is not None and raise_at < first_pytest, job
        value = int(runs[raise_at].split("vm.max_map_count=")[1].split()[0])
        assert value >= 262144, value


def test_classifier_head_ref_and_test_only_outputs_are_wired():
    changes = load(PR_TESTS)["jobs"]["changes"]
    classify = next(step for step in changes["steps"] if step.get("id") == "classify")
    assert classify["env"]["GITHUB_HEAD_REF"] == "${{ github.head_ref }}"
    for name in ("test_only", "selected_tests", "notcode_contracts"):
        assert changes["outputs"][name] == "${{ steps.classify.outputs." + name + " }}"
