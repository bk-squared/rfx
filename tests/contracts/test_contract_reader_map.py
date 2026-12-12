"""Measure a temporary repository with the same plugin and merger as CI."""

import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]


def test_measure_and_merge_contract_reads(tmp_path):
    sources = {
        "docs/page.md": "page",
        "docs/fixture.md": "fixture",
        "docs/body.md": "body",
        "docs/output.md": "",
        "docs/child.md": "child",
        "docs/sub/page.md": "nested",
        "scripts/run.py": 'open("docs/child.md").read()',
        "scripts/helper.py": "VALUE = 1",
        "rfx/__init__.py": "",
        "rfx/module.py": "",
        "tests/contracts/test_open.py": """
import pytest
page = open("docs/page.md").read()

@pytest.fixture
def content():
    return open("docs/fixture.md").read()

def test_open(content):
    assert content == "fixture" and page == "page"
    assert open("docs/body.md").read() == "body"
    open("docs/output.md", "w").close()
    open("rfx/module.py").read()
    open("untracked").read()
""",
        "tests/contracts/test_list.py": """
import os
def test_list():
    assert "run.py" in os.listdir("scripts")
""",
        "tests/contracts/test_glob.py": """
from pathlib import Path
def test_glob():
    assert list(Path(".").glob("docs/*/*.md"))
""",
        "tests/contracts/test_child.py": """
import subprocess, sys
def test_child():
    result = subprocess.run([sys.executable, "scripts/run.py"], capture_output=True, check=True)
    assert result.stderr == b""
""",
        "tests/contracts/test_cached.py": """
import sys
def test_cached():
    sys.path.insert(0, "scripts")
    import helper
    assert helper.VALUE == 1
""",
        "tests/contracts/test_import.py": """
import sys
from pathlib import Path
def test_import():
    sys.path_importer_cache.pop(str(Path.cwd()), None)
    import rfx.module
""",
    }
    for name, source in sources.items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source)
    env = {**os.environ, "PYTHONPATH": str(ROOT), "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
           "RFX_READER_DIR": str(tmp_path / "raw")}
    env.pop("RFX_READER_TEST", None)

    def run(*args):
        result = subprocess.run(args, cwd=tmp_path, env=env, text=True, capture_output=True)
        assert result.returncode == 0, result.stdout + result.stderr
        return result.stdout.strip()

    run("git", "init", "-q")
    run("git", "add", ".")
    run("git", "-c", "user.name=test", "-c", "user.email=test@example.invalid",
        "-c", "commit.gpgsign=false", "commit", "-qm", "fixture")
    (tmp_path / "untracked").touch()
    run(sys.executable, "-m", "compileall", "-q", "scripts/helper.py")
    (tmp_path / "scripts/helper.py").chmod(0o000)
    run(sys.executable, "-m", "pytest", "-p", "scripts.ci.contract_reader_map.plugin",
        "-p", "no:cacheprovider", "-q", "tests/contracts")
    (tmp_path / "shards").mkdir()
    run(sys.executable, "-m", "scripts.ci.contract_reader_map", "raw",
        "--shard-output", "shards/reads-1.json")
    run(sys.executable, "-m", "scripts.ci.contract_reader_map", "shards")
    assert json.loads((tmp_path / ".contract_readers.json").read_text()) == {
        "version": 1,
        "rfx_commit": run("git", "rev-parse", "HEAD"),
        "files": {
            "tests/contracts/test_open.py": ["docs/body.md", "docs/fixture.md", "docs/page.md"],
            "tests/contracts/test_list.py": ["scripts/"],
            "tests/contracts/test_glob.py": ["docs/", "docs/sub/"],
            "tests/contracts/test_child.py": ["docs/child.md", "scripts/run.py"],
            "tests/contracts/test_cached.py": ["scripts/helper.py"],
            "tests/contracts/test_import.py": [],
        },
    }
