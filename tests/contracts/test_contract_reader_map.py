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
        "docs/g.txt": "shared child",
        "library/constants.py": "VALUE = 17",
        "library/local.py": "VALUE = 23",
        "tests/contracts/shared_mutations.py": "VALUE = 5",
        "docs/body.md": "body",
        "docs/output.md": "",
        "docs/child.md": "child",
        "docs/sub/page.md": "nested",
        "scripts/run.py": 'open("docs/child.md").read()',
        "scripts/helper.py": "VALUE = 1",
        "scripts/plugin.py": "",
        "scripts/runner.py": "",
        "library/source.py": "def scan(): return 42",
        "library/bridge.py": "from library import source\ndef run(): return source.scan()",
        "tests/contracts/conftest.py": """
import pytest, subprocess, sys
@pytest.fixture(scope="session")
def shared():
    subprocess.run([sys.executable, "-c", "open('docs/g.txt').read()"], check=True)
    return open("docs/fixture.md").read()
""",
        **{f"tests/contracts/test_shared_{n}.py": """
from library.bridge import run
from library.constants import VALUE
from shared_mutations import VALUE as mutation
def test_cached(shared):
    import library.local
    assert VALUE + library.local.VALUE + mutation == 45
    assert shared == "fixture" and run() == 42
""" for n in range(2)},
        "tests/contracts/test_paths.py": """
import subprocess
def test_paths():
    subprocess.run(["git", "ls-files", "--", "docs/drafts", "docs/scratchpad"], check=True)
""",
        "tests/contracts/test_tree.py": """
import subprocess
def test_tree():
    subprocess.run(["git", "ls-files", "-z"], check=True, capture_output=True)
""",
        "tests/contracts/test_env.py": """
import subprocess, sys
from pathlib import Path
def test_env(tmp_path):
    env = {"PYTHONPATH": str(Path("scripts").resolve())}
    subprocess.run([sys.executable, "-m", "runner", "-p", "plugin"], cwd=tmp_path, env=env, check=True)
""",
        "tests/contracts/test_isolated.py": """
import subprocess, sys
def test_script():
    subprocess.run([sys.executable, "-I", "-S", "scripts/run.py"], check=True)
""",
        "tests/contracts/test_walk.py": """
import os
def test_walk():
    assert list(os.fwalk("docs/sub"))
""",
        "tests/contracts/test_cwd.py": """
import subprocess
from pathlib import Path
def test_cwd():
    subprocess.run(Path("/usr/bin/true"), cwd="alias", check=True)
""",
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
    env.pop("PYTEST_ADDOPTS", None)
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
    (tmp_path / "alias").symlink_to("docs/sub")
    run(sys.executable, "-m", "compileall", "-q", "scripts/helper.py")
    (tmp_path / "scripts/helper.py").chmod(0o000)
    run(sys.executable, "-m", "pytest", "-p", "scripts.ci.contract_reader_map.plugin",
        "-p", "no:cacheprovider", "-q", "tests/contracts")
    (tmp_path / "shards").mkdir()
    run(sys.executable, "-m", "scripts.ci.contract_reader_map", "raw",
        "--shard-output", "shards/reads-1.json")
    run(sys.executable, "-m", "scripts.ci.contract_reader_map", "shards")
    data = json.loads((tmp_path / ".contract_readers.json").read_text())
    assert data["version"] == 3
    assert data["rfx_commit"] == run("git", "rev-parse", "HEAD")
    readers = data["files"]
    assert data["blobs"] == {name: run("git", "rev-parse", f"HEAD:{name}") for name in readers}
    for n in range(2):
        assert {"library/bridge.py", "library/source.py", "docs/fixture.md"} <= set(
            readers[f"tests/contracts/test_shared_{n}.py"]
        )
    shared = {f"tests/contracts/test_shared_{n}.py" for n in range(2)}
    assert all("docs/g.txt" in readers[name] for name in shared)
    assert "docs/g.txt" not in readers["tests/contracts/test_open.py"]
    assert all({"library/constants.py", "library/local.py"} <= set(readers[name]) for name in shared)
    assert {"docs/drafts/", "docs/scratchpad/"} <= set(readers["tests/contracts/test_paths.py"])
    assert "./" in readers["tests/contracts/test_tree.py"]
    assert "docs/sub/" in readers["tests/contracts/test_cwd.py"]
    assert "docs/sub/" in readers["tests/contracts/test_walk.py"]
    assert {"scripts/", "scripts/runner.py", "scripts/plugin.py"} <= set(readers["tests/contracts/test_env.py"])
    assert "scripts/" in readers["tests/contracts/test_isolated.py"]
    assert readers["tests/contracts/test_open.py"] == [
        "docs/body.md", "docs/fixture.md", "docs/page.md", "untracked",
    ]
    assert readers["tests/contracts/test_list.py"] == ["scripts/"]
    assert readers["tests/contracts/test_glob.py"] == ["docs/", "docs/sub/"]
    assert readers["tests/contracts/test_child.py"] == ["docs/child.md", "scripts/run.py"]
    assert readers["tests/contracts/test_cached.py"] == ["scripts/helper.py"]
    assert readers["tests/contracts/test_import.py"] == []
    sys.path.insert(0, str(ROOT / "scripts/ci"))
    try:
        from select_notcode_tests import select_contracts
    finally:
        sys.path.pop(0)
    selected = select_contracts(["docs/drafts/note.md"], tmp_path)
    assert {"tests/contracts/test_paths.py", "tests/contracts/test_tree.py"} <= set(selected)
    assert "tests/contracts/test_shared_1.py" not in selected
    for path in ("tests/contracts/conftest.py", "tests/contracts/shared_mutations.py",
                 "library/constants.py", "library/local.py", "docs/g.txt"):
        blob = run("git", "rev-parse", f"HEAD:{path}")
        assert all(data["dependencies"][name][path] == blob for name in shared)
    assert not any(path.startswith("rfx/") for deps in data["dependencies"].values() for path in deps)
    assert shared <= set(select_contracts(["docs/g.txt"], tmp_path))
    helper = tmp_path / "tests/contracts/shared_mutations.py"
    helper.write_text('VALUE = open("docs/new.md").read()')
    assert shared <= set(select_contracts(["docs/new.md"], tmp_path))
    helper.rename(helper.with_suffix(".old"))
    assert shared <= set(select_contracts(["docs/new.md"], tmp_path))
