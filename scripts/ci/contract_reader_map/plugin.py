"""Set RFX_READER_DIR and load this plugin explicitly to measure contract files."""

import ast
import os
import sys
from contextlib import contextmanager
from functools import lru_cache
from importlib.util import resolve_name
from pathlib import Path
from types import ModuleType
from uuid import uuid4

import pytest

from .reader_audit import Recorder


def pytest_configure(config):
    if os.environ.get("RFX_READER_DIR"):
        config.pluginmanager.register(ContractReads(config.rootpath))


@lru_cache(maxsize=None)
def import_names(path, package):
    try:
        tree = ast.parse(path.read_bytes())
    except (OSError, SyntaxError, ValueError):
        return set()
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            try:
                base = resolve_name("." * node.level + (node.module or ""), package)
            except ImportError:
                continue
            names.add(base)
            names.update(f"{base}.{alias.name}" for alias in node.names)
    return names


class ContractReads:
    def __init__(self, root):
        self.root = root
        self.fixtures = {}
        self.users = {}
        self.tags = {}
        self.modules = {}
        self.env = pytest.MonkeyPatch()
        output = Path(os.environ["RFX_READER_DIR"]).resolve()
        output.mkdir(parents=True, exist_ok=True)
        self.env.setenv("RFX_READER_DIR", str(output))
        self.env.setenv("RFX_READER_ROOT", str(root))
        self.env.setenv("PYTHONPATH", str(Path(__file__).resolve().parent), prepend=os.pathsep)
        self.recorder = Recorder(root, output)
        sys.addaudithook(self.recorder.hook)

    @contextmanager
    def recording(self, node):
        if not node.path.is_relative_to(self.root / "tests/contracts") or node.path.suffix != ".py":
            yield
            return
        name = node.path.relative_to(self.root).as_posix()
        previous = self.recorder.current
        with pytest.MonkeyPatch.context() as env:
            env.setenv("RFX_READER_TEST", name)
            self.recorder.reads.setdefault(name, set())
            self.recorder.current = name
            try:
                yield
            finally:
                self.recorder.current = previous

    def imports(self, module, conftests=()):
        pending = [module, *conftests]
        seen = set()
        while pending:
            current = pending.pop()
            if id(current) in seen:
                continue
            seen.add(id(current))
            path = self.recorder.add(vars(current).get("__file__"))
            if not path:
                continue
            if path.endswith(".py"):
                for name in import_names(self.root / path, current.__package__):
                    if isinstance(sys.modules.get(name), ModuleType):
                        pending.append(sys.modules[name])
            for value in tuple(vars(current).values()):
                if isinstance(value, ModuleType):
                    pending.append(value)
                else:
                    name = getattr(value, "__module__", None)
                    if isinstance(name, str) and isinstance(sys.modules.get(name), ModuleType):
                        pending.append(sys.modules[name])

    @pytest.hookimpl(wrapper=True, tryfirst=True)
    def pytest_make_collect_report(self, collector):
        with self.recording(collector):
            report = yield
            if self.recorder.current and isinstance(collector, pytest.Module) and report.passed:
                self.modules[self.recorder.current] = collector.obj
                self.imports(collector.obj)
            return report

    @pytest.hookimpl(wrapper=True, tryfirst=True)
    def pytest_fixture_setup(self, fixturedef, request):
        if not self.recorder.current or fixturedef.scope == "function":
            return (yield)
        previous = self.recorder.fixture_reads
        self.recorder.fixture_reads = self.fixtures.setdefault(fixturedef.argname, set())
        tag = self.tags.setdefault(fixturedef.argname, f"fixture:{uuid4().hex}")
        try:
            with pytest.MonkeyPatch.context() as env:
                env.setenv("RFX_READER_TEST", tag)
                return (yield)
        finally:
            self.recorder.fixture_reads = previous

    @pytest.hookimpl(wrapper=True, tryfirst=True)
    def pytest_runtest_protocol(self, item, nextitem):
        with self.recording(item):
            result = yield
            if self.recorder.current:
                self.users.setdefault(self.recorder.current, set()).update(item.fixturenames)
            return result

    def pytest_sessionfinish(self, session):
        conftests = {
            Path(plugin.__file__).resolve().parent: plugin
            for plugin in session.config.pluginmanager.get_plugins()
            if isinstance(plugin, ModuleType) and (vars(plugin).get("__file__") or "").endswith("conftest.py")
        }
        for name, module in self.modules.items():
            self.recorder.current = name
            self.imports(module, (conftests[p] for p in (self.root / name).parents if p in conftests))
        self.recorder.current = None
        for fixture, tag in self.tags.items():
            self.recorder.reads["users:" + tag] = {
                name for name, fixtures in self.users.items() if fixture in fixtures
            }
        for name, fixtures in self.users.items():
            for fixture in fixtures:
                self.recorder.reads[name].update(self.fixtures.get(fixture, ()))
        self.recorder.dump()

    def pytest_unconfigure(self):
        self.env.undo()
