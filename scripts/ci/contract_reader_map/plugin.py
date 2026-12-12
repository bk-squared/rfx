"""Set RFX_READER_DIR and load this plugin explicitly to measure contract files."""

import os
import sys
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType

import pytest

from .reader_audit import Recorder


def pytest_configure(config):
    if os.environ.get("RFX_READER_DIR"):
        config.pluginmanager.register(ContractReads(config.rootpath))


class ContractReads:
    def __init__(self, root):
        self.root = root
        self.fixtures = {}
        self.users = {}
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

    def imports(self, module):
        pending = [module]
        seen = set()
        while pending:
            current = pending.pop()
            if id(current) in seen:
                continue
            seen.add(id(current))
            if not self.recorder.add(vars(current).get("__file__")):
                continue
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
                self.imports(collector.obj)
            return report

    @pytest.hookimpl(wrapper=True, tryfirst=True)
    def pytest_fixture_setup(self, fixturedef, request):
        if not self.recorder.current or fixturedef.scope == "function":
            return (yield)
        previous = self.recorder.fixture_reads
        self.recorder.fixture_reads = self.fixtures.setdefault(fixturedef.argname, set())
        try:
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

    def pytest_sessionfinish(self):
        for name, fixtures in self.users.items():
            for fixture in fixtures:
                self.recorder.reads[name].update(self.fixtures.get(fixture, ()))
        self.recorder.dump()

    def pytest_unconfigure(self):
        self.env.undo()
