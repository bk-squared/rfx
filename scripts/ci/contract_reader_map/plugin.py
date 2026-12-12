"""Set RFX_READER_DIR and load this plugin explicitly to measure contract files."""

import os
import sys
from contextlib import contextmanager
from pathlib import Path

import pytest

from .reader_audit import Recorder


def pytest_configure(config):
    if os.environ.get("RFX_READER_DIR"):
        config.pluginmanager.register(ContractReads(config.rootpath))


class ContractReads:
    def __init__(self, root):
        self.root = root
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

    @pytest.hookimpl(wrapper=True, tryfirst=True)
    def pytest_make_collect_report(self, collector):
        with self.recording(collector):
            return (yield)

    @pytest.hookimpl(wrapper=True, tryfirst=True)
    def pytest_runtest_protocol(self, item, nextitem):
        with self.recording(item):
            return (yield)

    def pytest_sessionfinish(self):
        self.recorder.dump()

    def pytest_unconfigure(self):
        self.env.undo()
