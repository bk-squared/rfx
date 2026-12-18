"""Shared guards for public admission tests."""

import pytest

from tests.admission import forbid_steps


@pytest.fixture
def before_step(monkeypatch):
    """Fail at time-loop entry, including the scan bound by the slab driver."""
    forbid_steps(monkeypatch)


@pytest.fixture
def before_scan(monkeypatch):
    """Allow section and device checks inside advance, but never a field scan."""
    forbid_steps(monkeypatch, allow_setup=True)
