"""Bounded subprocess isolation; no module-level XLA or precision switches."""
import os

import pytest

from .worker_client import matrix_client


@pytest.fixture(scope='module')
def matrix_worker(tmp_path_factory):
    directory = tmp_path_factory.mktemp('s0-worker')
    with matrix_client(directory, platform='cpu') as client:
        yield client


def pytest_configure(config):
    config.addinivalue_line('markers', 's0_weekly: S0 full-matrix cells outside its declared PR subset')


def pytest_collection_modifyitems(config, items):
    if os.environ.get('RFX_S0_FULL') == '1':
        return
    excluded = [item for item in items if item.get_closest_marker('s0_weekly')]
    items[:] = [item for item in items if not item.get_closest_marker('s0_weekly')]
    config.hook.pytest_deselected(items=excluded)
