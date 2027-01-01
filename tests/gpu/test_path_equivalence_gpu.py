"""One GPU against two for the same admitted S0 requests and record bounds."""
import pytest

from tests.contracts.path_equivalence.reporting import group
from tests.contracts.path_equivalence.test_matrix import CELLS
from tests.contracts.path_equivalence.worker_client import matrix_client

pytestmark = pytest.mark.multi_gpu
DRIVEN = {('_ports', 'lumped_port'), ('_ports', 'wire_port')}


def device_pairs():
    for cell in CELLS:
        if not cell.equivalence or 'distributed' not in cell.b:
            continue
        if (cell.traced or cell.row in DRIVEN or cell.row[0] == '_current_moments'
                or (cell.graded and cell.row[0] == '_materials')):
            yield cell


@pytest.fixture(scope='module')
def gpu_worker(gpu_pair, tmp_path_factory):
    with matrix_client(tmp_path_factory.mktemp('gpu-worker'), platform='gpu') as client:
        yield client


def check_measurements(cell, report):
    assert not report['failures'], report.get('traceback') or report['failures']
    names = {m['record'] for m in report['measurements']}
    for m in report['measurements']:
        if m['record'] in ('time_series', 'objective', 'gradient', 'current_moment_data.0'):
            assert m['leaf_peak'] > 0, f"{m['record']}: zero on both sides"
    assert 'time_series' in names and any(name.startswith('kernel.') for name in names)
    if cell.traced:
        assert {'objective', 'gradient'} <= names
    if cell.row in DRIVEN:
        groups = {group(name) for name in names}
        assert 'port_samples' in groups
        if cell.a.startswith('fwd_') or cell.row[1] == 'wire_port':
            assert 'port_dft' in groups
    if cell.row[0] == '_current_moments':
        assert any(name.startswith('current_moment_data') for name in names)


@pytest.mark.parametrize('cell', tuple(device_pairs()), ids=lambda cell: cell.id)
def test_device_pair(gpu_worker, cell):
    report = gpu_worker(cell)
    assert report['platform'] == 'gpu'
    check_measurements(cell, report)
