"""One GPU against three on a graded PEC box, including occupancy gradients."""
import jax
import pytest

from tests.contracts.path_equivalence import test_one_vs_several_devices_occupancy as cases

pytestmark = pytest.mark.multi_gpu


@pytest.fixture(scope='module')
def runs(gpu_triple):
    assert jax.devices()[:3] == list(gpu_triple)
    return {}


def test_no_occupancy(runs):
    cases.check_no_occupancy(runs, 3)


@pytest.mark.parametrize('row', cases.ROWS)
def test_occupancy(runs, row, record_property):
    cases.check_occupancy(runs, row, 3, record_property)


@pytest.mark.parametrize('row', cases.ROWS)
def test_occupancy_gradient(runs, row, record_property):
    cases.check_occupancy_gradient(runs, row, 3, record_property)
