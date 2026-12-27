"""Run the field census on one and two GPUs, then compare the same requests."""
import jax
import numpy as np
import pytest

from tests.contracts.path_equivalence.comparison import compare
from tests.contracts.test_run_forward_one_pipeline import ALWAYS_ON_FIELDS, check_fields, parameters

pytestmark = pytest.mark.multi_gpu
DEVICE_ROWS = tuple(row for row in ALWAYS_ON_FIELDS if row[1].startswith('multi-device-'))


def check_census_devices(declaration, path, direction, *, platform):
    devices = jax.local_devices(backend=platform)
    assert len(devices) >= 2 and jax.default_backend() == platform
    with jax.default_device(devices[0]):
        single = check_fields(declaration, path.removeprefix('multi-device-'), direction,
                              platform=platform)
    distributed = check_fields(declaration, path, direction, platform=platform)
    for entry in ('run', 'forward'):
        one, two = single[entry], distributed[entry]
        compare(one.dt, two.dt, record=f'{entry}.dt', kind='exact', measurements=[])
        assert one.time_series.shape[0] == 150 and np.any(one.time_series)
        assert one.time_series.devices() == {devices[0]}
        assert two.time_series.devices() == set(devices[:2])
        compare(one.time_series, two.time_series, record=f'{entry}.time_series',
                kind='step', measurements=[])
        if direction == 'a' and declaration in ('P-lumped', 'P-lumped2', 'P-wire-driven'):
            measured = slice(0, 1) if declaration == 'P-lumped2' and entry == 'forward' else slice(None)
            compare(one.freqs, two.freqs, record=f'{entry}.freqs', kind='exact', measurements=[])
            compare(one.s_params[:, measured], two.s_params[:, measured], record=f'{entry}.s_params',
                    kind='accumulated', measurements=[])


@pytest.mark.parametrize('declaration,path,direction', parameters(DEVICE_ROWS, 'L2'))
def test_census_fields(gpu_pair, declaration, path, direction):
    assert list(gpu_pair) == jax.local_devices(backend='gpu')[:2]
    check_census_devices(declaration, path, direction, platform='gpu')
