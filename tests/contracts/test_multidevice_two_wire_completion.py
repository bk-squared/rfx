"""Completion of one driven column beside the full graded two-wire S matrix."""
import jax
import numpy as np
import pytest

from tests._multi_device_scene import host_devices
from tests._multidevice_ringdown import (
    BINS_TWO_WIRE, scene, evaluate, record_length, compare, preserved_outputs, passing_tail,
)
from tests.contracts.test_multidevice_ringdown_completion import report_parity

pytestmark = pytest.mark.distributed


@pytest.mark.parametrize('device_count', [2, 3])
@pytest.mark.parametrize('main_drive', [0, 1])
def test_driven_column_completion_against_one_device(device_count, main_drive):
    n = record_length('graded', two_wire=True)
    results = []
    for devices in (None, host_devices(device_count)):
        sim, _, spec, _, _ = scene('graded', two_wire=True, main_drive=main_drive, ntff=True)
        result = evaluate(sim, 'graded', 'run', n, devices, spec=spec)
        assert result.s_params.shape == (2, 2, len(BINS_TWO_WIRE))
        assert np.isfinite(result.s_params).all()
        assert result.time_series.shape == (n, 1)
        assert result.ringdown.report.ok, result.ringdown.report
        np.testing.assert_array_equal(result.ringdown.freqs, BINS_TWO_WIRE)
        completed = np.asarray(result.ringdown.s_params)
        assert np.isfinite(completed[:, main_drive]).all()
        assert np.isnan(completed[:, 1 - main_drive]).all()
        for tail in result.settling_witness.get('per_drive', [result.settling_witness]):
            passing_tail(tail)
        results.append(result)
    one, several = results
    preserved_outputs(one, several)
    compare(one.time_series, several.time_series, ulps=True)
    compare(one.settling_db, several.settling_db)
    assert one.settling_witness.keys() == several.settling_witness.keys()
    compare(one.ringdown.s_params, several.ringdown.s_params)
    report_parity(one.ringdown.report, several.ringdown.report)
    for a, b in zip(jax.tree.leaves(one.ntff_data), jax.tree.leaves(several.ntff_data), strict=True):
        compare(a, b)
    ordinary = evaluate(scene('graded', two_wire=True, main_drive=main_drive, ntff=True)[0],
                        'graded', 'run', n, host_devices(device_count))
    compare(ordinary.s_params, several.s_params)
    compare(ordinary.time_series, several.time_series, ulps=True)
