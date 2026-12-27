"""Physics pin: a settled short line's voltage node cannot fail settling."""

import numpy as np
import pytest

from tests.unit.sparams.test_coaxial_line_settling import SHORTEST_ECHO_RECORD, _run


@pytest.mark.slow_physics
def test_short_line_voltage_null_on_a_judged_record():
    """Keep plane 3 on the 5.5 GHz node, 47 cells from the face of the short.

    The face lies on the reference plane, so the plane is 32 + 3 × 5 cells
    from both, 18.8 mm at 0.4 mm pitch. The 30 mm line
    used 1668 steps. Its historical records at 1500 steps (-41.5 dB)
    and 1650 steps (-59.1 dB) were too short for the echo bound.
    """
    result = _run(SHORTEST_ECHO_RECORD, termination='short',
                  probe_start_cells=32, probe_spacing_cells=5)
    assert result.settling_db <= -40., result.settling_db
    assert result.settling_witness['status'] == 'pass'
    target = float(np.asarray(result.freqs)[3])
    assert np.isclose(target, 5.5e9, rtol=1e-7, atol=0.)
    row = next(row for row in result.settling_witness['dropped_per_bin']
               if row['freq_hz'] == target)
    assert 'coax/plane3/V' in row['channels'], row
    assert row['count'] == len(row['channels'])
