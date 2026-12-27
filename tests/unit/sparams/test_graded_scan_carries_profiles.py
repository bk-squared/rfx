"""#3501: the lumped/wire S scan carries a graded mesh along each axis.

A 10 mm PEC box, 1 mm cells, one lumped port; the graded axis narrows to
0.6 mm cells in its middle, adjacent ratio at most 1.33. Two steps: a
shape witness, not a scattering measurement.
"""

import numpy as np
import pytest

from rfx import Simulation
from rfx.probes.sparam_driver import compute_lumped_wire_s_matrix_via_scan
from rfx.runners._admission import refused

FREQS = np.array([10e9, 11e9])
PROFILE = np.array([.001] * 3 + [.0008, .0006, .0006, .0006, .0006, .0008] + [.001] * 3)


def _model(axis):
    sim = Simulation(15e9, (.01,) * 3, dx=.001, boundary="pec", cpml_layers=2,
                     **{f"d{axis}_profile": PROFILE})
    sim.add_port((.004,) * 3, "ez")
    return sim


@pytest.mark.parametrize("axis", ["x", "y", "z"])
def test_scan_returns_graded_s(axis):
    sim = _model(axis)
    assert (f"_d{axis}_profile", "graded") not in refused(sim, "s_matrix_scan")
    s, *_ = compute_lumped_wire_s_matrix_via_scan(sim, FREQS, n_steps=2, skip_preflight=True)
    s = np.asarray(s)
    assert s.shape == (1, 1, len(FREQS)) and np.all(np.isfinite(s))
