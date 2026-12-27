"""A lossy solid beside or inside other metal: the metal drawn last owns the cells both cover."""
import numpy as np
import pytest

import rfx
from rfx.boundaries.spec import BoundarySpec
from rfx.errors import RfxRefusal

MM = 1e-3
WHOLE, LEFT, RIGHT = (0, 20), (0, 9), (9, 20)


def _record(*pieces, graded, height=2):
    """Late field of a closed box whose floor carries metal pieces (x range, bulk conductivity or None)."""
    profile = {"dz_profile": np.r_[np.full(4, 0.5), np.full(8, 1.0)] * MM} if graded else {}
    sim = rfx.Simulation(domain=(20 * MM, 20 * MM, 10 * MM), dx=MM, freq_max=12e9,
                         boundary=BoundarySpec.uniform("pec"), **profile)
    for (low, high), conductivity in pieces:
        solid = rfx.Box((low * MM, 0, 0), (high * MM, 20 * MM, height * MM))
        sim.add(solid, material="pec")
        if conductivity is not None:
            sim.add_wall_loss(shape=solid, sigma_bulk=conductivity, f0=10e9)
    sim.add_source((7 * MM, 7 * MM, 5 * MM), "ez", waveform=rfx.GaussianPulse(f0=10e9, bandwidth=0.5),
                   amplitude_kind="current")
    sim.add_probe((12 * MM, 12 * MM, 5 * MM), "ez")
    return np.asarray(sim.run(n_steps=600, skip_preflight=True).time_series)[:, 0]


@pytest.mark.parametrize("graded", [False, True])
@pytest.mark.parametrize("drawn, meant", [
    pytest.param([(WHOLE, None), (WHOLE, 1e3)], [(WHOLE, 1e3)], id="lossy drawn over perfect"),
    pytest.param([(WHOLE, None), (LEFT, 1e3)], [(LEFT, 1e3), (RIGHT, None)], id="lossy half drawn over perfect"),
    pytest.param([(WHOLE, 1e3), (RIGHT, None)], [(LEFT, 1e3), (RIGHT, None)], id="perfect half drawn over lossy"),
    pytest.param([(LEFT, 1e3), (RIGHT, 1e3)], [(WHOLE, 1e3)], id="two lossy halves"),
])
def test_metal_drawn_last_owns_the_cells(drawn, meant, graded):
    solved, expected = _record(*drawn, graded=graded), _record(*meant, graded=graded)
    perfect = _record((WHOLE, None), graded=graded)
    peak = np.abs(expected).max()
    assert np.abs(expected - perfect).max() > 1e-2 * peak
    assert np.abs(solved - expected).max() <= 1e-6 * peak


def test_a_lossy_solid_with_no_surface_left_is_refused():
    with pytest.raises(RfxRefusal, match="keeps no lossy surface"):
        _record((WHOLE, 1e3), (WHOLE, None), graded=False)
