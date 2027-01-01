"""Conductivity alone breaks a graded slab's symmetry when a live cell lacks it."""

import pytest

from rfx import Box
from tests.contracts.test_tfsf_graded_wall_volume import POLES, line


MIXED = dict(**POLES["debye"], lorentz_poles=(
    POLES["lorentz"]["lorentz_poles"] + POLES["drude"]["lorentz_poles"]))


@pytest.mark.parametrize("poles", [*POLES.values(), MIXED], ids=[*POLES, "mixed"])
@pytest.mark.parametrize("pol,axis", [("ez", "z"), ("ey", "y")])
def test_lossy_poles_at_a_pec_pair(poles, pol, axis):
    slab = line(sigma=.001, pol=pol, **poles)
    assert not slab.preflight(subpixel_smoothing=True).errors
    for entry in (slab.run, slab.forward):
        entry(n_steps=2, subpixel_smoothing=True, skip_preflight=True)
    slab.add_material("lossless", eps_r=4., **poles)
    end = [.045, .006, .006]
    end["xyz".index(axis)] = .001
    slab.add(Box((.039, 0., 0.), tuple(end)), material="lossless")
    with pytest.raises(ValueError, match=f"TF/SF {axis}_lo"):
        slab.run(n_steps=2, subpixel_smoothing=True, skip_preflight=True)
