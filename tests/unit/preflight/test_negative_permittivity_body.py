"""Preflight names a sphere or rod of negative permittivity, whose staircase absorbs the wrong power on any mesh."""

import numpy as np
import pytest

from rfx import Box, Cylinder, GaussianPulse, Simulation, Sphere, drude_pole, lorentz_pole
from rfx.materials.debye import DebyePole

GHZ = 2 * np.pi * 1e9
CENTRE = (.01, .01, .01)
BALL = Sphere(CENTRE, .004)
PLASMA = {"lorentz_poles": [drude_pole(11 * GHZ, .5 * GHZ)]}


def _notices(shape, graded=False, **material):
    mesh = {"dz_profile": np.array([1e-3] * 6 + [.8e-3] * 10 + [1e-3] * 6)} if graded else {}
    sim = Simulation(domain=(.02,) * 3, dx=1e-3, freq_max=12e9, boundary="pec", **mesh)
    sim.add_material("m", **material)
    sim.add(shape, material="m")
    sim.add_source((.003, .003, .003), "ez", waveform=GaussianPulse(f0=6e9))
    return [str(i) for i in sim.preflight() if str(i).startswith("Curved body of negative permittivity")]


@pytest.mark.parametrize("graded", [False, True])
@pytest.mark.parametrize("shape", [BALL, Cylinder(CENTRE, .004, .012, "x")], ids=["sphere", "rod"])
def test_plasma_ball_and_rod_are_named_with_cells_in_the_radius(shape, graded):
    notice, = _notices(shape, graded, **PLASMA)
    assert "'m'" in notice and type(shape).__name__ in notice and "= 4.0 cells" in notice
    assert "from 1.2GHz to 10.99GHz" in notice


def test_only_the_negative_part_of_the_band_is_named():
    """Without loss 2 + 1 / (1 - (f/f0)^2) is negative from f0 to sqrt(1.5) f0."""
    notice, = _notices(BALL, eps_r=2., lorentz_poles=[lorentz_pole(1., 6 * GHZ, 1e-6 * GHZ)])
    assert "negative from 6GHz to 7.348GHz." in notice


def test_two_bands_are_named_apart():
    """Between the two lines the permittivity is positive."""
    notice, = _notices(BALL, eps_r=2., lorentz_poles=[lorentz_pole(1., f * GHZ, .02 * GHZ) for f in (3, 7)])
    assert "negative from 3.001GHz to 3.422GHz and from 7GHz to 8.676GHz." in notice


def test_a_line_narrower_than_the_sampling_is_named():
    notice, = _notices(BALL, eps_r=2., lorentz_poles=[lorentz_pole(.01, 6.01 * GHZ, .001 * GHZ)])
    assert "negative from 6.01GHz to 6.025GHz." in notice


@pytest.mark.parametrize("shape,material", [
    (Box((.006,) * 3, (.014,) * 3), PLASMA),
    (BALL, {"eps_r": 10.}),
    (BALL, {"sigma": 1e8}),
    (BALL, {"eps_r": 5., "debye_poles": [DebyePole(73., 8.3e-12)]}),
    (BALL, {"lorentz_poles": [drude_pole(1 * GHZ, .1 * GHZ)]}),
    (BALL, {"eps_r": 20., "lorentz_poles": [drude_pole(4 * GHZ, .1 * GHZ)]}),
], ids=["box", "dielectric", "metal", "water", "plasma-below-band", "host-stays-positive"])
def test_other_bodies_get_no_notice(shape, material):
    assert _notices(shape, **material) == []
