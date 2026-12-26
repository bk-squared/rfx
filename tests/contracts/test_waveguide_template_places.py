"""A waveguide port drives and reads each field component where Yee holds it (#3288).

A template that lies half a cell to one side launches TE20 from a TE10 port on a guide that is symmetric across its
width, and reads TE20 in a pure TE10 wave.
"""

import numpy as np
import pytest

from rfx import Box, Simulation
from rfx.model.waveguide_mode_solver import _component_areas
from rfx.model.waveguide_modes import _discrete_te_mode_profiles, _discrete_tm_mode_profiles
from tests._scene_changes import assert_same, mirror, run_pair

BINS = np.array([9e9, 10e9, 11e9])


def guide(cells, *, n_modes=1, graded=False, boxes=()):
    width, height, length = .036, .009, .108
    dx = width / cells
    profile = {}
    if graded:
        shape = 1 + .3 * np.cos(np.pi * (np.arange(cells) + .5 - cells / 2) / cells)
        profile = dict(dy_profile=shape * width / shape.sum())
    sim = Simulation(freq_max=11e9, domain=(length, width, height), dx=dx, cpml_layers=10,
                     boundary=dict(x="cpml", y="pec", z="pec"), **profile)
    sim.add_material("block", eps_r=4.0)
    for box in boxes:
        sim.add(Box(*box), material="block")
    for x, direction in ((.018, "+x"), (.09, "-x")):
        sim.add_waveguide_port(x, direction=direction, f0=10e9, bandwidth=.4, freqs=BINS, name=direction,
                               n_modes=n_modes, ref_offset=2, probe_offset=4)
    return sim


@pytest.mark.parametrize("graded", [False, True], ids=["uniform", "graded"])
def test_te_and_tm_modes_are_orthogonal_on_the_grid(graded):
    """Power carried by two modes together is the sum of their powers, TE and TM alike."""
    u, v = np.full(12, 1.9e-3), np.full(6, 1.7e-3)
    if graded:
        u, v = u * np.linspace(.8, 1.2, 12), v * np.linspace(1.2, .8, 6)
    area_u, area_v = _component_areas(u, v)
    modes = [_discrete_te_mode_profiles(m, n, u, v) for m, n in ((1, 0), (2, 0), (0, 1), (1, 1), (2, 1))]
    modes += [_discrete_tm_mode_profiles(m, n, u, v) for m, n in ((1, 1), (2, 1), (1, 2))]
    power = [[np.sum(a[0] * b[3] * area_u - a[1] * b[2] * area_v) for b in modes] for a in modes]
    np.testing.assert_allclose(power, np.eye(len(modes)), atol=1e-12)


def test_an_empty_guide_converts_no_te10_into_te20():
    result = guide(12, n_modes=2).compute_waveguide_s_matrix(normalize=False, n_steps=1500)
    s = np.abs(np.asarray(result.s_params))
    assert s.shape[:2] == (4, 4)
    assert np.min(s[2, 0]) > .9
    assert np.max(s[[1, 3], 0]) < 1e-4, s[[1, 3], 0]


@pytest.mark.parametrize("graded", [False, True], ids=["uniform", "graded"])
def test_a_guide_and_its_mirror_image_give_the_same_s(graded):
    """A block at one side wall. Turning the guide over changes no S-parameter. A graded guide has only the flux S."""
    scene = guide(12, graded=graded, boxes=[((.048, 0., 0.), (.06, .012, .009))])

    def s_matrix(sim):
        return np.asarray(sim.compute_waveguide_s_matrix(normalize="flux" if graded else False, n_steps=1500).s_params)

    pair = run_pair(scene, mirror("y"), run=s_matrix)
    assert np.max(np.abs(pair.first.result[0, 0])) > .1
    assert_same(pair)
