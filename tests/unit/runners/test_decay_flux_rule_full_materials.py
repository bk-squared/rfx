"""Direct flux decay rules read the caller's full capacitor materials."""

import numpy as np
import pytest

import rfx
import rfx.nonuniform as nonuniform
from rfx.core.yee import init_materials
from rfx.lumped import LumpedRLCSpec, setup_rlc_materials
from rfx.stepping import graded_loop, uniform_loop


@pytest.mark.parametrize("lane", ["uniform", "graded"])
def test_decay_flux_rule_full_materials(lane, monkeypatch):
    options = {"dz_profile": np.asarray([.001, .0008, .0012] * 4)} if lane == "graded" else {}
    sim = rfx.Simulation(freq_max=10e9, domain=(.012, .012, .012), dx=.001,
                         boundary="cpml", cpml_layers=4, **options)
    grid = sim._build_nonuniform_grid() if lane == "graded" else sim._build_grid()
    materials = setup_rlc_materials(
        grid, LumpedRLCSpec(C=1e-12, topology="parallel", position=(.006, .006, .006)),
        init_materials(grid.shape))
    assert materials.eps_r_lumped is not None
    expected_mu = np.asarray(materials.mu_r).copy()
    expected_eps = tuple(None if a is None else np.asarray(a).copy()
                         for a in materials.eps_r_lumped)
    assert any(a is not None and np.any(a) for a in expected_eps)
    module = graded_loop if lane == "graded" else uniform_loop
    factory = module.make_field_decay_stop
    captured = []

    def capture(*args, **kwargs):
        captured.append(kwargs["materials"])
        rule = factory(*args, **kwargs)
        assert rule.echo_bound is not None
        assert rule.dt > 0
        return rule

    monkeypatch.setattr(module, "make_field_decay_stop", capture)
    kwargs = dict(decay_by=.1, min_steps=6, max_steps=6, check_interval=3,
                  n_end=0, radiated_flux_box=((.002, .002, .002), (.010, .010, .010)))
    if lane == "graded":
        result = nonuniform.run_nonuniform_until_decay(grid, materials, **kwargs)
        assert int(result["state"].step) == 6
    else:
        result = rfx.run_until_decay(grid, materials, boundary="cpml", return_state=True, **kwargs)
        assert int(result.state.step) == 6
    assert len(captured) == 1
    observed = captured[0]
    np.testing.assert_array_equal(observed.mu_r, expected_mu)
    assert observed.eps_r_lumped is not None
    for actual, expected in zip(observed.eps_r_lumped, expected_eps, strict=True):
        if expected is None:
            assert actual is None
        else:
            np.testing.assert_array_equal(actual, expected)
