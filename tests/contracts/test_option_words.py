"""A misspelled axis, option word or boundary key is refused by name instead of solving another model."""

import numpy as np
import pytest

from rfx import Cylinder, GaussianPulse, Simulation
from rfx.boundaries.spec import BoundarySpec

UNKNOWN = [("subpixel_smoothing", "full-tensor"), ("subpixel_smoothing", "Full_tensor"),
           ("subpixel_smoothing", "off"), ("conformal_pec", "cut-cell-floor"),
           ("conformal_pec", "off"), ("conformal_pec", "staircase")]


def _sim(graded=False):
    mesh = {"dz_profile": np.array([1e-3] * 4 + [.8e-3] * 5)} if graded else {}
    sim = Simulation(domain=(.008,) * 3, dx=1e-3, freq_max=10e9, boundary="pec", **mesh)
    sim.add_material("glass", eps_r=4.)
    sim.add(Cylinder((.004, .004, .004), .002, .004), material="glass")
    sim.add_source((.002, .002, .002), "ez", waveform=GaussianPulse(f0=6e9))
    sim.add_probe((.006, .006, .006), "ez")
    return sim


@pytest.mark.parametrize("axis", ["Z", "xy", "", 2, None])
def test_cylinder_refuses_an_axis_that_is_not_x_y_z(axis):
    with pytest.raises(ValueError, match="Cylinder axis must be 'x', 'y' or 'z'"):
        Cylinder((0., 0., 0.), 1e-3, 2e-3, axis)


@pytest.mark.parametrize("axis,length", [("x", 0), ("y", 1), ("z", 2)])
def test_cylinder_lies_along_the_named_axis(axis, length):
    lo, hi = Cylinder((0., 0., 0.), 1e-3, 6e-3, axis).bounding_box()
    assert int(np.argmax(np.subtract(hi, lo))) == length


@pytest.mark.parametrize("graded", [False, True])
@pytest.mark.parametrize("option,word", UNKNOWN)
def test_run_refuses_an_unknown_word_by_name(option, word, graded):
    with pytest.raises(ValueError) as refused:
        _sim(graded).run(n_steps=2, **{option: word})
    assert option in str(refused.value) and repr(word) in str(refused.value)


@pytest.mark.parametrize("word", ["full-tensor", "off"])
def test_forward_refuses_an_unknown_smoothing_word(word):
    with pytest.raises(ValueError, match="subpixel_smoothing"):
        _sim().forward(n_steps=2, subpixel_smoothing=word)


@pytest.mark.parametrize("option,value", [
    ("subpixel_smoothing", False), ("subpixel_smoothing", np.True_),
    ("subpixel_smoothing", "full_tensor"), ("subpixel_smoothing", "kottke_pec"),
    ("conformal_pec", None), ("conformal_pec", False), ("conformal_pec", np.True_)])
def test_run_takes_every_listed_value(option, value):
    assert np.isfinite(np.asarray(_sim().run(n_steps=2, **{option: value}).time_series)).all()


def test_boundary_dictionary_names_an_unknown_key():
    face = {"lo": "cpml", "hi": "cpml", "hi_thicknes": 4}
    with pytest.raises(ValueError, match="hi_thicknes'.*hi_thickness"):
        BoundarySpec(x=face, y="pec", z="pec")
    with pytest.raises(ValueError, match="'z_lo'"):
        BoundarySpec.from_dict({"x": "pec", "y": "pec", "z": "pec", "z_lo": "cpml"})


@pytest.mark.parametrize("decay", [False, True])
def test_low_level_refuses_unknown_smoothing_word(decay):
    import rfx
    from rfx.core.yee import init_materials

    grid = _sim().freeze_mesh()
    materials = init_materials(grid.shape)
    with pytest.raises(ValueError, match="subpixel_smoothing='off'"):
        if decay:
            rfx.run_until_decay(grid, materials, max_steps=2, check_interval=2, subpixel_smoothing="off")
        else:
            rfx.run(grid, materials, 2, subpixel_smoothing="off")
