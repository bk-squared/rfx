"""Surface loss on a staircase calls for a reference of the same shape."""
import warnings

import jax.numpy as jnp
import numpy as np
import pytest

from rfx import Box, Cylinder, MeshShape, OrientedBox, PolylineWire, Simulation, Sphere
from rfx.errors import AccuracyWarning


CENTER = (.008,)*3
LOSS = dict(sigma_bulk=7.e4, f0=4.e9)


def model(*shapes, graded=False):
    kw = dict(dz_profile=np.full(16, .001)) if graded else {}
    sim = Simulation(domain=(.016,)*3, dx=.001, freq_max=10.e9,
                     boundary="pec", snap="declared", **kw)
    for obj in shapes:
        sim.add(obj, material="pec")
        sim.add_wall_loss(shape=obj, **LOSS)
    p = (.004, .008, .008)
    sim.add_source(p, "ez", amplitude_kind="field", waveform=lambda t: jnp.where(t == 0, 1., 0.))
    sim.add_probe(p, "ez")
    return sim


def findings(sim):
    return [i for i in sim.preflight() if i.code == "wall_loss_staircase"]


@pytest.mark.parametrize("shape", [
    Cylinder(CENTER, .003, .010),
    Sphere(CENTER, .003),
    PolylineWire(((.008, .008, .004), (.008, .008, .012)), .002),
    OrientedBox(CENTER, (.004,)*3, ((.8, -.6, 0.), (.6, .8, 0.), (0., 0., 1.))),
])
def test_size_and_remedy(shape):
    issue, = findings(model(shape))
    assert issue.severity == "warning"
    assert issue.subjects == ("geometry[0]",)
    assert type(shape).__name__ in issue
    assert "too large on any mesh" in issue and "reference" in issue


def test_mesh_alignment_unknown():
    trimesh = pytest.importorskip("trimesh")
    pytest.importorskip("rtree")
    mesh = trimesh.creation.icosphere(subdivisions=1, radius=.003)
    mesh.apply_translation(CENTER)
    issue, = findings(model(MeshShape(mesh)))
    assert "MeshShape" in issue


def test_one_notice_for_coated_objects_only():
    sim = model(Sphere((.008, .004, .008), .002),
                Cylinder((.008, .012, .008), .002, .008))
    issue, = findings(sim)
    assert set(issue.subjects) == {"geometry[0]", "geometry[1]"}
    assert "Sphere" in issue and "Cylinder" in issue


def test_uncoated_curve_and_grid_faces_are_quiet():
    sim = model(Box((.006,)*3, (.010,)*3))
    sim.add(Sphere((.003,)*3, .002), material="pec")
    sim.add_wall_loss(faces="z_hi", **LOSS)
    assert not findings(sim)
    quarter_turn = ((0., -1., 0.), (1., 0., 0.), (0., 0., 1.))
    assert not findings(model(OrientedBox(CENTER, (.004,)*3, quarter_turn)))


@pytest.mark.parametrize("method", ["run", "forward"])
@pytest.mark.parametrize("graded", [False, True])
def test_ordinary_call_warns_and_keeps_the_response(method, graded):
    sim = model(Cylinder(CENTER, .003, .010), graded=graded)
    solve = getattr(sim, method)
    with pytest.warns(AccuracyWarning, match="too large on any mesh"):
        trace = np.asarray(solve(n_steps=6).time_series)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        quiet = np.asarray(solve(n_steps=6, skip_preflight=True).time_series)
    assert not any("too large on any mesh" in str(w.message) for w in caught)
    assert np.isfinite(trace).all() and np.max(np.abs(trace)) > 0.
    np.testing.assert_array_equal(trace, quiet)
