"""Surface loss on a staircase calls for a reference of the same shape."""
import warnings

import jax.numpy as jnp
import numpy as np
import pytest

from rfx import Box, Cylinder, MeshShape, OrientedBox, PolylineWire, Simulation, Sphere
from rfx.errors import AccuracyWarning


CENTER = (.008,)*3
LOSS = dict(sigma_bulk=7.e4, f0=4.e9)


def model(*shapes, graded=False, **loss):
    kw = dict(dz_profile=np.full(16, .001)) if graded else {}
    sim = Simulation(domain=(.016,)*3, dx=.001, freq_max=10.e9,
                     boundary="pec", snap="declared", **kw)
    for obj in shapes:
        sim.add(obj, material="pec")
        sim.add_wall_loss(shape=obj, **{**LOSS, **loss})
    p = (.004, .008, .008)
    sim.add_source(p, "ez", amplitude_kind="field", waveform=lambda t: jnp.where(t == 0, 1., 0.))
    sim.add_probe(p, "ez")
    return sim


def findings(sim):
    return [i for i in sim.preflight() if i.code == "wall_loss_staircase"]


class Rod(Cylinder):
    """A shape of the user's own: the loss does not know its normals."""


@pytest.mark.parametrize("shape", [
    Cylinder(CENTER, .003, .010),
    Sphere(CENTER, .003),
    PolylineWire(((.008, .008, .004), (.008, .008, .012)), .002),
    OrientedBox(CENTER, (.004,)*3, ((.8, -.6, 0.), (.6, .8, 0.), (0., 0., 1.))),
])
def test_stairs_corrected_by_the_drawn_normal_are_quiet_until_the_metal_is_resistive(shape):
    assert not findings(model(shape))
    issue, = findings(model(shape, sigma_bulk=900.))
    assert issue.subjects == ("geometry[0]",)
    assert "surface resistance" in issue and "too low" in issue


@pytest.mark.parametrize("shape, slanted", [
    (Cylinder(CENTER, .003, .010, axis="y"), True),
    (Cylinder(CENTER, .003, .010), False),
    (PolylineWire(((.008, .008, .004), (.008, .008, .012)), .002), True),
    (OrientedBox(CENTER, (.004,)*3, ((.8, -.6, 0.), (.6, .8, 0.), (0., 0., 1.))), False),
    (OrientedBox(CENTER, (.004,)*3, ((.8, 0., -.6), (0., 1., 0.), (.6, 0., .8))), True),
])
def test_stairs_on_unequal_cells_are_named(shape, slanted):
    """Stairs between two equal axes stay quiet. The round ends of a wire along z have stairs across all three."""
    sim = Simulation(domain=(.016,)*3, dx=.001, dz_profile=np.full(8, .002), freq_max=10.e9, boundary="pec",
                     snap="declared")
    sim.add(shape, material="pec")
    sim.add_wall_loss(shape=shape, **LOSS)
    found = findings(sim)
    assert len(found) == slanted
    assert not slanted or "a factor of 2 " in found[0] and "20 % at 2" in found[0]


def test_each_body_is_named_with_its_own_cells_and_resistance():
    """Two rods on cells 1 to 2 and 1 to 3, the second one also resistive at its own frequency."""
    cells = dict(dx_profile=np.repeat([.002, .001, .003], [8, 5, 5]), dy_profile=np.full(16, .001),
                 dz_profile=np.full(16, .001))
    sim = Simulation(domain=(.036, .016, .016), dx=.001, freq_max=10.e9, boundary="pec", snap="declared", **cells)
    rods = Cylinder((.008, .008, .008), .003, .010), Cylinder((.028, .008, .008), .005, .010)
    for rod, loss in zip(rods, (LOSS, dict(sigma_bulk=500., f0=9.e9))):
        sim.add(rod, material="pec")
        sim.add_wall_loss(shape=rod, **loss)
    found = {(issue.subjects, "factor" if "factor of" in issue else "9 GHz" if "f0 = 9 GHz" in issue else "?"): issue
             for issue in findings(sim)}
    assert set(found) == {(("geometry[0]",), "factor"), (("geometry[1]",), "factor"), (("geometry[1]",), "9 GHz")}
    assert "a factor of 2 " in found[("geometry[0]",), "factor"]
    assert "a factor of 3 " in found[("geometry[1]",), "factor"]


def test_the_resistance_is_judged_on_the_cells_of_the_mesh():
    """``dx`` sizes no cell where every axis has its own profile."""
    sim = Simulation(domain=(.016,)*3, dx=.0005, freq_max=10.e9, boundary="pec", snap="declared",
                     **{f"d{axis}_profile": np.full(16, .001) for axis in "xyz"})
    rod = Cylinder(CENTER, .003, .010)
    sim.add(rod, material="pec")
    sim.add_wall_loss(shape=rod, sigma_bulk=np.pi * 5e9 * 4e-7 * np.pi / 3.**2, f0=5e9)
    assert not findings(sim)


def flat_in_two_dimensions():
    return dict(domain=(.032, .032, .001), mode="2d_tmz"), Cylinder((.016, .016, 0.), .006, .012, axis="x"), 8.


def ends_beyond_the_box():
    wire = PolylineWire(((.016, .016, -.008), (.016, .016, .040)), .006)
    return dict(domain=(.032,)*3, dz_profile=np.full(16, .002)), wire, .01


def fine_cells_elsewhere():
    cells = np.r_[np.full(8, .000125), np.full(31, .001)]
    return dict(domain=(.032,)*3, dz_profile=cells), Cylinder((.016,)*3, .006, .020, axis="y"), 1.


def fine_cells_at_the_other_wall():
    cells = np.r_[np.full(31, .001), np.full(8, .000125)]
    return dict(domain=(.032, .032, .012), dx_profile=cells), Cylinder((.0042, .016, .006), .0064, .012), 1.


@pytest.mark.parametrize("scene", [flat_in_two_dimensions, ends_beyond_the_box, fine_cells_elsewhere,
                                   fine_cells_at_the_other_wall])
def test_only_the_stairs_the_model_has_are_judged(scene):
    """A section along the mesh, round ends outside the domain and fine cells away from the metal say nothing."""
    mesh, shape, resistance = scene()
    sim = Simulation(dx=.001, freq_max=10.e9, boundary="pec", snap="declared", **mesh)
    sim.add(shape, material="pec")
    sim.add_wall_loss(shape=shape, sigma_bulk=np.pi * 5e9 * 4e-7 * np.pi / resistance**2, f0=5e9)
    assert not findings(sim)


def test_size_and_remedy():
    issue, = findings(model(Rod(CENTER, .003, .010)))
    assert issue.severity == "warning"
    assert issue.subjects == ("geometry[0]",)
    assert "Rod" in issue
    assert "refining does not bring the loss" in issue and "reference" in issue


def test_imported_triangles_state_their_normals_but_a_subclass_does_not():
    trimesh = pytest.importorskip("trimesh")

    class CustomMesh(MeshShape):
        """A user shape can change what the triangles enclose."""

    mesh = trimesh.creation.icosphere(subdivisions=1, radius=.003)
    mesh.apply_translation(CENTER)
    assert not findings(model(MeshShape(mesh)))
    issue, = findings(model(MeshShape(mesh), sigma_bulk=900.))
    assert "surface resistance" in issue
    issue, = findings(model(CustomMesh(mesh)))
    assert "CustomMesh" in issue and "does not state" in issue


def test_one_notice_for_coated_objects_only():
    sim = model(Rod((.008, .004, .008), .002, .008), Rod((.008, .012, .008), .002, .008),
                Sphere((.012, .008, .008), .002))
    issue, = findings(sim)
    assert set(issue.subjects) == {"geometry[0]", "geometry[1]"}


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
    sim = model(Rod(CENTER, .003, .010), graded=graded)
    solve = getattr(sim, method)
    with pytest.warns(AccuracyWarning, match="refining does not bring the loss"):
        trace = np.asarray(solve(n_steps=6).time_series)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        quiet = np.asarray(solve(n_steps=6, skip_preflight=True).time_series)
    assert not any("refining does not bring the loss" in str(w.message) for w in caught)
    assert np.isfinite(trace).all() and np.max(np.abs(trace)) > 0.
    np.testing.assert_array_equal(trace, quiet)


def test_a_box_beside_a_round_body_is_read_without_a_numerical_warning():
    """Lines that run along the faces of a Box have no crossing with them."""
    sim = Simulation(domain=(.032,)*3, dx=.001, freq_max=10.e9, boundary="pec", snap="declared")
    box = Box((.010,)*3, (.022,)*3)
    sim.add(Sphere((.007,)*3, .004), material="pec")
    sim.add(box, material="pec")
    sim.add_wall_loss(shape=box, **LOSS)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        sim.run(n_steps=1, compute_s_params=False, skip_preflight=True)
