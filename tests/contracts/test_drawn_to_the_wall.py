"""A body drawn to the declared high face reaches the wall that is solved for that face.

The declared length need not be a whole number of cells, and a given profile may add up
to a little more. The solved wall then stands within one cell of the declared face. Each
scene is compared with the scene whose length was declared as solved.
"""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx import Box, Cylinder, Simulation
from rfx._traced_refusal import TracedStructureRefusal
from rfx.boundaries.spec import Boundary, BoundarySpec
from rfx.errors import RfxUnsupported

CELL, CELLS = 1e-3, 25
SOLVED = CELL * CELLS
SHAPES = ("metal box", "metal cylinder", "metal sheet", "metal mesh", "dielectric box", "dielectric cylinder")


def widths():
    cells = np.full(CELLS, CELL)
    cells[11:13] = .9 * CELL, 1.1 * CELL
    return cells


def scene(shape, axis, profile, length, top, boundary="pec", buried=None):
    side = (axis + 1) % 3
    size, lo, hi, centre = [12e-3] * 3, [4e-3] * 3, [8e-3] * 3, [6e-3] * 3
    size[axis], lo[axis], hi[axis], centre[axis] = length, 0., top, top / 2
    mesh = {} if profile is None else {f"d{'xyz'[axis]}_profile": profile}
    faces = {a: "pec" for a in "xyz"} | {"xyz"[axis]: boundary}
    sim = Simulation(freq_max=12e9, domain=tuple(size), dx=CELL, boundary=faces, cpml_layers=8,
                     snap="declared", **mesh)
    sim.add_material("glass", eps_r=4.)
    kind, form = shape.split()
    if form == "sheet":
        lo[side] = hi[side] = 6e-3
    if form == "cylinder":
        body = Cylinder(tuple(centre), 2e-3, top, axis="xyz"[axis])
    elif form == "mesh":
        trimesh = pytest.importorskip("trimesh")
        from rfx.geometry.mesh_import import MeshShape
        solid = trimesh.creation.box(extents=np.subtract(hi, lo))
        solid.apply_translation(np.add(hi, lo) / 2)
        body = MeshShape(solid)
    else:
        body = Box(tuple(lo), tuple(hi))
    if buried is not None:
        centre[axis] = top - 5e-3
        lo[axis], lo[side], hi[side] = top - 10e-3, 5e-3, 7e-3
        sim.add(Box(tuple(lo), tuple(hi)) if buried == "box" else
                Cylinder(tuple(centre), 1.8e-3, 10e-3, axis="xyz"[axis]), material="glass")
    sim.add(body, material="pec" if kind == "metal" else "glass")

    def at(along):
        return tuple(along if a == axis else 2e-3 if a == side else 6e-3 for a in range(3))

    field = "e" + "xyz"[side]
    sim.add_source(at(20e-3), component=field)
    sim.add_probe(at(23e-3), component=field)
    return sim


def record(sim, **options):
    return np.asarray(sim.run(n_steps=300, compute_s_params=False, skip_preflight=True, **options).time_series)


@pytest.mark.parametrize("graded", [False, True], ids=["uniform", "graded"])
@pytest.mark.parametrize("axis", range(3), ids="xyz")
@pytest.mark.parametrize("shape", SHAPES)
def test_a_body_drawn_to_the_declared_face_reaches_the_wall(shape, axis, graded):
    profile = widths() if graded else None
    drawn = record(scene(shape, axis, profile, 24.5e-3, 24.5e-3))
    solved = record(scene(shape, axis, profile, SOLVED, SOLVED))
    np.testing.assert_array_equal(drawn, solved)
    short = record(scene(shape, axis, profile, SOLVED, 24e-3))
    assert np.max(abs(drawn - short)) > 1e-2 * np.max(abs(drawn))


@pytest.mark.parametrize("axis", range(3), ids="xyz")
def test_a_declared_face_more_than_a_cell_from_the_wall_is_a_plane_inside(axis):
    drawn = record(scene("metal box", axis, widths(), 21e-3, 21e-3))
    inside = record(scene("metal box", axis, widths(), SOLVED, 21e-3))
    np.testing.assert_array_equal(drawn, inside)


@pytest.mark.parametrize("length", [24.5e-3, 21e-3])
@pytest.mark.parametrize("axis", [0, 2], ids="xz")
def test_a_traced_profile_solves_the_model_of_the_same_numbers(axis, length):
    def run(profile):
        sim = scene("metal box", axis, profile, length, length)
        return sim.forward(n_steps=300, skip_preflight=True).time_series

    numbers, traced = np.asarray(run(widths())), np.asarray(jax.jit(run)(jnp.asarray(widths())))
    assert np.max(abs(traced - numbers)) <= 1e-4 * np.max(abs(numbers))


@pytest.mark.parametrize("shape, axis, length", [
    ("dielectric box", 0, 24.2e-3), ("dielectric box", 0, SOLVED),
    ("dielectric box", 2, 24.2e-3), ("dielectric cylinder", 0, 24.2e-3)])
def test_a_traced_profile_continues_a_smoothed_body_into_the_absorber(shape, axis, length):
    def run(profile):
        sim = scene(shape, axis, profile, length, length, boundary="cpml")
        return sim.forward(n_steps=240, subpixel_smoothing=True, skip_preflight=True).time_series

    numbers = np.asarray(run(widths()))
    traced, _ = jax.jvp(run, (jnp.asarray(widths()),), (jnp.zeros(CELLS),))
    assert np.max(abs(traced - numbers)) <= 1e-4 * np.max(abs(numbers))


def test_a_smoothed_body_that_ends_four_cells_inside_a_longer_traced_profile_is_refused():
    """More than a cell from the solved wall the declared end is a plane inside the model, and the cells there can move."""
    def run(profile):
        sim = scene("dielectric box", 0, profile, 21e-3, 21e-3, boundary="cpml")
        return sim.forward(n_steps=2, subpixel_smoothing=True, skip_preflight=True).time_series

    with pytest.raises(TracedStructureRefusal, match="the cells end at x=0.025 m and the domain was declared to 0.021 m"):
        jax.jvp(run, (jnp.asarray(widths()),), (jnp.zeros(CELLS),))


@pytest.mark.parametrize("axis", range(3), ids="xyz")
@pytest.mark.parametrize("shape", ["metal sheet", "metal mesh"])
@pytest.mark.parametrize("top", [22e-3, 23e-3, 24e-3])
def test_a_profile_one_cell_longer_leaves_a_body_short_of_the_wall_as_drawn(shape, axis, top):
    drawn = record(scene(shape, axis, widths(), 24e-3, top))
    solved = record(scene(shape, axis, widths(), SOLVED, SOLVED if top == 24e-3 else top))
    np.testing.assert_array_equal(drawn, solved)


@pytest.mark.parametrize("axis", range(3), ids="xyz")
@pytest.mark.parametrize("shape", ["metal box", "metal cylinder"])
@pytest.mark.parametrize("length", [24.5e-3, 24.7e-3])
def test_conformal_metal_reaches_the_wall_and_hides_what_lies_in_it(shape, axis, length):
    solved = record(scene(shape, axis, None, SOLVED, SOLVED), conformal_pec=True)
    for buried in (None, "box", "cylinder") if shape == "metal box" else (None,):
        drawn = record(scene(shape, axis, None, length, length, buried=buried), conformal_pec=True)
        np.testing.assert_array_equal(drawn, solved)


def test_a_half_strip_centred_one_cell_inside_the_magnetic_wall_is_refused():
    sim = Simulation(freq_max=12e9, domain=(32e-3, 24e-3, 8e-3), dx=CELL, dy_profile=widths(), snap="declared",
                     boundary=BoundarySpec(x="pec", y=Boundary(lo="pec", hi="pmc"), z="pec"))
    sim.add_material("board", eps_r=2.2)
    sim.add(Box((0, 0, 0), (32e-3, 24e-3, 3e-3)), material="board")
    sim.add(Box((0, 22e-3, 3e-3), (32e-3, 24e-3, 3e-3)), material="pec")
    with pytest.raises(RfxUnsupported, match="without being centred on it"):
        sim.add_msl_port((6e-3, 24e-3, 0), width=4e-3, height=3e-3, direction="+x")
        sim.run(n_steps=5, compute_s_params=False, skip_preflight=True)


@pytest.mark.parametrize("smoothing", [False, True])
@pytest.mark.parametrize("shape", ["dielectric box", "metal box", "metal sheet"])
def test_an_open_end_is_the_same_on_a_graded_x_and_z_axis(shape, smoothing):
    x, z = (record(scene(shape, axis, widths(), 24.2e-3, 24.2e-3, boundary="cpml"), subpixel_smoothing=smoothing)
            for axis in (0, 2))
    assert np.max(abs(x - z)) <= 1e-3 * np.max(abs(z))
