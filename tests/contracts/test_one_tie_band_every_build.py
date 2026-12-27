"""A shape covers the same cells in a plain and in a compiled build."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx import Cylinder, Simulation, Sphere
from rfx._internal._grid_metric import half_open_volume_mask
from rfx.geometry.csg import PolylineWire
from rfx.geometry.rasterize_grid import axis_cell_sizes


@pytest.mark.parametrize("cell", [1 / 1024, 1e-3, 2.54e-4])
@pytest.mark.parametrize("offset", [0.0, 5e-6, 1.5e-5, 2.5e-5, 0.1])
def test_a_face_near_a_cell_centre_selects_the_same_cells(cell, offset):
    centres = (np.arange(30) + 0.5) * cell
    face = (15.5 + offset) * cell

    def cover(line):
        return half_open_volume_mask(line, 2 * cell, face, cell)

    plain = np.asarray(cover(centres))
    compiled = np.asarray(jax.jit(cover)(jnp.asarray(centres, jnp.float32)))
    np.testing.assert_array_equal(plain, compiled)
    assert plain.sum() == (13 if offset < 1e-4 else 14)


def _cells(body, *lines):
    """The material cells whose centres stand on these lines."""
    return body._mask_on_cells(lines, tuple(axis_cell_sizes(line) for line in lines))


def _body(kind, centre, radius, cell):
    if kind == "sphere":
        return Sphere((centre,) * 3, radius)
    if kind == "cylinder":
        return Cylinder((centre, centre, 2 * cell), radius, 4 * cell)
    return PolylineWire(((centre, centre, 0.0), (centre, centre, 6 * cell)), radius)


@pytest.mark.parametrize("kind", ["sphere", "cylinder", "wire"])
@pytest.mark.parametrize("cell", [1e-3, 2.54e-4, 1e-3 / 3])
@pytest.mark.parametrize("cells", [5, 10, 13])
def test_a_round_body_is_symmetric_and_the_same_in_every_build(kind, cell, cells):
    """Cells whose sample lies exactly on the surface follow one rule."""
    line = np.arange(2 * (cells + 4) + 1) * cell
    height = line if kind == "sphere" else line[:6]
    body = _body(kind, (cells + 4) * cell, cells * cell, cell)
    plain = np.asarray(body.mask_on_coords(line, line, height))
    compiled = np.asarray(jax.jit(body.mask_on_coords)(
        *(jnp.asarray(axis, jnp.float32) for axis in (line, line, height))))
    np.testing.assert_array_equal(plain, plain[::-1])
    np.testing.assert_array_equal(plain, np.swapaxes(plain, 0, 1))
    np.testing.assert_array_equal(plain, compiled)


@pytest.mark.parametrize("cell", [1e-3, 2.54e-4, 1e-3 / 3])
@pytest.mark.parametrize("axis", ["x", "y", "z"])
def test_a_rod_drawn_from_centre_to_centre_fills_the_cells_of_both(cell, axis):
    """Both flat ends are closed, in a plain and in a compiled build."""
    line = (np.arange(14) + 0.5) * cell
    for first in (2, 3):
        for count in (4, 5, 7, 10):
            low = (first + 0.5) * cell
            centre = [6 * cell] * 3
            centre["xyz".index(axis)] = low + count * cell / 2
            body = Cylinder(tuple(centre), 2.2 * cell, count * cell, axis=axis)
            plain = np.asarray(_cells(body, line, line, line))
            compiled = np.asarray(jax.jit(lambda *lines, body=body: _cells(body, *lines))(
                *(jnp.asarray(line, jnp.float32),) * 3))
            np.testing.assert_array_equal(plain, compiled)
            others = tuple(i for i in range(3) if i != "xyz".index(axis))
            np.testing.assert_array_equal(np.flatnonzero(plain.any(others)), first + np.arange(count + 1))


@pytest.mark.parametrize("axis", ["x", "y", "z"])
@pytest.mark.parametrize("low,high", [(5, 5), (4.6, 5), (5, 5.4), (4.8, 5.2), (5, 6)])
def test_a_point_query_of_a_cylinder_counts_both_ends(low, high, axis):
    """Also when the sample is on an end, or the disc has no height."""
    normal = "xyz".index(axis)
    others = tuple(i for i in range(3) if i != normal)
    for line in (np.arange(12) * 1e-3, np.array([0, 1, 2, 3, 4, 5, 6, 8, 9.5, 11]) * 1e-3):
        centre = [5e-3] * 3
        centre[normal] = (low + high) / 2 * 1e-3
        body = Cylinder(tuple(centre), 2.2e-3, (high - low) * 1e-3, axis=axis)
        plain = np.asarray(body.mask_on_coords(line, line, line))
        compiled = np.asarray(jax.jit(body.mask_on_coords)(*(jnp.asarray(line, jnp.float32),) * 3))
        np.testing.assert_array_equal(plain, compiled)
        np.testing.assert_array_equal(np.flatnonzero(plain.any(others)), [5, 6] if high == 6 else [5])
        plane = [line] * 3
        plane[normal] = line[5:6]
        np.testing.assert_array_equal(np.asarray(body.mask_on_coords(*plane)).squeeze(normal), plain.take(5, normal))


def test_a_traced_radius_covers_the_cells_of_the_same_plain_radius():
    line = (np.arange(12) + 0.5) * 1e-3
    radius = np.float32(0.0025)

    def cover(r):
        return Sphere((0.006, 0.0055, 0.0055), r).mask_on_coords(line, line, line)

    np.testing.assert_array_equal(np.asarray(cover(radius)), np.asarray(jax.jit(cover)(radius)))


@pytest.mark.parametrize("axis", range(3))
def test_a_slice_of_a_rod_has_the_cells_of_the_whole_rod(axis):
    line = (np.arange(12) + 0.5) * 1e-3
    body = Cylinder((.0055,) * 3, .0022, .004, "xyz"[axis])
    whole = np.asarray(_cells(body, line, line, line))
    np.testing.assert_array_equal(np.flatnonzero(whole.any(tuple(i for i in range(3) if i != axis))), range(3, 8))
    for index in (3, 7, 8):
        plane = [line] * 3
        plane[axis] = line[index:index + 1]
        widths = tuple(np.full(len(part), 1e-3) for part in plane)
        np.testing.assert_array_equal(
            np.asarray(body._mask_on_cells(tuple(plane), widths)).squeeze(axis), whole.take(index, axis))


@pytest.mark.parametrize("axis", range(3))
@pytest.mark.parametrize("plane,graded", [(.0055, False), (.0055, True), (0., False)])
def test_two_volumes_that_meet_in_a_plane_leave_no_empty_layer(axis, plane, graded):
    """A face of a Box, a solid or a layer passes its sample on; a cylinder end and a round tip keep theirs."""
    from rfx import Box
    from rfx.geometry.mesh_import import MeshShape
    from rfx.geometry.rasterize_grid import GridCoords, _sample_material_cells
    from rfx.geometry.via import Via

    trimesh = pytest.importorskip("trimesh")
    point = np.array([.0305, .0215, .0275])
    point[axis] = plane
    normal = np.eye(3)[axis]
    widths = [np.full(7, .001) for _ in range(3)]
    if graded:
        widths[axis] = np.array([.001, .0004, .0001, 8e-6, .0001, .0004, .001])
    lines = [np.cumsum(d) - d / 2 for d in widths]
    lines = [line - line[3] + c for line, c in zip(lines, point)]

    def bodies(sign):
        centre = point + sign * .002 * normal
        lo, hi = centre - .002, centre + .002
        return (Box(tuple(lo), tuple(hi)),
                MeshShape(trimesh.creation.box(bounds=[lo, hi])),
                Via(center=tuple(centre[:2]), drill_radius=.002, pad_radius=.003,
                    layers=[(lo[2], hi[2])]),
                Cylinder(tuple(centre), .0022, .004, "xyz"[axis]),
                Sphere(tuple(centre), .002),
                PolylineWire((tuple(centre), tuple(centre + sign * .001 * normal)), .002))

    sides = [bodies(sign) for sign in (-1, 1)]

    def sample(offset, include_mesh):
        axes = [line - offset * n for line, n in zip(lines, normal)]
        centres = GridCoords(*axes, (7,) * 3)
        nodes = GridCoords(*(c - d / 2 for c, d in zip(axes, widths)), (7,) * 3)
        return jnp.stack([jnp.stack([_sample_material_cells(
            shape, nodes, centres, cell_sizes=widths)[3, 3, 3]
            for shape in group if include_mesh or not isinstance(shape, MeshShape)]) for group in sides])

    offsets = np.array([-100., -30., -5., 0., 5., 30., 100.]) * 1e-9
    plain = np.stack([sample(delta, True) for delta in offsets])
    compiled = jax.jit(jax.vmap(lambda delta: sample(delta, False)))(offsets)
    np.testing.assert_array_equal(compiled, np.delete(plain, 1, axis=2))
    left, right = plain[:, 0], plain[:, 1]
    ownership = left[:, :, None].astype(int) + right[:, None, :]
    flat = 3 if axis == 2 else 2
    np.testing.assert_array_equal(ownership[:, :flat, :flat], 1)
    assert (ownership >= 1).all()
    band = (4e-9 if graded else 10.5e-9) if plane else 1e-12
    np.testing.assert_array_equal(left[:, 0], offsets > band)


@pytest.mark.parametrize("build", [
    lambda c: Sphere(c, .003),
    lambda c: Cylinder(c, .003, .005, "z"),
    lambda c: PolylineWire(((c[0], c[1], c[2] - .003), (c[0], c[1], c[2] + .003)), .003),
], ids=["sphere", "rod", "wire"])
def test_a_round_body_centred_on_a_sample_is_symmetric(build):
    """Every cell centre on the surface belongs to the body, on the low and the high side."""
    from rfx.geometry.rasterize_grid import GridCoords, _sample_material_cells

    width = np.full(15, .001)
    nodes = np.arange(15) * .001
    lines = GridCoords(nodes, nodes, nodes, (15,) * 3)
    centres = GridCoords(*(nodes + .0005,) * 3, (15,) * 3)
    body = build((.0075,) * 3)
    cells = np.asarray(_sample_material_cells(body, lines, centres, cell_sizes=(width,) * 3))
    assert cells[4:11, 7, 7].all() and not cells[3, 7, 7] and not cells[11, 7, 7]
    np.testing.assert_array_equal(cells, cells[::-1])
    np.testing.assert_array_equal(cells, cells[:, ::-1])


class _Tube(Cylinder):
    def mask_on_coords(self, x, y, z, **width):
        bore = Cylinder(self.center, self.radius / 2, self.height, self.axis)
        return super().mask_on_coords(x, y, z, **width) & ~bore.mask_on_coords(x, y, z)


class _Shell(Sphere):
    def mask_on_coords(self, x, y, z):
        return super().mask_on_coords(x, y, z) & ~Sphere(self.center, self.radius / 2).mask_on_coords(x, y, z)


@pytest.mark.parametrize("graded", [False, True])
@pytest.mark.parametrize("shape", [_Tube((.006,) * 3, .004, .006), _Shell((.006,) * 3, .004)], ids=["tube", "shell"])
def test_a_subclass_that_draws_its_own_samples_keeps_its_hole(shape, graded):
    profile = {"dz_profile": np.array([1e-3] * 5 + [9e-4] * 2 + [1e-3] * 5)} if graded else {}
    for material in ("pec", "ceramic"):
        sim = Simulation(freq_max=5e9, domain=(.012, .012, 0. if graded else .012), dx=1e-3, boundary="pec", **profile)
        sim.add_material("ceramic", eps_r=4.)
        sim.add(shape, material=material)
        grid = sim._build_realized_grid()
        if material == "pec":
            filled = np.asarray(sim.conductor_mask())
        else:
            filled = np.asarray(sim._assemble_materials(grid)[0].eps_r if not graded
                                else sim._assemble_materials_nu(grid)[0].eps_r) > 2.
        assert filled.any() and not filled[5:7, 5:7, 5:7].any()


@pytest.mark.parametrize("axis,graded", [(0, False), (1, False), (2, False), (0, True), (1, True)])
@pytest.mark.parametrize("material", ["pec", "ceramic"])
def test_a_rod_drawn_to_a_wall_reaches_the_wall_the_grid_builds(axis, graded, material):
    """The domain is half a cell short of its last node, so its high face lies on a cell centre."""
    from rfx.runners.nonuniform import assemble_materials_nu

    cell, length = 2. ** -10, 12.5 * 2. ** -10
    widths = np.full(13, cell)
    widths[3:5] = .875 * cell, 1.125 * cell
    domain, centre = [12 * cell] * 3, [6 * cell] * 3
    domain[axis], centre[axis] = length, length / 2
    sim = Simulation(freq_max=5e9, domain=tuple(domain), dx=cell, boundary="pec", snap="declared",
                     **({f"d{'xyz'[axis]}_profile": widths} if graded else {}))
    sim.add_material("ceramic", eps_r=4.)
    sim.add(Cylinder(tuple(centre), 3 * cell, length, "xyz"[axis]), material=material)
    if material == "pec":
        filled = np.asarray(sim.conductor_mask())
    else:
        filled = np.asarray((assemble_materials_nu(sim, sim._build_nonuniform_grid()) if graded
                             else sim._assemble_materials(sim._build_grid()))[0].eps_r) > 2.
    assert filled.any(tuple(i for i in range(3) if i != axis))[:13].all()


@pytest.mark.parametrize("radius", [5e-3, 5.000001e-3])
def test_an_oblique_wire_keeps_the_centres_beside_its_tips(radius):
    """The centre lies square to the wire at its tip, 5 mm away, where the coordinates of the far end are large."""
    lines = (np.arange(12) + .5) * 1e-3, (np.arange(12) + .5) * 1e-3, np.array([5.5, 6.5, 7.5]) * 1e-3
    ends = ((255.14e-3, 189.23e-3, 6.5e-3), (3.5e-3, .5e-3, 6.5e-3))
    for points in (ends, ends[::-1]):
        assert np.asarray(_cells(PolylineWire(points, radius), *lines))[0, 4, 1]
        assert np.asarray(jax.jit(lambda r: _cells(PolylineWire(points, r), *lines))(np.float32(radius)))[0, 4, 1]


@pytest.mark.parametrize("far", [145, 132, 90])
def test_a_wire_tip_that_touches_a_centre_fills_it_from_either_end(far):
    cell = 1e-3
    lines = (np.arange(160) + .5) * cell, (np.arange(12) + .5) * cell, (np.arange(12) + .5) * cell
    ends = ((far * cell, 6.5 * cell, 6.5 * cell), (3.5 * cell, 6.5 * cell, 6.5 * cell))
    for points in (ends, ends[::-1]):
        plain = np.asarray(_cells(PolylineWire(points, 3 * cell), *lines))
        traced = np.asarray(jax.jit(lambda radius: _cells(PolylineWire(points, radius), *lines))(np.float32(3 * cell)))
        assert plain[0, 6, 6]
        np.testing.assert_array_equal(plain, traced)


@pytest.mark.parametrize("kind", ["sphere", "cylinder", "wire"])
def test_a_body_a_million_cells_wide_ends_at_the_drawn_cell(kind):
    cell = 2. ** -24
    lines = (np.arange(12) + .5) * cell, (np.arange(12) + .5) * cell, (np.arange(12) + .5) * cell
    centre = (4 * cell - 1., 6 * cell, 6 * cell)
    body = {"sphere": Sphere(centre, 1.), "cylinder": Cylinder(centre, 1., 1., "z"),
            "wire": PolylineWire(((centre[0], centre[1], -1.), (centre[0], centre[1], 1.)), 1.)}[kind]
    np.testing.assert_array_equal(np.flatnonzero(np.asarray(_cells(body, *lines)).any((1, 2))), range(4))


@pytest.mark.parametrize("radius", [0., .003])
def test_a_concrete_jax_radius_of_a_wire_compiles(radius):
    masks = []
    for value in (radius, jnp.float32(radius)):
        sim = Simulation(freq_max=5e9, domain=(.03, .016, .016), dx=1e-3, boundary="pec")
        sim.add(PolylineWire(((.008,) * 3, (.025, .008, .008)), value), material="pec")
        masks += [np.asarray(sim.conductor_mask()), np.asarray(jax.jit(sim.conductor_mask)())]
    assert masks[0].any() or radius == 0
    for other in masks[1:]:
        np.testing.assert_array_equal(masks[0], other)


def _bodies(number):
    c, r = (number(.006), number(.006), number(.006)), number(.0022)
    return {"sphere": Sphere(c, r), "cylinder": Cylinder(c, r, number(.005), "z"),
            "wire": PolylineWire(((.006, .006, .003), (.006, .006, .009)), r)}


@pytest.mark.parametrize("kind", ["sphere", "cylinder", "wire"])
@pytest.mark.parametrize("graded", [False, True])
def test_concrete_jax_inputs_give_the_same_samples_inside_a_compiled_call(kind, graded):
    steps = np.array([1e-3] * 5 + [8e-4, 1.2e-3] + [1e-3] * 5) if graded else np.full(12, 1e-3)
    nodes = np.append(0., np.cumsum(steps)).astype(np.float32)
    line = jnp.asarray(nodes)
    plain = np.asarray(_bodies(float)[kind].mask_on_coords(line, line, line))
    body = _bodies(jnp.float32)[kind]
    inside = jax.jit(lambda: body.mask_on_coords(line, line, line))()
    passed = jax.jit(body.mask_on_coords)(line, line, line)
    one_traced = jax.jit(lambda x: body.mask_on_coords(x, line, line))(line)
    assert plain.any()
    for other in (inside, passed, one_traced):
        np.testing.assert_array_equal(plain, other)
    profile = {"dz_profile": steps} if graded else {}
    masks = []
    for number in (float, jnp.float32):
        sim = Simulation(freq_max=5e9, domain=(.012, .012, 0. if graded else .012), dx=1e-3, boundary="pec", **profile)
        sim.add_material("lossy", eps_r=4., sigma=1.)
        sim.add(_bodies(number)[kind], material="lossy")
        mask = lambda: sim.conductor_mask(sigma_threshold=.5)
        masks += [np.asarray(mask()), np.asarray(jax.jit(mask)())]
    assert masks[0].any()
    for other in masks[1:]:
        np.testing.assert_array_equal(masks[0], other)


def test_a_query_of_one_plane_has_the_tolerance_of_the_whole_query():
    """The rod ends 0.001 cells before the plane, one metre from the origin."""
    cell = 2. ** -10
    along, beside = (np.arange(990, 1006) + .5) * cell, (np.arange(12) + .5) * cell
    rod = Cylinder((996.5 * cell, 6 * cell, 6 * cell), 3 * cell, 7.998 * cell, "x")
    assert not np.asarray(rod.mask_on_coords(along, beside, beside))[10].any()
    assert not np.asarray(rod.mask_on_coords(along[10:11], beside, beside)).any()


def test_a_cylinder_of_negative_height_is_empty():
    line = (np.arange(16) + .5) * 1e-3
    assert not np.asarray(_cells(Cylinder((8e-3,) * 3, 3e-3, -8e-3, "x"), line, line, line)).any()


@pytest.mark.parametrize("cells", [100, 124, 201])
def test_a_long_rod_keeps_its_ends_when_its_centre_is_traced(cells):
    cell = 1e-3
    line = (np.arange(cells + 6) + .5) * cell
    side = (np.arange(8) + .5) * cell

    def cover(centre, line):
        return _cells(Cylinder((centre, 4 * cell, 4 * cell), 2 * cell, cells * cell, "x"), line, side, side)

    middle = (.5 + cells / 2) * cell
    for filled in (np.asarray(cover(middle, line)), np.asarray(jax.jit(cover)(middle, jnp.asarray(line, jnp.float32)))):
        np.testing.assert_array_equal(np.flatnonzero(filled.any((1, 2))), np.arange(cells + 1))


def test_opposite_samples_far_apart_share_one_band():
    """Both samples lie outside a disk of 800 cells by the same 0.0006 cells."""
    cell = 2. ** -10
    along = (np.array([4, 5, 6, 1602, 1603, 1604]) + .5) * cell
    beside = (np.arange(802, 808) + .5) * cell
    disk = Cylinder((804.5 * cell, 804.5 * cell, 2 * cell), 800 * cell, 4 * cell)
    widths = tuple(np.full(6, cell) for _ in range(3))
    filled = np.asarray(disk._mask_on_cells((along, beside, beside[:6] * 0 + 2 * cell), widths))[..., 0]
    np.testing.assert_array_equal(filled, filled[::-1])
