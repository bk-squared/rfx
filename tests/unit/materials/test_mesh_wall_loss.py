"""The wall resistance of imported metal follows its triangles."""
import numpy as np
import pytest

from rfx import Box, Cylinder, MeshShape, OrientedBox, Simulation, Sphere
from rfx.geometry.rasterize_grid import centres_from_uniform_grid
from rfx.model.stair_area import drawn_normals, stair_area, states_normals
from tests.unit.materials.test_wall_loss_drawn_surface import H, conductance, wire_loss

trimesh = pytest.importorskip("trimesh")
CENTRE = np.array([12.17, 11.86, 12.31]) * H


def imported(path, mesh, centre=CENTRE):
    mesh.export(path)
    return MeshShape.from_file(path, scale=1., translate=centre)


def stairs(*shapes):
    grid = Simulation(freq_max=20e9, domain=(24 * H,) * 3, dx=H, boundary="pec", snap="declared")._build_grid()
    lines = centres_from_uniform_grid(grid)[:3]
    metal = np.logical_or.reduce([np.asarray(shape.mask_on_coords(*lines)) for shape in shapes])
    for axis in range(3):
        yield axis, grid, metal ^ np.roll(metal, 1, axis), metal


@pytest.mark.parametrize("ball", [False, True], ids=["rod", "ball"])
def test_stl_stairs_have_the_area_of_round_metal(tmp_path, ball):
    radius, height = 8.2 * H, 14 * H
    if ball:
        mesh = trimesh.creation.icosphere(subdivisions=4, radius=radius)
        reference = Sphere(tuple(CENTRE), radius)
    else:
        mesh = trimesh.creation.cylinder(radius, height, sections=128)
        reference = Cylinder(tuple(CENTRE), radius, height)

    def total(body):
        return sum(stair_area([body], a, g, f, m)[f].sum() for a, g, f, m in stairs(body))

    assert total(imported(tmp_path / "round.stl", mesh)) == pytest.approx(total(reference), rel=.005)


def test_stl_facet_normals_match_the_rotated_box(tmp_path):
    size = np.array([11., 8., 14.]) * H
    transform = trimesh.transformations.rotation_matrix(.58, [1., 2., 3.])
    bar = OrientedBox(tuple(CENTRE), tuple(size), transform[:3, :3])
    mesh = imported(tmp_path / "bar.stl", trimesh.creation.box(size, transform=transform))
    for args in stairs(mesh):
        np.testing.assert_allclose(drawn_normals([mesh], *args), drawn_normals([bar], *args), atol=1e-6, rtol=0.)


def test_two_touching_meshes_lose_as_one_bar():
    transform = trimesh.transformations.rotation_matrix(.61, [2., 3., 1.])
    transform[:3, 3] = CENTRE
    size = np.array([12., 8., 13.]) * H
    bar = OrientedBox(tuple(CENTRE), tuple(size), transform[:3, :3])
    halves = tuple(MeshShape(trimesh.creation.box(size * [.5, 1., 1.], transform=transform)
                             .apply_translation(sign * size[0] * transform[:3, 0] / 4)) for sign in (-1, 1))
    expected = conductance(bar, (24,) * 3)[0]
    np.testing.assert_allclose(conductance(halves, (24,) * 3)[0], expected, rtol=1e-6)


def test_a_cut_ending_on_the_line_through_a_stair_is_hidden():
    """The x line meets the outer face and both sides of the cut at once. The cut faces it more directly."""
    h = 1 / 1024
    transform = np.array([[.8, -.6, 0., 0.], [.6, .8, 0., 0.], [0., 0., 1., 0.], [0., 0., 0., 1.]])
    grid = Simulation(freq_max=20e9, domain=(22 * h,) * 3, dx=h, boundary="pec", snap="declared")._build_grid()
    halves = []
    for side in (-1, 1):
        transform[:3, 3] = h * (np.array([10.125, 8.5, 9.3]) + side * 2 * transform[:3, 0])
        halves.append(MeshShape(trimesh.creation.box(np.array([4., 10., 10.]) * h, transform=transform)))
    lines = centres_from_uniform_grid(grid)[:3]
    metal = np.logical_or.reduce([np.asarray(shape.mask_on_coords(*lines)) for shape in halves])
    facets = np.zeros_like(metal)
    facets[7, 12, 7] = facets[13, 4, 7] = True
    np.testing.assert_allclose(drawn_normals(halves, 0, grid, facets, metal), [[.6, .8, 0.]] * 2, atol=1e-12)


def test_stl_wire_loss_in_a_square_shield(tmp_path):
    n = 8
    centre = (3 * n * H, 3 * n * H, 2 * H)
    wire = imported(tmp_path / "wire.stl", trimesh.creation.cylinder(n * H, 4 * H, sections=256), centre)
    assert wire_loss(wire, n) == pytest.approx(wire_loss(Cylinder(centre, n * H, 4 * H), n), rel=.01)


CELL = 1e-3


def in_cells(path, *parts):
    trimesh.util.concatenate(list(parts)).export(path)
    return MeshShape.from_file(path, scale=CELL)


def prism(*corners, z=(4, 20)):
    return trimesh.convex.convex_hull([[x, y, end] for x, y in corners for end in z])


def test_metal_inside_changes_no_loss(tmp_path):
    """An edge of the inner box lies in the slope, on lines through the cells. Its faces are buried there."""
    slope = in_cells(tmp_path / "slope.stl", prism((3, 4), (5.5, 4), (19.5, 18), (3, 18)))
    inner = in_cells(tmp_path / "inner.stl", trimesh.creation.box([5, 5, 10]).apply_translation([9.5, 13, 12]))
    alone = conductance(slope, (24,) * 3, h=CELL)[0]
    flat = conductance(Box((.006,) * 3, (.018,) * 3), (24,) * 3, h=CELL)[0].max()
    assert np.isclose(alone, 2**.5 * flat, rtol=1e-6).sum() > 100
    box = Box((.007, .0105, .007), (.012, .0155, .017))
    for metal in (inner, box):
        np.testing.assert_array_equal(conductance(slope, (24,) * 3, h=CELL, first=(metal,))[0], alone)


@pytest.mark.parametrize("rise,y0,end,y,x,cells", [
    (.5, 8, 17, 12.5 + 2**-16, 14.25 + 1.5 * 2**-16, (28, 24, 28)),
    (.2, 133, 138, 135.5 + 2**-12, 16.25 + .00116, (32, 142, 28)),
], ids=["near the origin", "142 cells from it"])
def test_metal_a_rounding_below_a_slope_changes_no_loss(tmp_path, rise, y0, end, y, x, cells):
    """The buried box ends 1e-5 to 1e-3 of a cell behind the slope, where the rasteriser moves the lines of the box."""
    start, top = x - (y - y0) / rise - 1e-5, end - .5
    corners = (2, y0), (start, y0), (start + (end - y0) / rise, end), (2, end)
    slope = in_cells(tmp_path / "slope.stl", prism(*corners, z=(3, 23)))
    box = trimesh.creation.box([x - 7, top - y, 14]).apply_translation([(7 + x) / 2, (y + top) / 2, 13])
    alone = conductance(slope, cells, h=CELL)[0]
    flat = conductance(Box((.006,) * 3, (.018,) * 3), (24,) * 3, h=CELL)[0].max()
    assert np.isclose(alone, (1 + rise) / np.hypot(1, rise) * flat, rtol=1e-5).sum() > 100
    for inner in (in_cells(tmp_path / "inner.stl", box), Box((.007, y * CELL, .006), (x * CELL, top * CELL, .02))):
        np.testing.assert_array_equal(conductance(slope, cells, h=CELL, first=(inner,))[0], alone)


def test_a_mesh_in_line_with_a_slope_changes_no_loss(tmp_path):
    """The edges of an imported box 7 mm away lie on the lines through some facets of a turned bar, drawn or imported.

    One line passes 1e-5 of a cell from an edge of the bar and may read either face of the imported one: four edges.
    """
    turn, tilt = np.radians(20), np.radians(25)
    rotation = (np.array([[np.cos(turn), -np.sin(turn), 0], [np.sin(turn), np.cos(turn), 0], [0, 0, 1]])
                @ np.array([[1, 0, 0], [0, np.cos(tilt), -np.sin(tilt)], [0, np.sin(tilt), np.cos(tilt)]]))
    cells, pose = (38, 28, 26), np.eye(4)
    pose[:3, :3], pose[:3, 3] = rotation, (16, 13, 10.8)
    bar = OrientedBox((.016, .013, .0108), (.006, .008, .012), rotation)
    imported_bar = in_cells(tmp_path / "bar.stl", trimesh.creation.box([6, 8, 12], transform=pose))
    corners = np.array([[28, 4, 4], [33, 14.5, 22]])
    far = in_cells(tmp_path / "far.stl", trimesh.creation.box(corners[1] - corners[0]).apply_translation(corners.mean(axis=0)))
    drawn = conductance(bar, cells, h=CELL, first=(Box(*map(tuple, corners * CELL)),))[0]
    np.testing.assert_array_equal(conductance(bar, cells, h=CELL, first=(far,))[0], drawn)
    read = conductance(imported_bar, cells, h=CELL, first=(far,))[0]
    assert np.sum(~np.isclose(read, drawn, rtol=2e-5)) <= 4 < np.sum(drawn != 0) / 200


def test_an_imported_rib_whose_top_a_file_rounds_past_a_cell_centre_leaves_the_slope_beside_it(tmp_path):
    """Single precision stores 2.7 mm, 13.5 cells of 0.2 mm, a rounding above the centre of a cell.

    A numpy warning on the way would reach the user as a preflight notice.
    """
    slope = trimesh.convex.convex_hull([[x, y, z] for x, y in ((5, 4), (25, 4), (25, 20), (5, 10)) for z in (4, 20)])
    corners = np.array([[7, 6, 7], [23, 26, 13.5]])
    rib = trimesh.creation.box(bounds=(corners * .2).tolist())
    plate, cells = in_cells(tmp_path / "plate.stl", slope), (30, 30, 24)
    rib.export(tmp_path / "rib.stl")
    imported = MeshShape.from_file(tmp_path / "rib.stl", scale=5 * CELL)
    assert imported.bounding_box()[1][2] > 13.5 * CELL
    drawn, edges = conductance(plate, cells, h=CELL, first=(Box(*map(tuple, corners * CELL)),))
    with np.errstate(divide="raise", invalid="raise"):
        read, same = conductance(plate, cells, h=CELL, first=(imported,))
    assert all(map(np.array_equal, edges, same))
    np.testing.assert_allclose(read, drawn, rtol=2e-5)
    flat = conductance(Box((.006,) * 3, (.018,) * 3), (24,) * 3, h=CELL)[0].max()
    assert np.isclose(drawn, 1.5 / 1.25**.5 * flat, rtol=1e-5).sum() > 100


def test_a_mesh_elsewhere_changes_no_loss(tmp_path):
    """A turned bar and an imported one far from it lose together what each loses alone, drawn without a file."""
    turn = np.array([(.8, .6, 0), (-.48, .64, .6), (.36, -.48, .8)]).T
    bar = OrientedBox((.01492, .0129398, .0101), (.01, .008, .01), turn)
    drawn = OrientedBox((.02703, .00611, .00607), (.004, .003, .004), turn.T)
    pose = np.eye(4)
    pose[:3, :3], pose[:3, 3] = turn.T, np.array(drawn.center) / CELL
    far = in_cells(tmp_path / "far.stl", trimesh.creation.box([4, 3, 4], transform=pose))
    alone, of_far = (conductance(shape, (32, 24, 24), h=CELL)[0] for shape in (bar, drawn))
    together = conductance((bar, far), (32, 24, 24), h=CELL)[0]
    assert not np.any((alone != 0) & (of_far != 0))
    np.testing.assert_allclose(together, alone + of_far, rtol=2e-5)


def test_a_mesh_a_nanometre_inside_a_rod_changes_no_loss():
    """An edge of the imported box runs along a line of cell centres, a nanometre below the rod's surface."""
    rod = Cylinder((.0195, .0145, .012), (73**.5 + 1e-6) * CELL, .016, "z")
    inside = MeshShape(trimesh.creation.box(bounds=[[11.5, 11.5, 6], [16, 16, 18]]).apply_scale(CELL))
    alone, together = (conductance(rod, (32, 28, 24), h=CELL, first=first)[0] for first in ((), (inside,)))
    np.testing.assert_allclose(together, alone, rtol=2e-5)


def hull(*corners):
    return MeshShape(trimesh.convex.convex_hull(corners).apply_scale(CELL))


@pytest.mark.parametrize("touch", ["corner", "corner of a box", "edge"])
def test_metal_that_touches_a_face_from_inside_changes_no_loss(touch):
    """At a cell centre: a corner on a face of slope 1/512 along the line, and an edge along the cells' diagonal."""
    if touch == "edge":
        outer = hull(*((x, y, z) for x in (4, 24) for z in (8, 18) for y in (z + (x - 14) / 2, 26)))
        inside, cells, area = hull(*((x, y, z) for x in (7, 14) for z in (10, 16) for y in (z, 20))), (30,) * 3, 5 / 3
    else:
        outer = hull(*((x, y, z) for x in (4, 19) for z in (9, 16)
                       for y in (12.5 + (x - 12) / 512 - 2 * (z - 12.5), 22)))
        inside = Box((.007, .0125, .0125), (.011999995, .017, .015))
        if touch == "corner":
            inside = MeshShape(trimesh.creation.box(bounds=[[7, 12.5, 12.5], [12, 17, 15]]).apply_scale(CELL))
        cells, area = (26,) * 3, (1 / 512 + 1 + 2) / (512**-2 + 1 + 4)**.5
    alone, together = (conductance(outer, cells, h=CELL, first=first)[0] for first in ((), (inside,)))
    flat = conductance(Box((.006,) * 3, (.018,) * 3), (24,) * 3, h=CELL)[0].max()
    assert np.isclose(alone, area * flat, rtol=1e-5).sum() > 100
    np.testing.assert_allclose(together, alone, rtol=2e-5)


@pytest.mark.parametrize("scene", ["shape behind a line", "crossing edges", "line beside in metal"])
def test_metal_that_a_line_does_not_meet_first_changes_no_loss(scene):
    """A box that ends where lines to a slope start; two edges that cross at a cell centre in a face, each along lines
    of slope 0.37; and a box whose edge lies on a line, with lines beside it that start in the outer metal."""
    solid, cells = trimesh.convex.convex_hull, (32, 28, 26)
    if scene == "shape behind a line":
        parts = [trimesh.creation.box(bounds=[[2, 4, 3], [10.5, 24, 12.5]]),
                 solid([(x, y, z) for y in (4, 24) for z in (4, 20) for x in (17.5 - z / 2, 26)])]
        inside, area = (Box((.004, .006, .005), (.0105, .022, .0125)),), 3 / 5**.5
    elif scene == "crossing edges":
        def top(u, v):
            return 28 + u - v, u + 16.5, v + 16.5
        parts = [solid([p for u in (-11.5, 12.5) for v in (-11.5, 11.5) for p in ((2, *top(u, v)[1:]), top(u, v))])]
        inside, cells, area = [], (56, 34, 34), 3**.5
        for turned, wide in ((False, 4), (True, 3)):
            corners = []
            for along in (-10, 10):
                for across in (-wide, 0, wide):
                    u, v = (across - .37 * along, along) if turned else (along, across + .37 * along)
                    x, y, z = top(u, v)
                    corners += [(6, y, z), (x - abs(across), y, z)]
            inside.append(hull(*corners))
    else:
        parts = [solid([(x, y, z + (y - y0) * rise) for x in xs for y in (y0, y1) for z in zs])
                 for xs, y0, y1, zs, rise in (((6, 15.25), 3.5, 12, (5.5, 10.5), -.5),
                                              ((8.5, 14.5), 8, 11.5, (2.5, 6.5), .5))]
        inside, cells, area = (Box((.0115, .0095, .00475), (.0145, .0105, .007)),), (20,) * 3, 3 / 5**.5
    outer = MeshShape(trimesh.util.concatenate(parts).apply_scale(CELL))
    alone, together = (conductance(outer, cells, h=CELL, first=first)[0] for first in ((), inside))
    flat = conductance(Box((.006,) * 3, (.018,) * 3), (24,) * 3, h=CELL)[0].max()
    assert np.isclose(alone, area * flat, rtol=1e-5).sum() > 40
    np.testing.assert_allclose(together, alone, rtol=2e-5)


@pytest.mark.parametrize("mode", ["2d_tmz", "2d_tez"])
def test_a_two_dimensional_file_loses_as_its_section_at_any_height(mode):
    """A turned bar in a model of one layer: the file with its middle or its upper end near the plane, and the bar."""
    turn, size = np.array([(.8, -.6, 0), (.6, .8, 0), (0, 0, 1)]), [14.1, 10.1, 8]
    pose = np.eye(4)
    pose[:3, :3], pose[:2, 3] = turn, 15
    drawn = conductance(OrientedBox((.015, .015, 0), np.multiply(size, CELL), turn), (30, 30, 1), h=CELL, mode=mode)[0]
    for height in (0, -3.75):
        pose[2, 3] = height
        bar = MeshShape(trimesh.creation.box(size, transform=pose).apply_scale(CELL))
        np.testing.assert_allclose(conductance(bar, (30, 30, 1), h=CELL, mode=mode)[0], drawn, rtol=2e-5)


def test_a_centre_that_the_rasteriser_moves_keeps_the_slope(tmp_path):
    """A face of the second solid lies 2e-5 of a cell beside the cell centres, which are then taken to lie on it."""
    slope = prism((6.00002, 4), (21, 4), (21, 17), (19.00002, 17))
    body = in_cells(tmp_path / "two.stl", slope, trimesh.creation.box([3, 3, 5]).apply_translation([14.00002, 20, 10]))
    grid = Simulation(freq_max=20e9, domain=(24 * CELL,) * 3, dx=CELL, boundary="pec", snap="declared")._build_grid()
    metal = np.asarray(body.mask_on_coords(*centres_from_uniform_grid(grid)[:3]))
    facets = metal ^ np.roll(metal, 1, 0)
    facets[19:] = facets[:, 17:] = False
    np.testing.assert_allclose(drawn_normals([body], 0, grid, facets, metal), [[.5**.5, .5**.5, 0.]] * facets.sum(),
                               atol=1e-6)


def test_a_closed_file_with_a_needle_is_read(tmp_path):
    """Seen along x the first triangle has an area of 1e-20 m2, which float64 rounds to zero."""
    h = 1 / 1024
    needle = """v 0.00390625 0.020996093750522235 0.020996093750426402
v 0.0048828125 0.0034179687505222316 0.003417968750426402
v 0.013671875 0.0043945312505222324 0.004394531250426402
v 0.0087890625 0.017578125 0.0048828125
f 1 2 3
f 1 4 2
f 2 4 3
f 1 3 4
"""
    path = tmp_path / "needle.obj"
    path.write_text(needle)
    body = MeshShape.from_file(path, scale=1.)
    points = 1024 * np.array([line.split()[1:] for line in needle.splitlines() if line[0] == "v"], dtype=float)
    faces = np.array([line.split()[1:] for line in needle.splitlines() if line[0] == "f"], dtype=int) - 1
    outward = np.array([np.cross(points[q] - points[p], points[r] - points[p]) for p, q, r in faces])
    outward = np.abs(outward / np.linalg.norm(outward, axis=1)[:, None])
    grid = Simulation(freq_max=20e9, domain=(24 * h,) * 3, dx=h, boundary="pec", snap="declared")._build_grid()
    metal = np.asarray(body.mask_on_coords(*centres_from_uniform_grid(grid)[:3]))
    for axis in range(3):
        found = drawn_normals([body], axis, grid, metal ^ np.roll(metal, 1, axis), metal)
        assert len(found) > 100
        np.testing.assert_allclose(np.abs(found[:, None] - outward).max(axis=2).min(axis=1), 0., atol=1e-6)


def test_an_open_mesh_does_not_state_its_normals():
    """A closed cube has the stairs' loss exactly. An open one keeps the notice, though its faces lie along the mesh."""
    mesh = trimesh.creation.box([8, 8, 8]).apply_translation([12, 12, 12]).apply_scale(CELL)
    whole = MeshShape(mesh.copy())
    mesh.update_faces(np.arange(len(mesh.faces)) != 0)
    for shape, codes in ((whole, []), (MeshShape(mesh, validate=False), ["wall_loss_staircase"])):
        assert states_normals(shape) == (not codes)
        sim = Simulation(freq_max=20e9, domain=(24 * CELL,) * 3, dx=CELL, boundary="pec", snap="declared")
        sim.add(shape, material="pec")
        sim.add_wall_loss(shape=shape, sigma_bulk=5.8e7, f0=10e9)
        sim.add_source((.004,) * 3, "ez", amplitude_kind="field")
        sim.add_probe((.005,) * 3, "ez")
        assert [f.code for f in sim.preflight() if f.code == "wall_loss_staircase"] == codes
