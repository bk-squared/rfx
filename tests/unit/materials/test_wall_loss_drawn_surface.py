"""The loss of round and slanted metal is that of the drawn surface, not of the stairs the mesh makes of it."""
import numpy as np
import pytest
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from rfx import Box, Cylinder, OrientedBox, PolylineWire, Simulation, Sphere
from rfx.boundaries.spec import BoundarySpec
from rfx.model.conductors import realized_conductors
from rfx.model.stair_area import stair_area
from rfx.model.wall_loss import build_wall_operator

MU0 = 4e-7 * np.pi
F0 = 10e9
RS = 0.02
SIGMA = np.pi * F0 * MU0 / RS**2
H = 0.5e-3


def conductance(shape, cells, boundary="pec", h=H, lossless=(), first=(), **mesh):
    """The operator's conductivity and the metal's edges, uniform or graded, in a closed box; one shape or several.

    ``first`` and ``lossless`` are perfect metal, drawn before and after them.
    """
    domain = tuple(n * h for n in cells)
    sim = Simulation(freq_max=20e9, domain=domain, dx=h, boundary=boundary, snap="declared", **mesh)
    for body in first:
        sim.add(body, material="pec")
    for body in shape if isinstance(shape, tuple) else (shape,):
        sim.add(body, material="pec")
        sim.add_wall_loss(shape=body, sigma_bulk=SIGMA, f0=F0)
    for body in lossless:
        sim.add(body, material="pec")
    graded = any(name.endswith("_profile") for name in mesh)
    grid = sim._build_nonuniform_grid() if graded else sim._build_grid()
    flat = (False, False, True) if getattr(grid, "is_2d", False) else None
    root = realized_conductors(sim, grid, nonuniform=graded, periodic=flat)
    return (np.asarray(build_wall_operator(sim, root, None, lane="contract").sigma_sheet, dtype=np.float64),
            [np.asarray(e) for e in root.edges])


def turned(shape_angle, centre, size):
    c, s = np.cos(shape_angle), np.sin(shape_angle)
    return OrientedBox(centre, size, ((c, -s, 0.0), (s, c, 0.0), (0.0, 0.0, 1.0)))


def static_line(sigma, metal):
    """Current of each edge along z, the metal at 1 V in a grounded box, from the five-point equations of the mesh."""
    free = ~metal
    free[[0, -1]] = free[:, [0, -1]] = False
    number = np.full(free.shape, -1)
    number[free] = np.arange(free.sum())
    rows, cols, vals, rhs = [], [], [], np.zeros(free.sum())
    i, j = np.nonzero(free)
    rows.append(number[i, j]), cols.append(number[i, j]), vals.append(np.full(i.size, 4.0))
    for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        other = number[i + di, j + dj]
        rows.append(number[i, j][other >= 0]), cols.append(other[other >= 0]), vals.append(-np.ones((other >= 0).sum()))
        np.add.at(rhs, number[i, j], metal[i + di, j + dj] * 1.0)
    matrix = sp.csc_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))))
    volts = metal * 1.0
    volts[free] = spla.spsolve(matrix, rhs)
    current = np.zeros(metal.shape)
    current[1:-1, 1:-1] = (4 * volts[1:-1, 1:-1] - volts[2:, 1:-1] - volts[:-2, 1:-1]
                           - volts[1:-1, 2:] - volts[1:-1, :-2])
    current[~metal] = 0.0
    assert (sigma[np.abs(current) > 1e-9] > 0).all()
    return current


def wire_loss(shape, n):
    """Loss of the line's own current over that of the same current spread evenly around the drawn circle."""
    sigma, edges = conductance(shape, (6 * n, 6 * n, 4))
    metal, sheet = edges[2][:, :, 2], sigma[2][:, :, 2]
    current = static_line(sheet, metal)
    on = np.abs(current) > 1e-9
    return float((current[on]**2 / (sheet[on] * H * H)).sum() * 2 * np.pi * n * H / RS / current.sum()**2)


@pytest.mark.parametrize("kind", ["cylinder", "wire", "off its nodes"])
def test_a_round_wire_loses_what_its_circle_loses(kind):
    """The current runs along the wire. The plain stairs go to 4 / pi, and 2.3.1 did not settle either."""
    def drawn(n):
        centre = [3 * n * H + (0.31 * H if kind == "off its nodes" else 0.0), 3 * n * H]
        if kind == "wire":
            return PolylineWire(((*centre, 0.0), (*centre, 4 * H)), n * H)
        return Cylinder((*centre, 2 * H), n * H, 4 * H)
    ratios = np.array([wire_loss(drawn(n), n) for n in (4, 8, 16)])
    assert (np.diff(np.abs(ratios - 1)) < 0).all(), ratios
    assert abs(ratios[-1] - 1) < 0.05, ratios


@pytest.mark.parametrize("slope", [(1, 3), (1, 1), (3, 4), (0, 1)])
def test_the_resistance_across_a_slanted_face_is_that_of_the_drawn_face(slope):
    """A current across the axis meets one stair after another. Two widths of a bar differ by faces without corners."""
    def around(repeats):
        width = repeats * np.hypot(*slope) * H
        bar = turned(np.arctan2(*slope), (30 * H, 30 * H, 2 * H), (width, width, 8 * H))
        sigma, _ = conductance(bar, (60, 60, 4))
        return sum(float((1 / s[:, :, 2][s[:, :, 2] > 0]).sum()) for s in sigma[:2]), 4 * width
    step = max(2, 2 * round(8 / np.hypot(*slope)))
    (less, narrow), (more, wide) = around(step), around(2 * step)
    assert more - less == pytest.approx((wide - narrow) * RS, rel=1e-5)


def sphere_loss(n):
    """Loss of a metal sphere in a uniform field over the closed form 6 pi Rs H^2 a^2, from the mesh's own equations.

    The potential sits at the cell centres, a face that touches metal carries no flux, and the current of an edge on
    the metal is the field around it. The walls hold the applied potential, so they mirror the sphere's dipole, along z
    with its sign and across x and y against it. Those images, summed at the sphere, lower its field in a box of five
    radii to 1 / (1 + total / 250) of the applied one.
    """
    m, n_y, k = np.ogrid[-4:5, -4:5, -200:201]
    apart = (m**2 + n_y**2 + k**2).astype(float)
    apart[4, 4, 200] = np.inf
    images = ((-1.0)**(m + n_y) * (3 * k**2 / apart - 1) / apart**1.5).sum()
    enclosed = 1 / (1 + images / 250)**2
    size = 5 * n
    sigma, _ = conductance(Sphere((size * H / 2,) * 3, n * H), (size,) * 3)
    x = np.arange(size) + 0.5 - size / 2
    metal = (x[:, None, None]**2 + x[None, :, None]**2 + x[None, None, :]**2) <= n**2
    number = np.full(metal.shape, -1)
    number[~metal] = np.arange((~metal).sum())
    applied = np.broadcast_to(x[None, None, :], metal.shape)
    rows, cols, vals = [], [], []
    rhs, diagonal = np.zeros((~metal).sum()), np.zeros((~metal).sum())
    for axis in range(3):
        for step in (1, -1):
            other = np.roll(number, -step, axis)
            edge = np.zeros(metal.shape, dtype=bool)
            np.moveaxis(edge, axis, 0)[-1 if step == 1 else 0] = True
            joined = ~metal & ~edge & (other >= 0)
            rows.append(number[joined]), cols.append(other[joined]), vals.append(-np.ones(joined.sum()))
            np.add.at(diagonal, number[joined], 1.0)
            outer = ~metal & edge
            np.add.at(diagonal, number[outer], 1.0)
            np.add.at(rhs, number[outer], applied[outer] + (step if axis == 2 else 0))
    rows.append(np.arange(diagonal.size)), cols.append(np.arange(diagonal.size)), vals.append(diagonal)
    matrix = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))))
    solved, info = spla.cg(matrix, rhs, x0=applied[~metal], rtol=1e-8, M=sp.diags(1 / diagonal))
    assert info == 0
    potential = np.zeros(metal.shape)
    potential[~metal] = solved
    field = []
    for axis in range(3):
        beside = np.take(metal, range(1, size), axis) | np.take(metal, range(size - 1), axis)
        inner = np.diff(potential, axis=axis) * ~beside
        field.append(np.pad(inner, [(1, 1) if a == axis else (0, 0) for a in range(3)]))
    lost = 0.0
    for c in range(3):
        a, b = (c + 1) % 3, (c + 2) % 3
        around = (field[b] - np.roll(field[b], 1, a))[tuple(slice(0, size) for _ in range(3))]
        around = around - (field[a] - np.roll(field[a], 1, b))[tuple(slice(0, size) for _ in range(3))]
        sheet = sigma[c][:size, :size, :size]
        on = sheet > 0
        lost += float((around[on]**2 * H / sheet[on]).sum())
    return lost / (6 * np.pi * RS * (n * H)**2) / enclosed


def test_a_sphere_in_a_uniform_field_loses_what_its_drawn_surface_loses():
    """The plain stairs lose 1.5 times as much on every mesh."""
    ratios = np.array([sphere_loss(n) for n in (3, 6, 12)])
    assert (np.diff(np.abs(ratios - 1)) < 0).all(), ratios
    assert abs(ratios[-1] - 1) < 0.03, ratios


def factors(monkeypatch, *args, **kwargs):
    """What the drawn surface multiplies each lossy edge's conductance by, for each field component."""
    now, _ = conductance(*args, **kwargs)
    with monkeypatch.context() as patch:
        patch.setattr("rfx.model.wall_loss.stair_area", lambda *a: None)
        plain, _ = conductance(*args, **kwargs)
    return [np.where(p > 0, a / np.where(p > 0, p, 1.0), 0.0) for a, p in zip(now, plain)], now


@pytest.mark.parametrize("periods", [-3, -1, 2])
def test_a_rod_moved_by_whole_periods_loses_the_same(periods):
    sides = BoundarySpec(x="periodic", y="pec", z="pec")
    here, _ = conductance(Cylinder((1e-3, 10e-3, 8e-3), 4e-3, 16e-3), (20, 20, 16), sides, 1e-3)
    moved, _ = conductance(Cylinder((1e-3 + periods * 20e-3, 10e-3, 8e-3), 4e-3, 16e-3), (20, 20, 16), sides, 1e-3)
    np.testing.assert_allclose(moved, here, rtol=1e-6)


@pytest.mark.parametrize("mode", ["2d_tmz", "2d_tez"])
def test_a_two_dimensional_bar_ignores_its_drawn_height(mode, monkeypatch):
    turn = ((0.8, -0.6, 0.0), (0.6, 0.8, 0.0), (0.0, 0.0, 1.0))
    found = [factors(monkeypatch, OrientedBox((15e-3, 15e-3, z), (14.1e-3, 14.1e-3, 8e-3), turn), (30, 30, 1),
                     "cpml", 1e-3, mode=mode) for z in (0.0, -3.88e-3)]
    np.testing.assert_array_equal(found[0][1], found[1][1])
    slanted = np.concatenate([f[f > 0] for f in (found[0][0][2:] if mode == "2d_tmz" else found[0][0][:2])])
    assert slanted.size
    np.testing.assert_allclose(slanted, 1.4, rtol=1e-5)


def test_the_rim_of_a_slanted_box_is_half_its_flat_end_and_half_its_side(monkeypatch):
    """A height that realizes the same cells changes nothing, and the flat end keeps the area of its cells."""
    turn = ((0.8, -0.6, 0.0), (0.6, 0.8, 0.0), (0.0, 0.0, 1.0))
    found = [factors(monkeypatch, OrientedBox((8e-3, 8e-3, 6e-3 + dz), (8.1e-3, 8.1e-3, 4e-3), turn), (32, 32, 24))
             for dz in (0.0, 0.19e-3, -0.19e-3)]
    for other in found[1:]:
        np.testing.assert_array_equal(found[0][1], other[1])
    end = np.concatenate([f[:, :, 8][f[:, :, 8] > 0] for f in found[0][0][:2]])
    side = np.concatenate([f[:, :, 10][f[:, :, 10] > 0] for f in found[0][0][:2]])
    np.testing.assert_allclose(side, 1.4, rtol=1e-5)
    assert set(np.round(end, 4)) == {1.0, 1.2}


def test_a_bent_wire_loses_the_same_drawn_from_either_end():
    h = 1 / 1024
    line = tuple(tuple(c * h for c in p) for p in ((6, 16, 16), (16, 16, 16), (22, 24, 16)))
    one, _ = conductance(PolylineWire(line, 3.1 * h), (32, 32, 32), h=h)
    other, _ = conductance(PolylineWire(line[::-1], 3.1 * h), (32, 32, 32), h=h)
    np.testing.assert_allclose(one, other, rtol=1e-6)


def test_points_added_to_a_wire_change_no_loss():
    """A segment's round ends lie inside the wire and are no part of its surface."""
    h = 1 / 1024
    corners = [(7, 7, 12), (25, 7, 12), (25, 25, 12), (7, 25, 12), (7, 7, 12)]
    more = [corners[0], (16, 7, 12), *corners[1:]]
    for one, other in (([(12, 12, 0), (12, 12, 24)], [(12, 12, z) for z in range(25)]), (corners, more)):
        few, many = (conductance(PolylineWire(tuple(tuple(c * h for c in p) for p in line), 3.3 * h),
                                 (32, 32, 24), h=h)[0] for line in (one, other))
        np.testing.assert_array_equal(few, many)


def test_a_wire_closed_through_a_period_has_no_ends():
    sides = BoundarySpec(x="pec", y="pec", z="periodic")
    found = [conductance(PolylineWire(((8e-3, 8e-3, z), (8e-3, 8e-3, z + 24e-3)), 3.4e-3), (16, 16, 24), sides, 1e-3)[0]
             for z in (0.0, 8e-3)]
    np.testing.assert_array_equal(*found)
    along = found[0][2][:, :, :24]
    np.testing.assert_allclose(along, np.broadcast_to(along[:, :, :1], along.shape), rtol=1e-6)


def test_a_two_dimensional_wire_has_the_loss_of_its_section():
    """A wire that leaves the plane, and its mirror image in the plane half a cell up where its cells are taken."""
    h = 1 / 1024
    found = [conductance(PolylineWire(((14 * h, 20 * h, low * h), (26 * h, 20 * h, high * h)), 3.61 * h), (40, 40, 1),
                         "cpml", h, mode="2d_tmz")[0] for low, high in ((-10, 10), (11, -9))]
    np.testing.assert_array_equal(*found)


def on_nodes(points, radius, h=1 / 1024):
    return PolylineWire(tuple(tuple(c * h for c in p) for p in points), radius * h)


def rod(centre, radius, height, h=1 / 1024):
    return Cylinder(tuple(c * h for c in centre), radius * h, height * h)


class Flat(Box):
    """A shape of the user that does not state its normals."""


class Core(Cylinder):
    """Another one, round."""


class Socket(OrientedBox):
    """A flat one with a recess, whose cells another body can fill without taking one of its own."""
    recess: OrientedBox

    def mask_on_coords(self, x, y, z):
        return super().mask_on_coords(x, y, z) & ~self.recess.mask_on_coords(x, y, z)


def wires(points, radius):
    """A bent wire as straight ones that meet in its points."""
    return tuple(on_nodes(pair, radius) for pair in zip(points[:-1], points[1:]))


def split(shape, along, at):
    """A turned box in two pieces along one of its own axes."""
    turn, size = np.asarray(shape.rotation), np.asarray(shape.size)
    pieces = []
    for side in (-1, 1):
        lo, hi = (-size[along] / 2, at) if side < 0 else (at, size[along] / 2)
        part = np.where(np.arange(3) == along, hi - lo, size)
        pieces.append(OrientedBox(tuple(np.asarray(shape.center) + turn[:, along] * (lo + hi) / 2), tuple(part),
                                  shape.rotation))
    return tuple(pieces)


def leaning(h=1 / 1024):
    """A plate whose face passes a metal centre at a thousandth of a cell, and whose cut would lie before that face."""
    n = np.array([0.28, 0.96 / np.sqrt(2), 0.96 / np.sqrt(2)])
    m = np.array([0.96, -0.28 / np.sqrt(2), -0.28 / np.sqrt(2)])
    centre = np.array([16.499, 15.5, 15.5]) - 1.25 * n
    turn = np.stack([n, m, np.cross(n, m)], axis=1)
    return OrientedBox(tuple(centre * h), (2.5 * h, 18 * h, 18 * h), tuple(map(tuple, turn)))


BLOCK, BLOCKS = Box((0.0,) * 3, (18 / 1024, 20 / 1024, 30 / 1024)), BoundarySpec(x="pec", y="periodic", z="pec")
CORNER = Box((15 / 1024, 14 / 1024, 0.0), (28 / 1024, 30 / 1024, 8 / 1024))
PAIR = rod((12.5, 20.5, 4), 10, 8), rod((16.5, 12.5, 4), 10, 8)
SECTION = [(27.5, 23.5, -19.5), (51.5, 55.5, -19.5)]
BENT = [(5.5457744, 20.8990592, 15.5), (14.1857744, 23.4190592, 15.5), (22.8257744, 25.9390592, 15.5)]
MIDDLE = tuple((np.array(BENT[0]) + BENT[1]) / 2)
THIN_Z = dict(dz_profile=np.full(4, 1 / 1024 / 128))
PLATE, BURIED = (Flat((0.0,) * 3, (60 / 1024, 60 / 1024, 12 / 1024)),
                 Core((30 / 1024, 30 / 1024, 18 / 1024), 7.95 / 1024, 28 / 1024))
POST = rod((30, 30, 25), 10, 34)
ELBOW = [(16.52, 36.26, 10.51), (16.52, 16.26, 10.51), (32.52, 4.26, 10.51)]


@pytest.mark.parametrize("one, other, cells, how", [
    (rod((16, 16, 4), 144.5**0.5, 8), rod((16, 16, 4), 144.5**0.5 - 1e-5, 8), (32, 32, 8), {}),
    (rod((20.5, 20.5, 8), 10, 9), rod((20.5, 20.5, 8), 10, 8.99998), (40, 40, 16), {}),
    (BLOCK, (BLOCK, rod((9.95, 10, 15), 8, 30)), (32, 20, 30), dict(boundary=BLOCKS)),
    ((rod((20, 20, 4), 8.35, 8), CORNER), (CORNER, rod((20, 20, 4), 8.35, 8)), (48, 48, 8), {}),
    (PAIR, PAIR[::-1], (40, 40, 8), {}),
    (on_nodes([(13.5, 15, 16.5), (33.5, 35, 16.5)], 64.5**0.5),
     on_nodes([(13.5, 15, 16.5), (23.5, 25, 16.5), (33.5, 35, 16.5)], 64.5**0.5), (48, 48, 40), {}),
    (on_nodes(BENT, 8.25), on_nodes([BENT[0], MIDDLE, *BENT[1:]], 8.25), (36,) * 3, {}),
    (leaning(), split(leaning(), 1, -0.00192 / 1024), (32,) * 3, {}),
    (on_nodes(SECTION, 467.24**0.5), on_nodes(SECTION, 467.24**0.5 - 1e-5), (80, 80, 1), dict(mode="2d_tmz")),
    (rod((24, 24, 2 / 128), 144.5**0.5, 4 / 128), rod((24, 24, 2 / 128), 144.5**0.5 - 5e-5, 4 / 128),
     (48, 48, 4 / 128), THIN_Z),
    (rod((24, 24, 6), 8, 12), (rod((24, 24, 3.25), 8, 6.5), rod((24, 24, 9.25), 8, 5.5)), (48, 48, 12), {}),
    (on_nodes(ELBOW, 7.49), wires(ELBOW, 7.49), (40, 44, 20), {}),
    (on_nodes(ELBOW, 7.49), on_nodes(ELBOW[::-1], 7.49), (40, 44, 20), {}),
], ids=["radius", "height", "buried", "order", "order of two alike", "inclined",
        "subdivided", "cut", "section", "thin cells", "cut through cell centres", "bent wire in pieces",
        "bent wire reversed"])
def test_drawings_of_the_same_metal_lose_the_same(one, other, cells, how):
    """Drawings that differ by a rounding, by a body inside another, by their order, by a cut or by a point on a
    straight wire."""
    (loss, metal), (again, same) = (conductance(shape, cells, h=1 / 1024, **how) for shape in (one, other))
    np.testing.assert_array_equal(metal, same)
    np.testing.assert_allclose(again, loss, rtol=1e-5)


@pytest.mark.parametrize("body, hidden, cells, plate", [
    (Box((3 / 1024,) * 3, (27 / 1024, 27 / 1024, 29 / 1024)), OrientedBox(
        (17 / 1024, 15.001 / 1024, 16 / 1024), (10 * 2**0.5 / 1024, 10 * 2**0.5 / 1024, 16 / 1024),
        ((0.5**0.5, -0.5**0.5, 0), (0.5**0.5, 0.5**0.5, 0), (0, 0, 1))), (32,) * 3, ()),
    (rod((16, 16, 16), 10, 24), Core((16 / 1024,) * 3, 7.95 / 1024, 20 / 1024), (32,) * 3, ()),
    (rod((16, 16, 16), 10, 32), Core((16 / 1024,) * 3, 7.95 / 1024, 32 / 1024), (32,) * 3, ()),
    (POST, BURIED, (60, 60, 42), (PLATE,)),
], ids=["a turned box whose edge touches the face", "a core that states no normals", "a core from wall to wall",
        "a core in a post and its plate"])
def test_metal_hidden_in_a_lossy_body_changes_no_loss(body, hidden, cells, plate):
    np.testing.assert_array_equal(conductance(body, cells, h=1 / 1024, first=(hidden, *plate))[0],
                                  conductance(body, cells, h=1 / 1024, first=plate)[0])


def test_a_body_that_shares_its_surface_with_a_shape_without_normals_keeps_its_stairs_and_is_named(monkeypatch):
    """A sleeve 0.6 cell thick, half as high as the post that it holds; a core inside the post is not named."""
    sleeve = Core((16 / 1024, 16 / 1024, 6 / 1024), 10.6 / 1024, 12 / 1024)
    sim = Simulation(freq_max=20e9, domain=(32 / 1024, 32 / 1024, 24 / 1024), dx=1 / 1024, boundary="pec",
                     snap="declared")
    sim.add(sleeve, material="pec")
    post = rod((16, 16, 12), 10, 24)
    sim.add(post, material="pec")
    sim.add_wall_loss(shape=post, sigma_bulk=SIGMA, f0=F0)
    line, = [str(i) for i in sim.preflight(check_ntff=False).by_code("wall_loss_staircase")]
    assert "has cells at its open surface that metal of a shape without stated normals takes or adjoins" in line
    for factor in factors(monkeypatch, post, (32, 32, 24), h=1 / 1024, first=(sleeve,))[0]:
        np.testing.assert_array_equal(factor[factor > 0], 1.)
    inner = Simulation(freq_max=20e9, domain=(32 / 1024, 32 / 1024, 24 / 1024), dx=1 / 1024, boundary="pec",
                       snap="declared")
    inner.add(Core((16 / 1024, 16 / 1024, 12 / 1024), 7 / 1024, 20 / 1024), material="pec")
    inner.add(post, material="pec")
    inner.add_wall_loss(shape=post, sigma_bulk=SIGMA, f0=F0)
    assert not inner.preflight(check_ntff=False).by_code("wall_loss_staircase")


def test_a_body_that_touches_a_shape_without_normals_keeps_its_stairs():
    """A rod buried in a flat body and its flat socket turned the normals of the faces that the socket leaves out."""
    def cells(*sizes):
        return tuple(n / 512 for n in sizes)

    turn = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
    socket = Socket(cells(11.71, 11.71, 8), cells(5.04, 5.04, 16), turn)
    object.__setattr__(socket, "recess", OrientedBox(cells(11.29, 11.29, 8), cells(4.75, 4.75, 11.6), turn))
    body = OrientedBox(cells(11.29, 11.29, 8), cells(5, 5, 12), turn)
    buried = rod((11.71, 11.71, 8), 2.5, 11.9, 1 / 512)
    loss, alone = (conductance(body, (22, 22, 16), h=1 / 512, first=(socket, *more))[0] for more in ((buried,), ()))
    np.testing.assert_array_equal(loss, alone)


@pytest.mark.parametrize("coated", [False, True])
def test_a_stair_behind_other_metal_takes_that_metals_normal(coated):
    """An edge between two half stairs: along x the line at y = 22.5 leaves the second circle last, that at 23.5 the
    first."""
    first, second = rod((20, 20, 4), 8.35, 8), rod((28, 14.51, 4), 8, 8)
    sigma, _ = conductance((first, second) if coated else first, (48, 48, 8), h=1 / 1024,
                           lossless=() if coated else (second,))
    up, down = (22.5 - 14.51) / 8, (23.5 - 20) / 8.35
    halves = up + np.sqrt(1 - up**2), down + np.sqrt(1 - down**2)
    np.testing.assert_allclose(sigma[2][28, 23, 4] * RS / 1024, np.mean(halves), rtol=1e-5)


@pytest.mark.parametrize("graded", [False, True])
def test_each_stair_takes_the_normal_where_the_drawn_box_is_left(graded):
    """The line from a metal cell's centre to the next cell's is halved until it meets the turned box."""
    h = 1 / 1024
    c, s, tilt = 0.8, 0.6, 0.004
    turn = (np.array([[np.cos(tilt), 0, np.sin(tilt)], [0, 1, 0], [-np.sin(tilt), 0, np.cos(tilt)]])
            @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]))
    half = np.array([16.13, 16.13, 8.0]) * h / 2
    centre = np.full(3, 16 * h)
    bar = OrientedBox(tuple(centre), tuple(2 * half), tuple(map(tuple, turn)))
    profile = dict(dz_profile=np.where(np.arange(32) % 2, 0.95, 1.05) * h) if graded else {}
    sim = Simulation(freq_max=20e9, domain=(32 * h,) * 3, dx=h, boundary="pec", snap="declared", **profile)
    grid = sim._build_nonuniform_grid() if graded else sim._build_grid()
    lines = [np.cumsum(np.asarray(grid.cells(a), dtype=np.float64)) - np.asarray(grid.cells(a), dtype=np.float64) / 2
             for a in "xyz"]
    points = np.stack(np.meshgrid(*lines, indexing="ij"), axis=-1)

    def reach(at):
        return np.abs((at - centre) @ turn) / half
    metal = (reach(points) <= 1).all(axis=-1)
    judged = 0
    for axis in range(3):
        facets = metal ^ np.roll(metal, 1, axis)
        ahead, behind = points[facets], np.roll(points, 1, axis)[facets]
        inner = np.where(metal[facets][:, None], ahead, behind)
        outer = ahead + behind - inner
        for _ in range(60):
            middle = (inner + outer) / 2
            held = (reach(middle) <= 1).all(axis=1)[:, None]
            inner, outer = np.where(held, middle, inner), np.where(held, outer, middle)
        expected = np.abs(turn).sum(axis=0)[reach(outer).argmax(axis=1)]
        np.testing.assert_allclose(stair_area([bar], axis, grid, facets, metal)[facets], expected, rtol=1e-6)
        judged += facets.sum()
    assert judged > 500


def test_the_order_and_the_overlap_of_shapes_change_no_loss():
    """A rod through a turned bar: the part of each surface inside the other body is no surface."""
    sim = Simulation(freq_max=20e9, domain=(32 * H,) * 3, dx=H, boundary="pec", snap="declared")
    grid = sim._build_grid()
    bar = turned(np.arctan2(3, 4), (16 * H,) * 3, (12.3 * H, 12.3 * H, 8 * H))
    rod = Cylinder((16 * H,) * 3, 4.2 * H, 24 * H)
    x, y, z = np.meshgrid(*[(np.arange(n) + 0.5) * H for n in grid.shape], indexing="ij")
    u, v = 0.8 * (x - 16 * H) + 0.6 * (y - 16 * H), 0.8 * (y - 16 * H) - 0.6 * (x - 16 * H)
    alone = [(np.abs(u) <= 6.15 * H) & (np.abs(v) <= 6.15 * H) & (np.abs(z - 16 * H) <= 4 * H),
             ((x - 16 * H)**2 + (y - 16 * H)**2 <= (4.2 * H)**2) & (np.abs(z - 16 * H) <= 12 * H)]
    metal = alone[0] | alone[1]
    for axis in range(3):
        facets = metal ^ np.roll(metal, 1, axis)
        both = stair_area([bar, rod], axis, grid, facets, metal)
        np.testing.assert_array_equal(both, stair_area([rod, bar], axis, grid, facets, metal))
        for shape, own, other in ((bar, *alone), (rod, *alone[::-1])):
            clear = facets & ~(other | np.roll(other, 1, axis))
            np.testing.assert_allclose(both[clear], stair_area([shape], axis, grid, clear, own)[clear], rtol=1e-6)


@pytest.mark.parametrize("mesh", [{}, {"dz_profile": np.full(12, H)}], ids=["uniform", "graded"])
def test_metal_along_the_mesh_keeps_every_bit(mesh, monkeypatch):
    quarter = ((0.0, -1.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0))
    for shape in (Box((3 * H,) * 3, (7 * H,) * 3), OrientedBox((5 * H,) * 3, (4 * H,) * 3, quarter)):
        now, _ = conductance(shape, (12,) * 3, **mesh)
        with monkeypatch.context() as patch:
            patch.setattr("rfx.model.wall_loss.stair_area", lambda *a: None)
            plain, _ = conductance(shape, (12,) * 3, **mesh)
        np.testing.assert_array_equal(now, plain)


@pytest.mark.parametrize("mesh", [{}, {"dz_profile": np.full(12, H)}], ids=["uniform", "graded"])
def test_a_rod_keeps_its_loss_inside_the_absorber(mesh):
    """The rod is solved on through the pads with the section it was drawn with, so each cell of its length loses the
    same."""
    layers = 8
    rod = Cylinder((6e-3, 6e-3, 3e-3), 2e-3, 6e-3, axis="z")
    sigma, _ = conductance(rod, (24, 24, 12), boundary=BoundarySpec(x="pec", y="pec", z="cpml"),
                           cpml_layers=layers, **mesh)
    inside = sigma[2][:, :, layers + 6]
    assert inside.max() > 0
    for k in (1, layers - 1, layers, layers + 11, layers + 14):
        np.testing.assert_allclose(sigma[2][:, :, k], inside, rtol=1e-5)
