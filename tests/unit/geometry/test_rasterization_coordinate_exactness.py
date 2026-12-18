"""Rasterization node coordinates are exact and lane-independent (#802/#807).

The class defect: node coordinates were built three ways (csg's f32 product,
rasterize_grid's cast-once uniform builder, the NU cumsum with an f32 cast),
and under the default precision each rounded differently at the last ulp.
Node-aligned faces then flipped the documented half-open ``[lo, hi)``
inclusion per rounding accident, whole node planes of realized geometry
depended on ``jax_enable_x64``, and a one-cell sheet landed on different
planes in the uniform and non-uniform lanes.

The contract locked here:

* concrete node coordinates are HOST float64, exact, flag-independent
  (``_uniform_axis_nodes`` is THE uniform formula);
* every shape class realizes the same mask under x64=0 and x64=1;
* the uniform and NU material-cell samplers are bitwise
  equal on a uniform-valued profile, per axis (graded one axis at a time,
  so an axis swap cannot pass);
* the traced-profile (mesh-as-design-variable) path still traces and
  differentiates;
* the shape-class census is introspected, so a NEW shape class fails this
  suite until it is added to the parametrization.

x64 is flipped per-test via the scoped ``tests/_x64_compat.enable_x64``
context — never at module level (process-global, contaminates the shard).
"""
from __future__ import annotations

import inspect
import warnings

import numpy as np
import jax
import jax.numpy as jnp
import pytest

from rfx import Simulation
from rfx.errors import RfxRefusal
from rfx.geometry import csg as csg_mod
from rfx.geometry import curved as curved_mod
from rfx.geometry import mesh_import as mesh_import_mod
from rfx.geometry import via as via_mod
from rfx.geometry.csg import Box, Cylinder, OrientedBox, PolylineWire, Sphere, _grid_coords
from rfx.geometry.curved import CurvedPatch
from rfx.geometry.rasterize_grid import (
    _uniform_axis_nodes, _material_cell_mask,
    centres_from_uniform_grid, centres_from_nonuniform_grid,
    cell_sizes_from_uniform_grid, cell_sizes_from_nonuniform_grid,
    coords_from_nonuniform_grid,
    coords_from_uniform_grid,
)
from rfx.geometry.via import Via
from rfx.nonuniform import make_nonuniform_grid
from tests._x64_compat import enable_x64

try:
    import trimesh
except ImportError:
    trimesh = None

DX = 100e-6
DOM = (3e-3, 3e-3, 2e-3)
CPML = 4


def _grid():
    sim = Simulation(freq_max=20e9, domain=DOM, dx=DX, cpml_layers=CPML,
                     boundary="cpml")
    return sim._build_grid()


def _nu_grid(graded_axes=("x", "y", "z")):
    """NU grid with uniform-VALUED profiles on the requested axes only."""
    n = [int(round(d / DX)) for d in DOM]
    return make_nonuniform_grid(
        (DOM[0], DOM[1]),
        np.full(n[2], DX) if "z" in graded_axes else np.full(n[2], DX),
        DX, cpml_layers=CPML,
        dx_profile=np.full(n[0], DX) if "x" in graded_axes else None,
        dy_profile=np.full(n[1], DX) if "y" in graded_axes else None)


def _mesh_shape():
    box = trimesh.creation.box(extents=(1.7e-3, 1.7e-3, 0.9e-3),
                               transform=trimesh.transformations.
                               translation_matrix((1.5e-3, 1.5e-3, 0.9e-3)))
    return mesh_import_mod.MeshShape(box)


_SHAPE_CASES = {
    "oriented_box_three_axis": lambda: OrientedBox(
        (1.5e-3, 1.5e-3, 1.0e-3), (1.3e-3, 0.9e-3, 0.7e-3),
        np.array([[1., 2., 2.], [2., 1., -2.], [-2., 2., -1.]]) / 3),
    "box_volume_node_aligned": lambda: Box((0.5e-3, 0.5e-3, 0.4e-3),
                                           (2.5e-3, 2.5e-3, 1.2e-3)),
    "box_one_cell_volume": lambda: Box((0.5e-3, 0.5e-3, 0.4e-3),
                                       (2.5e-3, 2.5e-3, 0.5e-3)),
    "box_zero_thickness_sheet": lambda: Box((0.5e-3, 0.5e-3, 0.5e-3),
                                            (2.5e-3, 2.5e-3, 0.5e-3)),
    "cylinder_z": lambda: Cylinder((1.5e-3, 1.5e-3, 0.9e-3), radius=0.6e-3,
                                   height=0.8e-3, axis="z"),
    "cylinder_y": lambda: Cylinder((1.5e-3, 1.5e-3, 0.9e-3), radius=0.6e-3,
                                   height=0.8e-3, axis="y"),
    "cylinder_x": lambda: Cylinder((1.5e-3, 1.5e-3, 0.9e-3), radius=0.6e-3,
                                   height=0.8e-3, axis="x"),
    "sphere": lambda: Sphere((1.5e-3, 1.5e-3, 1.0e-3), radius=0.7e-3),
    "polyline_wire": lambda: PolylineWire(
        ((0.6e-3, 0.6e-3, 0.3e-3), (2.4e-3, 1.5e-3, 1.1e-3),
         (1.1e-3, 2.4e-3, 1.6e-3)), radius=0.23e-3),
    "via": lambda: Via(center=(1.5e-3, 1.5e-3), drill_radius=0.2e-3,
                       pad_radius=0.4e-3,
                       layers=[(0.4e-3, 0.8e-3), (0.8e-3, 1.2e-3)]),
    "curved_patch": lambda: CurvedPatch(center=(1.5e-3, 1.5e-3, 0.5e-3),
                                        length=1.6e-3, width=1.2e-3,
                                        radius=4e-3, axis="x"),
    "mesh_shape": None,
}


def _shape_for(name):
    if name == "mesh_shape":
        if trimesh is None:
            pytest.skip("trimesh not installed (cad extra)")
        return _mesh_shape()
    return _SHAPE_CASES[name]()


def _census():
    """Every public class in the geometry modules defining mask_on_coords."""
    found = set()
    for mod in (csg_mod, via_mod, curved_mod, mesh_import_mod):
        for _nm, cls in inspect.getmembers(mod, inspect.isclass):
            if cls.__module__ != mod.__name__ or _nm.startswith("_"):
                continue
            if "mask_on_coords" in vars(cls) and _nm != "Shape":
                found.add(cls.__name__)
    return found


def test_shape_class_census_is_covered():
    """A new shape class must be added to the parametrized cases."""
    covered = {"Box", "OrientedBox", "Cylinder", "Sphere", "PolylineWire", "Via",
               "CurvedPatch", "MeshShape"}
    assert _census() == covered, (
        "shape-class census changed; add the new class to _SHAPE_CASES in "
        "this file so the exactness contract covers it")


def test_oriented_box_census_fixture_exercises_rotation():
    shape = _shape_for("oriented_box_three_axis")
    grid = _grid()
    rotated = np.asarray(shape.mask(grid))
    unrotated = np.asarray(OrientedBox(shape.center, shape.size).mask(grid))
    assert rotated.any(), "the rotated fixture must occupy nodes"
    assert not np.array_equal(rotated, unrotated), "the fixture must exercise rotation"


def test_the_one_uniform_node_formula_is_exact_f64():
    nodes = _uniform_axis_nodes(56, 8, 100e-6)
    assert nodes.dtype == np.float64
    ref = (np.arange(56, dtype=np.float64) - 8) * 100e-6
    assert np.array_equal(nodes, ref)
    grid = _grid()
    gx, gy, gz = _grid_coords(grid)
    cu = coords_from_uniform_grid(grid)
    for a, b in ((gx, cu.x), (gy, cu.y), (gz, cu.z)):
        assert np.asarray(a).dtype == np.float64
        assert np.array_equal(np.asarray(a), np.asarray(b))


def _material_mask(shape, grid, nonuniform=False):
    coords = (coords_from_nonuniform_grid(grid) if nonuniform
              else coords_from_uniform_grid(grid))
    centres = (centres_from_nonuniform_grid(grid, coords) if nonuniform
               else centres_from_uniform_grid(grid))
    sizes = (cell_sizes_from_nonuniform_grid(grid) if nonuniform
             else cell_sizes_from_uniform_grid(grid))
    return _material_cell_mask(shape, coords, centres,
                               grid=None if nonuniform else grid, cell_sizes=sizes)


def test_node_aligned_box_realizes_the_documented_convention():
    """The #802 repro as a regression test (failed before the fix).

    ``Box((0,0,2.5e-3),(12.5e-3,3.4e-3,2.8e-3))`` on domain
    (12.5, 3.4, 3.9) mm, dx=100 um, cpml_layers=8: a cell belongs iff
    its centre lies in the Box. Node-aligned faces retain 12750 cells.
    The earlier float32 node-coordinate defect included the x/y hi-face
    nodes and produced 13230 cells at x64=0.
    The conductor contract is about where the walls are, rather than the cell count."""
    sim = Simulation(freq_max=20e9, domain=(12.5e-3, 3.4e-3, 3.9e-3),
                     dx=DX, cpml_layers=8, boundary="cpml")
    grid = sim._build_grid()
    box = Box((0.0, 0.0, 2.5e-3), (12.5e-3, 3.4e-3, 2.8e-3))
    m = np.asarray(_material_mask(box, grid))
    pads = grid.axis_pads
    assert int(m.sum()) == 12750
    for axis, (lo_n, hi_n) in enumerate(((0, 124), (0, 33), (25, 27))):
        occ = np.where(m.any(axis=tuple(i for i in range(3)
                                        if i != axis)))[0]
        assert occ.min() - pads[axis] == lo_n
        assert occ.max() - pads[axis] == hi_n

    from rfx.boundaries.pec import realized_pec_edge_masks, realized_wall_planes
    from rfx.geometry.rasterize_grid import (
        cell_centres_from_nodes, classify_pec_entry,
    )
    co = coords_from_uniform_grid(grid)
    cells, sheet, wire = classify_pec_entry(
        box, co, cell_centres_from_nodes(co), name="pec")
    assert sheet is None and wire is None
    edges = realized_pec_edge_masks(cells)
    walls_z = [k - pads[2] for k in realized_wall_planes(edges, 2)]
    assert walls_z == [25, 26, 27, 28], walls_z


def test_a_declared_sheet_realizes_the_plane_it_declares():
    """The conductor twin of the test above (#931 §1.3/§1.5).

    A zero-thickness Box states its plane; nothing is inferred from a
    tie-break, and the plane is the same in both lanes and at both x64
    flags — the #807 property, restated on the object that now carries it.
    The normal E edge stays live, which is what makes a sheet a sheet.
    """
    from rfx.boundaries.pec import realized_pec_edge_masks, realized_wall_planes
    from rfx.geometry.rasterize_grid import (
        cell_centres_from_nodes, classify_pec_entry,
    )
    grid = _grid()
    pads = grid.axis_pads
    z0 = 0.5e-3
    sheet_box = Box((0.5e-3, 0.5e-3, z0), (2.5e-3, 2.5e-3, z0))

    def _plane():
        co = coords_from_uniform_grid(grid)
        cells, sp, wire = classify_pec_entry(
            sheet_box, co, cell_centres_from_nodes(co), name="pec")
        assert cells is None and wire is None
        return sp, realized_pec_edge_masks(None, sheets=[sp])

    sp, edges = _plane()
    assert sp.normal_axis == 2
    assert sp.plane - pads[2] == int(round(z0 / DX))
    assert realized_wall_planes(edges, 2) == [sp.plane]
    assert not bool(np.asarray(edges[2]).any()), "normal Ez must stay live"
    with enable_x64():
        sp64, _ = _plane()
    assert sp64.plane == sp.plane, "declared plane moved with jax_enable_x64"


@pytest.mark.parametrize("case", sorted(_SHAPE_CASES))
def test_realized_mask_is_x64_invariant(case):
    """Same declaration, same cells, regardless of jax_enable_x64."""
    shape = _shape_for(case)
    grid = _grid()
    if case in ("curved_patch", "box_zero_thickness_sheet"):
        with pytest.raises(RfxRefusal) as first:
            _material_mask(shape, grid)
        with enable_x64(), pytest.raises(RfxRefusal) as second:
            _material_mask(shape, grid)
        assert str(first.value) == str(second.value)
        return
    m0 = np.asarray(_material_mask(shape, grid))
    with enable_x64():
        m1 = np.asarray(_material_mask(shape, grid))
    assert np.array_equal(m0, m1), (
        f"{case}: realized cells changed with jax_enable_x64 "
        f"({int(m0.sum())} vs {int(m1.sum())})")


@pytest.mark.parametrize("case", sorted(_SHAPE_CASES))
@pytest.mark.parametrize("graded", ["x", "y", "z", "xyz"])
def test_uniform_and_nu_lanes_realize_identical_masks(case, graded):
    """Material masks agree on the same primal-cell spine.

    Each axis is exercised as the explicitly-profiled one separately —
    a uniform-valued profile that only ever grades z would let an axis
    swap in the coordinate builder pass unnoticed.
    """
    shape = _shape_for(case)
    grid = _grid()
    gnu = _nu_grid(tuple(graded))
    if case in ("curved_patch", "box_zero_thickness_sheet"):
        with pytest.raises(RfxRefusal) as first:
            _material_mask(shape, grid)
        with pytest.raises(RfxRefusal) as second:
            _material_mask(shape, gnu, True)
        assert str(first.value) == str(second.value)
        return
    mu = np.asarray(_material_mask(shape, grid))
    mn = np.asarray(_material_mask(shape, gnu, True))
    sl = tuple(slice(0, s) for s in mu.shape)
    assert np.array_equal(mu, mn[sl]), (
        f"{case} (graded={graded}): lanes realize different cells "
        f"({int(mu.sum())} vs {int(mn[sl].sum())})")
    gx, gy, gz = _grid_coords(grid)
    cn = coords_from_nonuniform_grid(gnu)
    for a, b in ((gx, cn.x), (gy, cn.y), (gz, cn.z)):
        an, bn = np.asarray(a), np.asarray(b)
        assert np.array_equal(an, bn[:an.size])


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_one_cell_box_lands_on_one_and_the_same_node_plane_in_both_lanes(axis):
    """A node-aligned one-cell material Box owns its forward primal cell.

    Both lanes and x64 settings use the same centre window.
    """
    lo = [0.5e-3] * 3
    hi = [2.5e-3] * 3
    lo[axis], hi[axis] = 0.4e-3, 0.5e-3
    sheet = Box(tuple(lo), tuple(hi))
    grid = _grid()
    gnu = _nu_grid()
    other = tuple(i for i in range(3) if i != axis)
    mu = np.asarray(_material_mask(sheet, grid))
    mn = np.asarray(_material_mask(sheet, gnu, True))
    pu = np.where(mu.any(axis=other))[0]
    pn = np.where(mn.any(axis=other))[0]
    assert len(pu) == 1 and len(pn) == 1
    assert pu.tolist() == pn.tolist()
    with enable_x64():
        mu64 = np.asarray(_material_mask(sheet, grid))
    assert np.array_equal(mu, mu64)
    ax_coords = np.asarray(_grid_coords(grid)[axis])
    lo_node = np.where(ax_coords == lo[axis])[0]
    assert lo_node.size == 1, "fixture: lo face must sit bitwise on a node"
    assert pu[0] == lo_node[0]


def test_traced_profile_mask_path_still_traces_and_differentiates():
    """GEO Tier-2 contract: traced coords stay traced (mesh as DoF).

    The mask itself is piecewise-constant in the profile; the gradient
    flows through the coordinate values a mask-weighted sum reads. The
    guard is that the traced branch neither hits np.asarray on a tracer
    nor breaks under jit/grad.
    """
    box = Box((0.5e-3, 0.5e-3, 0.4e-3), (2.5e-3, 2.5e-3, 1.2e-3))
    grid = _grid()
    gx, gy, _gz = (np.asarray(c) for c in _grid_coords(grid))
    nz = 20

    def f(dz_profile):
        cum = jnp.concatenate([jnp.zeros(1), jnp.cumsum(dz_profile)])
        zc = cum[:-1] - cum[0]
        from rfx.geometry.rasterize_grid import GridCoords, cell_centres_from_nodes
        nodes = GridCoords(gx, gy, zc, (len(gx), len(gy), len(zc)))
        sizes = (np.full(len(gx), DX), np.full(len(gy), DX), dz_profile)
        m = _material_cell_mask(box, nodes, cell_centres_from_nodes(nodes, sizes),
                                cell_sizes=sizes)
        return jnp.sum(jnp.where(m, zc[None, None, :], 0.0))

    prof = jnp.full(nz, DX, dtype=jnp.float32)
    val = jax.jit(f)(prof)
    g = jax.grad(f)(prof)
    assert np.isfinite(float(val))
    assert g.shape == (nz,)
    assert np.all(np.isfinite(np.asarray(g)))
    assert float(jnp.abs(g).sum()) > 0.0


def test_cylinder_boundary_inclusion_convention_is_pinned():
    """Cylinder's radial predicate is CLOSED (``r2 <= radius**2``): a node
    EXACTLY on the rim belongs to the shape.

    This is the DIELECTRIC (node) sampler, which #931 §1.8 leaves alone, so
    791 is unchanged by the lattice ownership contract. The old complaint
    that Box and Cylinder "disagree about faces" was about this sampler and
    stays true here on purpose; for CONDUCTORS both primitives now go
    through one centre sampler and agree, pinned in
    ``test_realized_edges_per_primitive.py``. No committed test pinned that
    convention — a boundary-inclusion regression (``<=`` -> ``<``) left the
    whole related suite green (adjudicated 2026-09-01) because every other
    cylinder fixture keeps its rim off-node.

    Knife-radius contract fixture: the center sits bitwise on a node and the
    radius is declared as the exact f64 node distance of 6 cells, so rim
    nodes satisfy ``r2 == radius**2`` EXACTLY in the class's own host-f64
    arithmetic (#802). Measured on this fixture: 2 rim columns (the +x and
    +y axis nodes; the -x/-y differences land one ulp off), 7 z planes,
    791 cells closed vs 777 open — the convention flip drops exactly the
    14 rim cells and reds the pinned count AND the rim-membership assert,
    under both x64 flags."""
    grid = _grid()
    x, y, z = (np.asarray(c) for c in _grid_coords(grid))
    pad = grid.axis_pads
    cxi, cyi, czi = pad[0] + 15, pad[1] + 15, pad[2] + 9
    cx, cy, cz = float(x[cxi]), float(y[cyi]), float(z[czi])
    radius = float(x[cxi + 6] - cx)
    cyl = Cylinder((cx, cy, cz), radius=radius, height=0.75e-3, axis="z")

    r2 = ((x - cx) ** 2)[:, None] + ((y - cy) ** 2)[None, :]
    rim = np.argwhere(r2 == radius * radius)
    assert rim.shape[0] >= 1, (
        "fixture guard: no node sits EXACTLY on the rim — the closed/open "
        "conventions would be indistinguishable and this test vacuous")
    assert rim.shape[0] == 2 and rim.tolist() == [[19, 25], [25, 19]]
    z_planes = np.flatnonzero(np.abs(z - cz) <= 0.75e-3 / 2)
    assert z_planes.size == 7

    m0 = np.asarray(cyl.mask(grid))
    with enable_x64():
        m1 = np.asarray(cyl.mask(grid))
    assert np.array_equal(m0, m1), "knife-radius set moved with x64"

    for i, j in rim:
        assert m0[i, j, z_planes].all(), (
            f"rim column ({i},{j}) excluded — the closed (r2 <= R^2) "
            f"boundary convention flipped (open would drop exactly these "
            f"knife-radius cells while every sibling test stays green)")
    assert int(m0.sum()) == 791, (
        f"realized cell count {int(m0.sum())} != pinned 791 (open predicate "
        f"measures 777: the 2 rim columns x 7 z planes)")


def test_hand_built_grid_without_the_exact_spine_warns_and_widens():
    """A NonUniformGrid whose float64 spine is missing (built by hand, or a
    spine field replaced by a non-float64 array) used to fall back to the
    widened float32 store SILENTLY — the pre-#802 node line, 2.8e-10 m
    (uniform-valued x) / 3.9e-10 m (graded z at 0.3048 mm) off the exact
    one, which realized a node-aligned box at 2000 cells against 1800 from
    the spine (measured 2026-09-02, both flags). The producer now says so.
    `make_nonuniform_grid` always populates the spine on concrete profiles,
    so a built grid must NOT warn — that is asserted too."""
    from rfx.geometry.rasterize_grid import ExactNodeSpineMissingWarning

    g = _nu_grid()
    with warnings.catch_warnings():
        warnings.simplefilter("error", ExactNodeSpineMissingWarning)
        ref = coords_from_nonuniform_grid(g)

    cases = [
        ("z only", dict(dz_f64=None), "axis z"),
        ("all three", dict(dx_arr_f64=None, dy_arr_f64=None, dz_f64=None),
         "axis x, y, z"),
        ("wrong dtype", dict(dz_f64=np.asarray(g.dz_f64, dtype=np.float32)),
         "axis z"),
    ]
    for tag, kill, expect in cases:
        g_hand = g._replace(**kill)
        with pytest.warns(ExactNodeSpineMissingWarning, match=expect):
            c = coords_from_nonuniform_grid(g_hand)
        z = np.asarray(c.z)
        assert z.dtype == np.float64, tag
        dz_max = float(np.max(np.abs(z - np.asarray(ref.z))))
        assert 0.0 < dz_max < 1e-8, (tag, dz_max)
        for keep in ("x", "y"):
            if keep in expect.replace("axis ", ""):
                continue
            np.testing.assert_array_equal(
                np.asarray(getattr(c, keep)), np.asarray(getattr(ref, keep)),
                err_msg=f"{tag}: axis {keep} kept its spine and must not move")


def test_graded_node_coordinates_keep_host_float64_spine():
    profile = np.array([100, 137, 161, 123, 100], dtype=np.float64) * 1e-6
    grid = make_nonuniform_grid((.001, .001), profile, 100e-6, cpml_layers=2)
    coords = coords_from_nonuniform_grid(grid)
    widths = np.r_[np.full(2, 100e-6), profile, np.full(3, 100e-6)]
    expected = np.r_[0., np.cumsum(widths[:-1])]
    expected -= expected[2]
    assert np.asarray(coords.z).dtype == np.float64
    np.testing.assert_allclose(coords.z, expected, rtol=0, atol=1e-18)


def test_traced_sheet_closed_face_uses_float32_node_band():
    from rfx.geometry.rasterize_grid import GridCoords, sheet_footprint_traced

    nodes = jnp.arange(13, dtype=jnp.float32)
    face = 10.
    spacing = 1.
    band = 1e-9 * spacing + min(16 * np.finfo(np.float32).eps * face,
                                 .5e-3 * spacing)

    def footprint(line, offset):
        coords = GridCoords(line, line, line, (13, 13, 13))
        sheet = Box((face + offset, 1., 1.), (11., 2., 1.))
        return sheet_footprint_traced(sheet, coords, 2)[10, 1, 1]

    evaluate = jax.jit(footprint)
    assert bool(evaluate(nodes, .5 * band))
    assert not bool(evaluate(nodes, 2 * band))


@pytest.mark.parametrize("points", [
    ((0, 1), (2, 3)),
    ((0, 1, 2, 3), (4, 5, 6, 7)),
    ((0, 1, 2), (3, 4)),
    ((0, 1, 2, 3), (4, 5, 6)),
    (0, 1),
])
def test_wire_bounds_refuse_non_xyz_points(points):
    wire = PolylineWire(points, radius=0.25)
    with pytest.raises(ValueError, match=r"PolylineWire\.points.*three coordinates"):
        wire.bounding_box()


def test_wire_bounds_include_radius_and_interior_extrema():
    wire = PolylineWire(((1, 3, 2), (4, 1, 5), (0, 2, 3)), radius=0.25)
    assert wire.bounding_box() == ((-0.25, 0.75, 1.75), (4.25, 3.25, 5.25))
