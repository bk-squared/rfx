"""A resistive strip is solved at its drawn width, by the DC and the f0 model alike.

Structure: a line with PEC walls in x and PMC walls in y carries a TEM wave
(Ex) along z. A z-normal strip of sheet resistance R_s = eta0 fills a fraction
``f`` of the line's width in y. In this narrow cross section the strip is a
quasi-static shunt and

    |S21| = 1 / (1 + f/2)

at every frequency. |S21| therefore reads the electrical width that was solved.

An f0 rim carries the distance from the adjacent interior cell centre
to the drawn face. A fixed half of a dual cell only gives that distance
for an aligned face with equal neighbouring cells.

The base mesh has lambda_min/100 cells. A sheet of point sources drives the
line. The transmitted DFT plane is normalized by the same plane of the empty
line. In the aligned control, doubling the record from 2500 to 5000 steps
moved |S21| by at most 1e-5 on both paths and both models (measured 2026-10-07).
"""
from functools import lru_cache

import numpy as np
import pytest

from rfx import Box, GaussianPulse, Simulation
from rfx.boundaries.spec import BoundarySpec

C0 = 299792458.0
ETA0 = 376.730313668
MU0 = 4e-7 * np.pi
F0 = 9e9
FREQS = np.linspace(8e9, 10e9, 5)
DX = C0 / 10e9 / 100
NX, NZ = 4, 100
N_STEPS = 2500
THICKNESS = 35e-6
TOL = 1e-3


def _build(arm, width, graded, *, wall_to_wall=False, sources=True,
           y_boundary="pmc", span=None, shape=None, outside=1., edge_cell=None):
    """Build a reference, DC or f0 line with ``span`` and ``outside`` in units of DX.

    ``edge_cell`` varies the final interior cell in metres around its nominal
    width DX. The source coordinates stay at their nominal positions, and one
    probe outside the moving cell replaces the plane, whose area reads it.
    """
    ny = width * 5 // 4
    dy = np.full(ny, DX)
    dy[[0, -1]] = outside * DX
    ys = np.arange(ny) * DX
    kw = {}
    if outside != 1.:
        kw["dy_profile"] = dy
        ys[1:] += (outside - 1) * DX
    if edge_cell is not None:
        import jax.numpy as jnp
        from rfx.core.jax_utils import is_tracer

        kw.update(dt=float(0.9 * DX / (C0 * np.sqrt(3.))), dt_min_cell=0.9 * DX)
        if is_tracer(edge_cell):
            kw["dy_profile"] = jnp.asarray(dy).at[-2].set(edge_cell)
        else:
            dy[-2] = edge_cell
            kw["dy_profile"] = dy

    dom = (NX * DX, float(dy.sum()) if "dy_profile" in kw else ny * DX, NZ * DX)
    if graded:
        half = [1.25 * DX] * 8 + [DX] * 40
        kw["dz_profile"] = np.array(half + half[::-1])
    sim = Simulation(freq_max=10e9, domain=dom, dx=DX,
                     boundary=BoundarySpec(x="pec", y=y_boundary, z="cpml"),
                     cpml_layers=12, snap="declared", **kw)
    if arm != "ref":
        lo, hi = ((0.0, dom[1]) if wall_to_wall
                  else ((ny - width) // 2 * DX, (ny + width) // 2 * DX))
        if span is not None:
            lo, hi = span[0] * DX, span[1] * DX
        sigma = (np.pi * F0 * MU0 / ETA0**2 if arm == "f0"
                 else 1.0 / (ETA0 * THICKNESS))
        corners = ((0.0, lo, dom[2] / 2), (dom[0], hi, dom[2] / 2))
        sim.add_thin_conductor(
            Box(*corners) if shape is None else shape(*corners),
            sigma_bulk=sigma, thickness=THICKNESS,
            surface_impedance_f0=F0 if arm == "f0" else None)
    if sources:
        wave = GaussianPulse(f0=F0, bandwidth=0.8)
        for i in range(NX):
            for j in range(ny):
                sim.add_source((i * DX, ys[j], dom[2] / 8), component="ex",
                               waveform=wave, amplitude_kind="field")
        if edge_cell is not None:
            sim.add_probe((2 * DX, 4 * DX, 2 * dom[2] / 3), component="ex")
        else:
            sim.add_dft_plane_probe(axis="z", coordinate=2 * dom[2] / 3,
                                    component="ex", freqs=FREQS, name="trans")
    return sim


def _plane(arm, width, graded, *, entry="run", **kw):
    sim = _build(arm, width, graded, **kw)
    assert sim._uses_nonuniform_mesh == graded
    if entry == "forward":
        result = sim.forward(n_steps=N_STEPS, skip_preflight=True)
    else:
        result = sim.run(n_steps=N_STEPS, compute_s_params=False, skip_preflight=True)
    return result.dft_planes["trans"].accumulator


@lru_cache(maxsize=None)
def _reference(width, graded, y_boundary="pmc", entry="run", outside=1.):
    ref = _plane("ref", width, graded, y_boundary=y_boundary, entry=entry, outside=outside)
    return np.asarray(ref).mean(axis=(1, 2))


def _s21(arm, width, graded, y_boundary="pmc", *, entry="run", outside=1., **kw):
    field = _plane(arm, width, graded, y_boundary=y_boundary, entry=entry, outside=outside, **kw)
    return np.abs(np.asarray(field).mean(axis=(1, 2))
                  / _reference(width, graded, y_boundary, entry, outside))


@pytest.mark.parametrize("width", [
    8,
    pytest.param(16, marks=pytest.mark.slow),
    pytest.param(24, marks=pytest.mark.slow),
])
@pytest.mark.parametrize("graded", [False, True], ids=["uniform", "graded"])
def test_resistive_strip_is_solved_at_its_drawn_width(width, graded):
    expected = 1.0 / (1.0 + 0.8 / 2.0)
    dc = _s21("dc", width, graded)
    f0 = _s21("f0", width, graded)
    assert np.max(np.abs(dc - expected)) < TOL, (dc, expected)
    assert np.max(np.abs(f0 - expected)) < TOL, (f0, expected)
    assert np.max(np.abs(dc - f0)) < TOL, (dc, f0)


@pytest.mark.parametrize("entry", ["run", "forward"])
@pytest.mark.parametrize("overhang,outside", [
    (0., 1.), (.005, 1.), (.35, 1.), (.8, 1.),
    (0., .5), (0., .75), (0., 1.25), (0., 1.5), (0., 2.),
])
def test_electrical_width_follows_both_drawn_faces(entry, overhang, outside):
    """Infer width in metres, so the tolerance applies to width itself."""
    graded = outside != 1.
    span = (outside - overhang, outside + 8 + overhang)
    s21 = _s21("f0", 8, graded, span=span, outside=outside, entry=entry)
    inferred = (8 + 2 * outside) * DX * 2 * (1 / s21 - 1)
    np.testing.assert_allclose(inferred, (8 + 2 * overhang) * DX, rtol=1e-3)


def test_s21_gradient_moves_the_last_interior_node_under_a_fixed_drawn_face():
    """Widening the last interior cell widens the line while the strip stays put.

    The inferred share decreases. Both perturbations keep the outermost
    sheet row on the same node and the source indices unchanged.
    """
    import jax
    import jax.numpy as jnp

    phase = np.exp(-2j * np.pi * F0 * .9 * DX / (C0 * np.sqrt(3.)) * np.arange(N_STEPS))

    def transmission(cell):
        def spectrum(arm):
            sim = _build(arm, 8, True, span=(.65, 9.35), edge_cell=cell)
            result = sim.forward(n_steps=N_STEPS, skip_preflight=True)
            return jnp.sum(result.time_series[:, 0] * phase)
        return jnp.abs(spectrum("f0") / spectrum("ref"))

    step = .05 * DX
    difference = (transmission(DX + step) - transmission(DX - step)) / (2 * step)
    gradient = jax.grad(transmission)(jnp.float32(DX))
    assert difference > 0
    np.testing.assert_allclose(gradient, difference, rtol=.01)


@pytest.mark.parametrize("span,nodes", [((0., .75), (0, 0)), ((9.25, 10.), (10, 10)), ((0., 1.75), (0, 1))],
                         ids=["low-wall-row", "high-wall-row", "two-rows"])
def test_a_strip_on_the_wall_keeps_its_drawn_width(span, nodes):
    """The magnetic wall owns half a cell; a strip that ends inside the next cell is wider than that."""
    inferred = 10 * DX * 2 * (1 / _s21("f0", 8, False, span=span) - 1)
    np.testing.assert_allclose(inferred, (span[1] - span[0]) * DX, rtol=5e-3)
    across = {a.axis: a for a in _build("f0", 8, False, sources=False, span=span).realized_geometry().entities[0].axes}["y"]
    assert across.node_range == nodes
    assert across.bounds_m == pytest.approx((span[0] * DX, span[1] * DX), rel=1e-9)


def test_wall_to_wall_f0_sheet_covers_the_whole_line():
    """A sheet reaching both walls has no free rim."""
    s21 = _s21("f0", 8, False, wall_to_wall=True)
    assert np.max(np.abs(s21 - 1.0 / 1.5)) < TOL, s21


def test_jit_rim_conductivity_tracks_the_live_cell_and_its_dual():
    """At cell width (1 + delta) DX the rim weight is (.85 - .5 delta)/(1 + .5 delta)."""
    import jax
    import jax.numpy as jnp
    from rfx.core.yee import init_materials
    from rfx.materials.thin_conductor import apply_thin_conductor, build_sheet_impedance_ctx

    sim = _build("f0", 8, True, sources=False, span=(.65, 9.35))
    grid = sim._build_nonuniform_grid()
    materials = init_materials(grid.shape)
    sheet, = sim._thin_conductors

    def ratio(delta):
        dy = jnp.asarray(grid.dy_arr).at[8].set((1 + delta) * DX)
        mesh = grid._replace(dy_arr=dy, dy_arr_f64=None)
        specs = []
        apply_thin_conductor(mesh, sheet, materials, sheet_specs=specs)
        ex = build_sheet_impedance_ctx(specs).sigma_sheet[0]
        return ex[1, 9].sum() / ex[1, 8].sum()

    value, slope = jax.jit(jax.value_and_grad(ratio))(jnp.float32(0))
    np.testing.assert_allclose([value, slope], [.85, -.925], rtol=1e-5)


def _sheet_ctx(sim, graded=False):
    from rfx.model.conductors import realized_conductors
    grid = sim._build_nonuniform_grid() if graded else sim._build_grid()
    root = realized_conductors(sim, grid, nonuniform=graded, mode="audit")
    return root.sheet_context(root.pec_edges)


def _rows(mask, axis):
    other = tuple(a for a in range(3) if a != axis)
    return [] if mask is None else np.flatnonzero(np.asarray(mask).any(axis=other)).tolist()


def _edge_values(ctx, component):
    mask = np.asarray(getattr(ctx, "mask_e" + "xyz"[component]))
    return np.asarray(ctx.sigma_sheet[component])[mask]


@pytest.mark.parametrize("graded", [False, True], ids=["uniform", "graded"])
def test_only_ex_has_a_rim_on_the_y_faces(graded):
    ctx = _sheet_ctx(_build("f0", 8, graded, sources=False), graded)
    assert _rows(ctx.mask_ex, 1) == list(range(1, 10))
    assert _rows(ctx.mask_ey, 1) == list(range(1, 9))
    y = np.nonzero(ctx.mask_ex)[1]
    np.testing.assert_allclose(_edge_values(ctx, 0) * ETA0 * DX,
                               np.where((y == 1) | (y == 9), .5, 1.), rtol=1e-6)
    np.testing.assert_allclose(_edge_values(ctx, 1) * ETA0 * DX, 1., rtol=1e-6)
    assert not np.any(ctx.mask_ez)


@pytest.mark.parametrize("first_hi,share,seam", [
    pytest.param(4.5, (3.5 + 2 * 4.5) / 10, .25 + 2 * .75, id="abutting"),
    pytest.param(7., (6. + 2 * 4.5) / 10, 1. + 2 * .75, id="rim-inside"),
])
def test_each_sheet_contributes_its_own_covered_share(first_hi, share, seam):
    """A seam at 4.5 has 0.5 and 1.5 cells beside it and the second sheet has twice G."""
    dy = np.array([1.] * 4 + [.5, 1.5] + [1.] * 4) * DX
    sim = Simulation(freq_max=10e9, domain=(10 * DX,) * 3, dx=DX, dy_profile=dy,
                     boundary=BoundarySpec(x="pec", y="pmc", z="pec"), snap="declared")
    for lo, hi, multiplier in ((1., first_hi, 1.), (4.5, 9., 2.)):
        sim.add_thin_conductor(Box((0., lo * DX, 5 * DX), (10 * DX, hi * DX, 5 * DX)),
                               sigma_bulk=np.pi * F0 * MU0 * (multiplier / ETA0)**2,
                               thickness=THICKNESS, surface_impedance_f0=F0)
    ctx = _sheet_ctx(sim, True)
    weights = np.asarray(ctx.sigma_sheet[0])[4, 1:-1, 5] * ETA0 * DX
    assert weights[4] == pytest.approx(seam, rel=1e-6)
    assert weights @ ((dy[:-1] + dy[1:]) / 2) / dy.sum() == pytest.approx(share, rel=1e-6)


def _f0_sim(*boxes):
    sim = Simulation(freq_max=10e9, domain=(10 * DX, 10 * DX, 10 * DX), dx=DX,
                     boundary=BoundarySpec(x="pec", y="pmc", z="pec"), snap="declared")
    for lo, hi in boxes:
        sim.add_thin_conductor(Box(tuple(v * DX for v in lo), tuple(v * DX for v in hi)),
                               sigma_bulk=1e4, thickness=THICKNESS, surface_impedance_f0=F0)
    return sim


def test_x_normal_film_weights_ey_across_z():
    ctx = _sheet_ctx(_f0_sim(((5, 0, 1.65), (5, 10, 8.8))))
    scale = np.sqrt(np.pi * F0 * MU0 / 1e4) * DX
    z = np.nonzero(ctx.mask_ey)[2]
    np.testing.assert_allclose(_edge_values(ctx, 1) * scale,
                               np.where(z == 2, .85, np.where(z == 8, 1.3, 1.)), rtol=1e-6)
    np.testing.assert_allclose(_edge_values(ctx, 2) * scale, 1., rtol=1e-6)


@pytest.mark.parametrize("radius", [3., 3.35])
@pytest.mark.parametrize("outline", ["disc", "rotated_square"])
def test_point_contact_with_a_bounding_face_has_no_rim(radius, outline):
    """All tangential edges keep the original full conductivity bit for bit."""
    from rfx.geometry.csg import Cylinder
    from rfx.model.conductors import realized_conductors
    from tests.unit.materials.test_sheet_impedance import PlanarSheet

    class Diamond(PlanarSheet):
        def mask_on_coords(self, x, y, z):
            distance = abs(x[:, None] - 5 * DX) + abs(y[None, :] - 5 * DX)
            return super().mask_on_coords(x, y, z) & (distance <= radius * DX)[:, :, None]

    sim = _f0_sim()
    shape = (Cylinder((5 * DX,) * 3, radius * DX, 0.0, axis="z") if outline == "disc" else
             Diamond(2, 5 * DX, ((5 - radius) * DX,) * 2, ((5 + radius) * DX,) * 2))
    sim.add_thin_conductor(shape, sigma_bulk=1e4, thickness=THICKNESS, surface_impedance_f0=F0)
    root = realized_conductors(sim, sim._build_grid(), nonuniform=False, mode="audit")
    ctx = root.sheet_context(root.pec_edges)
    spec, = root.sheet_impedance
    for c, mask in enumerate((ctx.mask_ex, ctx.mask_ey)):
        assert np.any(mask)
        np.testing.assert_array_equal(_edge_values(ctx, c), np.asarray(spec.sigma_sheet)[mask])


@pytest.mark.parametrize("outside,span", [
    (1., (1., 9.)), (1., (.65, 9.8)), (1.5, (1.5, 9.5)), (.75, (.4, 9.1)),
])
def test_f0_record_reports_the_solved_extent(outside, span):
    """The electrical extent includes both overhangs while the node indices stay fixed."""
    sim = _build("f0", 8, outside != 1., sources=False, span=span, outside=outside)
    rec = {a.axis: a for a in sim.realized_geometry().entities[0].axes}
    assert rec["y"].node_range == (1, 9) and rec["y"].cell_range is None
    assert rec["y"].extent_m == pytest.approx((span[1] - span[0]) * DX, rel=1e-9)
    assert rec["y"].bounds_m == pytest.approx((span[0] * DX, span[1] * DX), rel=1e-9)
    assert rec["x"].extent_m == pytest.approx(NX * DX, rel=1e-9)
    assert rec["z"].extent_m == 0.0


def _planar(lo, hi):
    """The Box's rectangle as a non-Box shape: its own sampler, the same drawn faces."""
    from tests.unit.materials.test_sheet_impedance import PlanarSheet
    return PlanarSheet(2, lo[2], (lo[0], lo[1]), (hi[0], hi[1]))


@pytest.mark.parametrize("graded", [False, True], ids=["uniform", "graded"])
@pytest.mark.parametrize("span", [(1., 9.), (.65, 9.35)])
def test_a_rectangle_is_weighted_by_its_drawn_faces_whatever_shape_declares_it(graded, span):
    box = _sheet_ctx(_build("f0", 8, graded, sources=False, span=span), graded)
    other = _sheet_ctx(_build("f0", 8, graded, sources=False, shape=_planar, span=span), graded)
    for name in ("mask_ex", "mask_ey", "mask_ez"):
        np.testing.assert_array_equal(np.asarray(getattr(other, name)),
                                      np.asarray(getattr(box, name)), err_msg=name)
    for c in (0, 1):
        np.testing.assert_array_equal(_edge_values(other, c), _edge_values(box, c))


@pytest.mark.parametrize("span", [(0, 5), (5, 10), (2, 7)])
def test_a_periodic_axis_has_no_wall(span):
    """A drawn face on the seam node is a free edge like any other."""
    sim = _build("f0", 8, False, sources=False, y_boundary="periodic", span=span)
    ctx = _sheet_ctx(sim)
    rim = np.isin(np.nonzero(ctx.mask_ex)[1], np.asarray(span) % 10)
    assert rim.sum() == 2 * NX
    np.testing.assert_allclose(_edge_values(ctx, 0) * ETA0 * DX, np.where(rim, .5, 1.), rtol=1e-6)
    axis = {a.axis: a for a in sim.realized_geometry().entities[0].axes}["y"]
    assert axis.node_range == span
    assert axis.bounds_m == pytest.approx((span[0] * DX, span[1] * DX), rel=1e-9, abs=1e-15)
    assert axis.extent_m == pytest.approx(5 * DX, rel=1e-9)


@pytest.mark.parametrize("start", [0., .35])
def test_only_the_whole_period_has_no_rim_even_when_all_rows_are_loaded(start):
    sim = _build("f0", 8, False, sources=False, y_boundary="periodic", span=(start, 10))
    ctx = _sheet_ctx(sim)
    assert _rows(ctx.mask_ex, 1) == list(range(10))
    weights = np.ones(10)
    if start:
        weights[0], weights[1] = .5, .5 + 1 - start
    np.testing.assert_allclose(_edge_values(ctx, 0) * ETA0 * DX,
                               weights[np.nonzero(ctx.mask_ex)[1]], rtol=1e-6)
    np.testing.assert_allclose(_edge_values(ctx, 1) * ETA0 * DX, 1., rtol=1e-6)
    axis = {a.axis: a for a in sim.realized_geometry().entities[0].axes}["y"]
    assert axis.node_range == (int(np.ceil(start)), 10)
    assert axis.extent_m == pytest.approx((10 - start) * DX, rel=1e-9)


def test_strips_on_either_side_of_a_periodic_seam_are_solved_the_same_width():
    """Half of the period, drawn 0..5 or 5..10: |S21| = 1/(1 + 0.5/2) for both."""
    low = _s21("f0", 8, False, "periodic", span=(0, 5))
    high = _s21("f0", 8, False, "periodic", span=(5, 10))
    assert np.max(np.abs(low - 0.8)) < TOL, low
    assert np.max(np.abs(high - 0.8)) < TOL, high
    assert np.max(np.abs(low - high)) < 1e-4, (low, high)


def test_traced_and_eager_graded_meshes_solve_the_same_strip():
    """Traced and concrete cell sizes give the same width on a node line.

    The objective is summed over the record, so the cross-trace bar is 1e-4 of
    it; one cell of strip width moves it by 7 %, half a cell by 3.7 %.
    """
    import jax
    import jax.numpy as jnp

    from rfx.core.jax_utils import is_tracer
    from rfx.runners.nonuniform import run_nonuniform_path

    ny, nz = 10, 60
    dt = 0.9 / (C0 * np.sqrt(3.0 / (0.9 * DX) ** 2))

    def loss(scale):
        dy = ((jnp.full((ny,), DX) * scale).astype(jnp.float32) if is_tracer(scale)
              else np.full((ny,), DX) * float(scale))
        half = [1.25 * DX] * 4 + [DX] * 25
        sim = Simulation(snap="declared", freq_max=10e9, domain=(NX * DX, ny * DX, nz * DX), dx=DX,
                         dy_profile=dy, dz_profile=np.array(half + half[::-1]),
                         boundary=BoundarySpec(x="pec", y="pmc", z="cpml"),
                         cpml_layers=8, dt=float(dt), dt_min_cell=float(0.9 * DX))
        z = nz * DX / 2
        sim.add_thin_conductor(Box((0.0, 1 * DX, z), (NX * DX, 9 * DX, z)),
                               sigma_bulk=np.pi * F0 * MU0 / ETA0**2,
                               thickness=THICKNESS, surface_impedance_f0=F0)
        for j in range(ny):
            sim.add_source((DX, j * DX, nz * DX / 8), component="ex",
                           waveform=GaussianPulse(f0=F0, bandwidth=0.8),
                           amplitude_kind="field")
        sim.add_probe((DX, 5 * DX, 2 * nz * DX / 3), "ex")
        result = run_nonuniform_path(sim, n_steps=1500)
        return jnp.sum(jnp.asarray(result.time_series)[:, 0] ** 2)

    eager = float(loss(1.0))
    traced = float(jax.value_and_grad(loss)(jnp.float32(1.0))[0])
    assert eager > 0
    assert abs(traced - eager) <= 1e-4 * eager, (traced, eager)


def test_sheet_conducts_across_both_in_plane_axes():
    ctx = _sheet_ctx(_f0_sim(((2, 3, 5), (7, 8, 5))))
    scale = np.sqrt(np.pi * F0 * MU0 / 1e4) * DX
    for c, mask, faces in ((0, ctx.mask_ex, [3, 8]), (1, ctx.mask_ey, [2, 7])):
        rim = np.isin(np.nonzero(mask)[1 - c], faces)
        assert rim.sum() == 10
        np.testing.assert_allclose(_edge_values(ctx, c) * scale, np.where(rim, .5, 1.), rtol=1e-6)


def test_continuation_into_cpml_keeps_the_full_dual_width():
    sim = Simulation(freq_max=10e9, domain=(10 * DX,) * 3, dx=DX,
                     boundary="cpml", cpml_layers=3, snap="declared")
    sim.add_thin_conductor(Box((3 * DX, 0., 5 * DX), (7 * DX, 10 * DX, 5 * DX)),
                           sigma_bulk=1e4, thickness=THICKNESS, surface_impedance_f0=F0)
    ctx = _sheet_ctx(sim)
    assert _rows(ctx.mask_ex, 1) == list(range(sim._build_grid().shape[1]))
    np.testing.assert_allclose(_edge_values(ctx, 0) * np.sqrt(np.pi * F0 * MU0 / 1e4) * DX,
                               1., rtol=1e-6)


def test_one_orientation_stores_two_coefficients_per_tangential_component():
    import jax
    from rfx.materials.thin_conductor import sheet_edge_coeffs
    from rfx.model.materials import with_components
    from rfx.core.yee import init_materials
    from rfx.geometry.rasterize_grid import unpadded_high_walls

    sim = _f0_sim(((2, 2.65, 5), (7, 8.8, 5)))
    grid = sim._build_grid()
    materials = with_components(init_materials(grid.shape), grid, periodic=(False, False, False),
                                high_wall=unpadded_high_walls(grid))
    coeffs = sheet_edge_coeffs(_sheet_ctx(sim), materials.components, grid.dt)
    assert [a.shape for a in jax.tree.leaves(coeffs)] == [grid.shape] * 4
