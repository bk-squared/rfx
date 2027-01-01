"""A box means the same cells on every axis: in the one layer of a 2-D run, over a period and beside a pad."""

import jax.numpy as jnp
import numpy as np
import pytest

import rfx
from rfx import Box, Cylinder, GaussianPulse, Simulation
from rfx._internal._axis_frame import AxisExtent, box_index, box_pieces, solved_nodes
from rfx.boundaries.spec import BoundarySpec
from rfx.fidelity import fidelity_report
from rfx.interop import design_to_dict, simulation_from_design
from rfx.mesh_edges import edge_aware_profiles
from tests._scene_changes import shift

PERIOD = 20e-3


@pytest.mark.parametrize("mode", ["2d_tmz", "2d_tez"])
def test_the_radiated_flux_stop_ends_a_2d_run(mode):
    sim = Simulation(freq_max=10e9, domain=(.024, .018, .001), dx=1e-3, mode=mode, boundary="cpml", cpml_layers=8)
    component = "ez" if mode == "2d_tmz" else "ex"
    sim.add_source((.012, .009, 0.), component, amplitude_kind="current",
                   waveform=GaussianPulse(6e9, bandwidth=.9, amplitude=1e-9))
    sim.add_probe((.018, .009, 0.), component)
    result = sim.run(until_decay=1e-3, decay_check_interval=10, decay_max_steps=900,
                     radiated_flux_box=((.006, .004, 0.), (.018, .014, .001)))
    stop = next(d.values for d in result.diagnostics if d.code == "until_decay.stop")
    assert np.isfinite(stop["reached"]) and stop["reached"] <= 1e-3
    assert result.time_series.shape[0] < 900


def design_scene(end, *, graded=False, step=2e-3):
    """Metal walls on x and z; a design of 8 mm along the period that ends at ``end``, its source and its probe."""
    mesh = {"dz_profile": np.full(6, 2e-3)} if graded else {}
    sim = Simulation(domain=(12e-3, PERIOD, 0. if graded else 12e-3), dx=step, freq_max=15e9,
                     boundary=BoundarySpec(x="pec", y="periodic", z="pec"), **mesh)
    sim.add_material("high", eps_r=7.)
    sim.add_source((6e-3, (end + 4e-3) % PERIOD, 6e-3), "ez", waveform=GaussianPulse(f0=10e9, bandwidth=.8),
                   amplitude_kind="current")
    sim.add_probe((6e-3, (end - 12e-3) % PERIOD, 6e-3), "ez")
    return sim


def box(end):
    return dict(corner_lo=(4e-3, end - 8e-3, 4e-3), corner_hi=(8e-3, end, 8e-3))


def energy(result):
    return jnp.sum(result.time_series[:, 0] ** 2)


def by_optimize(end, graded=False):
    out = rfx.optimize(design_scene(end, graded=graded), rfx.DesignRegion(**box(end), eps_range=(1., 7.)), energy,
                       n_iters=3, n_steps=300, verbose=False)
    return out.loss_history, out.eps_design


def by_topology(end):
    out = rfx.topology_optimize(design_scene(end), rfx.TopologyDesignRegion(
        **box(end), material_bg="air", material_fg="high"), energy, n_iterations=2, verbose=False)
    return out.history, out.density


def by_stages(end):
    out = rfx.progressive_optimize(
        lambda step: design_scene(end, step=step), rfx.DesignRegion(**box(end), eps_range=(1., 7.)), energy,
        [rfx.ProgressiveStage(dx=h, n_iters=2, n_steps=300) for h in (2e-3, 1e-3)], verbose=False)
    return out.stages[-1].loss_history, out.stages[-1].eps_design


@pytest.mark.parametrize("design", [
    pytest.param(by_optimize, id="optimize"),
    pytest.param(lambda end: by_optimize(end, graded=True), id="optimize-graded"),
    pytest.param(by_topology, id="topology"),
    pytest.param(by_stages, id="progressive"),
])
def test_a_design_moved_to_the_end_of_the_period_is_the_same_design(design):
    """The upper corner lies inside the period, then on its end. Loss, gradient steps and design must agree."""
    (loss, values), (moved_loss, moved_values) = design(14e-3), design(PERIOD)
    assert values.shape == moved_values.shape
    np.testing.assert_allclose(moved_loss, loss, rtol=1e-4)
    np.testing.assert_allclose(moved_values, values, rtol=1e-3)


def test_a_design_over_the_whole_period_holds_each_layer_once():
    grid = design_scene(14e-3)._build_grid()
    lo, hi = grid.interval_to_indices((4e-3, 0., 4e-3), (8e-3, PERIOD, 8e-3))
    nodes = solved_nodes(grid, lo, hi)
    assert [len(r) for r in nodes] == [3, 10, 3]
    assert np.zeros(grid.shape)[box_index(nodes, grid.shape)].shape == (3, 10, 3)


def test_the_pieces_of_a_box_over_the_seam_are_its_cells():
    grid = design_scene(14e-3)._build_grid()
    nodes = solved_nodes(grid, *grid.interval_to_indices(box(PERIOD)["corner_lo"], box(PERIOD)["corner_hi"]))
    written, pieced = np.zeros(grid.shape, int), np.zeros(grid.shape, int)
    written[box_index(nodes, grid.shape)] = 1
    for i0, i1, j0, j1, k0, k1 in box_pieces(nodes, grid.shape):
        pieced[i0:i1, j0:j1, k0:k1] += 1
    np.testing.assert_array_equal(written, pieced)
    assert written.sum() == 3 * 5 * 3 and written[:, 0].sum() == 9


def test_a_pad_is_no_part_of_a_design():
    grid = Simulation(domain=(12e-3,) * 3, dx=2e-3, freq_max=15e9, cpml_layers=5)._build_grid()
    axis = AxisExtent.of(grid, 0)
    assert (axis.first, axis.count) == (5, 7)
    assert axis.nodes(3, 40) == range(5, 12)


def findings(sim):
    return sorted((f.code, f.severity, str(f.loc)) for f in sim.preflight())


def sheet_scene(y, body):
    """A body in the middle of an x line, periodic across, drawn over ``y``."""
    sim = Simulation(freq_max=10e9, domain=(.024, .012, .012), dx=1e-3, cpml_layers=8,
                     boundary=BoundarySpec(x="cpml", y="periodic", z="periodic"))
    sheet = Box((.012, y[0], 0.), (.012, y[1], .012))
    block = Box((.012, y[0], 0.), (.014, y[1], .012))
    sim.add_material("foam", eps_r=3.)
    if body in FILMS:
        sim.add_thin_conductor(sheet, thickness=1e-6, **FILMS[body])
    elif body == "butted":
        middle = .5 * (y[0] + y[1]) + .4e-3
        sim.add(Box((.012, y[0], 0.), (.012, middle, .012)), material="pec")
        sim.add(Box((.012, middle, 0.), (.012, y[1], .012)), material="pec")
    elif body == "rod":
        sim.add(Cylinder((.013, .5 * (y[0] + y[1]), .006), radius=.003, height=.012, axis="z"), material="foam")
    else:
        if body in ("block", "sheet on block"):
            sim.add(block, material="pec")
        if body == "slab":
            sim.add(block, material="foam")
        if body in ("pec", "sheet on block"):
            sim.add(sheet, material="pec")
    sim.add_source((.006, .006, .006), "ey", waveform=GaussianPulse(f0=6e9, bandwidth=.8), amplitude_kind="current")
    sim.add_probe((.018, .006, .006), "ey")
    return sim


FILMS = {"film": dict(sigma_bulk=5.8e7), "f0 film": dict(sigma_bulk=5.8e7, surface_impedance_f0=6e9),
         "resistive film": dict(sigma_bulk=1e6 / 30.)}


def sizes(sim):
    """Each body's findings, realized size and face residuals as ``fidelity_report`` gives them."""
    return [(item["entity"], sorted(f["kind"] for f in item["findings"]),
             [(axis["realized_extent_um"], *axis["face_residual_um"]) for axis in item.get("axes", ())])
            for item in fidelity_report(sim)]


@pytest.mark.parametrize("sheet", ["pec", "film"])
@pytest.mark.parametrize("y", [pytest.param((0., .012), id="period"), pytest.param((-1., 1.), id="beyond")])
def test_a_sheet_over_the_whole_period_has_no_size_finding(sheet, y):
    codes = [f for f in sheet_scene(y, sheet).preflight() if f.code == "realization"]
    assert not codes, [str(f) for f in codes]


def test_a_block_over_the_whole_period_lies_on_the_lattice():
    assert not sheet_scene((0., .012), "block").preflight().by_code("off_lattice_design_edges")


@pytest.mark.parametrize("y", [pytest.param((.002, .008), id="on-node"), pytest.param((.0023, .0083), id="off-node")])
@pytest.mark.parametrize("body", ["pec", *FILMS, "butted", "block", "sheet on block", "slab", "rod"])
def test_a_body_reads_the_same_size_and_findings_anywhere_in_the_period(body, y):
    document = design_to_dict(sheet_scene(y, body))
    scenes = [simulation_from_design(change.document(document) if change else document)
              for change in (None, shift("y", 4), shift("y", 7))]
    here, at_the_end, across = map(findings, scenes)
    assert here == at_the_end == across
    here, at_the_end, across = map(sizes, scenes)
    for moved in (at_the_end, across):
        for (name, kinds, extents), (_, moved_kinds, moved_extents) in zip(here, moved, strict=True):
            assert moved_kinds == kinds, name
            np.testing.assert_allclose(moved_extents, extents, atol=1e-6, err_msg=name)


def strip(*pieces):
    """One z-normal strip on a mesh built for its edges, drawn as the given x spans (mm)."""
    domain, mm = (.020, .010, .006), 1e-3
    whole = [Box((4 * mm, 3 * mm, 2 * mm), (16 * mm, 7 * mm, 2 * mm))]
    sim = Simulation(freq_max=10e9, domain=domain, dx=.5e-3, boundary="pec", cpml_layers=0,
                     **edge_aware_profiles(domain, .5e-3, sheets=whole, axes="xyz"))
    for lo, hi in pieces:
        sim.add_thin_conductor(Box((lo * mm, 3 * mm, 2 * mm), (hi * mm, 7 * mm, 2 * mm)))
    return sim


def test_a_joined_end_is_no_edge_of_a_sheet():
    joined = strip((4., 9.9), (9.9, 16.))
    assert not joined.preflight().by_code("realization")
    assert not joined.preflight().by_code("off_lattice_design_edges")


def test_an_end_at_a_gap_is_still_an_edge_of_a_sheet():
    assert strip((4., 9.9), (11.1, 16.)).preflight().by_code("off_lattice_design_edges")


class Plate:
    """A custom sheet on x = 12 mm that covers the period, with or without the image of its first row."""

    def __init__(self, closed):
        self.closed = closed

    def bounding_box(self):
        return (.012, 0., 0.), (.012, .012, .012)

    def mask_on_coords(self, x, y, z):
        inside = (y > -1e-9) & (y < (.012 + 1e-9 if self.closed else .0115))
        return (jnp.abs(x - .012) < 1e-9)[:, None, None] & inside[None, :, None] & (z > -1.)[None, None, :]


@pytest.mark.parametrize("closed", [True, False])
def test_a_slot_at_the_end_of_the_period_is_named(closed):
    sim = sheet_scene((.002, .008), "none")
    sim.add_thin_conductor(Plate(closed))
    found = sim.preflight().by_code("sheet_open_at_period")
    assert [f.loc for f in found] == ([] if closed else ["thin_conductor[0]"])


def lit_sheet(side, **wave):
    """A plane wave on a sheet that fills the cross-section; the sides are absorbers, wrapped by the wave."""
    sim = Simulation(freq_max=16e9, domain=(.040, .008, .008), dx=1e-3, boundary="cpml", cpml_layers=8)
    sim.add_material("slab", eps_r=3.)
    sim.add(Box((.024, -side, -side), (.028, side, side)), material="slab")
    sim.add(Box((.020, -side, -side), (.020, side, side)), material="pec")
    sim.add_tfsf_source(f0=9e9, bandwidth=.8, polarization="ez", direction="+x", margin=3, **wave)
    sim.add_probe((.030, .004, .004), "ez")
    return sim


@pytest.mark.parametrize("wave", [pytest.param({}, id="normal"),
                                  pytest.param(dict(angle_deg=30., method="methodB"), id="open-oblique")])
def test_preflight_and_the_run_realize_the_same_conductor_edges(wave):
    from rfx.boundaries.tfsf import run_periodic_flags
    from rfx.model.conductors import realized_conductors
    sim = lit_sheet(1., **wave)
    audit = sim._campaign_ctx().realized()
    root = realized_conductors(sim, sim._build_realized_grid(), periodic=run_periodic_flags(sim))
    assert audit.periodic == root.periodic != (False,) * 3
    for seen, solved in zip(audit.pec_edges, root.pec_edges):
        np.testing.assert_array_equal(np.asarray(seen), np.asarray(solved))


def test_a_drawing_beyond_a_wrapped_absorber_has_no_size_finding():
    found = [f for f in lit_sheet(1.).preflight() if f.code == "realization"]
    assert not found, [str(f) for f in found]


@pytest.mark.parametrize("mode", ["2d_tmz", "2d_tez"])
@pytest.mark.parametrize("body", ["dielectric", "block", "sheet", "film"])
def test_a_two_dimensional_model_with_a_periodic_thin_axis_is_read_and_run(mode, body):
    """The thin axis of a 2-D model has no length, and a plane wave makes it periodic."""
    sim = Simulation(freq_max=15e9, domain=(.024, .012, 1e-3), dx=1e-3, cpml_layers=6, snap="declared", mode=mode,
                     boundary=BoundarySpec(x="cpml", y="periodic", z="cpml"))
    low, high = (.010, .004, 0.), (.014, .008, 1e-3)
    if body == "film":
        sim.add_thin_conductor(Box((.012, .004, 0.), (.012, .008, 1e-3)), sigma_bulk=1e4, thickness=1e-6)
    elif body == "sheet":
        sim.add(Box((.012, .004, 0.), (.012, .008, 1e-3)), material="pec")
    else:
        sim.add_material("m", eps_r=4.)
        sim.add(Box(low, high), material="m" if body == "dielectric" else "pec")
    component = "ez" if mode == "2d_tmz" else "ey"
    sim.add_tfsf_source(f0=8e9, bandwidth=.8, polarization=component, margin=2)
    sim.add_probe((.018, .006, 0.), component)
    sim.preflight()
    axes = [item["axes"] for item in sim.fidelity_report(print_report=False) if item.get("axes")]
    assert axes and {axis["axis"] for axis in axes[0]} >= {"x", "y"}
    record = np.asarray(sim.run(n_steps=60, compute_s_params=False, skip_preflight=True).time_series)
    assert np.isfinite(record).all() and np.any(record)
