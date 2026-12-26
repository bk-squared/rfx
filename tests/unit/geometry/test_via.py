"""Via / through-hole geometry tests."""

import jax
import numpy as np
import pytest

from rfx import Simulation, vmap_material_sweep
from rfx.boundaries.spec import BoundarySpec
from rfx.errors import RfxRefusal
from rfx.geometry.csg import Box
from rfx.geometry.via import Via
from rfx.interop import design_to_dict, simulation_from_design
from tests._scene_changes import assert_same, mirror, run_pair


class TestViaConstruction:
    """Basic construction and validation."""

    def test_basic_construction(self):
        via = Via(
            center=(0.01, 0.01),
            drill_radius=0.15e-3,
            pad_radius=0.3e-3,
            layers=[(0, 0.8e-3), (0.8e-3, 1.6e-3)],
        )
        assert via.center == (0.01, 0.01)
        assert via.drill_radius == 0.15e-3
        assert via.pad_radius == 0.3e-3
        assert via.material == "pec"

    def test_custom_material(self):
        via = Via(
            center=(0, 0),
            drill_radius=0.1e-3,
            pad_radius=0.2e-3,
            layers=[(0, 1e-3)],
            material="copper",
        )
        assert via.material == "copper"

    def test_invalid_drill_radius(self):
        with pytest.raises(ValueError, match="drill_radius must be positive"):
            Via(center=(0, 0), drill_radius=0, pad_radius=0.2e-3, layers=[(0, 1e-3)])

    def test_pad_smaller_than_drill_raises(self):
        with pytest.raises(ValueError, match="pad_radius.*must be >= drill_radius"):
            Via(
                center=(0, 0),
                drill_radius=0.3e-3,
                pad_radius=0.1e-3,
                layers=[(0, 1e-3)],
            )

    def test_empty_layers_raises(self):
        with pytest.raises(ValueError, match="layers must be non-empty"):
            Via(center=(0, 0), drill_radius=0.1e-3, pad_radius=0.2e-3, layers=[])


class TestViaShapes:
    """Shape generation from to_shapes()."""

    def test_two_layers_shape_count(self):
        """Two layers with shared boundary: 1 conductor + 3 unique z-boundaries."""
        via = Via(
            center=(0.01, 0.01),
            drill_radius=0.15e-3,
            pad_radius=0.3e-3,
            layers=[(0, 0.8e-3), (0.8e-3, 1.6e-3)],
        )
        shapes = via.to_shapes()
        assert len(shapes) == 4
        for shape, mat in shapes:
            assert isinstance(shape, Box)
            assert mat == "pec"

    def test_conductor_spans_all_layers(self):
        """Vertical conductor should span from z_min to z_max."""
        via = Via(
            center=(0.005, 0.005),
            drill_radius=0.15e-3,
            pad_radius=0.3e-3,
            layers=[(0, 0.8e-3), (0.8e-3, 1.6e-3)],
        )
        shapes = via.to_shapes()
        conductor = shapes[0][0]
        assert conductor.corner_lo[2] == pytest.approx(0.0)
        assert conductor.corner_hi[2] == pytest.approx(1.6e-3)

    def test_conductor_width_matches_drill(self):
        """Conductor cross-section should be 2 * drill_radius."""
        x, y = 0.005, 0.01
        r_drill = 0.15e-3
        via = Via(
            center=(x, y),
            drill_radius=r_drill,
            pad_radius=0.3e-3,
            layers=[(0, 1e-3)],
        )
        conductor = via.to_shapes()[0][0]
        assert conductor.corner_lo[0] == pytest.approx(x - r_drill)
        assert conductor.corner_hi[0] == pytest.approx(x + r_drill)
        assert conductor.corner_lo[1] == pytest.approx(y - r_drill)
        assert conductor.corner_hi[1] == pytest.approx(y + r_drill)

    def test_pad_width_matches_pad_radius(self):
        """Pads should be 2 * pad_radius wide."""
        x, y = 0.01, 0.01
        r_pad = 0.3e-3
        via = Via(
            center=(x, y),
            drill_radius=0.15e-3,
            pad_radius=r_pad,
            layers=[(0, 1e-3)],
        )
        pad = via.to_shapes()[1][0]
        assert pad.corner_lo[0] == pytest.approx(x - r_pad)
        assert pad.corner_hi[0] == pytest.approx(x + r_pad)
        assert pad.corner_lo[1] == pytest.approx(y - r_pad)
        assert pad.corner_hi[1] == pytest.approx(y + r_pad)

    def test_pads_are_zero_thickness(self):
        """Pads declare zero thickness — a SHEET (#931 §1.5); the barrel is
        a volume.

        One primitive emits both declarations, which is why ``Via`` is the
        clearest case in the contract: the drill-radius conductor spans the
        layers and owns cells, each pad is a footprint on the layer face it
        was drawn on and owns none. Realization pinned in
        ``test_realized_edges_per_primitive.py::
        test_via_barrel_is_a_volume_and_its_pads_are_sheets``.
        """
        via = Via(
            center=(0, 0),
            drill_radius=0.1e-3,
            pad_radius=0.2e-3,
            layers=[(0, 1e-3)],
        )
        shapes = via.to_shapes()
        for shape, _ in shapes[1:]:
            assert shape.corner_lo[2] == shape.corner_hi[2]

    def test_single_layer(self):
        """Via with single layer: 1 conductor + 2 pads (top and bottom)."""
        via = Via(
            center=(0, 0),
            drill_radius=0.1e-3,
            pad_radius=0.2e-3,
            layers=[(0, 1e-3)],
        )
        shapes = via.to_shapes()
        assert len(shapes) == 3

    def test_three_layers(self):
        """Via with three layers: 1 conductor + 4 unique boundary pads."""
        via = Via(
            center=(0, 0),
            drill_radius=0.1e-3,
            pad_radius=0.2e-3,
            layers=[(0, 0.5e-3), (0.5e-3, 1.0e-3), (1.0e-3, 1.5e-3)],
        )
        shapes = via.to_shapes()
        assert len(shapes) == 5

    def test_shared_boundary_deduplication(self):
        """Adjacent layers sharing a z-boundary produce only one pad there."""
        via_two = Via(
            center=(0, 0),
            drill_radius=0.1e-3,
            pad_radius=0.2e-3,
            layers=[(0, 1e-3), (1e-3, 2e-3)],
        )
        shapes = via_two.to_shapes()
        pad_zs = [s.corner_lo[2] for s, _ in shapes[1:]]
        assert len(pad_zs) == 3
        assert len(set(pad_zs)) == 3

    def test_custom_material_propagates(self):
        """All shapes should carry the specified material."""
        via = Via(
            center=(0, 0),
            drill_radius=0.1e-3,
            pad_radius=0.2e-3,
            layers=[(0, 1e-3)],
            material="copper",
        )
        for _, mat in via.to_shapes():
            assert mat == "copper"


class TestViaAlias:
    """to_simulation_items is an alias for to_shapes."""

    def test_alias_matches(self):
        via = Via(
            center=(0.01, 0.01),
            drill_radius=0.15e-3,
            pad_radius=0.3e-3,
            layers=[(0, 0.8e-3)],
        )
        assert via.to_simulation_items() == via.to_shapes()


class TestViaRepr:
    def test_repr(self):
        via = Via(
            center=(0, 0),
            drill_radius=0.1e-3,
            pad_radius=0.2e-3,
            layers=[(0, 1e-3)],
        )
        r = repr(via)
        assert "Via(" in r
        assert "drill_radius" in r
        assert "pad_radius" in r


SHEET_EDGE = .25 * 2 ** .5


def solved_scene(via, *, pieces=False, port=False, **options):
    """A metal via between a source and a probe, drawn whole or as its pieces."""
    given = dict(domain=(.020, .020, .010), dx=1e-3, freq_max=15e9, boundary="pec", cpml_layers=0, snap="declared")
    sim = Simulation(**{**given, **options})
    for shape in [box for box, _ in via.to_shapes()] if pieces else [via]:
        sim.add(shape, material="pec")
    if port:
        sim.add_port((.010, .010, .005), "ez", impedance=50., extent=.002, terminates=via)
    sim.add_source((.004, .005, .001), "ez")
    sim.add_probe((.016, .014, .001), "ez")
    return sim


def metal_via(layers, pad_radius=.004, drill_radius=.001):
    return Via(center=(.010, .010), drill_radius=drill_radius, pad_radius=pad_radius, layers=layers)


@pytest.mark.parametrize("options, run", [
    pytest.param({}, {}, id="uniform"),
    pytest.param(dict(domain=(.020, .020, 0), dz_profile=np.array([1e-3] * 5 + [.8e-3] * 5)), {}, id="graded"),
    pytest.param(dict(boundary=BoundarySpec(x="periodic", y="pec", z="pec")), {}, id="periodic"),
    pytest.param(dict(boundary="cpml", cpml_layers=6), dict(devices=2), id="two devices"),
])
def test_a_metal_via_is_solved_as_its_pieces(options, run):
    if "devices" in run:
        run = dict(devices=jax.devices()[:run["devices"]])
        assert len(run["devices"]) == 2
    via = metal_via([(.002, .005)])
    whole, pieces = (solved_scene(via, pieces=p, **options) for p in (False, True))
    for a, b in zip(whole.realized_geometry().edge_masks, pieces.realized_geometry().edge_masks, strict=True):
        assert np.any(b)
        np.testing.assert_array_equal(a, b)
    first, second = (np.asarray(s.run(n_steps=200, **run).time_series) for s in (whole, pieces))
    assert np.any(second)
    np.testing.assert_array_equal(first, second)


@pytest.mark.parametrize("layers", [[(0., .003)], [(0., .002), (.002, .005)]], ids=["one layer", "two layers"])
def test_a_standing_and_a_hanging_via_read_the_same(layers):
    """A pad has no thickness, so turning the box upside down changes nothing."""
    assert_same(run_pair(solved_scene(metal_via(layers)), mirror("z"), n_steps=300))


def test_strict_mode_judges_each_pad_as_a_sheet():
    """A sheet is solved a quarter of the cell diagonal past its last node at each free edge."""
    layers = [(.002, .005)]
    with pytest.raises(RfxRefusal, match=r"geometry\[0\]\.pad\[0\] 'pec' x: drawn 8mm.*solved as 8.707mm"):
        solved_scene(metal_via(layers), snap="strict").run(n_steps=2)
    drawn_as_solved = metal_via(layers, pad_radius=(3 + SHEET_EDGE) * 1e-3)
    assert np.any(solved_scene(drawn_as_solved, snap="strict").run(n_steps=100).time_series)


def test_a_barrel_thinner_than_a_cell_is_refused_by_name():
    sim, refusal = solved_scene(metal_via([(.002, .005)], drill_radius=.3e-3)), "The barrel of PEC Via 'pec' is thinner"
    assert any(issue.severity == "error" and refusal in issue for issue in sim.preflight())
    with pytest.raises(RfxRefusal, match=refusal):
        sim.run(n_steps=2)


def test_a_number_means_the_same_shape_with_a_via_before_it():
    """An integer ``terminates=`` and ``geometry[n]`` count ``add()`` calls, not pieces."""
    via, strip = metal_via([(0., .003)]), Box((.013, .008, .006), (.018, .012, .007))
    named = {}
    for name in (0, via, 1, strip):
        sim = solved_scene(via).add(strip, material="pec")
        sim.add_port((.013, .010, .004), "ez", impedance=50., extent=.002, terminates=name)
        document = design_to_dict(sim)
        rebuilt = simulation_from_design(document)
        assert design_to_dict(rebuilt) == document
        shapes, again = ([ref.entry.shape for ref in s._ports[-1].terminates] for s in (sim, rebuilt))
        assert shapes == again
        named[name] = shapes, document["excitations"]["lumped_ports"][-1]["terminates"]
    pieces = [box for box, _ in via.to_shapes()]
    assert named[0] == named[via] == (pieces, [["_geometry", 0]])
    assert named[1] == named[strip] == ([strip], [["_geometry", 1]])
    assert [e.label for e in sim.realized_geometry().entities] == [
        "geometry[0].barrel", "geometry[0].pad[0]", "geometry[0].pad[1]", "geometry[1]"]


def test_a_port_ends_on_a_whole_via_or_is_refused():
    """A design document names shapes, so a port that named one pad came back on every piece."""
    via = metal_via([(0., .003)])
    sim = solved_scene(via, port=True)

    def end_on(name):
        sim.add_port((.010, .010, .005), "ez", impedance=50., extent=-.002, terminates=name)

    for one in (via.to_shapes()[2][0], sim._ports[0].terminates[2]):
        with pytest.raises(ValueError, match=r"geometry\[0\]\.pad\[1\], one piece of a Via.* by 0, the number"):
            end_on(one)
    end_on([box for box, _ in via.to_shapes()])
    for s in (sim, simulation_from_design(design_to_dict(sim))):
        assert len(s._geometry) == 3
        assert [ref.entry for ref in s._ports[-1].terminates] == s._geometry


def test_a_later_change_of_the_drawn_via_changes_nothing():
    layers = [(0., .003)]
    via = metal_via(layers)
    sim = solved_scene(via)
    before = design_to_dict(sim)["geometry"]
    layers.append((.003, .006))
    via.pad_radius = .006
    sim.add_port((.010, .010, .005), "ez", impedance=50., extent=-.002, terminates=via)
    assert [ref.entry for ref in sim._ports[-1].terminates] == sim._geometry
    document = design_to_dict(sim)
    assert document["geometry"] == before
    for a, b in zip(sim.realized_geometry().edge_masks,
                    simulation_from_design(document).realized_geometry().edge_masks, strict=True):
        assert np.any(a)
        np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("first, second", [(1., 1e7), (1e7, 1.)], ids=["to metal", "from metal"])
def test_a_via_is_drawn_again_when_its_material_changes_class(first, second):
    """By a conductivity sweep, and by registering the material again."""
    def scene(sigma, terminates=None):
        sim = Simulation(domain=(.020, .020, .010), dx=1e-3, freq_max=15e9, boundary="pec", snap="declared")
        sim.add_material("post", eps_r=2., sigma=sigma).add(metal_via([(.002, .005)]), material="post")
        sim.add_source((.004, .005, .001), "ez")
        sim.add_probe((.016, .014, .001), "ez")
        sim.add_port((.010, .010, .007), "ez", impedance=50., extent=-.002, terminates=terminates)
        return sim

    expected = np.asarray(scene(second).run(n_steps=100).time_series)
    assert np.any(expected)
    sim = scene(first, 0 if first > 1e6 else None)
    swept = vmap_material_sweep(sim, "post.sigma", [second], n_steps=100)
    np.testing.assert_array_equal(swept.time_series[0], expected)
    sim.add_material("post", eps_r=2., sigma=second)
    assert all(any(ref.entry is entry for entry in sim._geometry) for ref in sim._ports[-1].terminates)
    np.testing.assert_array_equal(sim.run(n_steps=100).time_series, expected)
    np.testing.assert_array_equal(simulation_from_design(design_to_dict(sim)).run(n_steps=100).time_series, expected)


def test_a_via_is_named_by_its_object_after_its_material_changed():
    via = metal_via([(.002, .005)])
    sim = Simulation(domain=(.020, .020, .010), dx=1e-3, freq_max=15e9, boundary="pec", snap="declared")
    sim.add_material("post", sigma=1e7).add(via, material="post")
    sim.add_material("post", sigma=1.).add_material("post", sigma=1e7)
    for name in (via, 0):
        sim.add_port((.010, .010, .007), "ez", impedance=50., extent=-.002, terminates=name)
        assert [ref.entry for ref in sim._ports[-1].terminates] == sim._geometry


def test_the_design_document_keeps_a_via_whole():
    via = metal_via([(0., .005)])
    scene = solved_scene(via, port=True).add(via, material="pec")
    document = design_to_dict(scene)
    assert [entry["shape"]["kind"] for entry in document["geometry"]] == ["via", "via"]
    assert "pec" in document["material_library"]
    assert [list(ref) for ref in document["excitations"]["lumped_ports"][0]["terminates"]] == [["_geometry", 0]]
    rebuilt = simulation_from_design(document)
    assert design_to_dict(rebuilt) == document
    for a, b in zip(rebuilt.realized_geometry().edge_masks,
                    solved_scene(via, pieces=True).realized_geometry().edge_masks, strict=True):
        np.testing.assert_array_equal(a, b)
