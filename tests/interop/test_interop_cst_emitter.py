"""Contract tests for the rfx → CST Studio Suite script emitter.

They need no CST and no licence. They pin what a user of the cross-check
depends on: the plan (shapes, ownership by rfx's painting order, ports and
their orientation, conductors meeting a port as rfx realizes them, conformal
walls, boundaries, band), every refusal, the Drude parameter map proven by
evaluating both permittivity definitions at three frequencies, that the
emitted script compiles, and that its VBA carries the planned values for
small public cases: a PEC-post cavity, a dielectric slab between two
waveguide ports, a lumped-port dipole with a far field and a microstrip line.
"""

from __future__ import annotations

import ast
import copy
import math

import pytest

from rfx.api import Simulation
from rfx.boundaries.spec import Boundary, BoundarySpec
from rfx.geometry import Box, Cylinder, Via
from rfx.interop import (
    CST_EMITTER_VERSION,
    UnsupportedDesignFeature,
    design_to_dict,
    emit_cst_script,
    plan_cst_projection,
)
from rfx.materials.lorentz import drude_pole
from rfx.sources.sources import GaussianPulse


def _refuses(match: str):
    return pytest.raises(UnsupportedDesignFeature, match=match)


def _cavity(port2_z: float = 0.005, port2_extent: float | None = None) -> Simulation:
    sim = Simulation(freq_max=2.0e9, domain=(0.030, 0.020, 0.015), dx=5.0e-3,
                     boundary="pec", cpml_layers=0)
    sim.add_material("fill", eps_r=2.2)
    sim.add_material("cap", eps_r=4.0)
    sim.add(Box((0.020, 0.0, 0.0), (0.030, 0.010, 0.015)), material="pec")
    sim.add(Box((0.0, 0.0, 0.0), (0.030, 0.020, 0.005)), material="fill")
    sim.add(Box((0.005, 0.005, 0.0), (0.025, 0.015, 0.005)), material="cap")
    sim.add_port(position=(0.010, 0.010, 0.005), component="ez", impedance=50.0,
                 waveform=GaussianPulse(f0=1.0e9, bandwidth=0.8))
    sim.add_port(position=(0.015, 0.010, port2_z), component="ez", impedance=50.0, excite=False,
                 extent=port2_extent)
    return sim


def _waveguide(material: str = "slab", **properties) -> Simulation:
    walls = Boundary(lo="pec", hi="pec")
    sim = Simulation(freq_max=15e9, domain=(0.060, 0.022, 0.010), dx=1.0e-3, cpml_layers=8,
                     boundary=BoundarySpec(x="cpml", y=walls, z=walls))
    sim.add_material(material, **(properties or {"eps_r": 4.0}))
    sim.add(Box((0.025, 0.0, 0.0), (0.035, 0.022, 0.010)), material=material)
    sim.add_waveguide_port(0.010, direction="+x", f0=10e9, bandwidth=0.3, name="left")
    sim.add_waveguide_port(0.050, direction="-x", f0=10e9, bandwidth=0.3, name="right")
    return sim


def _conformal_guide() -> Simulation:
    sim = Simulation(freq_max=15e9, domain=(0.060, 0.024, 0.010), dx=1.0e-3, cpml_layers=8,
                     boundary=BoundarySpec(x="cpml", y=Boundary(lo="pec", hi="pec", conformal=True),
                                           z=Boundary(lo="pec", hi="pec")))
    sim.add_material("slab", eps_r=4.0)
    sim.add(Box((0.025, 0.0, 0.0), (0.035, 0.024, 0.010)), material="slab")
    for x, direction, name in ((0.010, "+x", "left"), (0.050, "-x", "right")):
        sim.add_waveguide_port(x, direction=direction, y_range=(0.001, 0.023), f0=10e9, bandwidth=0.3,
                               name=name)
    return sim


def _dipole(upper_z: float = 0.0995, arm=None) -> Simulation:
    sim = Simulation(freq_max=3.0e9, domain=(0.120, 0.120, 0.160), dx=2.0e-3,
                     boundary="cpml", cpml_layers=8)
    sim.add(Cylinder(center=(0.060, 0.060, 0.0605), radius=0.002, height=0.035, axis="z"), material="pec")
    sim.add(arm or Cylinder(center=(0.060, 0.060, upper_z), radius=0.002, height=0.035, axis="z"),
            material="pec")
    sim.add_port(position=(0.060, 0.060, 0.078), component="ez", impedance=73.0, extent=0.004,
                 waveform=GaussianPulse(f0=1.5e9, bandwidth=0.8))
    sim.add_ntff_box((0.020, 0.020, 0.020), (0.100, 0.100, 0.140), freqs=[1.5e9])
    return sim


def _msl() -> Simulation:
    sim = Simulation(freq_max=10e9, domain=(0.032, 0.020, 0.010), dx=0.5e-3, cpml_layers=8,
                     boundary=BoundarySpec(x="cpml", y="cpml", z=Boundary(lo="pec", hi="cpml")))
    sim.add_material("sub", eps_r=3.0)
    sim.add(Box((0.0, 0.0, 0.0), (0.032, 0.020, 0.001)), material="sub")
    sim.add(Box((0.0, 0.0075, 0.001), (0.032, 0.0125, 0.0015)), material="pec")
    sim.add_msl_port((0.008, 0.010, 0.0), width=0.005, height=0.001, direction="+x",
                     waveform=GaussianPulse(f0=5e9, bandwidth=0.8))
    sim.add_msl_port((0.024, 0.010, 0.0), width=0.005, height=0.001, direction="-x", excite=False)
    return sim


_FIXTURES = {"cavity": _cavity, "waveguide": _waveguide, "dipole": _dipole, "msl": _msl}


def _literals(src: str) -> dict:
    out = {}
    for node in ast.parse(src).body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            out[node.targets[0].id] = ast.literal_eval(node.value)
    return out


def _codes(src: str) -> list[str]:
    return [code for _, code in _literals(src)["HISTORY"]]


def _block(codes: list[str], name: str) -> str:
    return next(c for c in codes if f'.Name "{name}"' in c)


def test_cavity_plan_keeps_rfx_painting_order():
    common = plan_cst_projection(design_to_dict(_cavity())).common
    owners = {s.ident: s.owners for s in common.solids}
    assert owners == {"rfx_g0": (), "rfx_g1": ("rfx_g0", "rfx_g2"), "rfx_g2": ("rfx_g0",)}
    assert common.faces == dict.fromkeys(common.faces, "pec")
    assert [p.family for p in common.ports] == ["lumped", "lumped"]
    assert common.ports[0].start == pytest.approx((10.0, 10.0, 5.0))
    assert common.ports[0].stop == pytest.approx((10.0, 10.0, 10.0))
    assert common.band_hz == pytest.approx((0.2e9, 1.8e9))
    assert common.report_freqs_hz is None
    assert any(note.startswith("mesh.dx") for note in common.not_carried)


def test_cavity_script_compiles_and_builds_the_model():
    src = emit_cst_script(design_to_dict(_cavity()))
    compile(src, "cst_cavity.py", "exec")
    codes = _codes(src)
    joined = "\n".join(codes)
    for expected in ('.Xmin "electric"', '.Zmax "electric"', '.Name "rfx_cap"', '.Epsilon "4.0"',
                     'Solid.Insert "rfx:rfx_g1", "rfx:rfx_g0"', 'Solid.Insert "rfx:rfx_g1", "rfx:rfx_g2"',
                     'Solid.Insert "rfx:rfx_g2", "rfx:rfx_g0"', 'Solid.Insert "rfx:rfx_domain", "rfx:rfx_g0"',
                     '.SetP1 "False", "10.0", "10.0", "5.0"', '.SetP2 "False", "10.0", "10.0", "10.0"',
                     '.Impedance "50.0"', 'Solver.FrequencyRange "0.2", "1.8"', '.FrequencySamples "1001"'):
        assert expected in joined, expected
    post = _block(codes, "rfx_g0")
    assert '.Material "PEC"' in post and '.Xrange "20.0", "30.0"' in post and '.Zrange "0.0", "15.0"' in post
    solids = [i for i, c in enumerate(codes) if c.startswith(("With Brick", "With Cylinder"))]
    inserts = [i for i, c in enumerate(codes) if c.startswith("Solid.Insert")]
    assert max(solids) < min(inserts)
    data = _literals(src)
    assert data["RUN_RECORD"]["emitter"] == CST_EMITTER_VERSION
    assert data["TOUCHSTONE_NAME"] == "s_parameters.s2p"
    assert data["PORT_NUMBERS"] == [1, 2]
    assert data["FARFIELD"] is None
    assert data["RUN_RECORD"]["sweep"]["frequency_range_hz"] == pytest.approx([0.2e9, 1.8e9])


def test_negative_extent_port_runs_along_plus_component():
    doc = design_to_dict(_cavity(port2_z=0.010, port2_extent=-0.005))
    port = plan_cst_projection(doc).common.ports[1]
    assert port.start == pytest.approx((15.0, 10.0, 5.0)) and port.stop == pytest.approx((15.0, 10.0, 10.0))
    port_code = [c for c in _codes(emit_cst_script(doc)) if c.startswith("With DiscretePort")][1]
    assert '.SetP1 "False", ' + ", ".join(f'"{c!r}"' for c in port.start) in port_code
    assert '.SetP2 "False", ' + ", ".join(f'"{c!r}"' for c in port.stop) in port_code


def test_port_end_moves_to_the_conductor_rfx_realizes_on_its_node():
    doc = design_to_dict(_dipole(upper_z=0.1004))
    plan = plan_cst_projection(doc)
    port = plan.common.ports[0]
    assert port.start == pytest.approx((60.0, 60.0, 78.0))
    assert port.stop == pytest.approx((60.0, 60.0, 82.9))
    src = emit_cst_script(doc)
    port_code = next(c for c in _codes(src) if c.startswith("With DiscretePort"))
    assert '.SetP2 "False", ' + ", ".join(f'"{c!r}"' for c in port.stop) in port_code
    notes = [n for n in _literals(src)["RUN_RECORD"]["approximations"] if "extended to it" in n]
    assert len(notes) == 1 and "upper end" in notes[0] and "lumped port 1" in notes[0]
    line = next(n for n in plan.approximations if "rfx's port runs between its nodes" in n)
    rfx_nodes, tool_ends = line.split("; the tool's port runs ")
    assert repr(list(port.stop)) in tool_ends and "82.9" not in rfx_nodes
    collar = copy.deepcopy(doc)
    collar["geometry"].append({"shape": {"kind": "box", "params": {
        "corner_lo": [0.059, 0.059, 0.0825], "corner_hi": [0.061, 0.061, 0.0845]}}, "material_name": "pec"})
    with _refuses("upper end at 82.*more than one declared conductor.*not determined"):
        plan_cst_projection(collar)


def test_port_end_shortened_to_a_face_inside_its_end_cell():
    plan = plan_cst_projection(design_to_dict(_dipole(upper_z=0.099)))
    assert plan.common.ports[0].stop == pytest.approx((60.0, 60.0, 81.5))
    notes = [n for n in plan.approximations if "shortened to it" in n]
    assert len(notes) == 1 and "upper end" in notes[0]


@pytest.mark.parametrize("arm, match", [
    pytest.param(Box((0.0604, 0.058, 0.082), (0.064, 0.062, 0.117)),
                 r"upper end at 82.*inside geometry\[1\].*misses its declared surface within half a "
                 r"cell \(0\.4 mm away\)", id="rfx-connects-line-misses"),
    pytest.param(Cylinder(center=(0.060, 0.060, 0.0859), radius=0.003, height=0.020, axis="y"),
                 r"upper end at 82.*surface of geometry\[1\] 0\.9 mm from the node.*rfx leaves a gap",
                 id="line-reaches-rfx-does-not"),
    pytest.param(Cylinder(center=(0.060, 0.060, 0.1005), radius=0.002, height=0.035, axis="z"),
                 r"upper end at 82.*face of geometry\[1\] lies 1\.0 mm from the node, exactly half a cell",
                 id="face-at-half-a-cell"),
    pytest.param(Cylinder(center=(0.060, 0.060, 0.098), radius=0.002, height=0.035, axis="z"),
                 r"geometry\[1\] covers rfx's port cell 80\.0", id="conductor-on-the-port-cell"),
    pytest.param(Cylinder(center=(0.060, 0.060, 0.082), radius=0.0012, height=0.010, axis="y"),
                 r"upper end at 82.*geometry\[1\] covers the port line for 1\.2 mm inside the node",
                 id="line-inside-beyond-half-the-end-cell"),
    pytest.param(Box((0.059, 0.059, 0.079), (0.061, 0.061, 0.081)),
                 r"geometry\[1\] covers rfx's port cell 78\.0", id="solid-inside-the-span"),
    pytest.param(Box((0.0595, 0.0595, 0.0795), (0.0605, 0.0605, 0.0805)),
                 r"geometry\[1\] lies on the port line inside the port's span", id="sub-cell-solid-on-the-line"),
    pytest.param(Box((0.058, 0.058, 0.080), (0.062, 0.062, 0.080)),
                 r"PEC sheet geometry\[1\] crosses the port line at rfx's interior node 80\.0",
                 id="sheet-across-an-interior-node"),
    pytest.param(Box((0.060, 0.059, 0.076), (0.060, 0.061, 0.084)),
                 r"PEC sheet geometry\[1\] lies along the port line on rfx's node plane x = 60\.0\d* mm and "
                 r"covers the port's edge 78\.0\d*\.\.80\.0.*live cells", id="sheet-on-the-port-edges"),
    pytest.param(Box((0.060, 0.059, 0.081), (0.060, 0.061, 0.085)),
                 r"PEC sheet geometry\[1\] lies along the port line inside the port's span, 81\.0\d*\.\.82\.0",
                 id="sheet-along-the-line-inside-the-span"),
    pytest.param(Box((0.0604, 0.059, 0.082), (0.0604, 0.061, 0.090)),
                 r"sheet geometry\[1\] takes the port's upper end node at 82\.0\d* mm edge-on, but the "
                 r"declared sheet lies 0\.4 mm off the port line", id="sheet-edge-on-at-the-end-off-the-line"),
])
def test_port_end_is_refused_where_rfx_and_the_tool_would_differ(arm, match):
    with _refuses(match):
        plan_cst_projection(design_to_dict(_dipole(arm=arm)))


@pytest.mark.parametrize("bottom, outcome", [
    pytest.param(0.082, 82.0, id="pad-on-the-end-node"),
    pytest.param(0.0815, 81.5, id="pad-inside-the-end-cell"),
    pytest.param(0.080, r"geometry\[1\] covers rfx's port cell 80\.0", id="barrel-on-the-port-cell"),
])
def test_a_port_meets_a_metal_via_as_it_meets_its_boxes(bottom, outcome):
    via = Via(center=(0.060, 0.060), drill_radius=0.002, pad_radius=0.004, layers=[(bottom, 0.117)])
    whole, pieces = _dipole(arm=via), _dipole(arm=via.to_shapes()[0][0])
    for pad, _ in via.to_shapes()[1:]:
        pieces.add(pad, material="pec")
    if isinstance(outcome, str):
        for sim in (whole, pieces):
            with _refuses(outcome):
                plan_cst_projection(design_to_dict(sim))
        return
    plans = [plan_cst_projection(design_to_dict(sim)) for sim in (whole, pieces)]
    assert plans[0].common.ports == plans[1].common.ports
    assert plans[0].common.ports[0].stop == pytest.approx((60.0, 60.0, outcome))
    note, = (n for n in plans[0].approximations if "Via.to_shapes" in n)
    assert "a volume" in note and "a sheet" in note


def test_lumped_port_near_a_conductor_on_a_conformal_domain_is_refused():
    doc = design_to_dict(_cavity())
    doc["boundary"]["spec"]["x"]["conformal"] = True
    doc["geometry"].append(_geometry("box", {"corner_lo": [0.005, 0.005, 0.011],
                                             "corner_hi": [0.015, 0.015, 0.015]}, "pec"))
    with _refuses(r"upper end at 10\.0 mm: geometry\[3\] lies 1\.0 mm from the node, within a cell.*Dey-Mittra"):
        plan_cst_projection(doc)


def test_conformal_walls_follow_the_waveguide_port_range():
    doc = design_to_dict(_conformal_guide())
    plan = plan_cst_projection(doc)
    walls = {s.ident: s for s in plan.common.solids if s.source.startswith("boundary.spec.y.conformal")}
    assert set(walls) == {"rfx_conformal_y_lo", "rfx_conformal_y_hi"}
    lo, hi = walls["rfx_conformal_y_lo"], walls["rfx_conformal_y_hi"]
    assert lo.is_pec and hi.is_pec
    assert (lo.lo, lo.hi) == (pytest.approx((0.0, 0.0, 0.0)), pytest.approx((60.0, 1.0, 10.0)))
    assert (hi.lo, hi.hi) == (pytest.approx((0.0, 23.0, 0.0)), pytest.approx((60.0, 24.0, 10.0)))
    slab = next(s for s in plan.common.solids if s.ident == "rfx_g0")
    assert slab.owners == ("rfx_conformal_y_lo", "rfx_conformal_y_hi")
    assert not any("not bounded" in note for note in plan.approximations)
    assert (plan.common.clearance["xmin"], plan.common.clearance["xmax"]) == pytest.approx((25.0, 25.0))
    codes = _codes(emit_cst_script(doc))
    assert f'.Yrange "{hi.lo[1]!r}", "{hi.hi[1]!r}"' in _block(codes, "rfx_conformal_y_hi")
    assert f'.Yrange "{lo.lo[1]!r}", "{lo.hi[1]!r}"' in _block(codes, "rfx_conformal_y_lo")
    assert '.Material "PEC"' in _block(codes, "rfx_conformal_y_lo")
    apertures = [c for c in codes if c.startswith("With Port")]
    assert len(apertures) == 2 and all(f'.Yrange "{lo.hi[1]!r}", "{hi.lo[1]!r}"' in c for c in apertures)
    refined = copy.deepcopy(doc)
    refined["refinement"] = {"z_range": [0.0, 0.002]}
    with _refuses("graded or refined mesh"):
        plan_cst_projection(refined)
    narrow = copy.deepcopy(doc)
    narrow["excitations"]["waveguide_ports"][1]["y_range"] = [0.012, 0.020]
    narrow["excitations"]["waveguide_ports"][0]["y_range"] = [0.001, 0.010]
    with _refuses("leave no guide"):
        plan_cst_projection(narrow)
    graded = copy.deepcopy(doc)
    graded["mesh"]["dz_profile"] = {"values": [0.001] * 10}
    with _refuses("graded or refined mesh"):
        plan_cst_projection(graded)


def _wall_spans(doc: dict) -> dict:
    return {s.ident: (s.lo[1], s.hi[1]) for s in plan_cst_projection(doc).common.solids if s.wall}


def test_conformal_walls_for_unequal_ranges_and_a_range_on_the_domain_wall():
    doc = design_to_dict(_conformal_guide())
    unequal = copy.deepcopy(doc)
    unequal["excitations"]["waveguide_ports"][1]["y_range"] = [0.002, 0.022]
    assert _wall_spans(unequal) == {"rfx_conformal_y_lo": pytest.approx((0.0, 2.0)),
                                    "rfx_conformal_y_hi": pytest.approx((22.0, 24.0))}
    unbounded = [n for n in plan_cst_projection(unequal).approximations if "not bounded" in n]
    assert len(unbounded) == 1 and unbounded[0].startswith("waveguide port 1 (left)")
    on_wall = copy.deepcopy(doc)
    for port in on_wall["excitations"]["waveguide_ports"]:
        port["y_range"] = [0.0, 0.023]
    assert _wall_spans(on_wall) == {"rfx_conformal_y_hi": pytest.approx((23.0, 24.0))}


def test_waveguide_slab_ports_on_the_faces_behind_on_rfx_report_grid():
    doc = design_to_dict(_waveguide())
    plan = plan_cst_projection(doc)
    left, right = plan.common.ports
    assert (left.face, right.face) == ("xmin", "xmax")
    assert (left.deembed, right.deembed) == pytest.approx((10.0, 10.0))
    assert (left.mode, right.mode) == ("TE10", "TE10")
    assert plan.boundaries["xmin"] == "open" and plan.boundaries["ymin"] == "electric"
    assert plan.auto_norm is False
    assert plan.common.band_hz == pytest.approx((1.5e9, 15e9))
    assert len(plan.common.report_freqs_hz) == 50
    src = emit_cst_script(doc)
    compile(src, "cst_waveguide.py", "exec")
    joined = "\n".join(_codes(src))
    for expected in ('.Orientation "xmin"', '.Orientation "xmax"', '.ReferencePlaneDistance "-10.0"',
                     '.Xrange "0.0", "0.0"', '.Xrange "60.0", "60.0"', '.Yrange "0.0", "22.0"',
                     '.Zrange "0.0", "10.0"', '.Name "rfx_slab"', 'Solver.FrequencyRange "1.5", "15.0"',
                     '.FrequencySamples "50"', '.AutoNormImpedance "False"'):
        assert expected in joined, expected
    no_f0 = copy.deepcopy(doc)
    for port in no_f0["excitations"]["waveguide_ports"]:
        port["f0"] = None
    assert plan_cst_projection(no_f0).common.band_hz == pytest.approx((1.5e9, 15e9))


def test_freqs_hz_sets_the_linear_sample_count_or_refuses():
    doc = design_to_dict(_waveguide())
    src = emit_cst_script(doc, freqs_hz=[8e9, 9e9, 10e9, 12e9])
    assert '.FrequencySamples "5"' in "\n".join(_codes(src))
    assert _literals(src)["RUN_RECORD"]["sweep"]["requested_freqs_hz"] == [8e9, 9e9, 10e9, 12e9]
    with _refuses("no such grid"):
        emit_cst_script(doc, freqs_hz=[1.0e9, 1.001e9, 21.011e9])
    with _refuses("single frequency"):
        emit_cst_script(doc, freqs_hz=[10e9])


def test_dipole_far_field_monitor_and_rotated_free_cylinders():
    doc = design_to_dict(_dipole())
    plan = plan_cst_projection(doc)
    assert plan.common.farfield.freqs_hz == (1.5e9,)
    assert [s.kind for s in plan.common.solids] == ["cylinder", "cylinder"]
    assert plan.common.ports[0].start == pytest.approx((60.0, 60.0, 78.0))
    assert plan.common.ports[0].stop == pytest.approx((60.0, 60.0, 82.0))
    assert not any("extended" in note for note in plan.approximations)
    src = emit_cst_script(doc)
    compile(src, "cst_dipole.py", "exec")
    joined = "\n".join(_codes(src))
    for expected in ('.Xmin "open"', '.OuterRadius "2.0"', '.Impedance "73.0"', '.FrequencySamples "3"'):
        assert expected in joined, expected
    farfield = _literals(src)["FARFIELD"]
    assert farfield["freqs_hz"] == [1.5e9] and farfield["samples"] == 3
    rotated = copy.deepcopy(doc)
    rotated["geometry"][0]["shape"]["params"].update(center=[0.030, 0.060, 0.080], axis="x")
    codes = _codes(emit_cst_script(rotated))
    assert any('.Angle "0.0", "90.0", "0.0"' in c and '.Transform "Shape", "Rotate"' in c for c in codes)


def test_solid_wholly_inside_a_later_cylinder_is_not_built():
    doc = design_to_dict(_waveguide())
    doc["geometry"].append({"shape": {"kind": "box", "params": {
        "corner_lo": [0.029, 0.010, 0.004], "corner_hi": [0.031, 0.012, 0.006]}}, "material_name": "slab"})
    doc["geometry"].append({"shape": {"kind": "cylinder", "params": {
        "center": [0.030, 0.011, 0.005], "radius": 0.003, "height": 0.008, "axis": "z"}},
        "material_name": "slab"})
    plan = plan_cst_projection(doc)
    assert [s.source for s in plan.common.solids] == ["geometry[0]", "geometry[2]"]
    assert any(n.startswith("geometry[1]: lies wholly inside geometry[2]") for n in plan.approximations)
    doc["geometry"][1]["shape"]["params"]["corner_hi"][0] = 0.034
    assert [s.source for s in plan_cst_projection(doc).common.solids] == ["geometry[0]", "geometry[1]",
                                                                          "geometry[2]"]


def test_concentric_cylinder_inside_a_wider_later_one_is_not_built():
    doc = design_to_dict(_waveguide())
    for radius in (0.002, 0.0025):
        doc["geometry"].append(_geometry("cylinder", {"center": [0.030, 0.011, 0.005], "radius": radius,
                                                      "height": 0.008, "axis": "z"}, "slab"))
    plan = plan_cst_projection(doc)
    assert [s.source for s in plan.common.solids] == ["geometry[0]", "geometry[2]"]
    assert any(n.startswith("geometry[1]: lies wholly inside geometry[2]") for n in plan.approximations)


def test_msl_ports_need_the_line_to_reach_the_face():
    doc = design_to_dict(_msl())
    plan = plan_cst_projection(doc)
    p1, p2 = plan.common.ports
    assert (p1.face, p2.face) == ("xmin", "xmax")
    assert (p1.deembed, p2.deembed) == pytest.approx((8.0, 8.0))
    assert p1.rect_lo == pytest.approx((0.0, 0.0, 0.0)) and p1.rect_hi == pytest.approx((0.0, 20.0, 8.0))
    assert plan.auto_norm and plan.norming_impedance == 50.0 and plan.full_deembedding
    compile(emit_cst_script(doc), "cst_msl.py", "exec")
    short = copy.deepcopy(doc)
    short["geometry"][1]["shape"]["params"]["corner_lo"][0] = 0.004
    with _refuses("must run as PEC"):
        plan_cst_projection(short)


def _rfx_epsilon(eps_inf: float, pole: dict, omega: float) -> complex:
    return eps_inf + pole["kappa"] / (pole["omega_0"] ** 2 - omega ** 2 + 2j * pole["delta"] * omega)


def _cst_drude_epsilon(values: dict, omega: float) -> complex:
    wp, nu = values["DispCoeff1Eps"], values["DispCoeff2Eps"]
    real = values["EpsInfinity"] - wp ** 2 / (omega ** 2 + nu ** 2)
    loss = wp ** 2 * nu / (omega * (omega ** 2 + nu ** 2))
    return real - 1j * loss


def test_drude_map_matches_rfx_permittivity_at_three_frequencies():
    omega_p, gamma = 2.0 * math.pi * 6.0e9, 1.0e9
    doc = design_to_dict(_waveguide("plasma", eps_r=1.5, lorentz_poles=[drude_pole(omega_p, gamma)]))
    pole = doc["materials"]["plasma"]["lorentz_poles"][0]
    plan = plan_cst_projection(doc)
    values = next(m.values for m in plan.materials if m.kind == "Drude")
    assert values["DispCoeff1Eps"] == pytest.approx(omega_p, rel=1e-15)
    assert values["DispCoeff2Eps"] == pytest.approx(gamma, rel=1e-15)
    for f in (1.0e9, 6.0e9, 2.0e10):
        omega = 2.0 * math.pi * f
        rfx = _rfx_epsilon(1.5, pole, omega)
        assert abs(_cst_drude_epsilon(values, omega) - rfx) <= 1e-12 * abs(rfx)
        assert abs(_cst_drude_epsilon(values, f) - rfx) > 1e-3 * abs(rfx)
    plasma = _block(_codes(emit_cst_script(doc)), "rfx_plasma")
    wp, nu = values["DispCoeff1Eps"], values["DispCoeff2Eps"]
    assert f'.DispCoeff1Eps "{wp!r}"' in plasma and f'.DispCoeff2Eps "{nu!r}"' in plasma


def test_drude_with_conductivity_is_refused():
    doc = design_to_dict(_waveguide("plasma", eps_r=1.0, sigma=10.0,
                                    lorentz_poles=[drude_pole(2.0 * math.pi * 6.0e9, 1.0e9)]))
    with _refuses("Sigma is ignored"):
        plan_cst_projection(doc)


def _film(lo=(0.005, 0.005, 0.012), hi=(0.025, 0.015, 0.012), **changes) -> dict:
    film = {"shape": {"kind": "box", "params": {"corner_lo": list(lo), "corner_hi": list(hi)}},
            "sigma_bulk": 1.0e4, "thickness": 1.0e-5, "eps_r": 1.0, "surface_impedance_f0": None}
    film.update(changes)
    return film


def test_sheets_pinned_and_thin_conductors_are_read():
    from rfx.core.yee import MU_0

    doc = design_to_dict(_cavity())
    doc["pinned_sheets"] = [{"normal_axis": 2, "plane_index": 2, "i_range": [1, 4], "j_range": [1, 3],
                             "sigma_bulk": 5.8e7, "thickness": 3.5e-5, "eps_r": 1.0,
                             "surface_impedance_f0": None, "name": "lid"}]
    foil = _film((0.020, 0.005, 0.006), (0.030, 0.015, 0.006), sigma_bulk=5.8e7, surface_impedance_f0=1.0e9)
    doc["thin_conductors"] = [_film((0.020, 0.005, 0.012), (0.030, 0.015, 0.012)), foil]
    plan = plan_cst_projection(doc)
    sheets = {s.source: s for s in plan.common.sheets}
    lid = sheets["pinned_sheets[0]"]
    assert lid.lo == pytest.approx((5.0, 5.0, 10.0)) and lid.hi == pytest.approx((20.0, 15.0, 10.0))
    assert sheets["thin_conductors[0]"].resistance_ohm == pytest.approx(10.0)
    assert sheets["thin_conductors[1]"].resistance_ohm == pytest.approx(
        math.sqrt(math.pi * 1.0e9 * MU_0 / 5.8e7))
    codes = _codes(emit_cst_script(doc))
    rs = sheets["thin_conductors[0]"].resistance_ohm
    assert any(f'.OhmicSheetImpedance "{rs!r}", "0.0"' in c for c in codes)
    assert '.Material "PEC"' in _block(codes, "rfx_lid")
    doc["pinned_sheets"][0]["sigma_bulk"] = 1.0e3
    with _refuses("lossy pinned sheet"):
        plan_cst_projection(doc)


def test_thin_conductor_clipped_to_the_domain_is_listed():
    doc = design_to_dict(_cavity())
    wide = _film()
    wide["shape"]["params"]["corner_hi"][0] = 0.040
    doc["thin_conductors"] = [wide]
    plan = plan_cst_projection(doc)
    assert plan.common.sheets[0].hi == pytest.approx((30.0, 15.0, 12.0))
    assert any(n.startswith("thin_conductors[0]: footprint clipped to the domain") for n in plan.approximations)


def test_resistive_sheet_on_a_port_end_node_moves_the_end_where_rfx_joins_it():
    doc = design_to_dict(_cavity())
    for film, kind in ((_film(), "lossy film"),
                       (_film(sigma_bulk=5.8e7, surface_impedance_f0=1.0e9), "Leontovich sheet")):
        doc["thin_conductors"] = [film]
        plan = plan_cst_projection(doc)
        assert plan.common.ports[0].stop == pytest.approx((10.0, 10.0, 12.0))
        assert plan.common.ports[1].stop == pytest.approx((15.0, 10.0, 12.0))
        notes = [n for n in plan.approximations if "extended to it" in n]
        assert len(notes) == 2
        assert all(f"upper end at 10.0 mm: rfx's realized {kind} thin_conductors[0]" in n for n in notes)
    doc["thin_conductors"] = [_film((0.0101, 0.005, 0.012), (0.025, 0.015, 0.012))]
    with _refuses(r"lumped port 1 .*upper end at 10\.0 mm: rfx puts the lossy film thin_conductors\[0\] on the "
                  r"port's end node at 10\.0 mm and joins it to the port there, but the declared sheet does not "
                  r"reach the port line"):
        plan_cst_projection(doc)


def test_resistive_sheet_at_a_half_cell_tie_on_a_graded_axis_is_refused_at_the_end_node():
    """dz_profile of three 5 mm cells: a sheet 0.5 nm above the half cell is inside rfx's tie band.

    rfx puts it on the lower node, z = 10 mm, the ports' upper end node, and
    joins it to both ports, so the emitter must reach the end rule and refuse
    the tie instead of leaving the ports 2.5 mm short of the sheet.
    """
    doc = design_to_dict(_cavity())
    doc["mesh"]["dz_profile"] = {"values": [0.005, 0.005, 0.005]}
    doc["thin_conductors"] = [_film((0.005, 0.005, 0.0125000005), (0.025, 0.015, 0.0125000005),
                                    sigma_bulk=5.8e7, surface_impedance_f0=1.0e9)]
    with _refuses(r"lumped port 1 .*rfx's nearest-node snap ties"):
        plan_cst_projection(doc)


def test_lumped_port_on_a_refined_mesh_is_refused():
    doc = design_to_dict(_dipole(upper_z=0.1001))
    assert plan_cst_projection(doc).common.ports[0].stop == pytest.approx((60.0, 60.0, 82.6))
    doc["refinement"] = {"z_range": [0.070, 0.090], "ratio": 2, "xy_margin": None, "tau": 0.5,
                         "validation": "production", "topology": "overlap_z_slab"}
    with _refuses(r"lumped_ports on a refined mesh.*fine indices.*does not rebuild the fine grid"):
        plan_cst_projection(doc)


def _open_y(d: dict) -> None:
    d["boundary"]["spec"]["y"].update(lo="cpml", hi="cpml")
    d["boundary"]["legacy"]["pec_faces"] = [f for f in d["boundary"]["legacy"]["pec_faces"]
                                            if not f.startswith("y")]


def _ntff_on_cavity(d: dict) -> None:
    d["observables"]["ntff"] = design_to_dict(_dipole())["observables"]["ntff"]


def _geometry(kind: str, params: dict, material: str) -> dict:
    return {"shape": {"kind": kind, "params": params}, "material_name": material}


def _via(material: str, painted: str) -> dict:
    return _geometry("via", {"center": [0.010, 0.010], "drill_radius": 0.001, "pad_radius": 0.002,
                             "layers": [[0.0, 0.005]], "material": material}, painted)


_DRUDE = {"omega_0": 0.0, "delta": 1.0e9, "kappa": 1.0e20}


@pytest.mark.parametrize("fixture, mutate, match", [
    ("waveguide", lambda d: d["materials"]["slab"].update(debye_poles=[{"delta_eps": 1.0, "tau": 1e-11}]), "Debye"),
    ("waveguide", lambda d: d["materials"]["slab"].update(chi3=1e-18), "chi3"),
    ("waveguide", lambda d: d["materials"]["slab"].update(
        lorentz_poles=[{"omega_0": 2 * math.pi * 5e9, "delta": 1e8, "kappa": 1e20}]), "Lorentz resonance"),
    ("waveguide", lambda d: d["materials"]["slab"].update(lorentz_poles=[_DRUDE, _DRUDE]),
     "2 Lorentz/Drude poles"),
    ("waveguide", lambda d: d["materials"]["slab"].update(
        lorentz_poles=[{**_DRUDE, "kappa": {"density": 1.0}}]), "RelativeStrength"),
    ("waveguide", lambda d: d["materials"]["slab"].update(lorentz_poles=[{**_DRUDE, "kappa": -1.0}]),
     "Drude pole with kappa=-1.0"),
    ("waveguide", lambda d: d["boundary"]["spec"].update(y={"lo": "periodic", "hi": "periodic"}), "periodic"),
    ("waveguide", lambda d: d["boundary"]["legacy"]["pec_faces"].append("x_lo"), "legacy.pec_faces"),
    ("waveguide", lambda d: d["boundary"]["legacy"].update(cpml_layers=0), "with 0 layers"),
    ("waveguide", lambda d: d["excitations"].update(floquet_ports=[{"name": "floquet_0"}]), "Floquet"),
    ("waveguide", lambda d: d["excitations"].update(tfsf={"f0": 1e9}), "TFSF"),
    ("waveguide", lambda d: d["excitations"].update(coaxial_ports=[{"face": "bottom"}]), "coaxial"),
    ("waveguide", lambda d: d["excitations"].update(lumped_rlc=[{"R": 50.0}]), "RLC"),
    ("waveguide", lambda d: d["excitations"].update(soft_sources=[{"component": "ez"}]), "soft source"),
    ("waveguide", lambda d: d["observables"].update(probes=[{"component": "ez"}]), "probe"),
    ("waveguide", lambda d: d["observables"].update(flux_monitors=[{"name": "f"}]), "flux"),
    ("waveguide", lambda d: d["observables"].update(current_moments={"axis": "z"}), "current_moments"),
    ("waveguide", lambda d: d["geometry"].append(_geometry("curved_patch", {}, "slab")), "no STEP writer yet"),
    ("waveguide", lambda d: d["geometry"].append(_geometry("polyline_wire", {}, "slab")), "polyline_wire"),
    ("waveguide", lambda d: d["geometry"].append(_geometry("torus", {}, "slab")), "unknown shape kind"),
    ("waveguide", lambda d: d["geometry"].append(_geometry("sphere", {
        "center": [0.030, 0.011, 0.005], "radius": 0.002}, "slab")), "Sphere"),
    ("waveguide", lambda d: d["excitations"]["waveguide_ports"][0].update(n_modes=2), "n_modes=2"),
    ("waveguide", lambda d: d["excitations"]["waveguide_ports"][0].update(mode=[2, 0]), "fundamental"),
    ("waveguide", lambda d: d["excitations"]["waveguide_ports"][0].update(probe_plane=0.012),
     "probe_plane=0.012"),
    ("waveguide", lambda d: d["boundary"]["spec"]["x"].update(lo="pec"), "backing onto a pec face"),
    ("waveguide", _open_y, "spanning the absorbing y faces"),
    ("waveguide", lambda d: d["excitations"]["waveguide_ports"][0].update(direction="+q"), "expected one of"),
    ("waveguide", lambda d: d["domain"].update(mode="2d_tmz"), "2-D"),
    ("waveguide", lambda d: d.pop("thin_conductors"), "absent"),
    ("cavity", lambda d: d["excitations"]["lumped_ports"][0].update(radius=0.001), "wire port of radius"),
    ("cavity", lambda d: d["excitations"]["lumped_ports"][0].update(reference_plane_cells=1),
     "reference_plane_cells"),
    pytest.param("cavity", lambda d: d["excitations"]["lumped_ports"][0].update(extent=0.001),
                 "snaps to zero length", id="sub-cell-wire-extent"),
    ("cavity", lambda d: d["excitations"]["lumped_ports"][0].update(impedance=0.0), "positive impedance"),
    ("cavity", lambda d: d["excitations"]["lumped_ports"][0].update(position=[0.010, 0.010, 0.0145]),
     "outside the domain"),
    ("cavity", _ntff_on_cavity, "every face is closed"),
    ("cavity", lambda d: d["thin_conductors"].append(_film(eps_r=2.0)), "eps_r=2.0"),
    ("cavity", lambda d: d["thin_conductors"].append({**_film(), "shape": {"kind": "cylinder", "params": {}}}),
     "on a cylinder shape"),
    ("cavity", lambda d: d["geometry"].append(_via("fill", "pec")), "painted as 'pec'"),
    ("cavity", lambda d: d["geometry"].append(_via("fill", "fill")), "via of material 'fill'"),
    ("cavity", lambda d: d["geometry"].append(_geometry("cylinder", {
        "center": [0.0, 0.010, 0.005], "radius": 0.002, "height": 0.004, "axis": "z"}, "fill")),
     "crossing the domain face"),
    pytest.param("cavity", lambda d: d["geometry"].append(_geometry("box", {
        "corner_lo": [0.006, 0.006, 0.004], "corner_hi": [0.014, 0.014, 0.009]}, "pec")),
        r"geometry\[3\] covers rfx's port cell 5\.0\d*\.\.10\.0.*releases the port's one driven edge",
        id="conductor-on-a-one-edge-port-cell"),
    pytest.param("cavity", lambda d: d["boundary"]["spec"].update(z={"lo": "periodic", "hi": "periodic"}),
                 "periodic boundary", id="periodic-axis-through-the-port-ends"),
    pytest.param("cavity", lambda d: d["boundary"]["spec"].update(x={"lo": "periodic", "hi": "periodic"}),
                 "periodic boundary", id="periodic-axis-across-the-port-cells"),
    pytest.param("dipole", lambda d: d.update(thin_conductors=[_film((0.058, 0.058, 0.080), (0.062, 0.062, 0.080))]),
                 r"lumped port 1 .*the lossy film thin_conductors\[0\] lies on rfx's node plane z = 80\.0\d* mm, an "
                 r"interior node of the port, and rfx's realized sheet reaches the port line",
                 id="lossy-film-across-an-interior-node"),
    pytest.param("dipole", lambda d: d.update(thin_conductors=[_film(
        (0.058, 0.058, 0.080), (0.062, 0.062, 0.080), sigma_bulk=5.8e7, surface_impedance_f0=1.0e9)]),
        r"the Leontovich sheet thin_conductors\[0\] lies on rfx's node plane z = 80\.0\d* mm, an interior node",
        id="leontovich-sheet-across-an-interior-node"),
    pytest.param("dipole", lambda d: d.update(thin_conductors=[_film((0.060, 0.058, 0.076), (0.060, 0.062, 0.084))]),
                 r"the lossy film thin_conductors\[0\] lies along the port line on rfx's node plane x = 60\.0\d* mm, "
                 r"and rfx's realized sheet reaches the port line", id="lossy-film-along-the-line"),
    pytest.param("dipole", lambda d: d["excitations"]["lumped_ports"][0].update(position=[0.0, 0.060, 0.078]),
                 r"lumped port 1 .*reach past the absorbing face xmin", id="port-cells-past-an-absorbing-face"),
    ("dipole", lambda d: d["observables"]["ntff"]["freqs"].update(values=[0.0]), "positive frequencies"),
    ("dipole", lambda d: d["observables"]["ntff"]["freqs"].update(values=[1.0e9, 1.00001e9]),
     "NTFF frequencies"),
    ("msl", lambda d: d["excitations"]["msl_ports"][1].update(impedance=75.0), "impedances"),
    ("msl", lambda d: d["excitations"]["msl_ports"][0].update(direction="+z"), "along x or y"),
])
def test_refusals_name_the_construct(fixture, mutate, match):
    doc = design_to_dict(_FIXTURES[fixture]())
    mutate(doc)
    with _refuses(match):
        emit_cst_script(doc)


def test_mixed_port_families_and_portless_designs_are_refused():
    doc = design_to_dict(_cavity())
    doc["excitations"]["waveguide_ports"] = design_to_dict(_waveguide())["excitations"]["waveguide_ports"]
    with _refuses("mixed families"):
        plan_cst_projection(doc)
    bare = design_to_dict(_cavity())
    bare["excitations"]["lumped_ports"] = []
    with _refuses("no port"):
        emit_cst_script(bare)
    with _refuses("open_boundary"):
        plan_cst_projection(design_to_dict(_cavity()), open_boundary="far")
