"""Contract tests for the rfx → HFSS (PyAEDT 1.4) script emitter.

They need no AEDT and no licence. They pin the plan (shapes, ownership by
rfx's painting order, ports and their orientation, conductors meeting a port
as rfx realizes them, conformal walls, boundary tiles, sweep), every
refusal, that the emitted script compiles, and that its data carry the
planned values for small public cases: a PEC-post cavity, a dielectric slab
between two waveguide ports, a lumped-port dipole with a far field and a
microstrip line.
"""

from __future__ import annotations

import ast
import copy
import math
from unittest.mock import Mock

import numpy as np
import pytest

from rfx.api import Simulation
from rfx.boundaries.spec import Boundary, BoundarySpec
from rfx.geometry import Box, Cylinder
from rfx.interop import (
    HFSS_EMITTER_VERSION,
    UnsupportedDesignFeature,
    design_to_dict,
    emit_hfss_script,
    plan_cst_projection,
    plan_hfss_projection,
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


def _dipole(upper_z: float = 0.0995) -> Simulation:
    sim = Simulation(freq_max=3.0e9, domain=(0.120, 0.120, 0.160), dx=2.0e-3,
                     boundary="cpml", cpml_layers=8)
    for z_center in (0.0605, upper_z):
        sim.add(Cylinder(center=(0.060, 0.060, z_center), radius=0.002, height=0.035, axis="z"),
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


def _literals(src: str) -> dict:
    out = {}
    for node in ast.parse(src).body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            out[node.targets[0].id] = ast.literal_eval(node.value)
    return out


def _emit(doc: dict, **kwargs) -> dict:
    src = emit_hfss_script(doc, **kwargs)
    compile(src, "hfss_script.py", "exec")
    return {"src": src, **_literals(src)}


def test_cavity_script_carries_the_planned_model():
    out = _emit(design_to_dict(_cavity()))
    assert out["SUBTRACTIONS"] == [("rfx_g1", ["rfx_g0", "rfx_g2"]), ("rfx_g2", ["rfx_g0"])]
    assert {m["name"]: m["permittivity"] for m in out["MATERIALS"]} == {"rfx_cap": 4.0, "rfx_fill": 2.2}
    assert [s["material"] for s in out["SOLIDS"]] == ["pec", "rfx_fill", "rfx_cap"]
    post = out["SOLIDS"][0]
    assert post["origin"] == pytest.approx([20.0, 0.0, 0.0]) and post["sizes"] == pytest.approx([10.0, 10.0, 15.0])
    assert sorted(t["kind"] for t in out["TILES"]) == ["pec"] * 6
    p1 = out["PORTS"][0]
    assert p1["family"] == "lumped" and p1["impedance"] == 50.0 and p1["renormalize"]
    assert p1["line"] == [pytest.approx([10.0, 10.0, 5.0]), pytest.approx([10.0, 10.0, 10.0])]
    xs = sorted({point[0] for point in p1["points"]})
    assert xs == pytest.approx([7.5, 12.5])
    sweep = out["SWEEP"]
    assert sweep["kind"] == "interpolating" and sweep["points"] == 201 and sweep["points_basis"] == "default"
    assert (sweep["start_ghz"], sweep["stop_ghz"]) == pytest.approx((0.2, 1.8))
    assert out["SETUP"]["frequency_ghz"] == pytest.approx(1.8)
    assert out["RUN_RECORD"]["emitter"] == HFSS_EMITTER_VERSION
    assert out["TOUCHSTONE_NAME"] == "s_parameters.s2p" and out["FARFIELD"] is None


@pytest.mark.parametrize("project", [plan_hfss_projection, plan_cst_projection])
@pytest.mark.parametrize("mixed", [False, True])
def test_pmc_port_requires_a_half_domain_model(project, mixed):
    sim = Simulation(freq_max=2e9, domain=(.016, .010, .008), dx=.001,
                     boundary=BoundarySpec(x=Boundary(lo="pmc", hi="pec"), y="pec", z="pec"))
    sim.add_port((0, .005, .003), "ez", impedance=50., waveform=GaussianPulse(f0=1e9, bandwidth=.8))
    if mixed:
        sim.add_port((.008, .005, .003), "ez", impedance=50., excite=False)
    with _refuses("beside the magnetic wall x_lo" if mixed else "PMC.*x_lo"):
        project(design_to_dict(sim))


@pytest.mark.parametrize("project", [plan_hfss_projection, plan_cst_projection])
@pytest.mark.parametrize("kind", ["wire", "msl"])
def test_pmc_port_at_a_high_wall_is_refused(project, kind):
    sim = Simulation(freq_max=2e9, domain=(.016, .010, .008), dx=.001,
                     boundary=BoundarySpec(x="pec", y=Boundary(lo="pec", hi="pmc"), z="pec"))
    pulse = GaussianPulse(f0=1e9, bandwidth=.8)
    if kind == "wire":
        sim.add_port((.008, .0099, .004), "ez", impedance=50., extent=-.002, waveform=pulse)
    else:
        sim.add(Box((0, .009, .002), (.016, .010, .002)), material="pec")
        sim.add_msl_port((.004, .010, 0), width=.002, height=.002, waveform=pulse)
    with _refuses("PMC.*y_hi"):
        project(design_to_dict(sim))


@pytest.mark.parametrize("project", [plan_hfss_projection, plan_cst_projection])
def test_graded_port_uses_the_lower_node_within_the_tie_band(project):
    profile = np.array([.001] * 4 + [.0005] * 4 + [.001] * 78)
    sim = Simulation(freq_max=2e9, domain=(.084, .018, .008), dx=.001, dx_profile=profile, boundary="pec")
    sim.add_port((.0025000000000001, .005, .003), "ez", impedance=50.,
                 waveform=GaussianPulse(f0=1e9, bandwidth=.8))
    port, = project(design_to_dict(sim)).common.ports
    assert (port.start[0], port.stop[0]) == pytest.approx((2., 2.))


def test_negative_extent_port_line_runs_along_plus_component():
    out = _emit(design_to_dict(_cavity(port2_z=0.010, port2_extent=-0.005)))
    assert out["PORTS"][1]["line"] == [pytest.approx([15.0, 10.0, 5.0]), pytest.approx([15.0, 10.0, 10.0])]


def test_port_line_reaches_the_conductor_rfx_realizes_on_its_node():
    out = _emit(design_to_dict(_dipole(upper_z=0.1004)))
    port = out["PORTS"][0]
    assert port["line"] == [pytest.approx([60.0, 60.0, 78.0]), pytest.approx([60.0, 60.0, 82.9])]
    assert sorted({p[2] for p in port["points"]}) == pytest.approx([78.0, 82.9])
    assert out["SOLIDS"][1]["base"][2] == pytest.approx(82.9)
    notes = [n for n in out["RUN_RECORD"]["approximations"] if "extended to it" in n]
    assert len(notes) == 1 and "lumped port 1" in notes[0]


def test_conformal_walls_follow_the_waveguide_port_range():
    out = _emit(design_to_dict(_conformal_guide()))
    walls = {s["name"]: s for s in out["SOLIDS"] if s["source"].startswith("boundary.spec.y.conformal")}
    assert set(walls) == {"rfx_conformal_y_lo", "rfx_conformal_y_hi"}
    assert all(w["material"] == "pec" and w["kind"] == "box" for w in walls.values())
    assert walls["rfx_conformal_y_lo"]["origin"] == pytest.approx([0.0, 0.0, 0.0])
    assert walls["rfx_conformal_y_lo"]["sizes"] == pytest.approx([60.0, 1.0, 10.0])
    assert walls["rfx_conformal_y_hi"]["origin"] == pytest.approx([0.0, 23.0, 0.0])
    assert walls["rfx_conformal_y_hi"]["sizes"] == pytest.approx([60.0, 1.0, 10.0])
    assert ("rfx_g0", ["rfx_conformal_y_lo", "rfx_conformal_y_hi"]) in out["SUBTRACTIONS"]
    left = out["PORTS"][0]
    assert sorted({p[1] for p in left["points"]}) == pytest.approx([1.0, 23.0])
    assert left["line"] == [pytest.approx([0.0, 12.0, 0.0]), pytest.approx([0.0, 12.0, 10.0])]
    assert not [t for t in out["TILES"] if t["kind"] == "radiation"]


def test_open_face_tiles_leave_out_the_conformal_wall_footprint():
    doc = design_to_dict(_conformal_guide())
    for port in doc["excitations"]["waveguide_ports"]:
        port["z_range"] = [0.0, 0.008]
    out = _emit(doc)
    for face, x in (("xmin", 0.0), ("xmax", 60.0)):
        tiles = [t for t in out["TILES"] if t["name"].startswith(f"rfxbnd_{face}")]
        assert [t["kind"] for t in tiles] == ["radiation"]
        points = tiles[0]["points"]
        assert sorted({p[0] for p in points}) == pytest.approx([x])
        assert sorted({p[1] for p in points}) == pytest.approx([1.0, 23.0])
        assert sorted({p[2] for p in points}) == pytest.approx([8.0, 10.0])


@pytest.mark.parametrize("face, kind", [("absorbing", "radiation"), ("pmc", "pmc")])
def test_a_metal_sheet_in_a_face_is_left_out_of_that_face_boundary(face, kind):
    sim = Simulation(freq_max=2.0e9, domain=(0.030, 0.020, 0.015), dx=5.0e-3, cpml_layers=8,
                     boundary=BoundarySpec(x="cpml", y="cpml",
                                           z=Boundary(lo="cpml" if face == "absorbing" else "pmc", hi="cpml")))
    sim.add(Box((0.005, 0.005, 0.0), (0.025, 0.015, 0.0)), material="pec")
    sim.add_port(position=(0.015, 0.010, 0.005), component="ez", impedance=50.0,
                 waveform=GaussianPulse(f0=1.0e9, bandwidth=0.8))
    out = _emit(design_to_dict(sim))
    tiles = [t for t in out["TILES"] if t["name"].startswith("rfxbnd_zmin")]
    assert {t["kind"] for t in tiles} == {kind}
    spans = [[(min(p[a] for p in t["points"]), max(p[a] for p in t["points"])) for a in (0, 1)] for t in tiles]
    assert sum((x1 - x0) * (y1 - y0) for (x0, x1), (y0, y1) in spans) == pytest.approx(30 * 20 - 20 * 10)
    assert not any(x0 < 15 < x1 and y0 < 10 < y1 for (x0, x1), (y0, y1) in spans)


def test_waveguide_slab_wave_ports_cover_the_faces_behind_on_rfx_report_grid():
    out = _emit(design_to_dict(_waveguide()))
    left, right = out["PORTS"]
    assert (left["family"], left["renormalize"], left["mode"]) == ("waveguide", False, "TE10")
    assert (left["deembed"], right["deembed"]) == pytest.approx((10.0, 10.0))
    assert left["line"] == [pytest.approx([0.0, 11.0, 0.0]), pytest.approx([0.0, 11.0, 10.0])]
    assert right["line"] == [pytest.approx([60.0, 11.0, 0.0]), pytest.approx([60.0, 11.0, 10.0])]
    assert all(t["kind"] == "pec" for t in out["TILES"]) and len(out["TILES"]) == 4
    sweep = out["SWEEP"]
    assert (sweep["start_ghz"], sweep["stop_ghz"], sweep["points"]) == pytest.approx((1.5, 15.0, 50))
    assert len(sweep["rfx_report_freqs_hz"]) == 50


@pytest.mark.parametrize("freqs", [None, [0.4e9, 1.2e9, 1.7e9]])
def test_discrete_sweep_setup_uses_the_requested_grid(freqs):
    script = emit_hfss_script(design_to_dict(_cavity()), sweep_type="Discrete", freqs_hz=freqs)
    scope = {"__name__": "emitted"}
    exec(script, scope)
    app = Mock()
    scope["_setup"](app)
    if freqs is None:
        app.create_single_point_sweep.assert_not_called()
        args = app.create_linear_count_sweep.call_args.kwargs
        assert args["sweep_type"] == "Discrete"
        assert (args["start_frequency"], args["stop_frequency"], args["num_of_freq_points"]) == pytest.approx(
            (.2, 1.8, 201))
    else:
        app.create_linear_count_sweep.assert_not_called()
        assert app.create_single_point_sweep.call_args.kwargs["freq"] == pytest.approx([.4, 1.2, 1.7])


def test_freqs_hz_makes_a_discrete_sweep():
    out = _emit(design_to_dict(_waveguide()), freqs_hz=[8e9, 9e9, 10e9, 12e9])
    assert out["SWEEP"]["kind"] == "discrete"
    assert out["SWEEP"]["freqs_ghz"] == pytest.approx([8.0, 9.0, 10.0, 12.0])
    assert out["SETUP"]["frequency_ghz"] == pytest.approx(12.0)
    with _refuses("sweep_type"):
        emit_hfss_script(design_to_dict(_waveguide()), sweep_type="Adaptive")


def test_dipole_radiation_tiles_cylinders_and_far_field():
    out = _emit(design_to_dict(_dipole()))
    assert sorted(t["kind"] for t in out["TILES"]) == ["radiation"] * 6
    arms = out["SOLIDS"]
    assert [a["axis"] for a in arms] == ["Z", "Z"]
    assert [a["base"][2] for a in arms] == pytest.approx([43.0, 82.0])
    assert [a["height"] for a in arms] == pytest.approx([35.0, 35.0])
    port = out["PORTS"][0]
    assert port["impedance"] == 73.0
    assert port["line"] == [pytest.approx([60.0, 60.0, 78.0]), pytest.approx([60.0, 60.0, 82.0])]
    farfield = out["FARFIELD"]
    assert farfield["freqs_ghz"] == pytest.approx([1.5]) and farfield["sphere"] == "rfx_sphere"
    assert out["SETUP"]["frequency_ghz"] == pytest.approx(2.7)


def test_msl_wave_ports_are_renormalized_and_leave_the_rest_of_the_face_open():
    out = _emit(design_to_dict(_msl()))
    p1 = out["PORTS"][0]
    assert p1["family"] == "msl" and p1["renormalize"] and p1["impedance"] == 50.0
    assert p1["line"] == [pytest.approx([0.0, 10.0, 0.0]), pytest.approx([0.0, 10.0, 1.0])]
    xmin = [t for t in out["TILES"] if t["name"].startswith("rfxbnd_xmin")]
    assert len(xmin) == 1 and xmin[0]["kind"] == "radiation"
    assert sorted({p[2] for p in xmin[0]["points"]}) == pytest.approx([8.0, 10.0])


def test_sphere_is_built_and_owns_its_overlap():
    doc = design_to_dict(_waveguide())
    doc["geometry"].append({"shape": {"kind": "sphere", "params": {"center": [0.030, 0.011, 0.005],
                                                                    "radius": 0.002}},
                            "material_name": "slab"})
    out = _emit(doc)
    sphere = out["SOLIDS"][1]
    assert sphere["kind"] == "sphere" and sphere["radius"] == pytest.approx(2.0)
    assert out["SUBTRACTIONS"] == [("rfx_g0", ["rfx_g1"])]


def test_solid_wholly_inside_a_later_sphere_is_not_built():
    doc = design_to_dict(_waveguide())
    doc["geometry"].append({"shape": {"kind": "box", "params": {
        "corner_lo": [0.029, 0.010, 0.004], "corner_hi": [0.031, 0.012, 0.006]}}, "material_name": "slab"})
    doc["geometry"].append({"shape": {"kind": "sphere", "params": {
        "center": [0.030, 0.011, 0.005], "radius": 0.0025}}, "material_name": "slab"})
    out = _emit(doc)
    assert [s["source"] for s in out["SOLIDS"]] == ["geometry[0]", "geometry[2]"]
    assert out["SUBTRACTIONS"] == [("rfx_g0", ["rfx_g2"])]
    assert any(n.startswith("geometry[1]: lies wholly inside geometry[2]")
               for n in out["RUN_RECORD"]["approximations"])


def test_pinned_sheet_is_read_and_lossy_sheets_are_refused():
    doc = design_to_dict(_cavity())
    doc["pinned_sheets"] = [{"normal_axis": 2, "plane_index": 2, "i_range": [1, 4], "j_range": [1, 3],
                             "sigma_bulk": 5.8e7, "thickness": 3.5e-5, "eps_r": 1.0,
                             "surface_impedance_f0": None, "name": "lid"}]
    out = _emit(doc)
    lid = next(s for s in out["PEC_SHEETS"] if s["name"] == "rfx_lid")
    assert sorted({p[2] for p in lid["points"]}) == pytest.approx([10.0])
    assert sorted({p[0] for p in lid["points"]}) == pytest.approx([5.0, 20.0])
    doc["thin_conductors"] = [{"shape": {"kind": "box", "params": {"corner_lo": [0.020, 0.005, 0.012],
                                                                  "corner_hi": [0.030, 0.015, 0.012]}},
                               "sigma_bulk": 1.0e4, "thickness": 1.0e-5, "eps_r": 1.0,
                               "surface_impedance_f0": None}]
    with _refuses("resistive sheet"):
        plan_hfss_projection(doc)


def test_dispersive_and_partly_conducting_materials_are_refused():
    with _refuses("Drude"):
        plan_hfss_projection(design_to_dict(_waveguide(
            "plasma", eps_r=1.0, lorentz_poles=[drude_pole(2.0 * math.pi * 6.0e9, 1.0e9)])))
    with _refuses("does not solve inside"):
        plan_hfss_projection(design_to_dict(_waveguide("lossy", eps_r=2.0, sigma=2.0e5)))


@pytest.mark.parametrize("mutate, match", [
    (lambda d: d["materials"]["slab"].update(debye_poles=[{"delta_eps": 1.0, "tau": 1e-11}]), "Debye"),
    (lambda d: d["materials"]["slab"].update(chi3=1e-18), "chi3"),
    (lambda d: d["materials"]["slab"].update(
        lorentz_poles=[{"omega_0": 2 * math.pi * 5e9, "delta": 1e8, "kappa": 1e20}]), "Lorentz resonance"),
    (lambda d: d["boundary"]["spec"].update(y={"lo": "periodic", "hi": "periodic"}), "periodic"),
    (lambda d: d["excitations"].update(floquet_ports=[{"name": "floquet_0"}]), "Floquet"),
    (lambda d: d["excitations"].update(tfsf={"f0": 1e9}), "TFSF"),
    (lambda d: d["excitations"].update(coaxial_ports=[{"face": "bottom"}]), "coaxial"),
    (lambda d: d["excitations"].update(lumped_rlc=[{"R": 50.0}]), "RLC"),
    (lambda d: d["observables"].update(dft_planes=[{"axis": "z"}]), "DFT plane"),
    (lambda d: d["geometry"].append({"shape": {"kind": "curved_patch", "params": {}},
                                     "material_name": "slab"}), "no STEP writer yet"),
    (lambda d: d["geometry"].append({"shape": {"kind": "oriented_box", "params": {}},
                                     "material_name": "slab"}), "oriented_box"),
    (lambda d: d["excitations"]["waveguide_ports"][0].update(mode=[2, 0]), "fundamental"),
    (lambda d: d.pop("pinned_sheets"), "absent"),
])
def test_refusals_name_the_construct(mutate, match):
    doc = design_to_dict(_waveguide())
    mutate(doc)
    with _refuses(match):
        emit_hfss_script(doc)


def test_mixed_port_families_are_refused():
    doc = design_to_dict(_cavity())
    doc["excitations"]["msl_ports"] = copy.deepcopy(design_to_dict(_msl())["excitations"]["msl_ports"])
    with _refuses("mixed families"):
        plan_hfss_projection(doc)
