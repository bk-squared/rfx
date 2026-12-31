"""Every entry of the design document reaches the openEMS script, is named in its header, or is refused."""
import pytest

from rfx.api import Simulation
from rfx.geometry import Box
from rfx.interop import UnsupportedDesignFeature, design_to_dict, simulation_from_design
from rfx.interop.emitters import emit_openems_script, plan_openems_projection
from rfx.sources.sources import GaussianPulse


def _cavity() -> Simulation:
    sim = Simulation(freq_max=2.0e9, domain=(0.030, 0.020, 0.015), dx=5.0e-3, boundary="pec", cpml_layers=0)
    sim.add(Box((0.005, 0.005, 0.0), (0.010, 0.010, 0.005)), material="pec")
    sim.add_port(position=(0.010, 0.010, 0.005), component="ez", impedance=50.0,
                 waveform=GaussianPulse(f0=1.0e9, bandwidth=0.8))
    sim.add_port(position=(0.020, 0.010, 0.005), component="ez", impedance=50.0, excite=False)
    return sim


def test_a_pinned_sheet_is_refused():
    sim = _cavity()
    sim.add_pinned_sheet(plane_index=2, i_range=(1, 4), j_range=(1, 3))
    with pytest.raises(UnsupportedDesignFeature, match="add_pinned_sheet"):
        emit_openems_script(design_to_dict(sim))


@pytest.mark.parametrize("section, where", [
    (lambda doc: doc, "design document"),
    (lambda doc: doc["solver"], "solver"),
    (lambda doc: doc["excitations"]["lumped_ports"][1], r"excitations\.lumped_ports\[1\]"),
])
def test_an_entry_rfx_does_not_know_is_refused_by_name(section, where):
    doc = design_to_dict(_cavity())
    section(doc)["added_later"] = 3
    with pytest.raises(UnsupportedDesignFeature, match=f"{where} key mismatch.*added_later"):
        emit_openems_script(doc)


def test_ledger_refuses_a_valid_explicit_port_order_it_does_not_read():
    doc = design_to_dict(_cavity())
    doc["excitations"]["port_and_source_order"] = ["lumped_ports", "lumped_ports"]
    simulation_from_design(doc)
    with pytest.raises(UnsupportedDesignFeature, match=r"cannot project excitations\.port_and_source_order=.*does not read"):
        emit_openems_script(doc)


def test_a_sheet_reaches_the_script_and_its_thickness_is_named():
    sim = _cavity()
    sim.add_thin_conductor(Box((0.005, 0.005, 0.010), (0.020, 0.015, 0.010)), sigma_bulk=5.8e7, thickness=35e-6)
    plan = plan_openems_projection(design_to_dict(sim))
    sheet, = (item for item in plan.geometry if item.material_ident == "sheet_0")
    assert (sheet.start_mm, sheet.stop_mm) == ((5.0, 5.0, 10.0), (20.0, 15.0, 10.0))
    assert [note for note in plan.approximations if "thin_conductors[0].thickness=3.5e-05" in note]


@pytest.mark.parametrize("section, key, value", [
    (lambda doc: doc["boundary"]["legacy"], "cpml_kappa_max", 5.0),
    (lambda doc: doc["solver"], "snap", "declared"),
    (lambda doc: doc["solver"], "pec_occupancy_model", "kottke"),
    (lambda doc: doc["excitations"]["lumped_ports"][0], "terminates", [["_geometry", 0]]),
])
def test_an_entry_left_out_of_the_script_is_named_in_its_header(section, key, value):
    doc = design_to_dict(_cavity())
    before = plan_openems_projection(doc).approximations
    section(doc)[key] = value
    added = set(plan_openems_projection(doc).approximations) - set(before)
    assert [note for note in added if note.startswith("not carried: ") and f"{key}={value!r}" in note]


@pytest.mark.parametrize("tool", ["cst", "hfss"])
def test_guide_face_provenance_keeps_the_same_script_for_pec_walls(tool):
    from rfx.interop import emit_cst_script, emit_hfss_script
    from rfx.interop.emitters._commercial import document_sha256
    from tests.interop.test_interop_cst_emitter import _waveguide

    emit = emit_cst_script if tool == "cst" else emit_hfss_script
    doc = design_to_dict(_waveguide())
    marked = emit(doc).replace(document_sha256(doc), "<design>")
    assert doc["boundary"].pop("faces_declared") is True
    assert emit(doc).replace(document_sha256(doc), "<design>") == marked
    doc["boundary"]["faces_declared"] = 1
    with pytest.raises(UnsupportedDesignFeature, match="boundary.faces_declared"):
        emit(doc)


@pytest.mark.parametrize("tool", ["cst", "hfss"])
def test_guide_face_provenance_refuses_an_open_side(tool):
    from rfx.boundaries.spec import Boundary, BoundarySpec
    from rfx.interop import plan_cst_projection, plan_hfss_projection

    plan = plan_cst_projection if tool == "cst" else plan_hfss_projection
    sim = Simulation(15e9, (.060, .022, .010), dx=.001, cpml_layers=8,
                     boundary=BoundarySpec(x="cpml", y=Boundary("cpml", "pec"), z="pec"))
    sim.add_waveguide_port(.010, direction="+x", f0=10e9)
    doc = design_to_dict(sim)
    with pytest.raises(UnsupportedDesignFeature, match="boundary.spec.y.lo.*declared absorbing"):
        plan(doc)
    doc["boundary"].pop("faces_declared")
    with pytest.raises(UnsupportedDesignFeature, match="boundary.spec.y.lo.*unknown"):
        plan(doc)


def test_guide_face_provenance_keeps_six_declared_absorbers_without_a_guide():
    from rfx.boundaries.spec import BoundarySpec
    from rfx.interop import plan_meep_projection

    def model():
        return Simulation(10e9, (.03, .02, .015), dx=.001, cpml_layers=8,
                          boundary=BoundarySpec.uniform("cpml"))

    sim = model()
    sim.add_port((.01, .01, .005), "ez", waveform=GaussianPulse(f0=5e9, bandwidth=.8))
    assert plan_openems_projection(design_to_dict(sim)).boundary == ("PML_8",) * 6
    sim = model()
    sim.add_source((.01, .01, .005), "ez", amplitude_kind="current", waveform=GaussianPulse(f0=5e9, bandwidth=.8))
    sim.add_probe((.02, .01, .005), "ez")
    assert len(plan_meep_projection(design_to_dict(sim)).pml) == 6


@pytest.mark.parametrize("tool", ["cst", "hfss"])
def test_what_no_shape_uses_is_named_and_not_refused(tool):
    from rfx.interop import plan_cst_projection, plan_hfss_projection
    from tests.interop.test_interop_cst_emitter import _waveguide

    project = plan_cst_projection if tool == "cst" else plan_hfss_projection
    sim = _waveguide()
    sim.add_material("spare", eps_r=2.1, sigma=0.01)
    doc = design_to_dict(sim)
    doc["refinement"] = {"z_range": [0.0, 0.002], "ratio": 2}
    notes = project(doc).common.not_carried
    assert [n for n in notes if "materials.spare.eps_r=2.1" in n and "painted by no geometry entry" in n]
    assert [n for n in notes if "refinement.ratio=2" in n and "subgrid" in n]
