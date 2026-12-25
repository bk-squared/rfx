"""Every entry of the design document reaches the openEMS script, is named in its header, or is refused."""
import pytest

from rfx.api import Simulation
from rfx.geometry import Box
from rfx.interop import UnsupportedDesignFeature, design_to_dict
from rfx.interop.emitters import emit_openems_script, openems, plan_openems_projection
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


@pytest.mark.parametrize("statement, section, key, path", [
    ("solver.snap", lambda doc: doc["solver"], "snap", "solver.snap='declared'"),
    ("excitations.lumped_ports[].terminates", lambda doc: doc["excitations"]["lumped_ports"][1], "terminates",
     "excitations.lumped_ports[1].terminates=[['_geometry', 0]]"),
])
def test_an_entry_the_exporter_neither_reads_nor_states_is_refused_by_its_path(
        monkeypatch, statement, section, key, path):
    """The state after rfx gains an entry that the exporter does not know yet."""
    monkeypatch.delitem(openems._NOT_CARRIED, statement)
    doc = design_to_dict(_cavity())
    section(doc)[key] = "declared" if key == "snap" else [["_geometry", 0]]
    with pytest.raises(UnsupportedDesignFeature) as caught:
        emit_openems_script(doc)
    assert f"cannot project {path}: " in str(caught.value)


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
