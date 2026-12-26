"""Every file that describes a run holds the whole design, or the reason it does not."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from rfx import Box, DebyePole, Simulation
from rfx.artifacts import build_scene_artifact, export_artifact_bundle
from rfx.interop import design_to_dict, simulation_from_design
from rfx.io import export_geometry_json, save_experiment_report, save_simulation_dataset
from rfx.sources.sources import CustomWaveform, GaussianPulse


def _model(thickness=35e-6, tau=1e-11) -> Simulation:
    sim = Simulation(freq_max=5e9, domain=(0.012,) * 3, boundary="cpml", dx=0.001, cpml_layers=4)
    sim.add_material("fill", eps_r=2.0, debye_poles=[DebyePole(1.0, tau)])
    sim.add(Box((0.002,) * 3, (0.004,) * 3), material="fill")
    sim.add_thin_conductor(Box((0.006, 0.006, 0.006), (0.009, 0.009, 0.006)), sigma_bulk=1e3, thickness=thickness)
    sim.add_port((0.005, 0.005, 0.005), "ez", impedance=50.0, waveform=GaussianPulse(f0=2e9))
    sim.add_probe((0.008, 0.005, 0.005), "ez")
    return sim


def _json_file(write):
    def read(path, sim):
        write(path, sim)
        return json.loads(path.read_text())
    return read


def _dataset(path, sim):
    import h5py

    save_simulation_dataset(path, sim, SimpleNamespace(time_series=np.zeros((3, 1))))
    with h5py.File(path, "r") as f:
        if "design" in f["input"]:
            return {"design": json.loads(f["input/design"].asstr()[()])}
        return {"design": None, "design_missing": f["input"].attrs["design_missing"]}


def _bundle(path, sim):
    export_artifact_bundle(path, sim)
    return json.loads((path / "report.json").read_text())["scene"]


RECORDS = {
    "geometry": _json_file(export_geometry_json),
    "report": _json_file(lambda path, sim: save_experiment_report(path, sim, SimpleNamespace(grid=None))),
    "dataset": _dataset,
    "bundle": _bundle,
}


@pytest.mark.parametrize("record", RECORDS)
def test_the_model_can_be_rebuilt_from_the_file(tmp_path, record):
    sim = _model()
    design = RECORDS[record](tmp_path / "record", sim)["design"]
    assert design == design_to_dict(sim)
    assert design_to_dict(simulation_from_design(design)) == design


@pytest.mark.parametrize("record", RECORDS)
@pytest.mark.parametrize("change", [{"thickness": 70e-6}, {"tau": 2e-11}])
def test_an_input_outside_the_hand_written_fields_changes_the_file(tmp_path, record, change):
    before, after = (RECORDS[record](tmp_path / name, _model(**kwargs))["design"]
                     for name, kwargs in (("before", {}), ("after", change)))
    assert before != after


@pytest.mark.parametrize("record", RECORDS)
def test_a_design_the_document_cannot_hold_is_named_in_the_file(tmp_path, record):
    sim = _model()
    sim.add_source((0.007, 0.005, 0.005), "ez", waveform=CustomWaveform(lambda t: t))
    written = RECORDS[record](tmp_path / "record", sim)
    assert written["design"] is None
    assert "CustomWaveform" in written["design_missing"]


def test_a_scene_that_is_no_simulation_says_so():
    scene = build_scene_artifact(SimpleNamespace(_geometry=[]))
    assert scene["design"] is None
    assert scene["design_missing"] == "SimpleNamespace is not an rfx Simulation"
