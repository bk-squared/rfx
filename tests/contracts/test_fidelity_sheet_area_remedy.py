"""The printed fidelity report completes on a round sheet, which has no known solved size."""
from rfx import Simulation
from rfx.fidelity import fidelity_report
from rfx.geometry.csg import Cylinder


def test_round_sheet_finding_prints_with_its_remedy(capsys):
    sim = Simulation(freq_max=10e9, domain=(.016, .016, .010), dx=.001,
                     boundary="pec", cpml_layers=0, snap="strict")
    sim.add_thin_conductor(Cylinder((.008, .008, .005), .0038, 0., axis="z"))
    report = fidelity_report(sim, print_report=True)
    findings = [f for item in report for f in item["findings"]
                if f["kind"] == "sheet_outline_unjudged"]
    assert findings
    assert all(f["remedy"] for f in findings)
    out = capsys.readouterr().out
    assert "[sheet_outline_unjudged]" in out
    assert "compare the result on three cell sizes" in out


def test_faceless_sheet_area_finding_prints_with_its_remedy(capsys):
    sim = Simulation(freq_max=10e9, domain=(.016, .016, .010), dx=.001,
                     boundary="pec", cpml_layers=0, snap="declared")
    sim.add_thin_conductor(Cylinder((.008, .008, .005), .0012, 0., axis="z"))
    report = fidelity_report(sim, print_report=True)
    findings = [f for item in report for f in item["findings"]
                if f["kind"] == "sheet_size_unjudged"]
    assert findings
    assert all(f["remedy"] for f in findings)
    assert "until it encloses a face" in capsys.readouterr().out
