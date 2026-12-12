"""The printed fidelity report completes on a non-Box sheet whose realized area misses its drawn area."""
from rfx import Simulation
from rfx.fidelity import fidelity_report
from rfx.geometry.csg import Cylinder, OrientedBox


def test_disc_sheet_area_finding_prints_with_its_remedy(capsys):
    sim = Simulation(freq_max=10e9, domain=(.016, .016, .010), dx=.001,
                     boundary="pec", cpml_layers=0, snap="strict")
    sim.add_thin_conductor(Cylinder((.008, .008, .005), .0038, 0., axis="z"))
    report = fidelity_report(sim, print_report=True)
    findings = [f for item in report for f in item["findings"]
                if f["kind"] == "sheet_effective_size"]
    assert findings
    assert all(f["remedy"] for f in findings)
    out = capsys.readouterr().out
    assert "[sheet_effective_size]" in out
    assert "refine the local cell size across the sheet" in out


def test_unmeasured_sheet_area_finding_prints_with_its_remedy(capsys):
    sim = Simulation(freq_max=10e9, domain=(.016, .016, .010), dx=.001,
                     boundary="pec", cpml_layers=0, snap="declared")
    sim.add_thin_conductor(OrientedBox(center=(.008, .008, .005), size=(.006, .004, 0.)))
    report = fidelity_report(sim, print_report=True)
    findings = [f for item in report for f in item["findings"]
                if f["kind"] == "sheet_size_unjudged"]
    assert findings
    assert all(f["remedy"] for f in findings)
    assert "whose drawn area is known" in capsys.readouterr().out
