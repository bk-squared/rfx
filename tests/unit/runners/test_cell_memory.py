"""A mesh whose cells alone do not fit the memory is refused before the first array of its size."""
import contextlib
import io
import warnings

import numpy as np
import pytest

from rfx import Box, Simulation
from rfx.api import _record_memory as record_memory
from rfx.api._cell_memory import bytes_per_cell, judge_cells
from rfx.api._record_memory import MachineMemory
from rfx.errors import RfxRefusal

MM = 1e-3


def board(thickness, foil=0.035, **options):
    sim = Simulation(freq_max=10e9, domain=(30 * MM, 40 * MM, 20 * MM), boundary="pec", **options)
    sim.add_material("board", eps_r=3.4)
    sim.add(Box((0, 0, 0), (30 * MM, 40 * MM, thickness * MM)), material="board")
    sim.add(Box((8 * MM, 12 * MM, thickness * MM), (22 * MM, 28 * MM, (thickness + foil) * MM)), material="pec")
    sim.add_source((3 * MM, 3 * MM, 1 * MM), "ez")
    return sim


@pytest.fixture
def machine(monkeypatch):
    def set_memory(limit, resident):
        monkeypatch.setattr(record_memory, "machine_memory",
                            lambda devices=None: MachineMemory(limit, resident, "this machine", True))
    return set_memory


ENTRIES = {
    "run": lambda sim: sim.run(n_steps=10),
    "run without preflight": lambda sim: sim.run(n_steps=10, skip_preflight=True),
    "forward": lambda sim: sim.forward(n_steps=10),
    "forward without preflight": lambda sim: sim.forward(n_steps=10, skip_preflight=True),
    "fidelity_report": lambda sim: sim.fidelity_report(),
    "realized_geometry": lambda sim: sim.realized_geometry(),
}


@pytest.mark.parametrize("entry", ENTRIES)
def test_thin_copper_on_a_thick_board_is_refused_with_the_part(entry, machine):
    """57 billion cells: the process grew to 406 GB before the system ended it."""
    machine(64e9, 16e9)
    with pytest.raises(RfxRefusal, match=r"5\.7e\+10 cells.*0\.0075 mm in x.*'pec' \(part 2 of the drawing\) "
                                         r"is 0\.035 mm thick along z.*zero thickness and give dx=") as refused:
        ENTRIES[entry](board(3.2))
    (finding,) = refused.value.diagnostics
    assert finding.code == "cell_memory"
    found = finding.to_dict()["measurements"]
    assert found["cells"]["value"] == np.prod([found[k]["value"] for k in ("nx", "ny", "nz")]) > 5e10
    assert found["needed"] == {"value": found["cells"]["value"] * 24, "unit": "byte", "limit": int(64e9)}


def test_preflight_reports_the_mesh_and_stops_there(machine):
    machine(64e9, 16e9)
    with contextlib.redirect_stdout(io.StringIO()) as said:
        report = board(3.2).preflight()
    assert not report.ok and [(i.code, i.severity) for i in report] == [("cell_memory", "error")]
    assert "0.035 mm thick" in said.getvalue()
    with pytest.raises(ValueError, match="5.7e.10 cells"):
        board(3.2).preflight(strict=True)


def test_a_mesh_that_fits_is_silent_and_runs():
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        report = board(3.2, 0.8, dx=0.4 * MM).preflight()
        board(3.2, 0.8, dx=0.4 * MM).run(n_steps=3)
    assert not report.by_code("cell_memory") and not [w for w in seen if "cells (" in str(w.message)]


@pytest.mark.parametrize("limit,resident,severity", [
    (1e12, 1e12, None), (1e12, 16e9, "warning"), (64e9, 16e9, "error"), (None, None, "warning")])
def test_only_a_mesh_above_everything_the_machine_has_is_an_error(limit, resident, severity, machine):
    machine(limit, resident)
    finding = judge_cells(Simulation(freq_max=1e9, domain=(1.6, 1.6, 1.6), dx=1 * MM, boundary="pec"))
    assert (None if finding is None else finding.severity) == severity
    assert finding is None or "rfx chose" not in str(finding)


@pytest.mark.parametrize("options,each", [
    ({}, 24), ({"precision": "mixed"}, 12), ({"mode": "2d_tmz"}, 12)])
def test_count_of_bytes_for_each_cell(options, each):
    assert bytes_per_cell(Simulation(freq_max=10e9, domain=(0.02, 0.02, 0.02), dx=MM, boundary="pec", **options)) == each
