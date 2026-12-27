"""The battery solves the drawn board before either DUT takes a time step."""

import copy
import json

import numpy as np
import pytest

from tests import _chain_battery_drift as drift


def test_battery_board_is_solved_as_drawn():
    """Pin free sheet bounds and the whole seam independently of the driver guard."""
    driver = drift.load_driver("tests/_msl_chain_battery.py")
    profiles = []
    cell = 600e-6 / 6.7
    side, end = (0.25 * np.hypot(h, 100e-6) - 0.35 * h for h in (cell, 100e-6))
    for dut, ladder in (("notch", (27, 3)), ("thru", (18, 39))):
        sim = driver.build_sim(100e-6, dut)
        geo = driver.assert_realized(sim, 100e-6, dut)
        assert geo["snap"] == "strict"
        assert geo["lane"] == "nonuniform"
        np.testing.assert_allclose(geo["free_edges_m"]["trace_y"], [0.003 - side, 0.0036 + side],
                                   rtol=0, atol=1e-9)
        assert geo["substrate_cells_under_strip"] == 3
        for port, feed in zip(geo["ports"], (0.003, 0.023), strict=True):
            assert abs(port["feed_plane_m"] - feed) <= 1e-12
            assert (port["n_probe_offset"], port["n_probe_spacing"]) == ladder
        if dut == "notch":
            np.testing.assert_allclose(geo["free_edges_m"]["stub_x"], [0.0127 - side, 0.0133 + side],
                                       rtol=0, atol=1e-9)
            np.testing.assert_allclose(geo["free_edges_m"]["stub_open_y"], [0.0156 + end],
                                       rtol=0, atol=1e-9)
            assert geo["seam"]["metal_nodes"] == geo["seam"]["stub_x_nodes"] == 7, geo["seam"]
            assert not geo["seam"]["outside_metal"]
            assert geo["seam"]["stub_y_free_ends"] == [False, True]
        else:
            assert geo["seam"] is None
        profiles.append(geo["profiles"])
    assert profiles[0] == profiles[1]


@pytest.mark.parametrize("dut", ["notch", "thru"])
def test_the_stored_board_is_the_one_built_today(dut):
    """The drift lock solves only on a GPU; a board that no longer matches its record is found here."""
    driver = drift.load_driver("tests/_msl_chain_battery.py")
    stored = json.loads((drift.REPO / "tests/fixtures/msl_chain_battery/fixture.json").read_text())
    entry = stored["solves"][f"{dut}_100um"]
    live = driver.assert_realized(driver.build_sim(100e-6, dut, drive=entry["drive"]), 100e-6, dut)
    assert not driver.board_differences(entry["realized"], live, 100e-6)
    changes = {"a trace edge by 0.1 cell": lambda b: b["free_edges_m"]["trace_y"].__setitem__(0, 0.00299),
               "the trace's end by 1 nm": lambda b: b["solved_bounds_m"]["trace"]["x"].__setitem__(1, 0.026 + 1e-9),
               "the sheet plane by 1 nm": lambda b: b["solved_bounds_m"]["trace"]["z"].__setitem__(0, 0.0003 + 1e-9),
               "one cell more": lambda b: b.update(n_cells=b["n_cells"] + 1),
               "a time step 0.1 % shorter": lambda b: b.update(dt_s=0.999 * b["dt_s"])}
    if dut == "notch":
        joined = live["solved_bounds_m"]["stub"]["y"][0] + 1e-9
        changes["the stub's joined end by 1 nm"] = lambda b: b["solved_bounds_m"]["stub"]["y"].__setitem__(0, joined)
    for name, change in changes.items():
        other = copy.deepcopy(live)
        change(other)
        assert driver.board_differences(entry["realized"], other, 100e-6), name
