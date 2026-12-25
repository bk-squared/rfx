"""Physical cell limits and realized edge locations for the opt-in builder."""
from functools import partial
import warnings

import numpy as np
import pytest

from rfx import Box, Simulation
from rfx.errors import ConfigurationWarning
from rfx.mesh_edges import SheetEdge, edge_aware_profile, edge_aware_profiles


MM = 1e-3
DX = 0.5 * MM
DOMAIN = (34*MM, 34*MM, 7*MM)
SHEETS = [Box((x*MM, y*MM, 3*MM), (u*MM, v*MM, 3*MM))
          for x, y, u, v in [(10, 22, 11, 30), (22, 22, 23, 30), (4, 4, 23.5, 20)]]
EDGES = [(4, 1), (10, 1), (11, -1), (22, 1), (23, -1), (23.5, -1)]


def test_floor_preserves_every_offset_when_a_seed_fits():
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConfigurationWarning)
        cells = edge_aware_profiles(DOMAIN, DX, sheets=SHEETS, axes="x",
                                    min_cell={"x": .2*MM})["dx_profile"]
    assert cells.min() >= .2*MM
    assert cells[0] == cells[-1] == DX
    assert not cells.demoted_edges
    nodes = np.r_[0., np.cumsum(np.asarray(cells))]
    assert nodes[-1] == pytest.approx(DOMAIN[0], abs=1e-14)
    for x, side in EDGES:
        i = np.searchsorted(nodes, x*MM)
        width = nodes[i] - nodes[i-1]
        end = nodes[i if side == 1 else i-1]
        assert side*(end-x*MM)/width == pytest.approx(.35, abs=1e-9)


def test_forced_loss_names_each_actual_terminal_and_reaches_preflight():
    with pytest.warns(ConfigurationWarning) as caught:
        profiles = edge_aware_profiles(DOMAIN, DX, sheets=SHEETS, axes="x", min_cell=DX)
    cells = profiles["dx_profile"]
    assert len(cells) == 68 and np.all(cells == DX)
    assert len(caught) == len(cells.demoted_edges) == 6
    for loss, message, (x, side) in zip(cells.demoted_edges, caught, EDGES, strict=True):
        assert loss.axis == "x" and loss.metal_side == side
        assert loss.position == pytest.approx(x*MM)
        assert loss.node == pytest.approx(x*MM)
        assert loss.offset_cells == pytest.approx(0., abs=1e-10)
        text = str(message.message)
        assert f"x sheet edge drawn at {x*MM:.12g} m" in text
        assert f"node {x*MM:.12g} m" in text and "offset" in text
    sim = Simulation(10e9, DOMAIN, dx=DX, boundary="pec", snap="strict", **profiles)
    for sheet in SHEETS:
        sim.add(sheet, material="pec")
    sim.add_source((17*MM, 17*MM, 5*MM), component="ez", amplitude_kind="current")
    report = sim.preflight()
    assert not report.by_code("assembly_refusal") and not report.by_code("assembly_fault")
    finding, = report.by_code("sheet_effective_size")
    assert finding.severity == "error"
    assert str(finding).count("solved as 1.354mm") == 2


def test_skip_only_an_impossible_edge_next_to_a_pinned_end():
    edges = [SheetEdge(.2*MM, 1), SheetEdge(3.175*MM, -1)]
    with pytest.warns(ConfigurationWarning, match="0.0002"):
        prof = edge_aware_profile(0, 6*MM, DX, sheet_edges=edges, min_cell=.4*MM)
    assert prof.cells.min() >= .4*MM
    assert prof.cells[0] == prof.cells[-1] == DX
    lost, = prof.demoted_edges
    assert lost.node == pytest.approx(DX)
    assert lost.offset_cells == pytest.approx(.6)
    assert prof.metal_end_nodes[1] == pytest.approx(3*MM)


def test_floor_refuses_conflicts_in_physical_units():
    with pytest.raises(ValueError, match="min_cell=0.0006.*dx=0.0005"):
        edge_aware_profiles(DOMAIN, DX, min_cell=.0006)
    with pytest.raises(ValueError, match="faces 0.001 and 0.0011.*min_cell=0.0002"):
        edge_aware_profile(0., 5*MM, DX, faces=[.001, .0011], min_cell=.0002)
    with pytest.raises(ValueError, match="boundary_cell"):
        edge_aware_profile(0., 5*MM, DX, boundary_cell=.1*MM, min_cell=.2*MM)
    with pytest.raises(ValueError, match="axis"):
        edge_aware_profiles(DOMAIN, DX, axes="x", min_cell={"z": .2*MM})


@pytest.mark.parametrize("face", [1.2, 4.2])
def test_face_at_wide_end_pin_keeps_the_only_feasible_fill(face):
    with pytest.warns(ConfigurationWarning, match="0.2 m"):
        p = edge_aware_profile(0., 5.4, 1., boundary_cell=1.2, faces=[face],
                               sheet_edges=[SheetEdge(.2, 1)], min_cell=.9)
    np.testing.assert_allclose(p.cells, [1.2, 1., 1., 1., 1.2], rtol=0, atol=1e-10)
    assert np.min(abs(p.nodes-face)) < 1e-10


def test_declared_face_spacing_checked_before_sheet_precedence():
    build = partial(edge_aware_profiles, (.005, .004, .004), DX, axes="x",
                    sheets=[Box((.001, .001, .002), (.003, .003, .002))])
    with pytest.raises(ValueError, match="faces 0.001 and 0.0011"):
        build(faces={"x": [.001, .0011]}, min_cell=.0002)
    with pytest.warns(ConfigurationWarning) as caught:
        build(faces={"x": [.001]}, min_cell=DX)
    assert "Sheet placement takes precedence" in str(caught[0].message)
