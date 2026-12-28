"""A microstrip line near a side absorber with few layers is named before the run."""
import numpy as np
import pytest

from rfx import Box, Simulation
from rfx.boundaries.spec import Boundary, BoundarySpec

H = 2.0**-12
CODE = "line_beside_thin_absorber"


def _line(layers, gap, *, cells=3, along="x", y=None, graded=False):
    """A strip 2 H wide, drawn ``gap`` H from both side faces, with a port at each end."""
    d, length, across = H / cells, 24 * H, (2 + 2 * gap) * H
    turn = (lambda p: p) if along == "x" else (lambda p: (p[1], p[0], p[2]))
    side = y or "cpml"
    names = {"x": "cpml", "y": side} if along == "x" else {"x": side, "y": "cpml"}
    size = turn((length, across, 7 * H))
    kwargs = {}
    if graded:
        cells = np.full(round(size[1] / d), d)
        cells[[0, 1, -2, -1]] = d * np.array([1.25, .75, .75, 1.25])
        kwargs = {"dy_profile": cells}
    sim = Simulation(5e9, size, dx=d, cpml_layers=layers, snap="declared",
                     boundary=BoundarySpec(**names, z=Boundary(lo="pec", hi="cpml")), **kwargs)
    sim.add_material("board", eps_r=3.66)
    sim.add(Box((0, 0, 0), turn((length, across, H))), material="board")
    sim.add(Box(turn((0, gap * H, H)), turn((length, (gap + 2) * H, H))), material="pec")
    for at, sign in ((8 * H, "+"), (16 * H, "-")):
        sim.add_msl_port(turn((at, across / 2, 0)), width=2 * H, height=H, direction=sign + along)
    return sim


@pytest.mark.parametrize("along", ["x", "y"])
@pytest.mark.parametrize("layers, gap, warns", [(8, 1, True), (11, 1, True), (12, 1, False), (16, 1, False), (8, 3, False)])
def test_the_measured_lines(along, layers, gap, warns):
    found = _line(layers, gap, along=along).preflight().by_code(CODE)
    assert len(found) == int(warns)
    if warns:
        assert found[0].severity == "warning" and len(found[0].subjects) == 2
        face = "y" if along == "x" else "x"
        assert all(f"face {face}_{end} ({layers} layers)" in str(found[0]) for end in ("lo", "hi"))


@pytest.mark.parametrize("cells", [3, 4, 5])
def test_a_strip_drawn_three_heights_away_is_silent_on_every_measured_mesh(cells):
    assert not _line(8, 3, cells=cells).preflight().by_code(CODE)


def test_graded_mesh_and_one_sided_wall():
    assert _line(8, 1, graded=True).preflight().by_code(CODE)
    found, = _line(8, 1, y=Boundary(lo="pec", hi="cpml")).preflight().by_code(CODE)
    assert "y_hi" in str(found) and "y_lo" not in str(found)
    assert not _line(8, 1, y="pec").preflight().by_code(CODE)
