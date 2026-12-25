"""Half or a quarter of a pin-fed structure gives the S11 of the whole one, pin radius included."""
import numpy as np
import pytest

from rfx import Box, GaussianPulse, Simulation
from rfx.boundaries.spec import Boundary, BoundarySpec
from tests._x64_compat import enable_x64

MM = 1e-3
WHOLE = (16, 12, 4)
FREQS = np.linspace(4e9, 12e9, 9)
GRADED = [1.0, 0.9, 0.8, 0.9, 1.0, 1.0]


def s11(cell, walls, radius=0.1, graded=False):
    """A metal plate of 8 x 6 mm on a board, fed at its centre; ``walls`` halve the axes they name."""
    size, centre, faces = list(WHOLE), [8.0, 6.0], {}
    for wall in walls:
        axis = "xy".index(wall[0])
        size[axis] /= 2
        centre[axis] = 0.0 if wall.endswith("lo") else size[axis]
        faces[wall[0]] = Boundary(**{wall[2:]: "pmc", "hi" if wall.endswith("lo") else "lo": "cpml"})
    kinds = {axis: faces.get(axis, "cpml") for axis in "xy"}
    mesh = {}
    if graded:
        half = np.repeat(GRADED, round(1 / cell)) * cell * MM
        mesh = {"dy_profile": half if "y_hi" in walls else half[::-1] if "y_lo" in walls
                else np.concatenate([half, half[::-1]])}
        size[1] = float(mesh["dy_profile"].sum()) / MM
        centre[1] = {"y_lo": 0.0, "y_hi": size[1]}.get(next((w for w in walls if w[0] == "y"), ""), size[1] / 2)
    sim = Simulation(domain=tuple(v * MM for v in size), dx=cell * MM, freq_max=12e9, cpml_layers=6,
                     boundary=BoundarySpec(z=Boundary(lo="pec", hi="cpml"), **kinds), precision="float64", snap="declared", **mesh)
    sim.add_material("board", eps_r=3.0)
    sim.add_material("block", eps_r=2.0, mu_r=1.8)
    sim.add(Box((0, 0, 0), (size[0] * MM, size[1] * MM, 1 * MM)), material="board")
    for material, half_x, half_y, z0 in (("block", 3, 2, 0), ("pec", 4, 3, 1)):
        sim.add(Box((max(0.0, centre[0] - half_x) * MM, max(0.0, centre[1] - half_y) * MM, z0 * MM),
                    (min(size[0], centre[0] + half_x) * MM, min(size[1], centre[1] + half_y) * MM, 1 * MM)), material=material)
    sim.add_port((centre[0] * MM, centre[1] * MM, 0.0), "ez", extent=1 * MM, radius=radius and radius * MM, impedance=50.0,
                 waveform=GaussianPulse(f0=8e9, bandwidth=0.9))
    result = sim.run(n_steps=round(500 / cell), compute_s_params=True, s_param_freqs=FREQS, skip_preflight=True)
    return np.asarray(result.s_params)[0, 0]


@pytest.mark.parametrize("cell", [1.0, 0.5])
def test_half_and_quarter_give_the_whole(cell):
    with enable_x64():
        whole = s11(cell, (), radius=0.1 * cell)
        assert np.abs(whole - s11(cell, (), radius=None)).max() > 0.05
        for walls in (("x_lo",), ("x_hi",), ("y_lo",), ("y_hi",), ("x_lo", "y_lo"), ("x_hi", "y_lo"), ("x_hi", "y_hi")):
            np.testing.assert_allclose(s11(cell, walls, radius=0.1 * cell), whole, rtol=0, atol=1e-9, err_msg=str(walls))


@pytest.mark.parametrize("walls", [("y_lo",), ("y_hi",)])
def test_half_gives_the_whole_on_a_graded_mesh(walls):
    with enable_x64():
        np.testing.assert_allclose(s11(1.0, walls, graded=True), s11(1.0, (), graded=True), rtol=0, atol=1e-9)


@pytest.mark.parametrize("offset, kind", [(0.0, "pec"), (1.0, "pmc"), (1.0, "pec")])
def test_other_walls_are_refused(offset, kind):
    sim = Simulation(domain=(8 * MM, 12 * MM, 4 * MM), dx=1 * MM, freq_max=12e9, cpml_layers=6,
                     boundary=BoundarySpec(x=Boundary(lo=kind, hi="cpml"), y="cpml", z=Boundary(lo="pec", hi="cpml")))
    sim.add_port((offset * MM, 6 * MM, 0.0), "ez", extent=1 * MM, radius=0.1 * MM, impedance=50.0)
    with pytest.raises(ValueError, match="two cells from transverse|every driven E edge is PEC"):
        sim.run(n_steps=2, skip_preflight=True)
