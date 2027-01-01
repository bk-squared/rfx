"""The preflight line on current that runs along a free edge of a resistive film."""
import numpy as np
import pytest

from rfx import Box, Simulation
from rfx.boundaries.spec import BoundarySpec

MM = 1e-3
CODE = "film_edge_current"


def strip(ohms, x=(0, 20), *, sides="pec", metal=(), **mesh):
    sim = Simulation(**{**dict(freq_max=9e9, domain=(20 * MM, 16 * MM, 8 * MM), dx=0.5 * MM, snap="declared",
                               boundary=BoundarySpec(x=sides, y="pec", z="pec")), **mesh})
    sim.add_thin_conductor(Box((x[0] * MM, 5 * MM, 4 * MM), (x[1] * MM, 11 * MM, 4 * MM)),
                           sigma_bulk=1 / (ohms * 1e-4), thickness=1e-4)
    for low, high in metal:
        sim.add(Box((low * MM, 7 * MM, 4 * MM), (high * MM, 9 * MM, 4 * MM)), material="pec")
    return sim


def lines(sim):
    return [str(issue) for issue in sim.preflight(check_ntff=False).by_code(CODE)]


@pytest.mark.parametrize("sim", [lambda: strip(2.4), lambda: strip(2.4, sides="periodic"),
                                 lambda: strip(2.4, (4, 16), metal=((1, 4), (16, 19)))],
                         ids=["between walls", "periodic", "joined in part"])
def test_a_film_fed_at_its_ends_is_named(sim):
    """R c / (800 h) is 1.8 GHz and R c / (40 h) is above ``freq_max``."""
    line, = lines(sim())
    assert "thin_conductor[0] (2.4 ohm per square, 500µm cells" in line
    assert "from 1.8 to 9 GHz" in line and "with cells of 99.93µm" in line


def test_a_film_on_a_metal_wall_has_no_loss_and_no_line():
    sim = strip(2.4)
    sim._thin_conductors.clear()
    sim.add_thin_conductor(Box((0, 5 * MM, 0), (20 * MM, 11 * MM, 0)), sigma_bulk=1 / 2.4e-4, thickness=1e-4)
    assert not lines(sim)


def test_a_film_with_four_free_edges_is_not_named():
    assert not lines(strip(2.4, (4, 16)))


@pytest.mark.parametrize("ohms, named", [(12.1, False), (11.9, True), (0.061, True), (0.0599, False)])
def test_the_range_ends_where_the_excess_falls_to_ten_percent(ohms, named):
    assert bool(lines(strip(ohms))) is named


def test_each_free_edge_counts_with_the_cells_beside_it():
    """Of cells of 2, 1 and 0.5 mm the edges at 6 and 10 mm see 1.5 and 0.75 mm: 0.1 ohm is in range at the second."""
    y = np.array([2.] * 3 + [1.] * 4 + [.5] * 12) * MM
    sim = Simulation(4e9, (20 * MM, 16 * MM, 8 * MM), dx=MM, dy_profile=y, boundary="pec", snap="declared")
    sim.add_thin_conductor(Box((0, 6 * MM, 4 * MM), (20 * MM, 10 * MM, 4 * MM)), sigma_bulk=1 / (0.1 * 1e-4), thickness=1e-4)
    line, = lines(sim)
    assert "750µm to 1.5mm cells at its free edges" in line.replace("1.500mm", "1.5mm"), line
    assert "from 0.4 to 0.999 GHz" in line, line


@pytest.mark.parametrize("mode, named", [("2d_tmz", True), ("2d_tez", False)])
def test_a_section_model_has_the_current_of_its_mode(mode, named):
    sim = Simulation(9e9, (40 * MM, 30 * MM, 0.5 * MM), dx=0.5 * MM, boundary="pec", mode=mode, snap="declared")
    sim.add_thin_conductor(Box((14 * MM, 10 * MM, 0), (26 * MM, 10 * MM, 0.5 * MM)), sigma_bulk=1 / 2.4e-4, thickness=1e-4)
    assert bool(lines(sim)) is named
