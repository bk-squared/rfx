"""The magnetic wall behind a coaxial feed resistor does not lengthen the echo bound."""

import numpy as np

from rfx.core.yee import MAGNETIC_WALL_MU_R, MaterialArrays, entered_permeability
from rfx.grid import Grid
from rfx.measurement.echo_bound import realized_echo_bound, sweep_echo_bounds
from rfx.model.volume_medium import volume_eps_mu


def _materials(shape, wall):
    eps = np.full(shape, 2.1, np.float32)
    mu = np.ones(shape, np.float32)
    mu[2, 2, 2] = 3.0
    if wall:
        mu[4:6, 4:6, 5] = MAGNETIC_WALL_MU_R
    return MaterialArrays(eps_r=eps, sigma=np.zeros(shape, np.float32), mu_r=mu)


def test_wall_cells_carry_no_echo():
    grid = Grid(freq_max=10e9, domain=(0.01, 0.01, 0.01), dx=1e-3, cpml_layers=0)
    plain, walled = (_materials(grid.shape, wall) for wall in (False, True))
    a, b = (realized_echo_bound(grid, m) for m in (plain, walled))
    assert float(a["n_max"]) == float(b["n_max"])
    assert float(a["tau_max"]) == float(b["tau_max"])
    np.testing.assert_allclose(float(b["n_max"]), np.sqrt(2.1 * 3.0), rtol=1e-6)
    assert float(np.max(entered_permeability(walled))) == 3.0
    assert float(np.max(volume_eps_mu(walled))) == float(np.max(volume_eps_mu(plain)))


def test_sweep_members_read_the_same_rule():
    grid = Grid(freq_max=10e9, domain=(0.01, 0.01, 0.01), dx=1e-3, cpml_layers=0)
    plain, walled = (_materials(grid.shape, wall) for wall in (False, True))
    members = MaterialArrays(*(np.stack([getattr(m, n) for m in (plain, walled)]) for n in ("eps_r", "sigma", "mu_r")))
    first, second = sweep_echo_bounds(grid, members)
    assert float(first["n_max"]) == float(second["n_max"])
