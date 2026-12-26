"""The oblique cross section belongs to a strip two cells high, whatever the number of periodic cells."""
import jax.numpy as jnp
import numpy as np
import pytest

from rfx.core.yee import MaterialArrays
from rfx.errors import RfxRefusal
from rfx.grid import C0, Grid
from rfx.measurement.rcs import compute_rcs

F0, H, HALF, ANGLE = 5e9, 0.004, 15, 20.0


def _response(cells, target):
    grid = Grid(freq_max=9e9, dx=H, domain=(0.12, 0.22, cells * H), cpml_layers=10, cpml_axes="xy", periodic_axes="z")
    i, j = grid.nx // 2, grid.ny // 2
    eps, sigma = jnp.ones(grid.shape), jnp.zeros(grid.shape)
    if target == "plate":
        sigma = sigma.at[i, j - HALF:j + HALF, :].set(1e7)
    else:
        eps = eps.at[i - 1:i + 2, j - 1:j + 2, :].set(1.2)
    out = compute_rcs(grid, MaterialArrays(eps, sigma, jnp.ones(grid.shape)), 1200, f0=F0, bandwidth=0.65, theta_inc=ANGLE,
                      polarization="ez", theta_obs=np.array([np.pi / 2]),
                      phi_obs=np.radians([180 - ANGLE, 180 + ANGLE, 90.0]), freqs=np.array([F0]),
                      cpml_layers=10, tfsf_margin=8, ntff_offset=2, subtract_incident_reference=True)
    return np.append(np.asarray(out.rcs_linear).ravel(), 10 ** (np.asarray(out.monostatic_rcs).ravel()[0] / 10))


@pytest.mark.parametrize("target", ["plate", "rod"])
def test_the_number_of_periodic_cells_does_not_change_the_result(target):
    reference = _response(6, target)
    for cells in (4, 5):
        np.testing.assert_allclose(_response(cells, target), reference, rtol=1e-3)
    if target == "plate":
        optics = 4 * np.pi * (2 * HALF * H * 2 * H * np.cos(np.radians(ANGLE)) * F0 / C0) ** 2
        assert abs(10 * np.log10(reference[0] / optics)) < 0.5


def test_a_grid_too_thin_for_the_surface_is_refused():
    with pytest.raises(RfxRefusal, match="at least 4 cells along z"):
        _response(3, "plate")
