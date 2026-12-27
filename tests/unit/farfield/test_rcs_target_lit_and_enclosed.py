"""compute_rcs lights the whole target and collects the field scattered by all of it, or refuses."""
import jax.numpy as jnp
import numpy as np
import pytest

from rfx.core.yee import MaterialArrays
from rfx.errors import RfxRefusal
from rfx.grid import Grid
from rfx.measurement.rcs import compute_rcs

CELLS, PAD, SIDE, F0 = 32, 8, 4, 3e9
MIDDLE = PAD + 14


def _response(corners, *, margin=3, offset=1, steps=768, **options):
    """dBsm forward and back for weak dielectric cubes of four cells with these low corners."""
    grid = Grid(freq_max=5e9, domain=(0.096,) * 3, dx=0.003, cpml_layers=PAD)
    eps = jnp.ones(grid.shape)
    for corner in corners:
        eps = eps.at[tuple(slice(c, c + SIDE) for c in corner)].set(1.2)
    out = compute_rcs(grid, MaterialArrays(eps, jnp.zeros_like(eps), jnp.ones_like(eps)), steps, f0=F0, bandwidth=0.7,
                      theta_obs=np.array([np.pi / 2]), phi_obs=np.array([0.0, np.pi]), freqs=np.array([F0]),
                      cpml_layers=PAD, tfsf_margin=margin, ntff_offset=offset, subtract_incident_reference=True,
                      **options)
    return np.asarray(out.rcs_dbsm)[0, 0]


def test_two_cubes_add_forward_and_cancel_backward():
    """30 mm apart at a wavelength of 100 mm: the forward fields are in phase, the backward ones 216 degrees apart."""
    one = _response([(MIDDLE,) * 3])
    forward, back = _response([(MIDDLE,) * 3, (PAD + 4, MIDDLE, MIDDLE)]) - one
    assert forward == pytest.approx(20 * np.log10(2), abs=0.05)
    assert back == pytest.approx(20 * np.log10(2 * abs(np.cos(2 * np.pi * 0.030 * F0 / 299792458.0))), abs=0.3)


def test_a_target_outside_the_total_field_is_refused():
    with pytest.raises(RfxRefusal, match=r"between cells 20 and .* along x.*from cell 12 to cell 25.*tfsf_margin"):
        _response([(MIDDLE,) * 3, (PAD + 4, MIDDLE, MIDDLE)], margin=12, offset=10, steps=2)


def test_the_last_accepted_position_along_the_wave_is_fully_lit():
    """A cell loads the edges on both its faces, so its far face must still lie in the incident wave."""
    for corner in range(PAD + CELLS, MIDDLE, -1):
        try:
            _response([(corner, MIDDLE, MIDDLE)], steps=2)
        except RfxRefusal as refusal:
            assert "incident wave" in str(refusal)
        else:
            break
    assert corner > MIDDLE + 1
    np.testing.assert_allclose(_response([(corner, MIDDLE, MIDDLE)]), _response([(MIDDLE,) * 3]), atol=0.02)


@pytest.mark.parametrize("axis, side", [("y", "lo"), ("y", "hi"), ("z", "lo")])
def test_the_surface_encloses_the_target_or_is_refused(axis, side):
    corner = [MIDDLE] * 3
    size = CELLS + 1 + 2 * PAD
    corner["xyz".index(axis)] = PAD + 4 if side == "lo" else size - PAD - 4 - SIDE
    np.testing.assert_allclose(_response([corner], offset=3), _response([corner], offset=1), atol=0.02)
    with pytest.raises(RfxRefusal, match=rf"{axis}_{side}.*ntff_offset=3 or smaller"):
        _response([corner], offset=4, steps=2)


@pytest.mark.parametrize("angles", [{"phi_inc": 90.0}, {"phi_inc": -30.0, "theta_inc": 20.0}])
def test_an_incident_azimuth_is_refused(angles):
    with pytest.raises(NotImplementedError, match="turn the target"):
        _response([(8, 8, 8)], steps=1, **angles)
