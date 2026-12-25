"""The indices of a filled guide's modes are those of the field each mode holds."""

import numpy as np
import pytest

from rfx import solve_waveguide_modes


def _field(family, m, n, ny, nz, a, b):
    y, z = (np.arange(ny) + .5) * np.pi / ny, (np.arange(nz) + .5) * np.pi / nz
    dy = m / a * np.outer(np.cos(m * y) if family == "TM" else np.sin(m * y),
                          np.sin(n * z) if family == "TM" else np.cos(n * z))
    dz = n / b * np.outer(np.sin(m * y) if family == "TM" else np.cos(m * y),
                          np.cos(n * z) if family == "TM" else np.sin(n * z))
    field = np.stack([dy, dz] if family == "TM" else [-dz, dy])
    return field / np.linalg.norm(field)


@pytest.mark.parametrize("a,b,cells", [
    (39.905e-3, 23e-3, 20), (39.905e-3, 23e-3, 40), (39.905e-3, 23e-3, 80),
    (22.86e-3, 10.16e-3, 20), (50e-3, 17.6e-3, 20)])
def test_names_near_cutoff_coincidences(a, b, cells):
    """TE20 and the 11 pair, or TE30 and the 11 or 21 pair, lie within the grid's own cutoff error."""
    ny, nz = cells, round(b / a * cells)
    modes = solve_waveguide_modes(a, b, a / cells, np.array([3e9]), n_modes=10,
                                  eps_cross=np.full((ny, nz), 4.), mu_cross=np.full((ny, nz), 2.))
    names = [(mode.mode_type, mode.mode_indices) for mode in modes]
    assert len(set(names)) == len(names)
    for mode in modes:
        held = np.stack([mode.ey_profile, mode.ez_profile])
        overlap = abs(np.sum(held * _field(mode.mode_type, *mode.mode_indices, ny, nz, a, b)))
        assert overlap / np.linalg.norm(held) > .999, (mode.mode_type, mode.mode_indices)
