"""The lowest mode of a uniformly filled PEC rectangle is invariant under scaling."""

import numpy as np
import pytest

from rfx import solve_waveguide_modes


@pytest.mark.parametrize("a", [0.13e-3, 22.86e-3, 4e3])
@pytest.mark.parametrize("ny", [20, 40, 60])
def test_first_filled_mode_at_any_scale(a, ny):
    """Check the single requested mode against the cell-centred Neumann spectrum."""
    c, eps = 299792458.0, 3.8
    dy = a / ny
    kc = 2 * np.sin(np.pi / (2 * ny)) / dy
    freqs = c / (2 * a * np.sqrt(eps)) * np.array([0.75, 1.25, 1.5, 1.9])
    mode, = solve_waveguide_modes(
        a, a / 2, dy, freqs, eps_cross=np.full((ny, ny // 2), eps)
    )
    assert (mode.mode_type, mode.mode_indices) == ("TE", (1, 0))
    assert mode.f_cutoff == pytest.approx(c * kc / (2 * np.pi * np.sqrt(eps)), rel=1e-9)
    beta = np.sqrt(eps * (2 * np.pi * freqs / c)**2 - kc**2 + 0j)
    np.testing.assert_allclose(mode.beta, beta, rtol=1e-9, atol=0)


def test_large_guide_keeps_first_tm_mode():
    """The Dirichlet fundamental has nonzero mean even at very small cutoff."""
    a, ny, eps = 4e3, 20, 3.8
    dy = a / ny
    modes = solve_waveguide_modes(
        a, a / 2, dy, np.array([5e4]), n_modes=5, eps_cross=np.full((ny, ny // 2), eps)
    )
    tm, = [mode for mode in modes if mode.mode_type == "TM"]
    assert tm.mode_indices == (1, 1)
    kc = 2 * np.hypot(np.sin(np.pi / (2 * ny)), np.sin(np.pi / ny)) / dy
    assert tm.f_cutoff == pytest.approx(299792458.0 * kc / (2 * np.pi * np.sqrt(eps)), rel=1e-9)
