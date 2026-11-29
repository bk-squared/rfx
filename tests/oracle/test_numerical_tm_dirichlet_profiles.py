"""Numerical TM fields preserve the scalar problem's zero Dirichlet exterior."""

import numpy as np
import pytest

from rfx import solve_waveguide_modes
from rfx.eigenmode import _scalar_eigenmodes_to_vector


def _sine_oracle(ny, nz, dy, dz, m=1, n=1):
    """Evaluate the discrete sine eigenpair and its closed-form central gradient."""
    theta_y = m * np.pi / (ny + 1)
    theta_z = n * np.pi / (nz + 1)
    phase_y = np.arange(1, ny + 1)[:, None] * theta_y
    phase_z = np.arange(1, nz + 1)[None, :] * theta_z
    scalar = np.sin(phase_y) * np.sin(phase_z)
    ey = np.sin(theta_y) * np.cos(phase_y) * np.sin(phase_z) / dy
    ez = np.sin(theta_z) * np.sin(phase_y) * np.cos(phase_z) / dz
    norm = np.sqrt(np.sum(ey**2 + ez**2) * dy * dz)
    ey, ez = ey / norm, ez / norm
    kc_squared = 4 * (np.sin(theta_y / 2)**2 / dy**2
                      + np.sin(theta_z / 2)**2 / dz**2)
    return scalar, (ey, ez, -ez, ey), kc_squared


def _assert_profiles(actual, expected):
    """Allow the single arbitrary eigenvector sign without changing relative fields."""
    overlap = sum(np.vdot(a, e).real for a, e in zip(actual, expected))
    sign = 1.0 if overlap >= 0 else -1.0
    for field, oracle in zip(actual, expected):
        np.testing.assert_allclose(sign * field, oracle, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("cells", [2, 4, 8])
def test_public_numerical_tm_matches_discrete_dirichlet_mode(cells):
    """A positive scalar eigenpair yields the normalized nonzero transverse fields."""
    width = height = 2.0
    spacing = width / cells
    modes = solve_waveguide_modes(
        width, height, spacing, np.array([100e6, 200e6, 300e6]),
        n_modes=3, eps_cross=np.ones((cells, cells)),
    )
    tm = next(mode for mode in modes if mode.mode_type == "TM")
    _, expected, kc_squared = _sine_oracle(cells, cells, spacing, spacing)
    actual = (tm.ey_profile, tm.ez_profile, tm.hy_profile, tm.hz_profile)
    _assert_profiles(actual, expected)
    np.testing.assert_allclose(
        np.sum(tm.ey_profile**2 + tm.ez_profile**2) * spacing**2,
        1.0, rtol=1e-12, atol=1e-12,
    )
    np.testing.assert_allclose(
        tm.f_cutoff, 299792458.0 * np.sqrt(kc_squared) / (2 * np.pi),
        rtol=1e-12, atol=0.0,
    )


@pytest.mark.parametrize("shape,steps,indices", [
    ((2, 2), (0.7, 0.3), (1, 1)),
    ((3, 4), (0.7, 0.3), (1, 2)),
    ((4, 3), (0.3, 0.7), (2, 1)),
])
def test_tm_converter_uses_each_axes_dirichlet_exterior(shape, steps, indices):
    """Rectangular cells and higher sine indices retain both boundary derivatives."""
    ny, nz = shape
    dy, dz = steps
    scalar, expected, kc_squared = _sine_oracle(ny, nz, dy, dz, *indices)
    scalar = scalar / np.linalg.norm(scalar)
    ey, ez, hy, hz, actual_kc = _scalar_eigenmodes_to_vector(
        np.array([kc_squared]), scalar.reshape(-1, 1),
        ny, nz, dy, dz, "TM", ny * dy, nz * dz,
    )[0]
    _assert_profiles((ey, ez, hy, hz), expected)
    assert actual_kc == kc_squared
