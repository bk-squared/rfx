"""Tests for the numerical eigenmode solver."""

import numpy as np
import pytest

from rfx.eigenmode import solve_waveguide_modes
from rfx.sources.waveguide_port import cutoff_frequency


WAVEGUIDE_WIDTH_M = 0.04
A = WAVEGUIDE_WIDTH_M
WAVEGUIDE_HEIGHT_M = 0.02
B = WAVEGUIDE_HEIGHT_M
CELL_SIZE_M = 0.001
DX = CELL_SIZE_M
FREQS = np.linspace(3e9, 8e9, 21)


class TestEigenmodeTE10MatchesAnalytical:
    """Numerical TE10 eigenmode should match analytical formulas."""

    def test_eigenmode_te10_matches_analytical(self):
        """Uniform eps_r=1: numerical TE10 cutoff matches c/(2a) within 2%.
        The profile's sign is free."""
        modes = solve_waveguide_modes(A, B, DX, FREQS, n_modes=1)
        assert len(modes) >= 1

        mode = modes[0]
        assert mode.mode_type == "TE"
        assert mode.mode_indices == (1, 0)

        fc_analytical = cutoff_frequency(A, B, 1, 0)
        fc_numerical = mode.f_cutoff

        rel_error = abs(fc_numerical - fc_analytical) / fc_analytical
        assert rel_error < 0.02, (
            f"TE10 cutoff: analytical={fc_analytical:.6e}, "
            f"numerical={fc_numerical:.6e}, rel_error={rel_error:.4f}"
        )

        ny = max(1, int(round(A / DX)))
        nz = max(1, int(round(B / DX)))
        y_coords = np.linspace(0.5 * DX, A - 0.5 * DX, ny)

        expected_ez = np.sin(np.pi * y_coords / A)
        expected_ez_2d = np.outer(expected_ez, np.ones(nz))

        ez_flat = mode.ez_profile.flatten()
        exp_flat = expected_ez_2d.flatten()

        corr = abs(np.corrcoef(ez_flat, exp_flat)[0, 1])
        assert corr > 0.95, f"TE10 Ez profile correlation = {corr:.4f}, expected > 0.95"


class TestEigenmodeTE10ProfileShape:
    """TE10 profile shape verification."""

    def test_eigenmode_te10_profile_shape(self):
        """TE10: ey_profile ~ 0, ez_profile is sinusoidal in y."""
        modes = solve_waveguide_modes(A, B, DX, FREQS, n_modes=1)
        mode = modes[0]

        ey_power = np.sum(mode.ey_profile ** 2)
        ez_power = np.sum(mode.ez_profile ** 2)

        if ez_power > 0:
            ratio = ey_power / ez_power
            assert ratio < 0.05, (
                f"TE10: Ey/Ez power ratio = {ratio:.4f}, expected < 0.05"
            )

        ez = mode.ez_profile
        if ez.shape[1] > 1:
            col_std = np.std(ez, axis=1)
            col_mean = np.mean(np.abs(ez), axis=1)
            significant = col_mean > 0.1 * np.max(col_mean)
            if np.any(significant):
                relative_z_variation = np.mean(col_std[significant] / col_mean[significant])
                assert relative_z_variation < 0.15, (
                    f"TE10 Ez z-variation = {relative_z_variation:.4f}, expected < 0.15"
                )

        fc = mode.f_cutoff
        above_cutoff = FREQS > fc * 1.1
        assert np.any(above_cutoff)
        beta_above = mode.beta[above_cutoff]
        assert np.all(np.abs(np.imag(beta_above)) < 1e-10), (
            "Beta should be real above cutoff"
        )
        assert np.all(np.real(beta_above) > 0), (
            "Beta should be positive above cutoff"
        )


@pytest.mark.parametrize("name,reason", [
    ("eps_cross", "dielectric interface"),
    ("mu_cross", "varying permeability"),
])
def test_eigenmode_partially_filled(name, reason):
    material = np.ones((round(A / DX), round(B / DX)))
    material[:material.shape[0] // 2] = 4.0
    with pytest.raises(ValueError, match=f"{name}.*{reason}"):
        solve_waveguide_modes(A, B, DX, FREQS, **{name: material})


class TestEigenmodeTM11:
    """TM11 mode verification."""

    def test_eigenmode_tm11(self):
        """Uniform TM11 cutoff matches analytical formula."""
        freqs_wide = np.linspace(3e9, 12e9, 31)
        TM11_SEARCH_MODE_COUNT = 10
        modes = solve_waveguide_modes(A, B, DX, freqs_wide, n_modes=TM11_SEARCH_MODE_COUNT)

        tm_modes = [m for m in modes if m.mode_type == "TM"]
        assert len(tm_modes) >= 1, "Should find at least one TM mode"

        tm11 = tm_modes[0]
        assert tm11.mode_indices == (1, 1), (
            f"First TM mode should be TM11, got {tm11.mode_indices}"
        )

        fc_analytical = cutoff_frequency(A, B, 1, 1)
        fc_numerical = tm11.f_cutoff

        rel_error = abs(fc_numerical - fc_analytical) / fc_analytical
        assert rel_error < 0.02, (
            f"TM11 cutoff: analytical={fc_analytical:.6e}, "
            f"numerical={fc_numerical:.6e}, rel_error={rel_error:.4f}"
        )


def _single(mode_type, m, n, a, b, ny, nz):
    y, z = (np.arange(ny)[:, None] + .5) / ny * np.pi, (np.arange(nz)[None, :] + .5) / nz * np.pi
    if mode_type == "TE":
        field = np.stack([-n / b * np.cos(m * y) * np.sin(n * z), m / a * np.sin(m * y) * np.cos(n * z)])
    else:
        field = np.stack([m / a * np.cos(m * y) * np.sin(n * z), n / b * np.sin(m * y) * np.cos(n * z)])
    return field / np.linalg.norm(field)


@pytest.mark.parametrize("a,b,shared", [
    (.02, .02, [("TE", (0, 1)), ("TE", (1, 0))]),
    (.02, .01, [("TE", (0, 1)), ("TE", (2, 0))]),
])
def test_modes_that_share_a_cutoff_are_returned_one_by_one(a, b, shared):
    """TE10 and TE01 of a square guide, TE20 and TE01 of a 2:1 guide: each returned mode is one of the pair."""
    ny, nz = round(a / .001), round(b / .001)
    modes = solve_waveguide_modes(a, b, .001, np.array([2e10]), n_modes=6, eps_cross=np.ones((ny, nz)))
    named = {(mode.mode_type, mode.mode_indices): mode for mode in modes}
    assert len(named) == 6
    first, second = (named[key] for key in shared)
    assert abs(first.f_cutoff / second.f_cutoff - 1) < 5e-3
    for (mode_type, indices), mode in named.items():
        field = np.stack([mode.ey_profile, mode.ez_profile])
        overlap = np.sum(field / np.linalg.norm(field) * _single(mode_type, *indices, a, b, ny, nz))
        assert abs(overlap) > .999, (mode_type, indices, overlap)


def test_material_arrays_keep_the_sign_of_the_analytic_profiles():
    ny, nz = round(A / DX), round(B / DX)
    filled = solve_waveguide_modes(A, B, DX, FREQS, n_modes=5, eps_cross=np.ones((ny, nz)))
    analytic = {(m.mode_type, m.mode_indices): m for m in solve_waveguide_modes(A, B, DX, FREQS, n_modes=8)}
    for mode in filled:
        other = analytic[mode.mode_type, mode.mode_indices]
        assert np.sum(mode.ey_profile * other.ey_profile + mode.ez_profile * other.ez_profile) * DX**2 > .999
