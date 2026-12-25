"""Numerical guide walls agree with continuum cell-centre fields and cutoffs."""

import json
import sys

import numpy as np
import pytest

from rfx import solve_waveguide_modes
from rfx.core.yee import EPS_0, MU_0
from rfx.eigenmode import _identify_mode_indices, _order_numerical_modes, WaveguideMode


LIGHT_SPEED = 299792458.0
MESHES = (8, 16, 32)


def _continuum(a, b, ny, nz, family, m, n):
    """Differentiate continuum potentials at cell centres independently of rfx."""
    y = (np.arange(ny)[:, None] + 0.5) * a / ny
    z = (np.arange(nz)[None, :] + 0.5) * b / nz
    ky, kz = m * np.pi / a, n * np.pi / b
    if family == "TM":
        ey = ky * np.cos(ky * y) * np.sin(kz * z)
        ez = kz * np.sin(ky * y) * np.cos(kz * z)
    else:
        ey = kz * np.cos(ky * y) * np.sin(kz * z)
        ez = -ky * np.sin(ky * y) * np.cos(kz * z)
    norm = np.sqrt(np.sum(ey**2 + ez**2) * a * b / (ny * nz))
    return np.stack((ey / norm, ez / norm))


def _electric(mode):
    """Check magnetic direction and retain the complete transverse electric pair."""
    np.testing.assert_array_equal(mode.hy_profile, -mode.ez_profile)
    np.testing.assert_array_equal(mode.hz_profile, mode.ey_profile)
    return np.stack((mode.ey_profile, mode.ez_profile))


def _profile_error(actual, expected):
    """Use one optimal global sign, with no independent component fitting."""
    sign = 1 if np.vdot(actual, expected).real >= 0 else -1
    delta = sign * actual - expected
    relative = np.linalg.norm(delta) / np.linalg.norm(expected)
    peak = np.max(np.abs(expected))
    walls = [np.max(np.abs(row)) / peak for row in (
        delta[:, 0, :], delta[:, -1, :], delta[:, :, 0], delta[:, :, -1],
    )]
    return float(relative), [float(value) for value in walls]


def _nearest(modes, family, expected):
    """Identify a family member by continuum field overlap, not its list position."""
    candidates = [mode for mode in modes if mode.mode_type == family]
    return min(candidates, key=lambda mode: _profile_error(_electric(mode), expected)[0])


def _solve(a, b, cells, route):
    """Exercise each public numerical entry with its actual rectangular shape."""
    dx = b / cells
    shape = (round(a / dx), cells)
    kwargs = {}
    if route in ("eps", "both"):
        kwargs["eps_cross"] = np.ones(shape)
    if route in ("mu", "both"):
        kwargs["mu_cross"] = np.ones(shape)
    modes = solve_waveguide_modes(a, b, dx, np.array([100e6, 200e6, 300e6]),
                                  n_modes=8, **kwargs)
    return modes, shape


def _orders(errors):
    """Return both measured refinement orders without fitting an endpoint."""
    return np.log2(np.abs(np.array(errors[:-1]) / np.array(errors[1:])))


@pytest.mark.parametrize("route", ["eps", "mu", "both"])
@pytest.mark.parametrize("a,b,families", [
    (2.0, 2.0, (("TM", 1, 1),)),
    (2.0, 1.0, (("TM", 1, 1), ("TE", 1, 1), ("TE", 1, 0))),
])
def test_continuum_wall_mesh_trend(a, b, families, route):
    """All three cutoffs meet 1%; profiles converge or match within 1e-8."""
    rows = {f"{family}{m}{n}": [] for family, m, n in families}
    subspace_errors = []
    for cells in MESHES:
        modes, (ny, nz) = _solve(a, b, cells, route)
        for family, m, n in families:
            expected = _continuum(a, b, ny, nz, family, m, n)
            mode = _nearest(modes, family, expected)
            error, walls = _profile_error(_electric(mode), expected)
            cutoff = LIGHT_SPEED / 2 * np.sqrt((m / a)**2 + (n / b)**2)
            cutoff_error = mode.f_cutoff / cutoff - 1
            rows[f"{family}{m}{n}"].append({
                "shape": [ny, nz], "cutoff_Hz": mode.f_cutoff,
                "cutoff_relative_error": float(cutoff_error),
                "profile_relative_L2": error, "wall_errors_over_peak": walls,
            })
            if a == b and cells == 8:
                assert mode.mode_indices == (1, 1)
                kc_squared = (2 * np.pi * mode.f_cutoff / LIGHT_SPEED)**2
                assert _identify_mode_indices(kc_squared, a, b, ny, nz, "TM") == (1, 1)
        if a == b:
            pair = [mode for mode in modes if mode.mode_type == "TE"][:2]
            basis = np.column_stack([_electric(mode).ravel() for mode in pair])
            residuals = []
            for m, n in ((1, 0), (0, 1)):
                expected = _continuum(a, b, ny, nz, "TE", m, n).ravel()
                coefficients = np.linalg.lstsq(basis, expected, rcond=None)[0]
                residuals.append(float(np.linalg.norm(basis @ coefficients - expected)
                                       / np.linalg.norm(expected)))
            subspace_errors.append(residuals)
    print(json.dumps({"a": a, "b": b, "route": route, "rows": rows,
                      "TE_pair_projection_residuals": subspace_errors}, sort_keys=True),
          file=sys.stderr)
    for family, m, n in families:
        values = rows[f"{family}{m}{n}"]
        errors = [row["cutoff_relative_error"] for row in values]
        assert all(-0.01 < error < 0 for error in errors)
        orders = _orders(errors)
        assert np.all((1.8 <= orders) & (orders <= 2.2)), orders
        profile_errors = [row["profile_relative_L2"] for row in values]
        if a == b or (family, m, n) == ("TE", 1, 0):
            assert max(profile_errors) <= 1e-8, profile_errors
            assert max(max(row["wall_errors_over_peak"]) for row in values) <= 1e-8
        else:
            assert profile_errors[0] > profile_errors[1] > profile_errors[2]
            orders = _orders(profile_errors)
            assert np.all((1.8 <= orders) & (orders <= 2.2)), orders
            assert profile_errors[-1] < 0.01
            for wall in range(4):
                wall_errors = [row["wall_errors_over_peak"][wall] for row in values]
                assert wall_errors[0] > wall_errors[1] > wall_errors[2]
    if subspace_errors:
        assert np.max(subspace_errors) <= 1e-8, subspace_errors


@pytest.mark.parametrize("cells", MESHES)
def test_uniform_permittivity_scales_every_cutoff(cells):
    """A constant nonunit eps weights wall and interior terms consistently."""
    a, b, eps = 2.0, 1.0, 4.0
    vacuum, shape = _solve(a, b, cells, "eps")
    filled = solve_waveguide_modes(a, b, b / cells, np.array([100e6]),
                                   n_modes=8, eps_cross=np.full(shape, eps))
    actual = sorted(mode.f_cutoff for mode in filled)
    expected = sorted(mode.f_cutoff / np.sqrt(eps) for mode in vacuum)
    print(json.dumps({"shape": list(shape), "eps": eps,
                      "vacuum_Hz": sorted(mode.f_cutoff for mode in vacuum),
                      "filled_Hz": actual}), file=sys.stderr)
    np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=0)


def test_two_cell_tm_is_nonzero_without_dependent_truncation():
    """Keep all available modes so a cutoff tie cannot omit the tiny-grid TM."""
    modes = solve_waveguide_modes(2.0, 2.0, 1.0, np.array([200e6]),
                                  n_modes=6, eps_cross=np.ones((2, 2)))
    tm = next(mode for mode in modes if mode.mode_type == "TM")
    field = _electric(tm)
    assert np.max(np.abs(field)) > 0.1
    np.testing.assert_allclose(np.sum(field**2), 1.0, rtol=1e-12)


def test_numerical_tie_precedes_truncation():
    """The square TE11/TM11 tie keeps TE first before the requested cut."""
    modes = solve_waveguide_modes(2.0, 2.0, 0.25, np.array([200e6]),
                                  n_modes=4, eps_cross=np.ones((8, 8)))
    assert [mode.mode_type for mode in modes] == ["TE", "TE", "TE", "TM"]
    assert modes[2].mode_indices == modes[3].mode_indices == (1, 1)
    assert abs(modes[2].f_cutoff**2 / modes[3].f_cutoff**2 - 1) <= 1e-9


def test_relative_tie_orders_family_then_identified_indices():
    """Known near-ties bracket the 1e-9 kc-squared rule independently."""
    field = np.ones((1, 1))
    def mode(relative_kc_squared, family, indices):
        return WaveguideMode(field, field, field, field, np.array([1.0]),
                             np.sqrt(relative_kc_squared), family, indices)
    modes = [mode(1.0, "TM", (1, 1)), mode(1 + 5e-10, "TE", (2, 0)),
             mode(1 + 4e-10, "TE", (0, 2)), mode(1 + 2e-9, "TE", (0, 1))]
    ordered = _order_numerical_modes(modes)
    assert [(item.mode_type, item.mode_indices) for item in ordered] == [
        ("TE", (0, 2)), ("TE", (2, 0)), ("TM", (1, 1)), ("TE", (0, 1)),
    ]
    anchored = [mode(1.0, "TM", (1, 1)), mode(1 + 8e-10, "TE", (2, 0)),
                mode(1 + 1.6e-9, "TE", (0, 1))]
    assert [(item.mode_type, item.mode_indices)
            for item in _order_numerical_modes(anchored)] == [
        ("TE", (2, 0)), ("TM", (1, 1)), ("TE", (0, 1)),
    ]


def test_analytic_control_remains_continuum():
    """The no-array path keeps its cutoff with rfx's vacuum constants."""
    analytic_speed = 1.0 / np.sqrt(EPS_0 * MU_0)
    for cells in MESHES:
        modes, _ = _solve(2.0, 1.0, cells, "analytic")
        tm = next(mode for mode in modes if mode.mode_type == "TM")
        np.testing.assert_allclose(tm.f_cutoff, analytic_speed / 2 * np.sqrt(1.25),
                                   rtol=1e-14)
