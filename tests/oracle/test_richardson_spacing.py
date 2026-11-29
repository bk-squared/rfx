"""Richardson limits of exact power laws must not depend on spacing units."""

import pytest

from rfx.convergence import richardson_extrapolation


def test_micrometre_quadratic_refines_initial_order():
    """The polynomial (h / 10 um)^2 has order two and limit zero."""
    extrapolated, order = richardson_extrapolation(
        [16.0, 4.0, 1.0], [4e-5, 2e-5, 1e-5], expected_order=10.0,
    )
    assert extrapolated == pytest.approx(0.0, rel=0.0, abs=1e-12)
    assert order == pytest.approx(2.0, rel=0.0, abs=1e-12)


@pytest.mark.parametrize("spacing_unit", [1e-120, 1e-5, 1.0, 1e120])
@pytest.mark.parametrize("coordinates", [(4.0, 2.0, 1.0), (5.0, 3.0, 1.0)])
@pytest.mark.parametrize("true_order", [2.0, 3.0])
@pytest.mark.parametrize("initial_order", [0.5, 10.0])
def test_exact_power_law_is_independent_of_spacing_units(
    spacing_unit, coordinates, true_order, initial_order,
):
    """An exact power law has the same limit in any spacing unit."""
    values = [7.0 + coordinate ** true_order for coordinate in coordinates]
    spacings = [coordinate * spacing_unit for coordinate in coordinates]
    extrapolated, order = richardson_extrapolation(
        values, spacings, expected_order=initial_order,
    )
    assert extrapolated == pytest.approx(7.0, rel=0.0, abs=1e-12)
    assert order == pytest.approx(true_order, rel=0.0, abs=1e-12)


def test_only_three_finest_samples_determine_order():
    """An unsorted coarse outlier cannot change the three-point fit."""
    extrapolated, order = richardson_extrapolation(
        [4.0, 12345.0, 1.0, 16.0], [2e-5, 8e-5, 1e-5, 4e-5],
        expected_order=10.0,
    )
    assert extrapolated == pytest.approx(0.0, rel=0.0, abs=1e-12)
    assert order == pytest.approx(2.0, rel=0.0, abs=1e-12)


@pytest.mark.parametrize("true_order, clipped_order", [(0.25, 0.5), (12.0, 10.0)])
def test_order_stays_within_existing_supported_interval(true_order, clipped_order):
    """Power-law orders outside the supported interval select its endpoints."""
    _, order = richardson_extrapolation(
        [4.0 ** true_order, 2.0 ** true_order, 1.0], [4e-5, 2e-5, 1e-5],
    )
    assert order == clipped_order


def test_two_points_use_expected_order():
    """The unchanged two-point path extrapolates with its supplied order."""
    extrapolated, order = richardson_extrapolation(
        [8.0, 2.0], [2e-5, 1e-5], expected_order=2.0,
    )
    assert extrapolated == pytest.approx(0.0, rel=0.0, abs=1e-12)
    assert order == 2.0


def test_constant_values_keep_fallback():
    """A constant metric needs no fitted order and keeps the initial guess."""
    assert richardson_extrapolation(
        [7.0, 7.0, 7.0], [4e-5, 2e-5, 1e-5], expected_order=3.0,
    ) == (7.0, 3.0)
