"""Richardson limits of exact power laws must not depend on spacing units."""

import math
from types import SimpleNamespace

import numpy as np
import pytest

from rfx import RichardsonDiagnostics, convergence_study, richardson_extrapolation


@pytest.mark.parametrize("scale", [1.0, 1e-35])
def test_cubic_order_and_relative_errors_are_independent_of_metric_units(scale):
    study = convergence_study(
        lambda h: SimpleNamespace(run=lambda: h),
        [4.0, 2.0, 1.0],
        lambda h: scale * (8 + h**3),
    )
    assert study.order == pytest.approx(3.0, rel=1e-12)
    assert study.extrapolated / scale == pytest.approx(8.0, rel=1e-12)
    assert study.errors == pytest.approx([8.0, 1.0, 0.125], rel=1e-12, abs=0.0)


@pytest.mark.parametrize("scale", [1e-18, 1.0])
def test_zero_limit_has_only_dimensional_residuals(scale):
    study = convergence_study(
        lambda h: SimpleNamespace(run=lambda: h),
        [2.0, 1.0], lambda h: -scale * h**2,
    )
    assert study.extrapolated == 0.0
    assert study.order == 2.0
    np.testing.assert_array_equal(study.metrics, [-4 * scale, -scale])
    np.testing.assert_array_equal(study.absolute_errors, [4 * scale, scale])
    assert np.isnan(study.errors).all()
    assert not (study.errors[-1] < 0.01)
    text = study.summary()
    assert "Abs. Error" in text and "%" not in text


@pytest.mark.parametrize("limit", [0.0, 2.0**-70])
def test_error_plot_distinguishes_zero_and_small_limits(limit):
    import matplotlib.pyplot as plt

    scale = 2.0**-70
    study = convergence_study(
        lambda h: SimpleNamespace(run=lambda: h),
        [2.0, 1.0], lambda h: limit + scale * h**2,
    )
    assert study.extrapolated == limit
    np.testing.assert_array_equal(study.absolute_errors, [4 * scale, scale])
    if limit:
        np.testing.assert_array_equal(study.errors, [4.0, 1.0])
    fig = study.plot()
    try:
        panel = fig.axes[1]
        expected = [400., 100.] if limit else [4 * scale, scale]
        label = "Relative error (%)" if limit else "Absolute error (metric units)"
        assert panel.get_ylabel() == label
        measured, slope = panel.lines
        np.testing.assert_array_equal(measured.get_ydata(), expected)
        np.testing.assert_array_equal(slope.get_ydata(), expected)
    finally:
        plt.close(fig)


@pytest.mark.parametrize("coarse", [0., 4.])
def test_zero_limit_plot_keeps_zero_residuals(coarse):
    import matplotlib.pyplot as plt

    study = convergence_study(
        lambda h: SimpleNamespace(run=lambda: h),
        [4., 2., 1.], lambda h: -coarse if h == 4. else 0.,
    )
    assert np.isnan(study.errors).all()
    np.testing.assert_array_equal(study.absolute_errors, [coarse, 0., 0.])
    fig = study.plot()
    try:
        panel = fig.axes[1]
        assert panel.get_yscale() == "linear"
        np.testing.assert_array_equal(panel.lines[0].get_ydata(), [coarse, 0., 0.])
    finally:
        plt.close(fig)


@pytest.mark.parametrize("values, distances", [
    ((1e-19, 2e-19, 0.), [1e-19, 2e-19, 0.]),
    ((0.1, 0.2, 0.), [0.1, 0.2, 0.]),
    ((-1., -1e-5, 0.), [1., 1e-5, 0.]),
])
def test_report_uses_metric_units_at_zero_finest_value(values, distances):
    """A reversal or a bounded order leaves the finest mesh as the reference."""
    import matplotlib.pyplot as plt

    study = convergence_study(
        lambda h: SimpleNamespace(run=lambda: h),
        [4., 2., 1.], dict(zip((4., 2., 1.), values)).__getitem__,
    )
    text = study.summary()
    assert "finest mesh" in text and "metric units" in text and "%" not in text
    reported = [float(row.split()[-1]) for row in text.splitlines() if len(row.split()) == 3 and row[0].isspace()]
    np.testing.assert_allclose(reported, distances, atol=0)
    fig = study.plot()
    try:
        panel = fig.axes[1]
        label = panel.get_ylabel()
        assert "finest mesh" in label and "metric units" in label and "%" not in label
        np.testing.assert_allclose(panel.lines[0].get_ydata(), distances, atol=0)
    finally:
        plt.close(fig)


def test_micrometre_quadratic_refines_initial_order():
    """The polynomial (h / 10 um)^2 has order two and limit zero."""
    extrapolated, order = richardson_extrapolation(
        [16.0, 4.0, 1.0], [4e-5, 2e-5, 1e-5], expected_order=10.0,
    )
    assert extrapolated == pytest.approx(0.0, rel=0.0, abs=1e-12)
    assert order == pytest.approx(2.0, rel=0.0, abs=1e-12)


@pytest.mark.parametrize("coefficient", [-1.0, 1.0])
@pytest.mark.parametrize("spacing_unit", [1e-120, 1e-5, 1.0, 1e120])
@pytest.mark.parametrize("coordinates", [(4.0, 2.0, 1.0), (5.0, 3.0, 1.0)])
@pytest.mark.parametrize("true_order", [2.0, 3.0])
@pytest.mark.parametrize("initial_order", [0.5, 10.0])
def test_exact_power_law_is_independent_of_spacing_units(
    spacing_unit, coordinates, true_order, initial_order, coefficient,
):
    """An exact power law has the same limit in any spacing unit."""
    values = [7.0 + coefficient * coordinate ** true_order for coordinate in coordinates]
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


@pytest.mark.parametrize("true_order, clipped_order, clipped_limit", [
    (0.25, 0.5, (math.sqrt(2) - 2 ** 0.25) / (math.sqrt(2) - 1)),
    (12.0, 10.0, -3072 / 1023),
])
def test_order_stays_within_existing_supported_interval(
    true_order, clipped_order, clipped_limit,
):
    """Power-law orders outside the supported interval select its endpoints."""
    extrapolated, order = richardson_extrapolation(
        [4.0 ** true_order, 2.0 ** true_order, 1.0], [4e-5, 2e-5, 1e-5],
    )
    assert order == clipped_order
    assert extrapolated == pytest.approx(clipped_limit, rel=0.0, abs=1e-12)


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


@pytest.mark.parametrize("quantity", ["h1", "h2", "h3", "f1", "f2", "f3", "guess"])
@pytest.mark.parametrize("invalid", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_selected_data_and_guess_remain_nonfinite(quantity, invalid):
    """Invalid data cannot become a finite reported order or extrapolation."""
    spacings = [4.0, 2.0, 1.0]
    values = [16.0, 4.0, 1.0]
    guess = 2.0
    if quantity == "guess":
        guess = invalid
    elif quantity.startswith("h"):
        spacings[int(quantity[1]) - 1] = invalid
    else:
        values[int(quantity[1]) - 1] = invalid
    extrapolated, order = richardson_extrapolation(values, spacings, guess)
    assert math.isnan(extrapolated)
    assert math.isnan(order)


@pytest.mark.parametrize("spacings", [[4.0, 2.0, 0.0], [-4.0, -2.0, -1.0]])
def test_nonpositive_finest_spacing_remains_nonfinite(spacings):
    """A nonphysical finest cell size has no finite fitted order."""
    extrapolated, order = richardson_extrapolation([16.0, 4.0, 1.0], spacings)
    assert math.isnan(extrapolated)
    assert math.isnan(order)


@pytest.mark.parametrize("values,spacings,guess", [
    ([7.0, 7.0, 7.0], [4.0, 2.0, float("nan")], 2.0),
    ([7.0, 7.0, 7.0], [4.0, 2.0, 1.0], float("nan")),
    ([4.0, 1.0], [2.0, 1.0], float("inf")),
    ([4.0, float("inf")], [2.0, 1.0], 2.0),
    ([4.0, 1.0], [2.0, 0.0], 2.0),
])
def test_invalid_inputs_do_not_escape_through_fallbacks(values, spacings, guess):
    """Flat and two-point paths cannot hide invalid selected inputs."""
    extrapolated, order = richardson_extrapolation(values, spacings, guess)
    assert math.isnan(extrapolated)
    assert math.isnan(order)


def test_nonmonotone_data_uses_upper_endpoint_and_its_limit():
    """Oscillatory data pins the bounded fit, not a convergence assertion."""
    extrapolated, order = richardson_extrapolation([1.0, 2.0, 1.0], [4.0, 2.0, 1.0])
    assert order == 10.0
    assert extrapolated == pytest.approx(1022 / 1023, rel=0.0, abs=1e-12)


def test_millimetre_quartic_refines_a_far_guess():
    """The independent law 7 + 3 (h / mm)^4 has limit 7 and order 4."""
    extrapolated, order = richardson_extrapolation(
        [775.0, 55.0, 10.0], [4e-3, 2e-3, 1e-3], expected_order=10.0,
    )
    assert extrapolated == pytest.approx(7.0, rel=0.0, abs=1e-12)
    assert order == pytest.approx(4.0, rel=0.0, abs=1e-12)


@pytest.mark.parametrize("values, order, source, monotone, clipped", [
    ([1, 2, 1], 10.0, "bound", False, True),
    ([4**10, 2**10, 1], 10.0, "fit", True, False),
    ([4**12, 2**12, 1], 10.0, "bound", True, True),
    ([4**0.25, 2**0.25, 1], 0.5, "bound", True, True),
])
def test_endpoint_diagnostics_distinguish_a_fit_from_a_bound(values, order, source, monotone, clipped):
    _, p, info = richardson_extrapolation(values, [4, 2, 1], return_diagnostics=True)
    assert p == order
    assert info == RichardsonDiagnostics(source, monotone, clipped)


def test_diagnostics_use_the_finest_triple_and_ignore_clipping_of_the_initial_guess():
    estimate, order, info = richardson_extrapolation(
        [1, 4, 16, 0], [1, 2, 4, 8], 12, return_diagnostics=True,
    )
    assert estimate == pytest.approx(0.0, rel=0.0, abs=1e-12)
    assert order == pytest.approx(2.0, rel=0.0, abs=1e-12)
    assert info == RichardsonDiagnostics("fit", True, False)


@pytest.mark.parametrize("values, spacings, guess, order, source, clipped", [
    ([8, 1], [2, 1], 3, 3, "two_point", False),
    ([2**12, 1], [2, 1], 12, 12, "two_point", False),
    ([7, 7, 7], [4, 2, 1], 12, 12, "roundoff", False),
    ([7, 7, 1], [4, 4, 1], 12, 12, "roundoff", False),
    ([16, 4, 1], [4, 4, 1], 12, 10, "repeated_spacing", True),
    ([16, 4, 1], [4, 4, 1], 2, 2, "repeated_spacing", False),
])
def test_diagnostics_identify_assumed_orders(values, spacings, guess, order, source, clipped):
    _, p, info = richardson_extrapolation(values, spacings, guess, return_diagnostics=True)
    assert p == order
    assert info == RichardsonDiagnostics(source, None, clipped)


@pytest.mark.parametrize("values, spacings, source", [
    ([4, 1], [1, 1], "two_point"),
    ([16, 4, 1], [4, 1, 1], "repeated_spacing"),
])
def test_tied_finest_pair_keeps_assumed_order_source_when_estimate_is_nonfinite(values, spacings, source):
    with pytest.warns(RuntimeWarning, match="divide by zero"):
        estimate, order, info = richardson_extrapolation(values, spacings, 2, return_diagnostics=True)
    assert math.isinf(estimate)
    assert order == 2
    assert info == RichardsonDiagnostics(source, None, False)


def test_diagnostics_report_invalid_data_before_the_two_point_fallback():
    estimate, order, info = richardson_extrapolation([4, math.nan], [2, 1], return_diagnostics=True)
    assert math.isnan(estimate)
    assert math.isnan(order)
    assert info == RichardsonDiagnostics("invalid", None, None)


def test_overflow_in_the_fit_can_leave_a_finite_order():
    with pytest.warns(RuntimeWarning):
        estimate, order, info = richardson_extrapolation(
            [-1e308, 1e308, -1e308], [4, 2, 1], return_diagnostics=True,
        )
    assert not math.isfinite(estimate)
    assert math.isfinite(order)
    assert info == RichardsonDiagnostics("invalid", None, None)


def test_overflow_in_a_difference_cannot_pass_as_a_finite_bound():
    with pytest.warns(RuntimeWarning, match="overflow"):
        estimate, order, info = richardson_extrapolation(
            [-1e308, 1e308, 5e307], [4, 2, 1], return_diagnostics=True,
        )
    assert math.isfinite(estimate)
    assert order == 10
    assert info == RichardsonDiagnostics("invalid", None, None)


def test_overflow_in_the_extrapolated_limit_invalidates_a_finite_fit():
    """The differences halve, but the linear limit 2e308 exceeds float64."""
    with pytest.warns(RuntimeWarning, match="overflow"):
        estimate, order, info = richardson_extrapolation(
            [0.0, 1e308, 1.5e308], [4, 2, 1], return_diagnostics=True,
        )
    assert estimate == math.inf
    assert order == pytest.approx(1.0, rel=0.0, abs=1e-12)
    assert info == RichardsonDiagnostics("invalid", None, None)
