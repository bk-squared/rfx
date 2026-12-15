"""Incident illumination in magnitude-only Fresnel extraction."""

import numpy as np
import pytest

from rfx.probes import extract_fresnel_from_planes


@pytest.mark.parametrize(
    "method, count", [("best_aligned", 6), ("bright_min", 9), ("median", 6)]
)
@pytest.mark.parametrize("dim", [0.0, 1e-7])
def test_fresnel_ignores_unlit_cells(method, count, dim):
    inc = np.ones((1, 10, 2), dtype=complex)
    inc[:, :count] = dim
    scat = np.zeros_like(inc)
    scat[:, count:] = 0.3j
    result = extract_fresnel_from_planes(scat, inc, np.array([1e9]), method=method)
    assert result == pytest.approx(0.3)


@pytest.mark.parametrize("band", [None, (1e9, 2e9)])
def test_fresnel_refuses_dark_plane(band):
    dark = np.zeros((1, 4, 2), dtype=complex)
    with pytest.raises(ValueError, match="incident power"):
        extract_fresnel_from_planes(dark, dark, np.array([1e9]), freq_range=band)


@pytest.mark.parametrize("method, expected", [("best_aligned", 0.3), ("bright_min", 0.4)])
def test_fresnel_retains_power_percentiles(method, expected):
    inc = np.array([[0.0, 0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 4.0]])
    scat = np.array([[0.0, 0.0, 0.0, 0.0, 0.3, 1.0, 1.2, 2.4]])
    result = extract_fresnel_from_planes(scat, inc, np.array([1e9]), method=method)
    assert result == pytest.approx(expected)


def test_fresnel_averages_only_illuminated_bins_at_small_scale():
    inc = np.array([[1e-32, 0.0], [0.0, 1e-32]], dtype=np.complex64)
    result = extract_fresnel_from_planes(0.3j * inc, inc, np.array([1e9, 2e9]))
    assert result == pytest.approx(0.3)
