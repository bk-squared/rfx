"""Hand-derived threshold crossings for disconnected impedance bands."""

import numpy as np
import pytest

from rfx.antenna import antenna_bandwidth


@pytest.mark.parametrize(
    ("s11_db", "expected"),
    [
        pytest.param(
            [0, -11, -11, -11, 0, 0, -100, -100, 0],
            (15 / 2, 14 / 5, 28 / 75, 61 / 10, 89 / 10),
            id="widest-interpolated-band-has-fewer-samples",
        ),
        pytest.param(
            [0, -20, -20, 0, 0, -20, -20, 0, 0],
            (5 / 2, 2, 4 / 5, 3 / 2, 7 / 2),
            id="equal-widths-select-first-band",
        ),
    ],
)
def test_interpolated_band_selection(s11_db, expected):
    """Select by crossing distance, retaining the first exact-width tie."""
    actual = antenna_bandwidth(
        np.asarray(s11_db), np.arange(1.0, 10.0), threshold_db=-10.0
    )

    np.testing.assert_allclose(actual, expected, rtol=1e-14, atol=0.0)
