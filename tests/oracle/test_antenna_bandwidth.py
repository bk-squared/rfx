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


@pytest.mark.parametrize("points", [8, 15, 57])
def test_a_falling_sweep_returns_the_same_band(points):
    """Bands 2.5 to 3.5 and 4.5 to 7.5 GHz: the wide one, with ordered edges, from either end."""
    freqs = np.linspace(1e9, 8e9, points)
    s11_db = np.interp(freqs / 1e9, np.arange(1.0, 9.0), [0, 0, -20, 0, -20, -20, -20, 0])
    expected = (6e9, 3e9, 0.5, 4.5e9, 7.5e9)
    for order in (slice(None), slice(None, None, -1)):
        np.testing.assert_allclose(antenna_bandwidth(s11_db[order], freqs[order]), expected, rtol=1e-13)


def test_equal_bands_of_a_falling_sweep_select_the_first_in_input_order():
    freqs = np.arange(9.0, 0.0, -1.0)
    actual = antenna_bandwidth(np.array([0, -20, -20, 0, 0, -20, -20, 0, 0]), freqs)
    np.testing.assert_allclose((actual.freq_lo, actual.freq_hi), (6.5, 8.5), rtol=1e-14)


def test_a_sweep_that_turns_back_is_refused():
    with pytest.raises(ValueError, match="only rise or only fall"):
        antenna_bandwidth(np.array([0, -20, -20, 0]), np.array([1.0, 3.0, 2.0, 4.0]))
