"""Per-unit patterns from independent whole-gap and coupled plane excitations."""
from types import SimpleNamespace

import numpy as np
import pytest

from rfx.grid import Grid
from rfx.measurement.drive_fields import (
    drive_field, normalized_far_fields, reference_plane_fields,
)
from rfx.measurement.farfield import NTFFBox, NTFFData, compute_far_field


def _surface():
    grid = Grid(3e9, (.009, .011, .008), dx=.001, cpml_layers=2)
    box = NTFFBox.from_grid(grid, i_lo=3, i_hi=5, j_lo=4, j_hi=6,
                            k_lo=3, k_hi=5, freqs=np.array([2e9, 1e9]))
    data = NTFFData(*(np.zeros((2, 2, 2, 4), complex) for _ in range(6)))
    data.x_lo[:, 0, 0, :2] = [1j, 1]
    return grid, box, data


def _drive(grid, box, data, column=0):
    source = np.zeros(71)
    source[0] = -4 / grid.dt
    pair = SimpleNamespace(impedance=4., excite=True, source=source), (np.zeros(2, complex),) * 5
    return drive_field(port_id=f"port:{column}:mode:0", column=column, ntff_data=data,
                       ntff_box=box, dt=grid.dt, n_steps=71, freqs=np.array([1e9, 2e9]),
                       pair=pair, wire=True)


def test_the_incident_wave_is_the_drive_s_own():
    """One pulse of -4 V dt behind 4 ohm: a = W / (2 sqrt(R cos(pi f dt))), W stamped half a step in."""
    grid, box, data = _surface()
    field = _drive(grid, box, data)
    angle = np.pi * np.array([1e9, 2e9]) * grid.dt
    wave = np.exp(-1j * angle) / np.sqrt(np.cos(angle))
    np.testing.assert_allclose(field.incident_wave, wave, rtol=1e-6)
    field = field._replace(incident_wave=np.array([2, 1 + 1j]))
    assert field.ntff_to_s == (1, 0)
    angles = ([.6, 1.1], [.3])
    raw = compute_far_field(data, box, grid, *angles)
    pattern, = normalized_far_fields((field,), grid, *angles)
    for measured, expected in zip(pattern[:2], raw[:2], strict=True):
        assert np.max(np.abs(expected)) > 0
        np.testing.assert_allclose(measured[0], expected[0] / (1 + 1j))
        np.testing.assert_allclose(measured[1], expected[1] / 2)
    with pytest.raises(ValueError, match="nonzero incident"):
        normalized_far_fields((field._replace(incident_wave=np.array([1, 0])),), grid, *angles)


def test_plane_fields_solve_for_both_complex_components():
    grid, box, base = _surface()
    angles = ([.4, .9], [.2, 1.3])
    unit = compute_far_field(base, box, grid, *angles)
    a = np.array([[[1, .5j], [0, 1]], [[0, 1], [1j, 0]]])
    strengths = ([3j, 2], [2, 3 + 1j])
    fields = []
    for column, scale in enumerate(strengths):
        data = base._replace(x_lo=base.x_lo * np.asarray(scale)[:, None, None, None])
        fields.append(_drive(grid, box, data, column))
    fields = reference_plane_fields(fields, a, (0, 1))
    patterns = normalized_far_fields(fields, grid, *angles)
    for pattern, amplitude in zip(patterns, (2, 3), strict=True):
        for measured, expected in zip(pattern[:2], unit[:2], strict=True):
            assert np.max(np.abs(expected)) > 0
            np.testing.assert_allclose(measured, amplitude * expected)
    singular = reference_plane_fields(fields, np.ones_like(a), (0, 1))
    with pytest.raises(ValueError, match="full-rank"):
        normalized_far_fields(singular, grid, *angles)


@pytest.mark.parametrize("freqs", [[1e9, 2.01e9], [1e9, 1e9]])
def test_unmatched_or_duplicate_bins_keep_raw_faces(freqs):
    grid, box, data = _surface()
    field = _drive(grid, box._replace(freqs=np.array(freqs)), data)
    assert None in field.ntff_to_s
    with pytest.raises(ValueError, match="unique realized S bin"):
        normalized_far_fields((field,), grid, [.3], [.5])
    np.testing.assert_array_equal(field.ntff_data.x_lo[:, 0, 0, 0], [1j, 1j])
