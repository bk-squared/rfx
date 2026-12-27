"""A lossy screen between two air samples must remain visible in flux S."""

import numpy as np
import pytest

from rfx import Box, Simulation


def _backed_screen(graded, **offsets):
    mesh = {}
    if graded:
        widths = np.full(40, .003)
        widths[18:20] = [.0029, .0031]
        mesh["dx_profile"] = widths
    guide = Simulation(
        freq_max=6e9, domain=(.120, .042, .021), dx=.003,
        boundary=dict(x="cpml", y="pec", z="pec"), cpml_layers=12, **mesh,
    )
    guide.add_material("screen", eps_r=1., sigma=.35)
    guide.add(Box((.027, 0., 0.), (.033, .042, .021)), material="screen")
    guide.add(Box((.048, 0., 0.), (.063, .042, .021)), material="pec")
    for x, direction in ((.012, "+x"), (.108, "-x")):
        guide.add_waveguide_port(
            x, direction=direction, name=direction, calibration_preset="measured",
            f0=5.5e9, bandwidth=.45, freqs=np.array([5., 5.5, 6.]) * 1e9, **offsets,
        )
    result = guide.compute_waveguide_s_matrix(n_steps=2000, normalize="flux")
    expected = [.021, .099]
    if graded:
        dtype = guide._build_nonuniform_grid().dx_arr.dtype
        expected = np.cumsum(widths, dtype=dtype)[[6, 32]]
    np.testing.assert_allclose(result.reference_planes, expected, rtol=0, atol=1e-8)
    return result


@pytest.mark.parametrize("graded", [False, True])
def test_moving_the_probe_across_a_screen_preserves_complex_s_and_absorption(graded):
    separate = _backed_screen(graded)
    coincident = _backed_screen(graded, probe_offset=3)
    np.testing.assert_array_equal(separate.reference_planes, coincident.reference_planes)
    for result in (separate, coincident):
        s = np.asarray(result.s_params)
        absorption = 1 - np.sum(np.abs(s) ** 2, axis=0)
        assert np.all((absorption[0] > .8) & (absorption[0] <= 1.))
        np.testing.assert_allclose(absorption[1], 0., atol=.01)
        np.testing.assert_allclose(s[[0, 1], [1, 0]], 0., atol=1e-5)
    np.testing.assert_allclose(separate.s_params, coincident.s_params, rtol=0, atol=1e-4)
