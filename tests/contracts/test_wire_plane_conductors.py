"""Wire ports with reference planes, for a sheet or the strip itself at the lower end of the wire."""
import numpy as np
import pytest

import rfx
from rfx.boundaries.spec import BoundarySpec

STEP = 1e-3
BAND = np.array([3e9, 4e9, 5e9])


def channel(*, height=.006, planes=.010, band=BAND, steps=1800):
    sim = rfx.Simulation(freq_max=1.2 * band[-1], domain=(.066, .010, height), dx=STEP, snap="declared",
                         cpml_layers=8, boundary=BoundarySpec(x="cpml", y="pec", z="pec"))

    def port(x, way, low):
        sim.add_port((x, .005, low), "ez", extent=.003, direction=way, impedance=75., radius=6e-5,
                     waveform=rfx.GaussianPulse(f0=band[1], bandwidth=.85), reference_plane_cells=round(planes / STEP))

    def solve():
        result = sim.run(n_steps=steps, compute_s_params=True, s_param_freqs=band)
        return np.asarray(result.s_params)
    return sim, port, solve


def centred_strip(left_low, right_low, **options):
    """A strip in the middle of a symmetric channel, each wire below it (0) or above it (3 mm)."""
    sim, port, solve = channel(**options)
    sim.add(rfx.Box((.006, .003, .003), (.060, .007, .003)), material="pec")
    port(.007, "-x", left_low)
    port(.059, "+x", right_low)
    return solve()


def test_a_wire_above_the_strip_reads_as_one_below():
    below = centred_strip(0., 0.)
    np.testing.assert_allclose(centred_strip(.003, .003), below, atol=2e-3)
    turned = centred_strip(0., .003)
    sign = np.array([[1., -1.], [-1., 1.]])[..., None]
    assert np.min(np.abs(below[1, 0])) > .5
    np.testing.assert_allclose(turned, sign * below, atol=5e-3)


def test_planes_more_than_half_a_wavelength_apart_are_refused_where_the_line_is_measured():
    """From above too. A third conductor beside the strip leaves the line to the two planes; without it q is solved."""
    far = dict(planes=.022, band=np.array([8e9, 8.5e9, 9e9]))
    sim, port, solve = channel(**far)
    sim.add(rfx.Box((.006, .004, .003), (.060, .006, .003)), material="pec")
    sim.add(rfx.Box((.006, .008, .003), (.060, .009, .003)), material="pec")
    port(.007, "-x", .003)
    port(.059, "+x", .003)
    with pytest.warns(rfx.errors.AccuracyWarning, match="msl_section_multiconductor"):
        with pytest.raises(ValueError, match="phase-wrap"):
            solve()
    s = centred_strip(.003, .003, **far)
    np.testing.assert_allclose(np.abs(s[1, 0]), 1., atol=.02)


def test_a_line_over_a_sheet_is_reciprocal():
    """The strip steps from 3 to 4 cells above a sheet on the metal wall, which changes no field."""
    def stepped(sheet):
        sim, port, solve = channel(height=.008)
        if sheet:
            sim.add(rfx.Box((0., .001, 0.), (.066, .009, 0.)), material="pec")
        sim.add(rfx.Box((.006, .003, .003), (.033, .007, .003)), material="pec")
        sim.add(rfx.Box((.033, .003, .003), (.033, .007, .004)), material="pec")
        sim.add(rfx.Box((.033, .003, .004), (.060, .007, .004)), material="pec")
        port(.007, "-x", 0.)
        sim.add_port((.059, .005, 0.), "ez", extent=.004, direction="+x", impedance=75., radius=6e-5,
                     waveform=rfx.GaussianPulse(f0=4e9, bandwidth=.85), reference_plane_cells=10)
        return solve()

    s = stepped(True)
    np.testing.assert_allclose(np.abs(s[0, 1]), np.abs(s[1, 0]), rtol=.01)
    np.testing.assert_allclose(s, stepped(False), atol=2e-3)
