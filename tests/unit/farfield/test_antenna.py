"""Tests for antenna metric extraction.

Validates gain, efficiency, beamwidth, front-to-back ratio, impedance
bandwidth, and the summary plot using synthetic far-field data.
"""

import numpy as np
import pytest

from rfx.farfield import FarFieldResult, radiation_pattern
from rfx.antenna import (
    ETA_0,
    antenna_gain,
    antenna_gain_dB,
    antenna_efficiency,
    half_power_beamwidth,
    front_to_back_ratio,
    antenna_bandwidth,
    BandwidthResult,
    plot_antenna_summary,
    _radiation_intensity,
    _total_radiated_power,
)

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAS_MPL = True
except ImportError:
    HAS_MPL = False



def _make_isotropic_ff(n_theta=91, n_phi=181, n_freqs=1):
    """Create a FarFieldResult with uniform radiation (isotropic pattern).

    For an isotropic radiator, U = const everywhere, so G = 1 (0 dBi).
    We set E_theta = const, E_phi = 0 to keep things simple.

    The constant is chosen so that the integrated power gives the
    expected isotropic result: P_rad = 4*pi*U.
    """
    theta = np.linspace(0.01, np.pi - 0.01, n_theta)
    phi = np.linspace(0, 2 * np.pi - 2 * np.pi / n_phi, n_phi)
    freqs = np.array([3e9] * n_freqs, dtype=np.float64)

    E_theta = np.ones((n_freqs, n_theta, n_phi), dtype=np.complex128)
    E_phi = np.zeros((n_freqs, n_theta, n_phi), dtype=np.complex128)

    return FarFieldResult(
        E_theta=E_theta, E_phi=E_phi,
        theta=theta, phi=phi, freqs=freqs,
    )


def _make_dipole_ff(n_theta=181, n_phi=181, n_freqs=1):
    """Create a FarFieldResult with sin(theta) pattern (z-dipole).

    Short dipole: E_theta ~ sin(theta), E_phi = 0.
    Theoretical directivity = 1.5 (1.76 dBi).
    """
    theta = np.linspace(0, np.pi, n_theta)
    assert theta[0] == 0 and theta[-1] == np.pi, "The dipole integration must include both poles to cover the polar caps."
    phi = np.linspace(0, 2 * np.pi - 2 * np.pi / n_phi, n_phi)
    freqs = np.array([3e9] * n_freqs, dtype=np.float64)

    sin_th = np.sin(theta)
    E_theta = sin_th[None, :, None] * np.ones((n_freqs, n_theta, n_phi),
                                                dtype=np.complex128)
    E_phi = np.zeros((n_freqs, n_theta, n_phi), dtype=np.complex128)

    return FarFieldResult(
        E_theta=E_theta, E_phi=E_phi,
        theta=theta, phi=phi, freqs=freqs,
    )


def _make_directional_ff(n_theta=181, n_phi=181):
    """Create a FarFieldResult with a forward-directed beam (cos^4 pattern).

    Strong forward lobe (theta < 90 deg), weak backward radiation.
    """
    theta = np.linspace(0.01, np.pi - 0.01, n_theta)
    phi = np.linspace(0, 2 * np.pi - 2 * np.pi / n_phi, n_phi)
    freqs = np.array([3e9], dtype=np.float64)

    cos_th = np.cos(theta)
    BACKWARD_FIELD_AMPLITUDE = 0.01
    pattern = np.where(cos_th > 0, cos_th ** 4, BACKWARD_FIELD_AMPLITUDE)
    E_theta = pattern[None, :, None] * np.ones((1, n_theta, n_phi),
                                                 dtype=np.complex128)
    E_phi = np.zeros((1, n_theta, n_phi), dtype=np.complex128)

    return FarFieldResult(
        E_theta=E_theta, E_phi=E_phi,
        theta=theta, phi=phi, freqs=freqs,
    )



def test_gain_isotropic():
    """Isotropic pattern should give gain = 1 (0 dBi) everywhere.
    """
    ff = _make_isotropic_ff()
    G = antenna_gain(ff)

    G_mean = np.mean(G[0])
    assert abs(G_mean - 1.0) < 0.05, \
        f"Isotropic gain mean = {G_mean:.4f}, expected ~1.0"

    G_dB = antenna_gain_dB(ff)
    G_dB_mean = np.mean(G_dB[0])
    assert abs(G_dB_mean) < 0.3, \
        f"Isotropic gain = {G_dB_mean:.2f} dBi, expected ~0 dBi"
    print(f"\nIsotropic gain: {G_dB_mean:.3f} dBi (expected 0)")


def test_gain_dipole_peak():
    """Short dipole peak gain should be ~1.76 dBi.
    """
    ff = _make_dipole_ff()
    G = antenna_gain(ff)
    G_dB = 10.0 * np.log10(np.max(G[0]))

    assert 1.0 < G_dB < 2.5, \
        f"Dipole peak gain = {G_dB:.2f} dBi, expected ~1.76 dBi"
    print(f"\nDipole peak gain: {G_dB:.3f} dBi (expected 1.76)")


def test_gain_realized():
    """Realized gain should be less than IEEE gain when input_power > P_rad.
    IEEE gain uses P_ref = P_rad.
    """
    ff = _make_dipole_ff()
    G_ieee = antenna_gain(ff)
    P_rad = _total_radiated_power(ff)

    G_real = antenna_gain(ff, input_power=P_rad * 2.0)
    np.testing.assert_allclose(G_real, G_ieee / 2.0, rtol=1e-10)
    print("\nRealized gain = IEEE gain / 2 when P_in = 2*P_rad: OK")



def test_efficiency_bounds():
    """Radiation efficiency should be in (0, 1] for P_in >= P_rad."""
    ff = _make_dipole_ff()
    P_rad = _total_radiated_power(ff)

    eta_perfect = antenna_efficiency(ff, input_power=P_rad)
    np.testing.assert_allclose(eta_perfect[0], 1.0, rtol=1e-10)

    eta_half = antenna_efficiency(ff, input_power=P_rad * 2.0)
    np.testing.assert_allclose(eta_half[0], 0.5, rtol=1e-10)

    eta_general = antenna_efficiency(ff, input_power=P_rad * 1.5)
    assert 0 < eta_general[0] < 1, \
        f"Efficiency = {eta_general[0]:.4f}, expected in (0, 1)"
    print(f"\nEfficiency bounds: eta={eta_general[0]:.4f} for P_in=1.5*P_rad")



def test_beamwidth_dipole():
    """Dipole E-plane HPBW should be near 90 degrees (theoretical: 90 deg)."""
    ff = _make_dipole_ff(n_theta=361)
    hpbw = half_power_beamwidth(ff, plane="E")

    assert 70 < hpbw < 110, \
        f"Dipole E-plane HPBW = {hpbw:.1f} deg, expected ~90 deg"
    print(f"\nDipole E-plane HPBW: {hpbw:.1f} deg (expected ~90)")


def test_beamwidth_symmetric():
    """Symmetric pattern should give equal E- and H-plane beamwidths.

    An isotropic-like pattern uniform across phi should have
    the same beamwidth in both planes.
    """
    ff = _make_dipole_ff(n_theta=361, n_phi=181)
    hpbw_e = half_power_beamwidth(ff, plane="E")
    hpbw_h = half_power_beamwidth(ff, plane="H")

    assert abs(hpbw_e - hpbw_h) < 5.0, \
        f"E-plane HPBW={hpbw_e:.1f}, H-plane HPBW={hpbw_h:.1f}, diff > 5 deg"
    print(f"\nSymmetric HPBW: E={hpbw_e:.1f}, H={hpbw_h:.1f} deg")


THETA = np.linspace(0, np.pi, 721)


def _width(e_theta, e_phi=0.0, *, phi, plane="E"):
    """Beamwidth of a pattern given as functions of theta (rows) and phi (columns)."""
    t, p = THETA[:, None], np.asarray(phi)[None]
    fields = [np.broadcast_to(f(t, p) if callable(f) else f, (len(THETA), len(phi)))[None] + 0j
              for f in (e_theta, e_phi)]
    return half_power_beamwidth(FarFieldResult(*fields, THETA, np.asarray(phi), np.array([3e9])), plane=plane)


AROUND = np.arange(8) * np.pi / 4


@pytest.mark.parametrize("start", (0.0, -np.pi / 2))
def test_beamwidth_reads_the_named_plane_whatever_the_azimuth_origin(start):
    """A z dipole and an x dipole in quadrature: sin^2 + b^2 cos^2 in the E cut, sin^2 + b^2 in the H cut."""
    b = 0.7
    cuts = dict(e_theta=lambda t, p: -np.sin(t) + 1j * b * np.cos(t) * np.cos(p),
                e_phi=lambda t, p: -1j * b * np.sin(p), phi=start + AROUND)
    e, h = (2 * np.degrees(np.arccos(np.sqrt(x))) for x in ((0.5 - b**2) / (1 - b**2), (1 - b**2) / 2))
    assert _width(**cuts, plane="E") == pytest.approx(e, abs=0.01)
    assert _width(**cuts, plane="H") == pytest.approx(h, abs=0.01)


def test_beamwidth_is_the_main_lobe_and_nan_without_one():
    spacing = np.pi * 0.15 * 3e9 / 299792458.0
    pair = _width(lambda t, p: np.sin(t) * np.cos(spacing * np.cos(t)), phi=AROUND)
    assert pair == pytest.approx(18.836, abs=0.01)
    assert np.isnan(_width(1.0, phi=AROUND))


@pytest.mark.parametrize("axis", (1, -1))
def test_beamwidth_of_a_beam_along_z_spans_both_halves_of_the_cut(axis):
    beam = lambda t, p: np.maximum(axis * np.cos(t), 0.0)  # noqa: E731
    assert _width(beam, phi=AROUND) == pytest.approx(90.0, abs=0.01)
    assert _width(beam, phi=AROUND, plane="H") == pytest.approx(90.0, abs=0.01)
    assert np.isnan(_width(beam, phi=[0.0, np.pi / 2]))


def test_beamwidth_refuses_a_plane_that_was_not_sampled():
    with pytest.raises(ValueError, match="H-plane cut needs phi = 90 degrees"):
        _width(lambda t, p: np.sin(t), phi=[0.0], plane="H")


@pytest.mark.parametrize("theta", [
    np.linspace(0, np.pi, 91), np.linspace(0.01, np.pi - 0.01, 91), np.linspace(0, np.pi, 90, endpoint=False),
])
@pytest.mark.parametrize("axis", [1, -1])
def test_beamwidth_of_a_beam_along_z_does_not_need_a_sample_on_the_axis(theta, axis):
    """cos^2 in one half space is 90 degrees wide, also where 0 or 180 degrees is not a sample."""
    field = np.repeat(np.maximum(axis * np.cos(theta), 0)[None, :, None], 2, axis=2) + 0j
    ff = FarFieldResult(field, 0 * field, theta, np.array([0.0, np.pi]), np.array([3e9]))
    assert half_power_beamwidth(ff) == pytest.approx(90.0, abs=0.2)


def test_beamwidth_narrow():
    """Directional pattern should have narrow beamwidth.
    """
    ff = _make_directional_ff(n_theta=361)
    hpbw = half_power_beamwidth(ff, plane="E")

    assert 20 < hpbw < 80, \
        f"Directional HPBW = {hpbw:.1f} deg, expected 20-80 deg"
    print(f"\nDirectional E-plane HPBW: {hpbw:.1f} deg")



def test_front_to_back_directional():
    """Directional pattern should have positive F/B ratio.
    """
    ff = _make_directional_ff()
    fb = front_to_back_ratio(ff)

    assert fb > 10, \
        f"F/B = {fb:.1f} dB, expected > 10 dB for directional pattern"
    print(f"\nDirectional F/B ratio: {fb:.1f} dB")


def test_front_to_back_symmetric():
    """Dipole (symmetric in theta) should have F/B near 0 dB."""
    ff = _make_dipole_ff()
    fb = front_to_back_ratio(ff)

    assert abs(fb) < 3, \
        f"Dipole F/B = {fb:.1f} dB, expected ~0 dB"
    print(f"\nDipole F/B ratio: {fb:.1f} dB (expected ~0)")


@pytest.mark.parametrize("front, back, ratio", [
    (0.0, 0.0, np.nan), (1.0, 0.0, np.inf), (0.0, 1.0, -np.inf), (1.0, 1.0, 0.0), (1.0, 1e-3, 60.0)])
@pytest.mark.parametrize("strength, dtype", [(1.0, np.complex128), (1.0, np.complex64), (1e-22, np.complex64)])
def test_front_to_back_of_dark_hemispheres_and_weak_fields(front, back, ratio, strength, dtype):
    theta, phi = np.linspace(0, np.pi, 37), np.arange(36) * np.pi / 18
    level = strength * np.where(theta < np.pi / 2, front, back)
    e = (level[None, :, None] * np.ones((1, 37, 36))).astype(dtype)
    ff = FarFieldResult(E_theta=e, E_phi=np.zeros_like(e), theta=theta, phi=phi, freqs=np.array([3e9]))
    np.testing.assert_allclose(front_to_back_ratio(ff), ratio, atol=1e-5)


@pytest.mark.parametrize("strength", [1.0, 1e-19, 7e-22, 1e-22, 1e-25])
def test_short_dipole_reads_alike_at_every_strength(strength):
    theta, phi = np.linspace(0, np.pi, 181), np.arange(72) * np.pi / 36
    e = (strength * np.sin(theta)[None, :, None] * np.ones((1, 181, 72))).astype(np.complex64)
    ff = FarFieldResult(E_theta=e, E_phi=np.zeros_like(e), theta=theta, phi=phi, freqs=np.array([3e9]))
    power = strength ** 2 / (2 * ETA_0) * 8 * np.pi / 3
    np.testing.assert_allclose(antenna_gain(ff).max(), 1.5, rtol=2e-4)
    np.testing.assert_allclose(antenna_efficiency(ff, power), 1.0, rtol=2e-4)
    np.testing.assert_allclose(half_power_beamwidth(ff), 90.0, atol=0.05)
    np.testing.assert_allclose(radiation_pattern(ff)[0, 30, 0], 20 * np.log10(0.5), atol=1e-4)



def test_bandwidth_extraction():
    """Synthetic S11 with a known -10 dB bandwidth centered at 3 GHz."""
    freqs = np.linspace(1e9, 5e9, 1001)
    s11_db = -2.0 + (-18.0) * np.exp(-((freqs - 3e9) / (0.3e9)) ** 2)
    s11_mag = 10.0 ** (s11_db / 20.0)
    phase = np.linspace(0, 2 * np.pi, len(freqs))
    s11_complex = s11_mag * np.exp(1j * phase)

    bw = antenna_bandwidth(s11_complex, freqs, threshold_db=-10.0)
    assert isinstance(bw, BandwidthResult)

    assert abs(bw.center_freq - 3e9) < 0.2e9, \
        f"Center freq = {bw.center_freq/1e9:.2f} GHz, expected ~3.0 GHz"
    assert bw.bandwidth_hz > 0.3e9, \
        f"Bandwidth = {bw.bandwidth_hz/1e6:.0f} MHz, expected > 300 MHz"
    assert bw.bandwidth_hz < 1.5e9, \
        f"Bandwidth = {bw.bandwidth_hz/1e6:.0f} MHz, expected < 1500 MHz"
    assert 0 < bw.fractional_bandwidth < 1, \
        f"FBW = {bw.fractional_bandwidth:.3f}, expected in (0, 1)"

    print(f"\nBandwidth: fc={bw.center_freq/1e9:.2f} GHz, "
          f"BW={bw.bandwidth_hz/1e6:.0f} MHz, FBW={bw.fractional_bandwidth:.1%}")


def test_bandwidth_from_db_array():
    """antenna_bandwidth should accept S11 already in dB (real array)."""
    freqs = np.linspace(1e9, 5e9, 501)
    s11_db = -2.0 + (-18.0) * np.exp(-((freqs - 3e9) / (0.3e9)) ** 2)

    bw = antenna_bandwidth(s11_db, freqs, threshold_db=-10.0)
    assert bw.bandwidth_hz > 0
    assert abs(bw.center_freq - 3e9) < 0.2e9
    print(f"\nBandwidth from dB array: BW={bw.bandwidth_hz/1e6:.0f} MHz")


def test_bandwidth_no_match():
    """When S11 is always above threshold, bandwidth should be zero."""
    freqs = np.linspace(1e9, 5e9, 101)
    s11_db = np.full_like(freqs, -3.0)
    assert np.all(s11_db > -10.0), "The no-match S11 input must stay above the -10 dB threshold."

    bw = antenna_bandwidth(s11_db, freqs, threshold_db=-10.0)
    assert bw.bandwidth_hz == 0.0
    assert np.isnan(bw.center_freq)
    print("\nNo-match bandwidth: OK")



@pytest.mark.skipif(not HAS_MPL, reason="matplotlib not installed")
def test_summary_plot_basic():
    """plot_antenna_summary should return a Figure without errors."""
    ff = _make_dipole_ff(n_theta=37, n_phi=37)
    fig = plot_antenna_summary(ff)
    assert fig is not None
    assert hasattr(fig, "savefig")
    plt.close(fig)
    print("\nSummary plot (basic): OK")


@pytest.mark.skipif(not HAS_MPL, reason="matplotlib not installed")
def test_summary_plot_with_s11():
    """plot_antenna_summary with S11 data should create 3 panels."""
    ff = _make_dipole_ff(n_theta=37, n_phi=37)
    freqs = np.linspace(1e9, 5e9, 101)
    s11 = -5 - 15 * np.exp(-((freqs - 3e9) / 0.5e9) ** 2)

    fig = plot_antenna_summary(ff, s11=s11, freqs=freqs)
    assert fig is not None
    axes = fig.get_axes()
    assert len(axes) == 3, f"Expected 3 panels, got {len(axes)}"
    plt.close(fig)
    print("\nSummary plot (with S11): OK, 3 panels")



def test_radiation_intensity_positive():
    """Radiation intensity should be non-negative everywhere."""
    ff = _make_dipole_ff()
    U = _radiation_intensity(ff)
    assert np.all(U >= 0), "Radiation intensity must be non-negative"


def test_total_radiated_power_positive():
    """Total radiated power should be positive for a non-trivial pattern."""
    ff = _make_dipole_ff()
    P = _total_radiated_power(ff)
    assert P[0] > 0, f"P_rad = {P[0]}, expected > 0"


@pytest.mark.skipif(not HAS_MPL, reason="matplotlib not installed")
def test_polar_cuts_share_a_peak():
    ff = _make_dipole_ff(n_theta=37, n_phi=36)
    ff.E_theta[:, :, 9] *= 0.1
    fig = plot_antenna_summary(ff)
    try:
        for panel in fig.axes[:2]:
            e, h = panel.lines
            assert max(e.get_ydata()) - max(h.get_ydata()) == pytest.approx(20.0)
        assert any("dB" in label.get_text() for label in fig.axes[0].get_yticklabels())
    finally:
        plt.close(fig)
