"""Tests for S-parameter de-embedding utilities.

Validates:
1. Zero-length de-embedding leaves S-params unchanged
2. Half-wave port extension produces known analytical phase shift
3. Symmetric two-port de-embedding preserves reciprocity
4. Thru-line de-embedding recovers the DUT from fixture + DUT + fixture
"""

import numpy as np
import pytest

from rfx.deembed import deembed_port_extension, deembed_thru


_C0 = 299_792_458.0



def _make_lossless_line_s(theta: float | np.ndarray) -> np.ndarray:
    """S-matrix of an ideal lossless transmission line with electrical length theta.

    For a matched line (Z_line == Z0):
        S11 = S22 = 0
        S12 = S21 = exp(-j*theta)

    Parameters
    ----------
    theta : float or (n_freqs,) array
        Electrical length in radians.

    Returns
    -------
    (2, 2, n_freqs) complex array
    """
    theta = np.atleast_1d(theta)
    n = len(theta)
    s = np.zeros((2, 2, n), dtype=np.complex128)
    s[0, 1, :] = np.exp(-1j * theta)
    s[1, 0, :] = np.exp(-1j * theta)
    return s


def _cascade_two_port(s_a: np.ndarray, s_b: np.ndarray) -> np.ndarray:
    """S of ``s_a`` followed by ``s_b``: the waves that run to and fro between them, summed."""
    between = 1 - s_a[1, 1] * s_b[0, 0]
    return np.array([
        [s_a[0, 0] + s_a[0, 1] * s_a[1, 0] * s_b[0, 0] / between, s_a[0, 1] * s_b[0, 1] / between],
        [s_a[1, 0] * s_b[1, 0] / between, s_b[1, 1] + s_b[0, 1] * s_b[1, 0] * s_a[1, 1] / between]])


class TestDeembedPortExtension:

    def test_zero_length_no_change(self):
        """De-embedding with zero port lengths must not alter S-params."""
        rng = np.random.default_rng(0)
        n_ports, n_freqs = 3, 20
        s = (rng.standard_normal((n_ports, n_ports, n_freqs))
             + 1j * rng.standard_normal((n_ports, n_ports, n_freqs)))
        freqs = np.linspace(1e9, 10e9, n_freqs)

        s_de = deembed_port_extension(s, freqs, [0.0, 0.0, 0.0])

        np.testing.assert_allclose(s_de, s, atol=1e-14)

    def test_half_wave_phase_shift(self):
        """De-embedding a half-wavelength line should flip S11 by 360 deg (no net change).

        For a single frequency f0 and a port extension of length L = lambda/2,
        the round-trip phase shift is 2*beta*L = 2*pi, so
        S11' = S11 * exp(j*2*pi) = S11.

        For a quarter-wave extension (round-trip = pi), S11' = -S11.
        """
        assert _C0 == deembed_port_extension.__globals__["_C0"], (
            'the wavelength setup must use the de-embedding wave speed'
        )
        f0 = 3e9
        lam = _C0 / f0
        freqs = np.array([f0])

        s = np.array([[[0.5 + 0.3j]]])

        L_half = lam / 2.0
        s_de_half = deembed_port_extension(s, freqs, [L_half])
        np.testing.assert_allclose(s_de_half, s, atol=1e-12,
                                   err_msg="Half-wave de-embed should be identity")

        L_quarter = lam / 4.0
        s_de_quarter = deembed_port_extension(s, freqs, [L_quarter])
        np.testing.assert_allclose(s_de_quarter, -s, atol=1e-12,
                                   err_msg="Quarter-wave de-embed should negate S11")

    def test_half_wave_with_eps_eff(self):
        """Effective permittivity scales the electrical length correctly.

        If eps_eff = 4, the wave velocity is halved, so a physical length
        of lambda_0/4 becomes an electrical half-wave.
        """
        f0 = 3e9
        lam0 = _C0 / f0
        freqs = np.array([f0])
        s = np.array([[[0.7 - 0.2j]]])

        L = lam0 / 4.0
        s_de = deembed_port_extension(s, freqs, [L], eps_eff=4.0)
        np.testing.assert_allclose(s_de, s, atol=1e-12)

    def test_symmetric_two_port(self):
        """De-embedding equal port lengths on a symmetric network preserves symmetry.

        A symmetric DUT (S11==S22, S12==S21) measured through identical feed
        lines should remain symmetric after de-embedding.
        """
        n_freqs = 30
        freqs = np.linspace(1e9, 6e9, n_freqs)

        rng = np.random.default_rng(42)
        s11 = 0.3 * np.exp(1j * rng.uniform(-np.pi, np.pi, n_freqs))
        s21 = 0.8 * np.exp(1j * rng.uniform(-np.pi, np.pi, n_freqs))

        s = np.zeros((2, 2, n_freqs), dtype=np.complex128)
        s[0, 0, :] = s11
        s[1, 1, :] = s11
        s[0, 1, :] = s21
        s[1, 0, :] = s21

        FEED_LINE_LENGTH_M = 0.01
        L = FEED_LINE_LENGTH_M
        s_de = deembed_port_extension(s, freqs, [L, L])

        np.testing.assert_allclose(s_de[0, 0], s_de[1, 1], atol=1e-14,
                                   err_msg="S11 != S22 after symmetric de-embed")
        np.testing.assert_allclose(s_de[0, 1], s_de[1, 0], atol=1e-14,
                                   err_msg="S12 != S21 after symmetric de-embed")

        np.testing.assert_allclose(np.abs(s_de), np.abs(s), atol=1e-14,
                                   err_msg="Magnitude changed by phase-only de-embed")

    def test_port_length_mismatch_raises(self):
        """Mismatched port count should raise ValueError."""
        s = np.zeros((2, 2, 5), dtype=np.complex128)
        freqs = np.linspace(1e9, 5e9, 5)

        with pytest.raises(ValueError, match="port_lengths has 3 entries"):
            deembed_port_extension(s, freqs, [0.01, 0.01, 0.01])

    def test_roundtrip_embed_deembed(self):
        """Embedding then de-embedding should recover the original S-params.

        Simulate measuring a DUT through matched feed lines:
        S_meas_ij = S_dut_ij * exp(-j*beta*(L_i + L_j))
        Then de-embedding should recover S_dut.
        """
        n_freqs = 50
        freqs = np.linspace(1e9, 10e9, n_freqs)
        beta = 2.0 * np.pi * freqs / _C0

        rng = np.random.default_rng(99)
        s_dut = 0.5 * (rng.standard_normal((2, 2, n_freqs))
                        + 1j * rng.standard_normal((2, 2, n_freqs)))

        L = np.array([0.015, 0.020])
        s_meas = np.empty_like(s_dut)
        for i in range(2):
            for j in range(2):
                s_meas[i, j, :] = s_dut[i, j, :] * np.exp(-1j * beta * (L[i] + L[j]))

        s_recovered = deembed_port_extension(s_meas, freqs, L)

        np.testing.assert_allclose(s_recovered, s_dut, atol=1e-12,
                                   err_msg="Round-trip embed/de-embed failed")



class TestDeembedThru:

    def test_thru_deembed_identity(self):
        """If the DUT is a thru and the fixture is a thru, result should be thru."""
        n_freqs = 20
        np.linspace(1e9, 10e9, n_freqs)

        s_thru = np.zeros((2, 2, n_freqs), dtype=np.complex128)
        s_thru[0, 1, :] = 1.0
        s_thru[1, 0, :] = 1.0

        s_meas = s_thru.copy()

        s_dut = deembed_thru(s_meas, s_thru)

        np.testing.assert_allclose(np.abs(s_dut[0, 1]), 1.0, atol=1e-10,
                                   err_msg="Thru de-embed of thru should give |S21|=1")
        np.testing.assert_allclose(np.abs(s_dut[0, 0]), 0.0, atol=1e-10,
                                   err_msg="Thru de-embed of thru should give |S11|=0")

    def test_thru_deembed_recovers_dut(self):
        """Cascade fixture + DUT + fixture, then de-embed with fixture thru.

        The thru standard is fixture cascaded with fixture.
        De-embedding the measurement should recover the DUT.
        """
        n_freqs = 30
        freqs = np.linspace(1e9, 6e9, n_freqs)
        FIXTURE_LENGTH_M = 0.01
        theta_fix = 2.0 * np.pi * freqs * FIXTURE_LENGTH_M / _C0

        s_fixture = _make_lossless_line_s(theta_fix)

        DUT_TRANSMISSION_MAGNITUDE = 0.7
        atten = DUT_TRANSMISSION_MAGNITUDE
        s_dut_true = np.zeros((2, 2, n_freqs), dtype=np.complex128)
        s_dut_true[0, 1, :] = atten
        s_dut_true[1, 0, :] = atten
        s_dut_true[0, 0, :] = 0.1
        s_dut_true[1, 1, :] = 0.1

        s_meas = _cascade_two_port(
            _cascade_two_port(s_fixture, s_dut_true),
            s_fixture,
        )

        s_thru = _cascade_two_port(s_fixture, s_fixture)

        s_dut_recovered = deembed_thru(s_meas, s_thru)

        np.testing.assert_allclose(s_dut_recovered, s_dut_true, atol=1e-10,
                                   err_msg="Thru de-embed did not recover DUT")

    def test_thru_deembed_input_validation(self):
        """Non-2-port inputs should raise ValueError."""
        s3 = np.zeros((3, 3, 5), dtype=np.complex128)
        s2 = np.zeros((2, 2, 5), dtype=np.complex128)

        with pytest.raises(ValueError, match="s_measured must be a 2-port"):
            deembed_thru(s3, s2)

        with pytest.raises(ValueError, match="s_thru must be a 2-port"):
            deembed_thru(s2, s3)

    def test_thru_deembed_freq_mismatch(self):
        """Mismatched frequency counts should raise ValueError."""
        s_a = np.zeros((2, 2, 10), dtype=np.complex128)
        s_b = np.zeros((2, 2, 5), dtype=np.complex128)

        with pytest.raises(ValueError, match="Frequency count mismatch"):
            deembed_thru(s_a, s_b)



class TestDeembedSeriesImpedance:
    """Series-element (feed-post) removal — the thru-deembed lane.

    The embed side below is written with INDEPENDENT ABCD arithmetic
    (not the module's own T helpers) so the round-trip is not a
    tautology.
    """

    @staticmethod
    def _abcd_line(zc, beta_l):
        return np.array([
            [np.cos(beta_l), 1j * zc * np.sin(beta_l)],
            [1j * np.sin(beta_l) / zc, np.cos(beta_l)],
        ], dtype=np.complex128)

    @staticmethod
    def _abcd_series(z):
        return np.array([[1.0, z], [0.0, 1.0]], dtype=np.complex128)

    @staticmethod
    def _abcd_to_s(m, z0):
        a, b, c, d = m[0, 0], m[0, 1], m[1, 0], m[1, 1]
        delta = a + b / z0 + c * z0 + d
        return np.array([
            [(a + b / z0 - c * z0 - d) / delta,
             2.0 * (a * d - b * c) / delta],
            [2.0 / delta,
             (-a + b / z0 - c * z0 + d) / delta],
        ], dtype=np.complex128)

    def _embedded_fixture(self, freqs, l1, l2, zc=48.0, z0=50.0,
                          length_m=0.016, beta_factor=1.055):
        """post(L1) . line(zc, beta*l) . post(L2), via ABCD; returns
        (s_meas, s_line) each of shape (2, 2, n_freqs)."""
        n = len(freqs)
        s_meas = np.empty((2, 2, n), dtype=np.complex128)
        s_line = np.empty((2, 2, n), dtype=np.complex128)
        for fi, f in enumerate(freqs):
            omega = 2.0 * np.pi * f
            beta_l = beta_factor * omega / 299792458.0 * length_m
            m_line = self._abcd_line(zc, beta_l)
            s_line[:, :, fi] = self._abcd_to_s(m_line, z0)
            m_tot = (self._abcd_series(1j * omega * l1)
                     @ m_line
                     @ self._abcd_series(1j * omega * l2))
            s_meas[:, :, fi] = self._abcd_to_s(m_tot, z0)
        return s_meas, s_line

    def test_roundtrip_recovers_bare_line_symmetric_posts(self):
        from rfx.deembed import deembed_series_inductance
        freqs = np.linspace(3e9, 7e9, 9)
        L = 0.35e-9
        s_meas, s_line = self._embedded_fixture(freqs, L, L)
        s_dut = deembed_series_inductance(s_meas, freqs, [L, L], z0=50.0)
        np.testing.assert_allclose(s_dut, s_line, atol=1e-12)

    def test_roundtrip_asymmetric_series_impedances(self):
        from rfx.deembed import deembed_series_impedance
        freqs = np.linspace(1e9, 9e9, 7)
        l1, l2 = 0.22e-9, 0.41e-9
        s_meas, s_line = self._embedded_fixture(freqs, l1, l2)
        omega = 2.0 * np.pi * freqs
        series_z = np.stack([1j * omega * l1, 1j * omega * l2])
        s_dut = deembed_series_impedance(s_meas, freqs, series_z, z0=50.0)
        np.testing.assert_allclose(s_dut, s_line, atol=1e-12)

    def test_zero_inductance_is_identity(self):
        from rfx.deembed import deembed_series_inductance
        freqs = np.linspace(3e9, 7e9, 5)
        s_meas, _ = self._embedded_fixture(freqs, 0.3e-9, 0.3e-9)
        s_same = deembed_series_inductance(s_meas, freqs, [0.0, 0.0])
        np.testing.assert_allclose(s_same, s_meas, atol=1e-13)

    def test_preserves_reciprocity_exactly_for_equal_posts(self):
        from rfx.deembed import deembed_series_inductance
        freqs = np.linspace(3e9, 7e9, 9)
        L = 0.35e-9
        s_meas, _ = self._embedded_fixture(freqs, L, L)
        s_meas[0, 1, :] *= (1.0 + 1e-4)
        s_dut = deembed_series_inductance(s_meas, freqs, [L, L])
        ratio_meas = s_meas[1, 0] / s_meas[0, 1]
        ratio_dut = s_dut[1, 0] / s_dut[0, 1]
        np.testing.assert_allclose(ratio_dut, ratio_meas, atol=1e-12)

    def test_input_validation(self):
        from rfx.deembed import (deembed_series_impedance,
                                 deembed_series_inductance)
        freqs = np.linspace(3e9, 7e9, 5)
        s = np.zeros((2, 2, 5), dtype=np.complex128)
        s[1, 0] = s[0, 1] = 1.0
        with pytest.raises(ValueError):
            deembed_series_impedance(np.zeros((3, 3, 5), dtype=complex),
                                     freqs, np.zeros((2, 5)))
        with pytest.raises(ValueError):
            deembed_series_impedance(s, freqs[:4], np.zeros((2, 5)))
        with pytest.raises(ValueError):
            deembed_series_impedance(s, freqs, np.zeros((2, 4)))
        with pytest.raises(ValueError):
            deembed_series_inductance(s, freqs, [0.1e-9])


class TestDeembedLineSegment:
    """Two-segment feed-post removal — the thru-deembed attempt-3 lane.

    The embed side is written with INDEPENDENT ABCD arithmetic (not the
    module's own T helpers) so the round-trip is not a tautology.
    """

    C0 = 299792458.0

    @staticmethod
    def _abcd_line(zc, theta):
        return np.array([
            [np.cos(theta), 1j * zc * np.sin(theta)],
            [1j * np.sin(theta) / zc, np.cos(theta)],
        ], dtype=np.complex128)

    @staticmethod
    def _abcd_to_s(m, z0):
        a, b, c, d = m[0, 0], m[0, 1], m[1, 0], m[1, 1]
        delta = a + b / z0 + c * z0 + d
        return np.array([
            [(a + b / z0 - c * z0 - d) / delta,
             2.0 * (a * d - b * c) / delta],
            [2.0 / delta,
             (-a + b / z0 - c * z0 + d) / delta],
        ], dtype=np.complex128)

    def _embedded_fixture(self, freqs, seg1, seg2, zc=48.0, z0=50.0,
                          length_m=0.016, beta_factor=1.055):
        """seg(zc1, tau1) . line . seg(zc2, tau2), via ABCD."""
        n = len(freqs)
        s_meas = np.empty((2, 2, n), dtype=np.complex128)
        s_line = np.empty((2, 2, n), dtype=np.complex128)
        for fi, f in enumerate(freqs):
            omega = 2.0 * np.pi * f
            beta_l = beta_factor * omega / self.C0 * length_m
            m_line = self._abcd_line(zc, beta_l)
            s_line[:, :, fi] = self._abcd_to_s(m_line, z0)
            m_tot = (self._abcd_line(seg1[0], omega * seg1[1])
                     @ m_line
                     @ self._abcd_line(seg2[0], omega * seg2[1]))
            s_meas[:, :, fi] = self._abcd_to_s(m_tot, z0)
        return s_meas, s_line

    def test_roundtrip_recovers_bare_line_symmetric_segments(self):
        from rfx.deembed import deembed_line_segment
        freqs = np.linspace(3e9, 7e9, 9)
        seg = (95.0, 4.0e-12)
        s_meas, s_line = self._embedded_fixture(freqs, seg, seg)
        s_dut = deembed_line_segment(s_meas, freqs, [seg, seg], z0=50.0)
        np.testing.assert_allclose(s_dut, s_line, atol=1e-12)

    def test_roundtrip_asymmetric_segments(self):
        from rfx.deembed import deembed_line_segment
        freqs = np.linspace(1e9, 9e9, 7)
        seg1, seg2 = (70.0, 3.0e-12), (120.0, 5.5e-12)
        s_meas, s_line = self._embedded_fixture(freqs, seg1, seg2)
        s_dut = deembed_line_segment(s_meas, freqs, [seg1, seg2], z0=50.0)
        np.testing.assert_allclose(s_dut, s_line, atol=1e-12)

    def test_zero_length_is_identity(self):
        from rfx.deembed import deembed_line_segment
        freqs = np.linspace(3e9, 7e9, 5)
        rng = np.random.default_rng(11)
        s = rng.standard_normal((2, 2, 5)) + 1j * rng.standard_normal(
            (2, 2, 5))
        s[1, 0] += 1.0
        assert np.all(s[1, 0] != 0), (
            'the zero-length fixture must keep S21 invertible'
        )
        s_dut = deembed_line_segment(s, freqs, [(80.0, 0.0), (80.0, 0.0)])
        np.testing.assert_allclose(s_dut, s, atol=1e-12)

    def test_reduces_to_series_inductance_in_short_limit(self):
        """tau -> 0 with zc*tau = L fixed reduces to the series-L removal
        (the attempt-1 instrument) to O((omega*tau)^2)."""
        from rfx.deembed import deembed_line_segment, deembed_series_inductance
        freqs = np.linspace(3e9, 7e9, 9)
        L = 0.35e-9
        ELECTRICALLY_NEGLIGIBLE_DELAY_S = 1.0e-15
        tau = ELECTRICALLY_NEGLIGIBLE_DELAY_S
        seg = (L / tau, tau)
        s_meas, _ = self._embedded_fixture(freqs, seg, seg)
        d_seg = deembed_line_segment(s_meas, freqs, [seg, seg])
        d_ind = deembed_series_inductance(s_meas, freqs, [L, L])
        np.testing.assert_allclose(d_seg, d_ind, atol=1e-6)

    def test_input_validation(self):
        from rfx.deembed import deembed_line_segment
        freqs = np.linspace(3e9, 7e9, 5)
        s = np.zeros((2, 2, 5), dtype=np.complex128)
        s[1, 0] = s[0, 1] = 1.0
        with pytest.raises(ValueError):
            deembed_line_segment(np.zeros((3, 3, 5), dtype=complex),
                                 freqs, [(95.0, 4e-12)] * 2)
        with pytest.raises(ValueError):
            deembed_line_segment(s, freqs[:4], [(95.0, 4e-12)] * 2)
        with pytest.raises(ValueError):
            deembed_line_segment(s, freqs, [(95.0, 4e-12)])
        with pytest.raises(ValueError):
            deembed_line_segment(s, freqs, [(-95.0, 4e-12),
                                            (95.0, 4e-12)])


@pytest.mark.parametrize("device", ["series", "line"])
@pytest.mark.parametrize("right", ["mirrored", "other"])
def test_thru_with_one_launch_removes_unequal_halves(device, right):
    """A launch that reads differently from its two ends, against S of the device from its own ABCD matrix."""
    ten = np.array([2., 6., 10., 14.]) / 10

    def line(z, degrees):
        p = np.deg2rad(degrees) * ten
        return np.moveaxis(np.array([[np.cos(p), 1j * z * np.sin(p)], [1j * np.sin(p) / z, np.cos(p)]], complex), 2, 0)

    def scatter(m, z=50.):
        a, b, c, d = m[:, 0, 0], m[:, 0, 1] / z, m[:, 1, 0] * z, m[:, 1, 1]
        n = a + b + c + d
        return np.array([[(a + b - c - d) / n, 2 / n], [2 / n, (b + d - a - c) / n]])

    launch = line(35, 20) @ line(80, 25)
    end = line(80, 25) @ line(35, 20) if right == "mirrored" else line(60, 40) @ line(30, 10)
    dut = np.tile(np.array([[1, 100.], [0, 1]], complex), (4, 1, 1)) if device == "series" else line(50, 90)
    whole, thru = scatter(launch @ dut @ end), scatter(launch @ end)
    np.testing.assert_allclose(deembed_thru(whole, thru, scatter(launch)), scatter(dut), atol=1e-12)
    assert np.abs(deembed_thru(whole, thru) - scatter(dut)).max() > .1
    with pytest.raises(ValueError, match="s_launch"):
        deembed_thru(whole, thru, scatter(launch)[..., :2])


HALVES = np.array([[.5, .5], [.5, .5]], complex)[:, :, None]


def two_port(s11, s12, s21, s22):
    return np.array([[s11, s12], [s21, s22]], complex)[:, :, None]


@pytest.mark.parametrize("known", [True, False])
def test_a_launch_that_lets_little_through_costs_no_more_digits_than_it_must(known):
    launch = two_port(.5, 1e-4, 1e-4, .5)
    whole = _cascade_two_port(_cascade_two_port(launch, HALVES), launch)
    thru = _cascade_two_port(launch, launch)
    np.testing.assert_allclose(deembed_thru(whole, thru, launch if known else None), HALVES, atol=1e-7)


@pytest.mark.parametrize("phase, known", [(80, False), (-80, False), (100, True), (180, True)])
def test_a_launch_that_turns_the_two_directions_differently(phase, known):
    launch = two_port(.1, np.exp(1j * np.deg2rad(phase)) * .9, .9, .1j)
    whole = _cascade_two_port(_cascade_two_port(launch, HALVES), launch)
    thru = _cascade_two_port(launch, launch)
    np.testing.assert_allclose(deembed_thru(whole, thru, launch if known else None), HALVES, atol=1e-12)


def test_a_thru_that_is_a_half_wave_needs_its_launch():
    launch = two_port(0, -1j, -1j, 0)
    whole, thru = -HALVES * np.array([[1, 1], [1, 1]])[:, :, None], two_port(0, -1, -1, 0)
    np.testing.assert_allclose(deembed_thru(whole, thru, launch), HALVES, atol=1e-15)
    with pytest.raises(ValueError, match=r"half wave.*s_launch.*\[0\]"):
        deembed_thru(whole, thru)


@pytest.mark.parametrize("blocked", [two_port(0, 0, 1, 0), two_port(.3, 0, 0, .3)])
def test_a_launch_that_blocks_one_direction_is_refused(blocked):
    through = two_port(0, 1, 1, 0)
    thru = np.concatenate((through, _cascade_two_port(blocked, through)), 2)
    for launches in ((np.concatenate((through, blocked), 2),), (np.concatenate((through, through), 2),), ()):
        with pytest.raises(ValueError, match=r"nothing through.*\[1\]"):
            deembed_thru(thru, thru, *launches)
