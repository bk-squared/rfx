"""S-parameter de-embedding utilities.

Provides post-processing routines to shift reference planes and remove
unwanted fixture or feed-line effects from measured or simulated S-parameters.

Three methods are implemented:

1. **Port extension de-embedding** — removes the phase delay introduced by
   known lengths of transmission line at each port.  This is the simplest
   and most common de-embedding approach for simulation post-processing.

2. **Thru-line de-embedding** — uses a measured thru standard to remove
   symmetric fixture effects from a DUT measurement (TRL-lite / thru-only
   calibration).

3. **Series-element de-embedding** — removes a known lumped series
   impedance (e.g. a feed-post inductance) at each port of a 2-port
   network via the exact wave-cascade inverse.
"""

from __future__ import annotations

import numpy as np

from rfx.measurement.phasors import exp_j

_C0 = 299_792_458.0
_HALF_WAVE = 1e-6


def deembed_port_extension(
    s_matrix: np.ndarray,
    freqs: np.ndarray,
    port_lengths: list[float] | np.ndarray,
    z0: float = 50.0,
    eps_eff: float | np.ndarray = 1.0,
) -> np.ndarray:
    """Remove port extension (transmission line) effects from S-parameters.

    Shifts the reference plane inward by removing the phase delay of the
    feed lines at each port.  Assumes lossless, matched feed lines (same
    impedance as the port reference impedance) so only a phase correction
    is needed.

    Parameters
    ----------
    s_matrix : ndarray, shape (n_ports, n_ports, n_freqs)
        Complex S-parameter matrix.
    freqs : ndarray, shape (n_freqs,)
        Frequency points in Hz.
    port_lengths : list of float or ndarray, shape (n_ports,)
        Physical length to de-embed from each port, in metres.
    z0 : float
        Port reference impedance (ohm).  Not used in the phase-only
        correction but kept for API consistency and future lossy extension.
    eps_eff : float or ndarray
        Effective relative permittivity of the feed line.  A scalar
        applies uniformly; an array of shape ``(n_freqs,)`` supports
        dispersive media.

    Returns
    -------
    ndarray, shape (n_ports, n_ports, n_freqs)
        De-embedded S-parameter matrix.
    """
    s_matrix = np.asarray(s_matrix, dtype=np.complex128)
    freqs = np.asarray(freqs, dtype=np.float64)
    port_lengths = np.asarray(port_lengths, dtype=np.float64)
    eps_eff = np.asarray(eps_eff, dtype=np.float64)

    n_ports = s_matrix.shape[0]
    s_matrix.shape[2]

    if port_lengths.shape[0] != n_ports:
        raise ValueError(
            f"port_lengths has {port_lengths.shape[0]} entries but "
            f"s_matrix has {n_ports} ports"
        )

    beta = 2.0 * np.pi * freqs * np.sqrt(eps_eff) / _C0

    port_phase = exp_j(np.outer(port_lengths, beta))

    s_deembedded = np.empty_like(s_matrix)
    for i in range(n_ports):
        for j in range(n_ports):
            s_deembedded[i, j, :] = (
                s_matrix[i, j, :] * port_phase[i, :] * port_phase[j, :]
            )

    return s_deembedded


def deembed_thru(
    s_measured: np.ndarray,
    s_thru: np.ndarray,
    s_launch: np.ndarray | None = None,
) -> np.ndarray:
    """De-embed a DUT using a thru-line measurement (TRL-lite).

    The thru standard is both fixture halves in cascade. Alone it fixes one
    launch only when the right half repeats the left one, or mirrors a launch
    that reads the same from both ends (S11 = S22): the fixture half is then
    the matrix root of the thru. A mirrored launch that reads differently
    from its two ends, or two different launches, need ``s_launch``, the
    left launch by itself. The right half follows from it and the thru.

    This is a simplified single-thru calibration; for full TRL accuracy,
    reflect and line standards would also be needed.

    The equal half is the one whose S12 and S21 differ in phase by less than
    90 degrees. A launch beyond that, as a ferrite phase shifter can be, needs
    ``s_launch``.

    The launches are taken off in S, port 1 first. No transfer matrix is
    formed: its entries grow with 1/S21, and a lossy launch would cost digits.

    Parameters
    ----------
    s_measured : ndarray, shape (2, 2, n_freqs)
        Measured S-parameters of the DUT including fixture.
    s_thru : ndarray, shape (2, 2, n_freqs)
        Measured S-parameters of the thru standard (fixture back-to-back).
    s_launch : ndarray, shape (2, 2, n_freqs), optional
        S-parameters of the left launch alone, port 2 towards the DUT, with
        the same reference impedance as the other two.

    Returns
    -------
    ndarray, shape (2, 2, n_freqs)
        De-embedded S-parameters of the DUT.

    Raises
    ------
    ValueError
        If inputs are not 2-port matrices or have mismatched frequency counts,
        if a launch lets nothing through in one direction, or if the thru alone
        is a half wave without reflection, which launches of any reflection
        can form. The message names the frequency indices.
    """
    s_measured = np.asarray(s_measured, dtype=np.complex128)
    s_thru = np.asarray(s_thru, dtype=np.complex128)

    if s_measured.shape[:2] != (2, 2):
        raise ValueError("s_measured must be a 2-port S-matrix (2, 2, n_freqs)")
    if s_thru.shape[:2] != (2, 2):
        raise ValueError("s_thru must be a 2-port S-matrix (2, 2, n_freqs)")
    if s_measured.shape[2] != s_thru.shape[2]:
        raise ValueError(
            f"Frequency count mismatch: s_measured has {s_measured.shape[2]}, "
            f"s_thru has {s_thru.shape[2]}"
        )

    if s_launch is None:
        left = right = _equal_half(s_thru)
    else:
        left = np.asarray(s_launch, dtype=np.complex128)
        if left.shape != s_thru.shape:
            raise ValueError(f"s_launch must have the shape of s_thru, {s_thru.shape}, not {left.shape}")
        _refuse(_blocks(left), "the left launch lets nothing through in one direction")
        right = _behind(left, s_thru)
    return _between(s_measured, left, right)


def _between(whole: np.ndarray, left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """S of the device in ``whole`` = left launch, device, right launch, each with port 2 to the next."""
    for side, launch in (("left", left), ("right", right)):
        _refuse(_blocks(launch), f"the {side} launch lets nothing through in one direction")
    return _turned(_behind(_turned(right), _turned(_behind(left, whole))))


def _turned(s: np.ndarray) -> np.ndarray:
    return s[::-1, ::-1]


def _behind(launch: np.ndarray, whole: np.ndarray) -> np.ndarray:
    """S of the 2-port behind ``launch``, where ``whole`` is the two in cascade."""
    step = whole[0, 0] - launch[0, 0]
    scale = launch[0, 1] * launch[1, 0] + launch[1, 1] * step
    return np.array([[step, whole[0, 1] * launch[1, 0]],
                     [whole[1, 0] * launch[0, 1], scale * whole[1, 1] - launch[1, 1] * whole[0, 1] * whole[1, 0]]]) / scale


def _blocks(launch: np.ndarray) -> np.ndarray:
    return np.abs(launch[0, 1] * launch[1, 0]) <= np.finfo(float).eps


def _refuse(bad: np.ndarray, why: str) -> None:
    if bad.any():
        raise ValueError(f"{why} at frequency indices {np.flatnonzero(bad).tolist()}: the device cannot be recovered there")


def _equal_half(s_thru: np.ndarray) -> np.ndarray:
    """S of the launch that gives ``s_thru`` when it follows itself."""
    s12, s21 = s_thru[0, 1], s_thru[1, 0]
    _refuse(s12 * s21 == 0, "the thru lets nothing through in one direction")
    ratio = np.sqrt(s12 / s21)
    turn = 1 + ratio * s21
    _refuse(np.abs(turn) < _HALF_WAVE,
            "the thru is a half wave without reflection, which does not fix its launch; pass s_launch")
    half21 = np.sqrt(s21 * (turn**2 - s_thru[0, 0] * s_thru[1, 1])) / turn
    return np.array([[s_thru[0, 0] / turn, ratio * half21], [half21, s_thru[1, 1] / turn]])


def deembed_series_impedance(
    s_matrix: np.ndarray,
    freqs: np.ndarray,
    series_z: np.ndarray,
    z0: float = 50.0,
) -> np.ndarray:
    """Remove a known series impedance at each port of a 2-port network.

    De-embeds a lumped series discontinuity (e.g. a feed-post inductance)
    sitting between each port's reference plane and the DUT, via the exact
    wave-cascade inverse

        ``T_dut = T_post(z_1)^-1 . T_meas . T_post(z_2)^-1``

    where ``T_post(z)`` is the wave-transfer matrix (reference ``z0``) of
    the series element with ``S11 = z/(z + 2*z0)``,
    ``S21 = 2*z0/(z + 2*z0)`` (equivalently ABCD ``[[1, z], [0, 1]]``).
    This removes BOTH discontinuities exactly — including the far-side one
    seen through the DUT by a driven-port reflection measurement — which a
    naive per-port ``Z_in - z`` subtraction cannot do (it removes only the
    near element and leaves the line-transformed far mismatch).

    Post-processing only: no simulation or extraction path calls this.

    Parameters
    ----------
    s_matrix : ndarray, shape (2, 2, n_freqs)
        Measured 2-port S-parameters (reference impedance ``z0``).
    freqs : ndarray, shape (n_freqs,)
        Frequency points in Hz (validated for shape consistency; the
        impedances are supplied per-frequency in ``series_z``).
    series_z : ndarray, shape (2, n_freqs)
        Complex series impedance to remove at each port, per frequency.
    z0 : float
        Port reference impedance (ohm).

    Returns
    -------
    ndarray, shape (2, 2, n_freqs)
        De-embedded S-parameters, same reference impedance.
    """
    s_matrix = np.asarray(s_matrix, dtype=np.complex128)
    freqs = np.asarray(freqs, dtype=np.float64)
    series_z = np.asarray(series_z, dtype=np.complex128)

    if s_matrix.shape[:2] != (2, 2):
        raise ValueError("s_matrix must be a 2-port S-matrix (2, 2, n_freqs)")
    n_freqs = s_matrix.shape[2]
    if freqs.shape != (n_freqs,):
        raise ValueError(
            f"freqs has shape {freqs.shape}, expected ({n_freqs},)")
    if series_z.shape != (2, n_freqs):
        raise ValueError(
            f"series_z has shape {series_z.shape}, expected (2, {n_freqs})")

    total = series_z + 2.0 * z0
    posts = np.array([[series_z / total, 2.0 * z0 / total], [2.0 * z0 / total, series_z / total]])
    return _between(s_matrix, posts[:, :, 0], posts[:, :, 1])


def deembed_series_inductance(
    s_matrix: np.ndarray,
    freqs: np.ndarray,
    inductances: "list[float] | np.ndarray",
    z0: float = 50.0,
) -> np.ndarray:
    """Remove a series inductance ``L_p`` at each port of a 2-port network.

    Convenience wrapper over :func:`deembed_series_impedance` with
    ``series_z[p, f] = 1j * 2*pi*f * L_p`` for feed-post de-embedding.

    Parameters
    ----------
    s_matrix : ndarray, shape (2, 2, n_freqs)
    freqs : ndarray, shape (n_freqs,) — Hz.
    inductances : sequence of 2 floats — henries, one per port.
    z0 : float — reference impedance (ohm).
    """
    freqs = np.asarray(freqs, dtype=np.float64)
    inductances = np.asarray(inductances, dtype=np.float64)
    if inductances.shape != (2,):
        raise ValueError(
            f"inductances has shape {inductances.shape}, expected (2,)")
    omega = 2.0 * np.pi * freqs
    series_z = 1j * omega[None, :] * inductances[:, None]
    return deembed_series_impedance(s_matrix, freqs, series_z, z0=z0)


def deembed_line_segment(
    s_matrix: np.ndarray,
    freqs: np.ndarray,
    segments: "list[tuple[float, float]] | np.ndarray",
    z0: float = 50.0,
) -> np.ndarray:
    """Remove a short lossless line segment at each port of a 2-port network.

    De-embeds a uniform transmission-line segment (characteristic
    impedance ``zc_seg``, one-way delay ``tau_seg``) sitting between each
    port's reference plane and the DUT, via the exact wave-cascade inverse

        ``T_dut = T_seg(zc_1, tau_1)^-1 . T_meas . T_seg(zc_2, tau_2)^-1``

    where ``T_seg`` is the wave-transfer matrix (reference ``z0``) of the
    segment with ABCD ``[[cos th, j*zc*sin th], [j*sin(th)/zc, cos th]]``,
    ``th = 2*pi*f*tau``.  This is the two-segment FEED-POST model: each
    post is a short line segment (series L = zc*tau AND shunt
    C = tau/zc, i.e. a delay), which a point series element
    (:func:`deembed_series_inductance`) under-describes — attempt 2 of
    that lane measured the omitted per-post transit being absorbed into
    the fitted line length.

    In the ``tau -> 0`` limit with ``zc*tau = L`` held fixed this
    reduces exactly to :func:`deembed_series_inductance`.

    Post-processing only: no simulation or extraction path calls this.

    Parameters
    ----------
    s_matrix : ndarray, shape (2, 2, n_freqs)
        Measured 2-port S-parameters (reference impedance ``z0``).
    freqs : ndarray, shape (n_freqs,)
        Frequency points in Hz.
    segments : sequence of 2 (zc_seg, tau_seg) pairs
        Segment characteristic impedance (ohm) and one-way delay
        (seconds) to remove at each port.
    z0 : float
        Port reference impedance (ohm).

    Returns
    -------
    ndarray, shape (2, 2, n_freqs)
        De-embedded S-parameters, same reference impedance.
    """
    s_matrix = np.asarray(s_matrix, dtype=np.complex128)
    freqs = np.asarray(freqs, dtype=np.float64)
    segs = np.asarray(segments, dtype=np.float64)

    if s_matrix.shape[:2] != (2, 2):
        raise ValueError("s_matrix must be a 2-port S-matrix (2, 2, n_freqs)")
    n_freqs = s_matrix.shape[2]
    if freqs.shape != (n_freqs,):
        raise ValueError(
            f"freqs has shape {freqs.shape}, expected ({n_freqs},)")
    if segs.shape != (2, 2):
        raise ValueError(
            f"segments has shape {segs.shape}, expected (2, 2) — two "
            "(zc_seg, tau_seg) pairs")
    if np.any(segs[:, 0] <= 0.0):
        raise ValueError("segment characteristic impedances must be > 0")

    zc, tau = segs.T[..., None]
    th = 2.0 * np.pi * freqs * tau
    b, c = 1j * zc * np.sin(th) / z0, 1j * np.sin(th) / zc * z0
    total = 2.0 * np.cos(th) + b + c
    lines = np.array([[(b - c) / total, 2.0 / total], [2.0 / total, (b - c) / total]])
    return _between(s_matrix, lines[:, :, 0], lines[:, :, 1])
