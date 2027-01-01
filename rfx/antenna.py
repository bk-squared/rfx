"""Antenna metric extraction from far-field data.

Provides gain, efficiency, beamwidth, front-to-back ratio, impedance
bandwidth, and a multi-panel summary plot.  All functions accept the
:class:`~rfx.farfield.FarFieldResult` produced by
:func:`~rfx.farfield.compute_far_field`.

References:
    Balanis, "Antenna Theory: Analysis and Design", 4th ed.
    IEEE Std 145-2013, "Definitions of Terms for Antennas"
"""

from __future__ import annotations

import warnings
from typing import NamedTuple

import numpy as np

from rfx._radiated_power import integrate_radiated_power
from rfx._warning_origin import user_stacklevel
from rfx.core.yee import EPS_0, MU_0
from rfx.errors import AccuracyWarning
from rfx.farfield import FarFieldResult
from rfx.measurement.farfield import _require_numpy_far_field, _squared_field

ETA_0 = float(np.sqrt(MU_0 / EPS_0))


def _radiation_intensity(ff: FarFieldResult) -> np.ndarray:
    """Radiation intensity U(theta, phi) for each frequency.

    U = (|E_theta|^2 + |E_phi|^2) / (2 * eta_0)

    The far-field result stores E*r products (V*m), so
    U = r^2 * |E|^2 / (2*eta_0) but we work per unit r^2
    since the 1/r factor is already omitted.

    Returns (n_freqs, n_theta, n_phi).
    """
    import jax.numpy as jnp

    from rfx.core.jax_utils import is_tracer
    if is_tracer(ff.E_theta) or is_tracer(ff.E_phi):
        return (jnp.abs(ff.E_theta) ** 2 + jnp.abs(ff.E_phi) ** 2) / (2.0 * ETA_0)
    return _squared_field(ff) / (2.0 * ETA_0)


def _total_radiated_power(ff: FarFieldResult) -> np.ndarray:
    """Total radiated power by integrating U over the full sphere.

    P_rad = integral U(theta, phi) sin(theta) d_theta d_phi

    Requires full-sphere coverage. A single phi cut assumes axisymmetry.
    In a model with periodic faces it is the power per cell of the infinite
    array, the sum over its lobes (``ff.array_lobes``), and any angles will do.
    Returns (n_freqs,).
    """
    if ff.array_lobes is not None:
        return ff.array_lobes.power / (2.0 * ETA_0)
    return integrate_radiated_power(_radiation_intensity(ff), ff.theta, ff.phi)


def _supplied_power(ff: FarFieldResult, input_power, reader: str) -> np.ndarray:
    """The supplied power per frequency, NaN with a warning where it is not positive and finite."""
    power = np.broadcast_to(np.asarray(input_power, dtype=np.float64), (len(ff.freqs),))
    usable = np.isfinite(power) & (power > 0)
    if not usable.all():
        where = ", ".join(f"{f / 1e9:.6g}" for f in np.asarray(ff.freqs, float)[~usable][:5])
        more = int((~usable).sum()) - 5
        warnings.warn(
            f"{reader}: input_power is missing, zero or negative at {where} GHz"
            f"{f' and {more} more frequencies' if more > 0 else ''}, so the result there is NaN. "
            "Give the power of the driven port; an undriven port has no available power.",
            AccuracyWarning, stacklevel=user_stacklevel())
    return np.where(usable, power, np.nan)


def antenna_gain(
    ff: FarFieldResult,
    *,
    input_power: np.ndarray | float | None = None,
) -> np.ndarray:
    """Antenna gain G(theta, phi) for each frequency.

    G = 4*pi * U(theta, phi) / P_ref

    where P_ref = P_rad (IEEE gain) when *input_power* is ``None``,
    or P_ref = P_in (realized gain) when *input_power* is given.
    P_rad requires full-sphere coverage (a single phi cut assumes
    axisymmetry). Realized gain accepts partial angular patterns.

    In a model with periodic faces P_rad is the power per cell of the infinite
    array. Toward broadside and the grating lobes the result is then the gain of
    the array divided by its number of cells; in other directions the array does
    not radiate.

    Parameters
    ----------
    ff : FarFieldResult
    input_power : array-like (n_freqs,) or scalar, optional
        Total input power in watts.  When provided the result is
        *realized gain* which accounts for mismatch loss.  At a frequency
        where it is NaN, infinite, zero or negative the gain is NaN, with a
        warning.

    Returns
    -------
    gain : (n_freqs, n_theta, n_phi) array (linear, not dB)
    """
    _require_numpy_far_field((ff, input_power), "antenna_gain")
    U = _radiation_intensity(ff)
    if input_power is not None:
        P_ref = _supplied_power(ff, input_power, "antenna_gain")
    else:
        P_ref = _total_radiated_power(ff)
        P_ref = np.where(P_ref == 0, 1.0, P_ref)
    return 4.0 * np.pi * U / P_ref[:, None, None]


def antenna_gain_dB(
    ff: FarFieldResult,
    *,
    input_power: np.ndarray | float | None = None,
) -> np.ndarray:
    """Antenna gain in dBi.  Same interface as :func:`antenna_gain`."""
    _require_numpy_far_field((ff, input_power), "antenna_gain_dB")
    G = antenna_gain(ff, input_power=input_power)
    return 10.0 * np.log10(np.maximum(G, 1e-30))


def antenna_efficiency(
    ff: FarFieldResult,
    input_power: np.ndarray | float,
) -> np.ndarray:
    """Radiation efficiency eta = P_rad / P_in.

    P_rad requires full-sphere coverage (a single phi cut assumes axisymmetry),
    even though input_power is supplied. In a model with periodic faces both
    powers are those of one cell inside the infinite array, and any angles will do.

    Parameters
    ----------
    ff : FarFieldResult
    input_power : array-like (n_freqs,) or scalar
        Total input power in watts.  At a frequency where it is NaN, infinite,
        zero or negative the efficiency is NaN, with a warning.

    Returns
    -------
    eta : (n_freqs,) array, values in [0, inf) theoretically in (0, 1].
    """
    _require_numpy_far_field((ff, input_power), "antenna_efficiency")
    return _total_radiated_power(ff) / _supplied_power(ff, input_power, "antenna_efficiency")


def _azimuth_index(phi, angle, within=np.radians(1.0)):
    """Index of the sampled azimuth at ``angle`` (rad, modulo a full turn), or None when none lies ``within`` it."""
    away = np.abs((np.asarray(phi, float) - angle + np.pi) % (2 * np.pi) - np.pi)
    index = int(np.argmin(away))
    return index if away[index] <= within else None


def half_power_beamwidth(
    ff: FarFieldResult,
    *,
    plane: str = "E",
    freq_idx: int = 0,
) -> float:
    """Half-power (3 dB) beamwidth of the main lobe in degrees.

    The cut is the great circle through the z axis at the plane's azimuth: ``ff.phi`` at that azimuth, and
    also at the azimuth opposite to it where that is sampled. The width runs from the highest sample of the
    cut to the first half-power crossing on each side, so a side lobe or a grating lobe does not widen it.

    A beam along +z or -z, such as a patch antenna's, spreads into both halves of the cut. Sample the
    opposite azimuth for it: phi = 0 and pi for ``"E"``, pi/2 and 3 pi/2 for ``"H"``.

    For a periodic cell this is the pattern of one cell with its currents in the array, not of the array.

    Parameters
    ----------
    ff : FarFieldResult
    plane : ``"E"`` (phi=0 cut) or ``"H"`` (phi=pi/2 cut).
    freq_idx : frequency index.

    Returns
    -------
    hpbw : float, degrees.  Returns ``nan`` if a 3 dB point is missing on either side of the peak
        (e.g. omnidirectional in the cut plane, or a beam along z with only one half of the cut sampled).

    Raises
    ------
    ValueError
        If no sampled azimuth lies within 1 degree of the plane's.
    """
    _require_numpy_far_field(ff, "half_power_beamwidth")
    angles = {"E": 0.0, "H": np.pi / 2}
    if plane.upper() not in angles:
        raise ValueError(f"plane must be 'E' or 'H', got {plane!r}")
    angle = angles[plane.upper()]
    near = _azimuth_index(ff.phi, angle)
    if near is None:
        raise ValueError(
            f"the {plane.upper()}-plane cut needs phi = {np.degrees(angle):g} degrees, and the far field was not "
            "computed within 1 degree of it. Add that azimuth to phi in compute_far_field().")
    far = _azimuth_index(ff.phi, angle + np.pi)

    theta = np.degrees(np.asarray(ff.theta, float))
    pattern = _squared_field(ff)[freq_idx]
    order = np.argsort(theta)
    position, power = theta[order], pattern[order, near]
    if far is not None:
        other = order[::-1]
        other = other[theta[other] > 0.0] if position[0] == 0.0 else other
        position = np.concatenate((-theta[other], position))
        power = np.concatenate((pattern[other, far], power))
        gap = 360.0 - (position[-1] - position[0])
        if len(theta) > 1 and gap <= 2.0 * np.max(np.diff(theta[order])) * (1 + 1e-6):
            once = slice(1 if np.isclose(gap, 0.0) else 0, None)
            position, power = position[once], power[once]
            position = np.concatenate((position - 360.0, position, position + 360.0))
            power = np.tile(power, 3)
    peak = np.max(power)
    if not peak > 0:
        return float("nan")

    level = power / peak - 0.5
    highest = np.flatnonzero(power == peak)
    top = int(highest[np.argmin(np.abs(position[highest]))])
    edges = []
    for step in (-1, 1):
        inside = top
        while 0 <= inside + step < len(level) and level[inside + step] >= 0.0:
            inside += step
        outside = inside + step
        if not 0 <= outside < len(level):
            return float("nan")
        share = level[inside] / (level[inside] - level[outside])
        edges.append(position[inside] + share * (position[outside] - position[inside]))
    return float(edges[1] - edges[0])


def front_to_back_ratio(
    ff: FarFieldResult,
    *,
    freq_idx: int = 0,
) -> float:
    """Front-to-back ratio in dB.

    F/B = max gain in forward hemisphere (theta < 90 deg)
        - max gain in backward hemisphere (theta > 90 deg)

    For a periodic cell this is the pattern of one cell with its currents in the array, not of the array.

    Parameters
    ----------
    ff : FarFieldResult
    freq_idx : frequency index.

    Returns
    -------
    fb_dB : float.  ``inf`` where only the backward hemisphere has no field, ``-inf`` where only the forward one has
        none, and ``nan`` where neither has any or where one of them was not sampled.
    """
    _require_numpy_far_field(ff, "front_to_back_ratio")
    power = _squared_field(ff)[freq_idx]
    theta = ff.theta

    fwd_mask = theta < np.pi / 2
    bwd_mask = theta > np.pi / 2

    if not np.any(fwd_mask) or not np.any(bwd_mask):
        return float("nan")

    fwd_max = np.max(power[fwd_mask, :])
    bwd_max = np.max(power[bwd_mask, :])

    if fwd_max <= 0 and bwd_max <= 0:
        return float("nan")
    if bwd_max <= 0:
        return float("inf")
    if fwd_max <= 0:
        return float("-inf")

    return float(10.0 * np.log10(fwd_max / bwd_max))


class BandwidthResult(NamedTuple):
    """Impedance bandwidth extraction result.

    center_freq : float, Hz
    bandwidth_hz : float, Hz
    fractional_bandwidth : float (ratio, e.g. 0.10 = 10 %)
    freq_lo : float, Hz — lower edge
    freq_hi : float, Hz — upper edge
    """
    center_freq: float
    bandwidth_hz: float
    fractional_bandwidth: float
    freq_lo: float
    freq_hi: float


def antenna_bandwidth(
    s11: np.ndarray,
    freqs: np.ndarray,
    *,
    threshold_db: float = -10.0,
) -> BandwidthResult:
    """Impedance bandwidth where |S11| < *threshold_db*.

    Finds the widest contiguous frequency range below the threshold,
    comparing widths after linearly interpolating each range's edges.
    Equal interpolated widths select the first range in input order.

    Parameters
    ----------
    s11 : (n_freqs,) complex or real.
        If complex, magnitude is computed.  If real, assumed to be in dB.
    freqs : (n_freqs,) Hz, rising or falling. A sweep that turns back is refused.
    threshold_db : float
        Threshold in dB (default -10 dB).

    Returns
    -------
    BandwidthResult
    """
    freqs = np.asarray(freqs, dtype=np.float64)
    s11 = np.asarray(s11)
    steps = np.diff(freqs)
    if np.any(steps > 0) and np.any(steps < 0):
        raise ValueError(
            "antenna_bandwidth: freqs must only rise or only fall along the sweep; "
            "sort s11 and freqs together by frequency")

    if np.iscomplexobj(s11):
        s11_db = 20.0 * np.log10(np.maximum(np.abs(s11), 1e-30))
    else:
        s11_db = s11.astype(np.float64)

    below = s11_db < threshold_db

    if not np.any(below):
        return BandwidthResult(
            center_freq=float("nan"),
            bandwidth_hz=0.0,
            fractional_bandwidth=0.0,
            freq_lo=float("nan"),
            freq_hi=float("nan"),
        )

    indices = np.flatnonzero(below)
    runs = np.split(indices, np.flatnonzero(np.diff(indices) > 1) + 1)
    bands = []
    for run in runs:
        lo_idx, hi_idx = run[0], run[-1]

        if lo_idx > 0:
            f0, f1 = freqs[lo_idx - 1], freqs[lo_idx]
            d0, d1 = s11_db[lo_idx - 1], s11_db[lo_idx]
            if d1 != d0:
                freq_lo = f0 + (threshold_db - d0) * (f1 - f0) / (d1 - d0)
            else:
                freq_lo = f0
        else:
            freq_lo = freqs[lo_idx]

        if hi_idx < len(freqs) - 1:
            f0, f1 = freqs[hi_idx], freqs[hi_idx + 1]
            d0, d1 = s11_db[hi_idx], s11_db[hi_idx + 1]
            if d1 != d0:
                freq_hi = f0 + (threshold_db - d0) * (f1 - f0) / (d1 - d0)
            else:
                freq_hi = f1
        else:
            freq_hi = freqs[hi_idx]

        freq_lo, freq_hi = min(freq_lo, freq_hi), max(freq_lo, freq_hi)
        bands.append((freq_hi - freq_lo, freq_lo, freq_hi))

    bw, freq_lo, freq_hi = max(bands, key=lambda band: band[0])
    fc = (freq_lo + freq_hi) / 2.0
    fbw = bw / fc if fc > 0 else 0.0

    return BandwidthResult(
        center_freq=float(fc),
        bandwidth_hz=float(bw),
        fractional_bandwidth=float(fbw),
        freq_lo=float(freq_lo),
        freq_hi=float(freq_hi),
    )


def plot_antenna_summary(
    ff: FarFieldResult,
    *,
    s11: np.ndarray | None = None,
    freqs: np.ndarray | None = None,
    freq_idx: int = 0,
    input_power: np.ndarray | float | None = None,
) -> object:
    """Multi-panel antenna summary figure.

    Panels:
    1. Radiation pattern (polar, both cuts in dB relative to the peak
       over all directions sampled at the selected frequency)
    2. Gain vs theta (rectangular)
    3. S11 vs frequency (if provided)
    4. Efficiency vs frequency or gain statistics

    Parameters
    ----------
    ff : FarFieldResult
    s11 : (n_freqs,) complex or real, optional
    freqs : (n_freqs,) Hz for the S11 data, optional
    freq_idx : frequency index for pattern plots.
    input_power : for realized gain computation, optional.

    Returns
    -------
    matplotlib Figure
    """
    _require_numpy_far_field((ff, input_power), "plot_antenna_summary")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        raise ImportError("matplotlib is required for plot_antenna_summary")

    has_s11 = s11 is not None and freqs is not None
    n_panels = 3 if has_s11 else 2

    fig = plt.figure(figsize=(5 * n_panels, 5))

    ax1 = fig.add_subplot(1, n_panels, 1, projection="polar")

    G = antenna_gain(ff, input_power=input_power)
    G_freq = G[freq_idx]

    e_idx, h_idx = _azimuth_index(ff.phi, 0.0), _azimuth_index(ff.phi, np.pi / 2)
    e_label = "E-plane"
    if e_idx is None:
        e_idx, e_label = 0, f"phi = {np.degrees(ff.phi[0]):g} deg"
    gain_db = 10.0 * np.log10(np.maximum(G_freq, 1e-30))
    floor_db = np.max(gain_db) - 40.0
    ax1.plot(ff.theta, np.maximum(gain_db[:, e_idx] - floor_db, 0.0), label=e_label)
    if h_idx is not None:
        ax1.plot(ff.theta, np.maximum(gain_db[:, h_idx] - floor_db, 0.0),
                 label="H-plane", linestyle="--")
    ax1.set_rlabel_position(337.5)
    ax1.set_ylim(0, 40)
    ax1.set_yticks([10, 20, 30, 40], labels=["−30", "−20", "−10", "0 dB"])

    freq_ghz = ff.freqs[freq_idx] / 1e9
    ax1.set_title(f"Pattern ({freq_ghz:.2f} GHz)")
    ax1.legend(loc="lower center", ncols=2, fontsize=8)

    ax2 = fig.add_subplot(1, n_panels, 2)
    theta_deg = np.degrees(ff.theta)
    ax2.plot(theta_deg, gain_db[:, e_idx], label=e_label)
    if h_idx is not None:
        ax2.plot(theta_deg, gain_db[:, h_idx], label="H-plane", linestyle="--")
    ax2.set_xlabel("Theta (degrees)")
    ax2.set_ylabel("Gain (dBi)")
    ax2.set_title("Gain vs Angle")
    ax2.legend(fontsize=8)
    ax2.grid(True, alpha=0.3)

    if has_s11:
        ax3 = fig.add_subplot(1, n_panels, 3)
        s11_arr = np.asarray(s11)
        freqs_arr = np.asarray(freqs)
        if np.iscomplexobj(s11_arr):
            s11_dB = 20.0 * np.log10(np.maximum(np.abs(s11_arr), 1e-30))
        else:
            s11_dB = s11_arr.astype(np.float64)
        freqs_ghz = freqs_arr / 1e9
        ax3.plot(freqs_ghz, s11_dB, "b-")
        ax3.axhline(-10, color="r", linestyle="--", alpha=0.5, label="-10 dB")
        ax3.set_xlabel("Frequency (GHz)")
        ax3.set_ylabel("|S11| (dB)")
        ax3.set_title("Return Loss")
        ax3.legend(fontsize=8)
        ax3.grid(True, alpha=0.3)

    fig.tight_layout()
    return fig
