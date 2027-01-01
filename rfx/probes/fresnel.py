"""Fresnel coefficient extraction from DFT plane data.

Provides post-processing utilities for extracting oblique-incidence
Fresnel reflection/transmission coefficients from plane DFT probes.

Physics
-------
For oblique TFSF simulations, the scattered-field probe (outside the
TFSF box) and incident-field probe (inside, vacuum reference) sit at
different x-positions.  A single-point probe suffers ~28% error because
the oblique phase front creates a y-dependent amplitude mismatch between
the two measurement planes (different pulse truncation at each y-cell).

The correct extraction exploits the fact that the per-cell spectral
ratio |E_scat(y,f)| / |E_inc(y,f)| equals the true |R| at y-cells
where both pulses are fully captured within the simulation window.
These are the cells with the strongest incident illumination.

The algorithm:
1. DFT plane probes accumulate Ez(f, y, z) at multiple frequencies.
2. For each y-cell, form the spectral magnitude ratio averaged over
   the frequency band.
3. Exclude unlit cells and select the top half by incident DFT power
   by default, or the top quartile for bright_min.
4. Among those well-illuminated cells, take the **minimum** ratio,
   which corresponds to the cell with best phase-front alignment
   between scattered and incident measurement planes.

This was validated in ``tests/oracle/test_fresnel_investigation.py``:
the best per-cell spectral value matches analytic |R_TE| to ~2.6%,
confirming the 2D auxiliary grid physics is accurate.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np

_C0 = 299_792_458.0


def extract_fresnel_from_planes(
    scat_acc: jnp.ndarray,
    inc_acc: jnp.ndarray,
    freqs: jnp.ndarray,
    freq_range: tuple[float, float] | None = None,
    method: str = "best_aligned",
    transverse_axis: int = 0,
) -> float:
    """Extract Fresnel coefficient from scattered/incident DFT plane probes.

    Computes per-cell spectral magnitude ratios across the DFT frequency
    band, then selects the best-aligned cells for accurate extraction.
    Each method excludes cells below 1e-12 of the peak in-band cell
    power. Percentiles are computed over the full plane. Only bins with
    nonzero incident magnitude enter each cell average. An empty band
    or a plane with no usable incident power raises ValueError.

    Parameters
    ----------
    scat_acc : (n_freqs, ny, nz) complex array
        DFT plane probe accumulator for the scattered field.
    inc_acc : (n_freqs, ny, nz) complex array
        DFT plane probe accumulator for the incident reference.
    freqs : (n_freqs,) float array
        Frequency array in Hz (matching the DFT probe).
    freq_range : (f_lo, f_hi) or None
        Frequency band over which to average.  If None, uses all
        frequencies where incident power exceeds 1% of peak.
    method : str
        Aggregation over transverse cells:
        ``"best_aligned"`` (default) -- among well-illuminated cells
        (top 50% by incident power), select the minimum per-cell ratio.
        This gives the cell where scattered/incident phase fronts are
        most aligned, yielding the true |R|.
        ``"median"`` -- median over illuminated cells.
        ``"bright_min"`` -- minimum ratio among top 25% illuminated cells.
    transverse_axis : int
        Which plane axis has the oblique phase variation.
        0 = first plane axis (y for x-normal plane).

    Returns
    -------
    float
        Estimated |R| or |T|.
    """
    scat = np.asarray(scat_acc)
    inc = np.asarray(inc_acc)
    freqs_arr = np.asarray(freqs)

    if freq_range is not None:
        f_lo, f_hi = freq_range
        band_mask = (freqs_arr >= f_lo) & (freqs_arr <= f_hi)
    else:
        inc_power_per_freq = np.sum(
            np.square(np.abs(inc), dtype=np.float64), axis=tuple(range(1, inc.ndim))
        )
        threshold = 0.01 * np.max(inc_power_per_freq, initial=0)
        band_mask = inc_power_per_freq > threshold

    if not np.any(band_mask):
        raise ValueError("No frequencies with usable incident power in the selected band")

    scat_band = scat[band_mask]
    inc_band = inc[band_mask]

    if scat_band.ndim == 3:
        if transverse_axis == 0:
            scat_mag = np.mean(np.abs(scat_band), axis=2)
            inc_mag = np.mean(np.abs(inc_band), axis=2)
        else:
            scat_mag = np.mean(np.abs(scat_band), axis=1)
            inc_mag = np.mean(np.abs(inc_band), axis=1)
    else:
        scat_mag = np.abs(scat_band)
        inc_mag = np.abs(inc_band)

    power = np.sum(np.square(inc_mag, dtype=np.float64), axis=0)
    peak = np.max(power, initial=0)
    if not np.isfinite(peak) or peak <= 0:
        raise ValueError("No usable incident power in the selected band")

    bright = (power > 0) & (power >= 1e-12 * peak)
    if method in ("best_aligned", "bright_min"):
        percentile = 50 if method == "best_aligned" else 75
        bright &= power >= np.percentile(power, percentile)
    elif method != "median":
        raise ValueError(
            f"method must be 'best_aligned', 'bright_min', or 'median', got {method!r}"
        )

    incident = inc_mag[:, bright]
    valid = incident > 0
    ratios = np.divide(
        scat_mag[:, bright], incident, out=np.zeros_like(incident, dtype=float), where=valid
    )
    per_cell = np.sum(ratios, axis=0) / np.sum(valid, axis=0)
    return float(np.median(per_cell) if method == "median" else np.min(per_cell))


def fresnel_r_te(angle_deg: float, eps_r: float) -> float:
    """Analytical TE Fresnel reflection coefficient magnitude.

    For a plane wave in vacuum hitting a dielectric half-space:

        R_TE = (n1*cos(theta_i) - n2*cos(theta_t))
             / (n1*cos(theta_i) + n2*cos(theta_t))

    Parameters
    ----------
    angle_deg : float
        Incidence angle in degrees.
    eps_r : float
        Relative permittivity of the second medium.

    Returns
    -------
    float
        |R_TE|
    """
    theta = np.radians(angle_deg)
    n1, n2 = 1.0, np.sqrt(eps_r)
    theta_t = np.arcsin(n1 / n2 * np.sin(theta))
    r_te = (n1 * np.cos(theta) - n2 * np.cos(theta_t)) / \
           (n1 * np.cos(theta) + n2 * np.cos(theta_t))
    return float(abs(r_te))


def fresnel_r_tm(angle_deg: float, eps_r: float) -> float:
    """Magnitude of vacuum to lossless dielectric TM reflection."""
    if not np.isfinite(eps_r) or eps_r <= 0 or not abs(angle_deg) < 90:
        raise ValueError("TM reflection requires positive finite eps_r and |angle_deg| < 90.")
    theta = np.radians(angle_deg)
    normal = np.sqrt(complex(eps_r - np.sin(theta) ** 2))
    incident = eps_r * np.cos(theta)
    return float(abs((normal - incident) / (normal + incident)))
