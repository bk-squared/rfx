"""Probe-0 S recovered from a microstrip result's own feed-plane fields.

``compute_msl_s_matrix`` / ``compute_mixed_s_matrix`` report S at each port's
declared feed plane: ``S = D_i S_probe0 D_j`` with
``D_p = exp(-1j * shift_beta[p] * reference_plane_offsets_m[p])``. Tests that
pin the PROBE-0 extraction (V/I wave split, multi-drive solve) against
planted or manufactured waves compare against ``probe0_s(result)``: the shift
undone by ``exp(+1j * beta * L)`` per port. Works on traced S (the factor is
a constant).
"""
from __future__ import annotations

import jax.numpy as jnp
import numpy as np


def line_s(result, S=None):
    """``S`` referred back from the declared references to ``line_impedances``.

    Since #2014 a line port's S is referenced to its declared ``impedance=``;
    the waves are still formed at the analytic line Z0. Tests whose subject is
    that line-Z0 internal (wave split, solve, dump replay, plane shift)
    compare against this. ``S`` defaults to ``result.S`` (``s_params`` on coax
    results); the declared references are ``reference_impedances`` or
    ``z0_ref``.
    """
    from rfx.sparams._port_reference import renormalize_power_waves

    if S is None:
        S = result.S if hasattr(result, "S") else result.s_params
    declared = getattr(result, "reference_impedances", None)
    if declared is None:
        declared = result.z0_ref
    return renormalize_power_waves(S, declared, result.line_impedances)


def probe0_s(result, S=None):
    """``S * exp(+j beta_i L_i) * exp(+j beta_j L_j)``; ``S`` defaults to result.S."""
    S = result.S if S is None else S
    beta = np.asarray(result.shift_beta, dtype=np.float64)
    offsets = np.asarray(result.reference_plane_offsets_m, dtype=np.float64)
    u = np.exp(1j * beta * offsets[:, None])
    factor = u[:, None, :] * u[None, :, :]
    if isinstance(S, np.ndarray):
        return S * factor.astype(S.dtype)
    S = jnp.asarray(S)
    return S * jnp.asarray(factor).astype(S.dtype)


def mode_probe0_s(result, S=None):
    """S at the probe planes and at ``line_impedances``, from S at the feeds and at the declared references.

    The mode reader carries its waves to the feed with the line's own mode, so the way back uses
    ``modal_line_impedances`` and ``line_gammas``; ``shift_beta`` belongs to the voltage and current reading.
    Bins without a mode take ``probe0_s(result, line_s(result, S))``.
    """
    S = np.asarray(result.S if S is None else S).astype(np.complex128)
    recorded = np.asarray(probe0_s(result, line_s(result, S))).astype(np.complex128)
    if getattr(result, "line_gammas", None) is None:
        return recorded
    z, gamma = (np.asarray(a, dtype=np.complex128) for a in (result.modal_line_impedances, result.line_gammas))
    n_ports, n_freqs = z.shape

    def table(values):
        values = np.asarray(values, dtype=np.float64)
        return np.broadcast_to(values if values.ndim == 2 else values[:, None], (n_ports, n_freqs))

    declared, line = table(result.reference_impedances), table(result.line_impedances)
    offsets = np.asarray(result.reference_plane_offsets_m, dtype=np.float64)
    out = recorded.copy()
    for k in np.flatnonzero(np.isfinite(z).all(axis=0) & np.isfinite(gamma).all(axis=0)):
        root = np.sqrt(declared[:, k])
        incident = np.eye(n_ports)
        voltage = root[:, None] * (incident + S[..., k])
        current = (incident - S[..., k]) / root[:, None]
        ahead = (voltage + z[:, k, None] * current) / 2 * np.exp(gamma[:, k] * offsets)[:, None] ** -1
        back = (voltage - z[:, k, None] * current) / 2 * np.exp(gamma[:, k] * offsets)[:, None]
        voltage, current = ahead + back, (ahead - back) / z[:, k, None]
        root = np.sqrt(line[:, k])[:, None]
        out[..., k] = (voltage / root - root * current) @ np.linalg.inv(voltage / root + root * current)
    return out


def vi_plant_entries(sim):
    """Check extra transverse channels and supply only the V/I plant's data."""
    plant = []
    for entry in sim._dft_planes:
        if entry.name.startswith("_msl_mode_"):
            assert entry.name not in sim._time_recorded_dft_planes
            axis = "y" if entry.axis == "x" else "x"
            role = {"e" + axis: "ew", "ez": "ez", "h" + axis: "hw", "hz": "hz"}[entry.component]
            assert entry.name.endswith("_" + role)
        else:
            plant.append(entry)
    return plant
