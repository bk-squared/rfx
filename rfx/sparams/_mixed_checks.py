"""Checks and explicit refusal masks for mixed S matrices."""

from rfx.errors import AccuracyWarning
import warnings

import jax
import numpy as np


def _mixed_refusal_mask(n_ports, drive_plan):
    """Refused positions of S and S_wave: every column driven at a lumped or wire port."""
    driven = np.zeros((n_ports, n_ports), dtype=bool)
    for family, local in drive_plan:
        if family == "lw":
            driven[:, local] = True
    return driven


def _warn_refused_mixed_entries(port_names, mask):
    columns = "; ".join(
        f"S[:,{k}] (port {port_names[k]!r}, index {k})"
        for k in np.flatnonzero(np.all(mask, axis=0))
    )
    warnings.warn(
        f"compute_mixed_s_matrix: refused lumped/wire-driven columns {columns} "
        "in both magnitude channels and S_wave; these entries and their "
        "s21_power_witness are NaN. Their drive is not yet read "
        "from the port's own source voltage. "
        "The joint passivity projection is not formed while entries are refused: "
        "S is unprojected, S_raw=None and passivity_correction=None. "
        "There is no lumped/wire drive alternative on the mixed lane today: "
        "use the uniform run(compute_s_params=True) S driver on a model without "
        "MSL ports, or use MSL ports only.",
        AccuracyWarning, stacklevel=3,
    )


def _warn_dependent_msl_drives(S_msl, freqs, condition):
    """Name the bins where the drives of two or more microstrip ports leave the waves unsolved."""
    if S_msl.shape[0] < 2:
        return
    lost = ~np.isfinite(np.asarray(jax.lax.stop_gradient(S_msl))).all(axis=(0, 1))
    if lost.any():
        warnings.warn(
            f"compute_mixed_s_matrix: the microstrip columns are NaN at {int(lost.sum())} of {lost.size} "
            f"frequencies ({', '.join(f'{f / 1e9:.4g}' for f in np.asarray(freqs)[lost][:8])} GHz). S is solved from "
            "the waves of all microstrip lines together, and there a drive sent no wave or two drives "
            "gave the same waves. Check that each drive's band holds these bins and that every line "
            "reaches its port.",
            AccuracyWarning, stacklevel=3,
        )
    solved = np.asarray(condition) < 1e300
    if solved.any() and np.max(condition[solved]) > 1e3:
        worst = int(np.argmax(np.where(solved, condition, 0)))
        warnings.warn(
            f"compute_mixed_s_matrix: the microstrip drives are nearly dependent, condition number up to "
            f"{condition[worst]:.3g} at {np.asarray(freqs)[worst] / 1e9:.4g} GHz (cond_a). An error in a recorded wave "
            "enters S enlarged by up to that factor, in both magnitude channels. Check settling_db and that each "
            "drive excites its own line.",
            AccuracyWarning, stacklevel=3,
        )


def _mixed_reciprocity_deviation(S):
    """Worst magnitude disagreement over finite reciprocal pairs and bins."""
    s = np.abs(np.asarray(jax.lax.stop_gradient(S)))
    worst_pair, worst = None, 0.0
    for i in range(int(s.shape[0])):
        for j in range(i + 1, int(s.shape[0])):
            a, b = s[i, j, :], s[j, i, :]
            finite = np.isfinite(a) & np.isfinite(b)
            if not np.any(finite):
                continue
            a, b = a[finite], b[finite]
            denom = np.maximum(np.maximum(a, b), 1e-12)
            dev = float(np.max(np.abs(a - b) / denom))
            if dev >= worst:
                worst, worst_pair = dev, (i, j)
    return None if worst_pair is None else (worst_pair, worst)


def _warn_partial_nonpassive(s, refused_positions, extractor, strict, passivity_tol, amplitude_eps):
    refused = np.asarray(refused_positions, dtype=bool)
    if refused.ndim == 2:
        refused = refused[..., None]
    refused = np.broadcast_to(refused, s.shape)
    complete = np.all(np.isfinite(s) & ~refused, axis=0)
    columns = s.transpose(1, 2, 0)[complete]
    powers = np.sum(np.abs(columns.astype(np.complex128)) ** 2, axis=-1)
    bad_power = powers.size and np.max(powers) > 1.0 + passivity_tol
    finite = np.abs(s[np.isfinite(s) & ~refused])
    bad_amplitude = finite.size and np.max(finite) > 1.0 + amplitude_eps
    n_inf = int(np.count_nonzero(np.isinf(s) & ~refused))
    n_nan = int(np.count_nonzero(np.isnan(s) & ~refused))
    messages = []
    if n_nan:
        messages.append(f"nonfinite_sparams: S-parameter data contains {n_nan} NaN value(s)")
    if n_inf:
        messages.append(f"nonfinite_sparams: S-parameter data contains {n_inf} Inf value(s)")
    if bad_power:
        col, freq = np.argwhere(complete)[int(np.argmax(powers))]
        messages.append(
            f"passivity_violation: max column power {np.max(powers):.6g} "
            f"exceeds limit {1.0 + passivity_tol:.6g} at driven port {col}, "
            f"frequency index {freq}"
        )
    if bad_amplitude:
        messages.append(f"per-frequency amplitude advisory: max |S| = {np.max(finite):.4g}")
    if messages:
        message = f"{extractor}: " + "; ".join(messages)
        if strict and (bad_power or n_inf or n_nan):
            raise ValueError(message)
        warnings.warn(message, AccuracyWarning, stacklevel=4)
