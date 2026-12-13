from __future__ import annotations

import time

import numpy as np

from . import fixtures as fx

from .harness import build_pec_fixture, te10_blob_ex, random_blob_3d, run_energy_audit

from .remis_energy import adjointness_residual

U32 = 2.0 ** -24

FS1_K = 20.0

FS1_SLOPE_MAX = 0.75

FS1_TREND_FLOOR = 50.0 * U32

def evaluate_fs1(steps: np.ndarray, energies: np.ndarray) -> dict:
    """Apply the pre-declared F-S1 criteria. E_0 = first post-projection
    sample (index 1); drift evaluated for n >= 1e4."""
    e0 = energies[1]
    n = steps[1:].astype(float)
    d = np.abs(energies[1:] - e0) / e0
    mask = n >= 1e4
    nm, dm = n[mask], d[mask]
    envelope = FS1_K * U32 * np.sqrt(nm)
    breach = dm > envelope
    out = {
        "E0": float(e0),
        "max_drift": float(d.max()),
        "drift_at_end": float(d[-1]),
        "n_end": int(n[-1]),
        "envelope_at_end": float(FS1_K * U32 * np.sqrt(n[-1])),
        "envelope_breach": bool(breach.any()),
        "n_breach_first": int(nm[breach][0]) if breach.any() else None,
    }

    if d.max() > FS1_TREND_FLOOR and nm[-1] / nm[0] > 3:
        edges = np.logspace(np.log10(nm[0]), np.log10(nm[-1]), 9)
        xs, ys = [], []
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = (nm >= lo) & (nm <= hi)
            if m.sum() >= 2:
                xs.append(np.sqrt(lo * hi))
                ys.append(np.sqrt(np.mean(dm[m] ** 2)))
        if len(xs) >= 4:
            slope = np.polyfit(np.log10(xs), np.log10(ys), 1)[0]
        else:
            slope = None
        out["trend_slope"] = float(slope) if slope is not None else None
        out["trend_evaluated"] = slope is not None
        out["trend_breach"] = bool(slope is not None and slope > FS1_SLOPE_MAX)
    else:
        out["trend_slope"] = None
        out["trend_evaluated"] = False
        out["trend_breach"] = False
    out["fs1_fired"] = bool(out["envelope_breach"] or out["trend_breach"])
    return out

def run_pa_arm(r: float, variant: str, n_steps: int, sample_every: int) -> dict:
    prof = (np.full(fx.N_FINE * 3 + fx.N_COARSE * 2, fx.DZ_FINE)
            if r == 1.0 else fx.pa_profile(r, variant))
    grid, mats = build_pec_fixture(prof, (fx.A_X, fx.B_Y), fx.DXY)
    ex0 = te10_blob_ex(grid)
    t0 = time.time()
    steps, E = run_energy_audit(grid, mats, {"ex": ex0}, n_steps,
                                sample_every=sample_every)
    wall = time.time() - t0
    res = evaluate_fs1(steps, E)
    res.update({"r": r, "variant": variant, "n_steps": n_steps,
                "grid": list(grid.shape), "dt": float(grid.dt),
                "wallclock_s": wall,
                "drift_series_n": steps[1::4].tolist(),
                "drift_series": ((E[1::4] - E[1]) / E[1]).tolist()})
    return res

def run_pb_arm(r: float, n_steps: int, sample_every: int, claim: bool) -> dict:
    prof = fx.pa_profile(r, "abrupt")
    grid, mats = build_pec_fixture(prof, fx.pb_domain_xy(), fx.DXY)
    adjr = max(adjointness_residual(grid, s) for s in range(2))
    fields = random_blob_3d(grid)
    t0 = time.time()
    steps, E = run_energy_audit(grid, mats, fields, n_steps,
                                sample_every=sample_every,
                                progress_every=max(1, 100000 // sample_every))
    wall = time.time() - t0
    res = evaluate_fs1(steps, E)
    if not claim:
        res["fs1_fired"] = None
        res["note"] = ("CPU SANITY ARM — 1e4 steps, no F-S1 verdict claimed; "
                       "full 1e6-step arm runs on GPU (vessl_w1_3d.yaml)")
    res.update({"r": r, "variant": "abrupt-3d", "n_steps": n_steps,
                "grid": list(grid.shape), "dt": float(grid.dt),
                "adjointness_residual": float(adjr),
                "wallclock_s": wall,
                "drift_series_n": steps[1::4].tolist(),
                "drift_series": ((E[1::4] - E[1]) / E[1]).tolist()})
    return res
