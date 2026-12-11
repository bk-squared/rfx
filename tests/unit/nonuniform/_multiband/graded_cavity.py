from __future__ import annotations

import argparse

import json

import time

import numpy as np

import jax.numpy as jnp

from rfx.harminv import harminv

from rfx.nonuniform import run_nonuniform

from .analytic_dispersion import C0, decompose, inv_arrays

from .harness import build_pec_fixture

A_X = 60e-3

B_Y = 3e-3

FINE_LEN = 12e-3

COARSE_LEN = 14e-3

R_CAP = 1.4

L_Z = 3 * FINE_LEN + 2 * COARSE_LEN

M_X = 1

P_Z = 4

F_TARGET = (C0 / 2) * np.sqrt((M_X / A_X) ** 2 + (P_Z / L_Z) ** 2)

DZF0 = 1e-3

DXY0 = 0.5e-3

SCALES = (0.25, 0.5, 1.0, 2.0)

T_TOTAL = 15e-9

MATCH_GUARD = 0.03

E_FLOOR_HZ = 0.3e6

BAND = (8.8e9, 10.6e9)

HARMINV_BAND = (6.5e9, 13.5e9)

SIGMA_T = 200e-12

Z_SRC = 8e-3

Z_PRB = 28e-3

G1_Z_FRACTION_MIN = 0.80

G2_GRADING_SHARE_MIN = 0.20

G3_MODEL_RESIDUAL_HZ = 0.15e6

DEFECT_TRANSITION = 2

def mb_profile(s: float) -> np.ndarray:
    dzf = s * DZF0
    dzc = R_CAP * dzf
    nf = int(round(FINE_LEN / dzf))
    nc = int(round(COARSE_LEN / dzc))
    assert abs(nf * dzf - FINE_LEN) < 1e-12 and abs(nc * dzc - COARSE_LEN) < 1e-12
    return np.asarray([dzf] * nf + [dzc] * nc + [dzf] * nf
                      + [dzc] * nc + [dzf] * nf, np.float64)

def uc_profile(s: float) -> np.ndarray:
    dzf = s * DZF0
    n = int(round(L_Z / dzf))
    assert abs(n * dzf - L_Z) < 1e-12
    return np.full(n, dzf, np.float64)

def assert_planes_realizable() -> None:
    """Both source and probe planes must be exact E nodes of BOTH profiles
    at EVERY scale (WP6R.6). Cheap, so it runs before the ladder."""
    for s in SCALES:
        for prof in (mb_profile(s), uc_profile(s)):
            zn = np.concatenate([[0.0], np.cumsum(prof)])
            for z in (Z_SRC, Z_PRB):
                assert np.min(np.abs(zn - z)) < 1e-12, (s, z, len(prof))

def transition_nodes(s: float) -> list[int]:
    dzf = s * DZF0
    nf = int(round(FINE_LEN / dzf))
    nc = int(round(COARSE_LEN / (R_CAP * dzf)))
    return [nf, nf + nc, 2 * nf + nc, 2 * nf + 2 * nc]

def _defect_inv_e(profile: np.ndarray, k_bad: int) -> np.ndarray:
    inv_e, _ = inv_arrays(profile)
    dfull = np.concatenate([profile, profile[-1:]])
    inv_e = inv_e.copy()
    inv_e[k_bad] = 1.0 / dfull[k_bad]
    return inv_e

def measure(s: float, multiband: bool, defect: bool = False) -> dict:
    prof = mb_profile(s) if multiband else uc_profile(s)
    dx = DXY0 * s
    grid, mats = build_pec_fixture(prof, (A_X, B_Y), dx)
    inv_e_override = None
    if defect:
        assert multiband, "the grading defect is null on a uniform mesh"
        k_bad = transition_nodes(s)[DEFECT_TRANSITION]
        inv_e_override = _defect_inv_e(prof, k_bad)
        grid = grid._replace(inv_dz=jnp.asarray(inv_e_override, jnp.float32))
    dt = float(grid.dt)
    n_steps = int(round(T_TOTAL / dt))
    t = np.arange(n_steps) * dt
    t0 = 5 * SIGMA_T
    wf = (np.exp(-((t - t0) / SIGMA_T) ** 2 / 2.0)
          * np.sin(2 * np.pi * F_TARGET * (t - t0))).astype(np.float32)
    zn = np.concatenate([[0.0], np.cumsum(prof)])
    k_src = int(np.argmin(np.abs(zn - Z_SRC)))
    k_prb = int(np.argmin(np.abs(zn - Z_PRB)))
    assert abs(zn[k_src] - Z_SRC) < 1e-12 and abs(zn[k_prb] - Z_PRB) < 1e-12




    i_a = int(round(A_X / 3 / dx))
    i_b = int(round(2 * A_X / 3 / dx))
    assert abs(i_a * dx - A_X / 3) < 1e-12 and abs(i_b * dx - 2 * A_X / 3) < 1e-12
    j_c = grid.ny // 2
    t_start = time.time()
    out = run_nonuniform(grid, mats, n_steps,
                         sources=[(i_a, j_c, k_src, "ey", wf),
                                  (i_b, j_c, k_src, "ey", wf)],
                         probes=[(i_a, j_c, k_prb, "ey")])
    ts = np.asarray(out["time_series"][:, 0], np.float64)
    wall = time.time() - t_start
    n_skip = int((2 * t0) / dt)
    sig = ts[n_skip:] - ts[n_skip:].mean()
    modes = sorted(harminv(sig, dt, *HARMINV_BAND), key=lambda m: m.freq)
    in_band = [m for m in modes if BAND[0] <= m.freq <= BAND[1]]
    if in_band:
        f_meas = float(min(in_band, key=lambda m: abs(m.freq - F_TARGET)).freq)
    else:
        f_meas = float("nan")
    valid = bool(np.isfinite(f_meas)
                 and abs(f_meas - F_TARGET) <= MATCH_GUARD * F_TARGET)
    model = decompose(prof, dx, A_X, dt, M_X, P_Z, L_Z,
                      inv_e_z_override=inv_e_override)
    return {
        "scale": s, "multiband": multiband, "defect": defect,
        "nz": len(prof), "n_steps": n_steps,
        "cells": int(grid.nx * grid.ny * grid.nz),
        "dt": dt,
        "modes": [(float(m.freq), float(m.Q), float(abs(m.amplitude)))
                  for m in modes[:6]],
        "f_meas": f_meas, "valid": valid,
        "err_hz": abs(f_meas - F_TARGET) if valid else float("nan"),
        "f_model": model["f_model"],
        "model_residual_hz": (f_meas - model["f_model"]) if valid else float("nan"),
        "e_z": model["e_z"], "e_x": model["e_x"], "e_t": model["e_t"],
        "e_total_model": model["e_total"], "z_fraction": model["z_fraction"],
        "wallclock_s": wall,
    }

def fit_order(rows: dict, multiband: bool, scales=SCALES):
    pts = [(DZF0 * s, rows[(multiband, s)]["err_hz"]) for s in scales
           if rows[(multiband, s)]["valid"]
           and rows[(multiband, s)]["err_hz"] >= E_FLOOR_HZ]
    if len(pts) < 3:
        return None, pts
    h = np.log10([p[0] for p in pts])
    e = np.log10([p[1] for p in pts])
    return float(np.polyfit(h, e, 1)[0]), pts

def judge(rows: dict, defect: bool = False, scales=SCALES) -> dict:
    """The frozen W4R.3 pass/fail rule + the W4R3 fixture-validity gates.

    ``scales`` exists so the packaged fast-lane regression can judge a
    reduced ladder through this same committed judge; the default is the
    pre-declared four-scale ladder and the evidence JSONs were produced
    with it.
    """
    out = {}
    p_uc, pts_uc = fit_order(rows, False, scales)
    p_mb, pts_mb = fit_order(rows, True, scales)
    out["p_uc"], out["p_mb"] = p_uc, p_mb
    out["n_fit_points"] = {"uc": len(pts_uc), "mb": len(pts_mb)}


    z_fracs = [rows[(mb, s)]["z_fraction"] for s in scales
               for mb in (False, True)]
    g1 = float(min(z_fracs))
    shares, resids = [], []
    for s in scales:
        mb, uc = rows[(True, s)], rows[(False, s)]
        shares.append(abs(mb["e_z"] - uc["e_z"]) / abs(mb["e_total_model"]))
        for r in (mb, uc):
            if r["valid"]:
                resids.append(abs(r["model_residual_hz"]))
    g2 = float(min(shares))
    g3 = float(max(resids)) if resids else float("nan")
    gates = {
        "g1_min_z_fraction": g1, "g1_target": G1_Z_FRACTION_MIN,
        "g1_pass": bool(g1 >= G1_Z_FRACTION_MIN),
        "g2_min_grading_share": g2, "g2_target": G2_GRADING_SHARE_MIN,
        "g2_pass": bool(g2 >= G2_GRADING_SHARE_MIN),
        "g3_max_model_residual_hz": g3, "g3_target": G3_MODEL_RESIDUAL_HZ,
        "g3_pass": bool(np.isfinite(g3) and g3 <= G3_MODEL_RESIDUAL_HZ),
    }
    out["fixture_gates"] = gates
    fixture_ok = gates["g1_pass"] and gates["g2_pass"] and gates["g3_pass"]

    if not fixture_ok:
        failed = [k for k in ("g1", "g2", "g3") if not gates[f"{k}_pass"]]
        out["verdict"] = ("FIXTURE-INVALID (validity gate(s) %s failed)"
                          % ", ".join(failed))
        out["fs4_fired"] = None
        out["anomaly_a4"] = None
    elif p_uc is None or p_mb is None:
        out["verdict"] = "INCONCLUSIVE (fewer than 3 valid fit points >= floor)"
        out["fs4_fired"] = None
        out["anomaly_a4"] = None
    elif p_uc < 1.7 or p_uc > 2.6:
        out["verdict"] = "FIXTURE-INVALID (p_uc %.2f outside [1.7, 2.6])" % p_uc
        out["fs4_fired"] = None
        out["anomaly_a4"] = None
    else:
        fired = bool(p_mb < 1.5 or p_mb < p_uc - 0.4)
        anomaly = bool(p_mb > p_uc + 0.4)
        out["fs4_fired"] = fired
        out["anomaly_a4"] = anomaly
        out["verdict"] = (f"p_uc={p_uc:.2f} p_mb={p_mb:.2f} fired={fired}"
                          + (" ANOMALY(p_mb>p_uc+0.4)" if anomaly else ""))
    if defect:
        out["revert_proof_pass"] = bool(out["fs4_fired"] is True)
    return out

def _print_row(e):
    tag = ("MB*" if e["defect"] else "MB") if e["multiband"] else "UC"
    print(f"{tag} s={e['scale']}: f={e['f_meas']/1e9:.6f} GHz "
          f"err={e['err_hz']/1e6:.4f} MHz model={e['f_model']/1e9:.6f} "
          f"resid={e['model_residual_hz']/1e6:+.4f} MHz "
          f"zfrac={e['z_fraction']:.4f} valid={e['valid']} "
          f"cells={e['cells']} wall={e['wallclock_s']:.0f}s", flush=True)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--revert-proof", action="store_true",
                    help="re-run the multiband arms with the grading defect")
    ap.add_argument("--bringup", action="store_true",
                    help="uniform-control instrument check only, writes nothing")
    args = ap.parse_args()

    assert_planes_realizable()
    if args.bringup:
        for s in (2.0, 1.0):
            _print_row(measure(s, False))
        return

    out = {"f_target_hz": float(F_TARGET), "mode": f"TE_{M_X}0{P_Z}",
           "a_x_m": A_X, "b_y_m": B_Y, "l_z_m": L_Z, "r_cap": R_CAP,
           "scales": list(SCALES), "e_floor_hz": E_FLOOR_HZ, "arms": []}
    rows = {}
    for mb in (False, True):
        for s in SCALES:
            e = measure(s, mb)
            rows[(mb, s)] = e
            out["arms"].append(e)
            _print_row(e)
    out.update(judge(rows))
    print("F-S4 (W4R3):", out["verdict"], flush=True)
    print("  fixture gates:", json.dumps(out["fixture_gates"]), flush=True)
    path = ("multiband_results/"
            "w4r3_zdominant_cavity.json")
    with open(path, "w") as fh:
        json.dump(out, fh, indent=1)
    print("wrote", path)

    if args.revert_proof:
        rp = {"f_target_hz": float(F_TARGET),
              "defect": ("CORE-C2 class: inv_dz (E-update dual metric) -> "
                         "primal 1/d[k] at ONE multiband transition node "
                         f"(transition index {DEFECT_TRANSITION}, z = 38 mm); "
                         "identically null on a uniform mesh"),
              "clean_p_uc": out["p_uc"], "clean_p_mb": out["p_mb"],
              "clean_verdict": out["verdict"], "arms": []}
        drows = {(False, s): rows[(False, s)] for s in SCALES}
        for s in SCALES:
            e = measure(s, True, defect=True)
            drows[(True, s)] = e
            rp["arms"].append(e)
            _print_row(e)
        rp.update(judge(drows, defect=True))
        rp["per_scale_shift_hz"] = {
            str(s): drows[(True, s)]["f_meas"] - rows[(True, s)]["f_meas"]
            for s in SCALES}
        print("REVERT-PROOF (defect arm):", rp["verdict"],
              "-> fires:", rp["fs4_fired"], flush=True)
        dpath = ("multiband_results/"
                 "w4r3_revert_proof.json")
        with open(dpath, "w") as fh:
            json.dump(rp, fh, indent=1)
        print("wrote", dpath)

if __name__ == "__main__":
    main()
