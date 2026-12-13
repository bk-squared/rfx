from __future__ import annotations

import collections

import json

from pathlib import Path

import numpy as np

A0_REPRODUCED_MAX = 1.0e-3

A0_STOP_MIN = 1.0e-2

A3_BORROWED_ABS = 0.02

A3_RELATIVE_FACTOR = 10.0

def _a3_fires(r, f, committed, label):
    """Per-bin A3 criteria for one residual vector r[f] (MSL ladder, one drive)."""
    r = np.asarray(r)
    idx10 = [i for i in committed if np.isclose(f[i], 10.0e9)]
    fired = []
    for i in committed:
        if r[i] > A3_BORROWED_ABS:
            fired.append(f"{f[i] / 1e9:.3g} GHz: {label} {r[i]:.4g} > 0.02 (borrowed)")
        if idx10 and not np.isclose(f[i], 10.0e9) and r[i] > A3_RELATIVE_FACTOR * r[idx10[0]]:
            fired.append(
                f"{f[i] / 1e9:.3g} GHz: {label} {r[i]:.4g} > 10x own 10 GHz "
                f"value {r[idx10[0]]:.4g} (load-bearing)"
            )
    return fired

def _classify_a3(fit, rec, freqs, committed):
    """A3 verdict from the MSL-ladder (array 1) residuals, committed bins only.

    ``fit``/``rec`` are [port array, drive, f]. Predeclared (#589 design A3):

    * MSL-DRIVEN MSL-ladder residual (fit OR recurrence) > 0.02 or > 10x its
      own 10 GHz value at a committed bin => EXTRACTOR ((b)-on-ladder
      supported).
    * (b)-on-ladder is FALSIFIED only when fit AND recurrence residuals of
      the MSL ladder are <= 0.02 (and <= 10x own 10 GHz) at ALL committed
      bins under BOTH drives ("residuals <= 0.02 at all bins/both drives").
    * Otherwise (MSL drive clean, coax drive not) => NON-CLOSING: (b)-on-
      ladder NOT falsified, no attribution.

    The coax-ladder residuals (array 0) are the comparator and never enter
    the verdict.
    """
    f = np.asarray(freqs)
    fit = np.asarray(fit)
    rec = np.asarray(rec)
    msl_drive = (_a3_fires(fit[1, 1, :], f, committed, "fit_residual")
                 + _a3_fires(rec[1, 1, :], f, committed, "recurrence_residual"))
    coax_drive = (_a3_fires(fit[1, 0, :], f, committed, "fit_residual")
                  + _a3_fires(rec[1, 0, :], f, committed, "recurrence_residual"))
    if msl_drive:
        return ("EXTRACTOR ((b)-on-ladder supported): MSL ladder, MSL drive: "
                + "; ".join(msl_drive))
    if coax_drive:
        return ("NON-CLOSING ((b)-on-ladder NOT falsified): MSL ladder under the MSL drive "
                "is <= 0.02 and <= 10x own 10 GHz at all committed bins, but under the coax "
                "drive: " + "; ".join(coax_drive)
                + " -- the predeclared falsifier requires residuals <= 0.02 at all bins/BOTH "
                  "drives; no attribution")
    return ("(b)-ON-LADDER FALSIFIED: MSL-ladder fit_residual AND recurrence_residual "
            "<= 0.02 and <= 10x own 10 GHz value at all committed bins under BOTH drives "
            "-- not worse than the validated coax lane; single-mode NOT thereby proven")

def _baseline_precision(base):
    """(jax_enable_x64, source) of a baseline JSON. A record without the
    ext_589.precision key is the tracked 369367252283-class record, which is
    documented as a default-float32 GPU run (no x64 pin in driver or test)."""
    prec = (base.get("ext_589") or {}).get("precision") or {}
    if "jax_enable_x64" in prec:
        return bool(prec["jax_enable_x64"]), "ext_589.precision.jax_enable_x64"
    return False, ("no precision key: tracked 369367252283-class record, documented as a "
                   "default-float32 GPU run (no x64 pin)")

def _match_bins(f_this, f_axis):
    """Index of each f_this[k] in f_axis (None when absent)."""
    f_axis = np.asarray(f_axis, dtype=float)
    out = []
    for f in f_this:
        j = np.where(np.isclose(f_axis, f))[0]
        out.append(int(j[0]) if len(j) else None)
    return out

def _f64_replicate_rule(*, base, ext, S, freqs_all, committed, ii, jj_leg, jj_ext,
                        x64_this, x64_base, same_fixture_and_steps):
    """Review required change 2, computed: between an f32 and an f64 run of
    the same fixture/steps, |S10| or |S01| moving by more than 2x at any
    committed bin => FLOOR (precision/extractor); |S22|, |S00| and col_power
    must reproduce within the A0 budget (two-tier). Ratios are max/min, so
    the rule is symmetric in which side is f64."""
    out = {
        "rule": "|S10| or |S01| moving > 2x between f32 and f64 at any committed bin => "
                "FLOOR (precision/extractor); |S22|, |S00|, col_power must reproduce within "
                "the A0 budget (<= 1e-3 reproduced; <= 1e-2 GPU spread; > 1e-2 exceeds)",
        "applicable": True,
        "f64_side": "this run" if x64_this else "baseline",
        "f32_side": "baseline" if x64_this else "this run",
        "same_fixture_and_steps": bool(same_fixture_and_steps),
        "freqs_hz": [float(freqs_all[i]) for i in ii],
        "abs_S10_this": None, "abs_S10_baseline": None, "ratio_S10": None,
        "abs_S01_this": None, "abs_S01_baseline": None, "ratio_S01": None,
        "s10_s01_max_ratio": None,
        "magnitude_deltas": {},
        "magnitude_max_delta": None,
        "not_computable": [],
        "verdict": None,
    }
    tiny = np.finfo(float).tiny
    S_this = np.asarray(S)
    ratio_parts = []
    s_abs = ext.get("s_abs") if isinstance(ext, dict) else None
    if s_abs and jj_ext is not None and all(k in s_abs for k in ("S10", "S01", "S00")):
        for name, (j, i) in (("S10", (1, 0)), ("S01", (0, 1))):
            a = np.abs(S_this[j, i, ii])
            b = np.asarray(s_abs[name], dtype=float)[jj_ext]
            ratio = np.maximum(a, b) / np.maximum(np.minimum(a, b), tiny)
            out[f"abs_{name}_this"] = a.tolist()
            out[f"abs_{name}_baseline"] = b.tolist()
            out[f"ratio_{name}"] = ratio.tolist()
            for k, r in enumerate(ratio):
                if not np.isfinite(r) or r > 2.0:
                    ratio_parts.append(f"{freqs_all[ii[k]] / 1e9:.3g} GHz |{name}| ratio {r:.3g}")
        out["s10_s01_max_ratio"] = float(np.max(np.concatenate(
            [out["ratio_S10"], out["ratio_S01"]])))
    else:
        out["not_computable"].append(
            "|S10|/|S01| 2x rule: baseline carries no ext_589.s_abs (tracked record); "
            "compare against the Step-A f32 remeasure JSON instead")

    mags = {}
    if "s22_abs" in base:
        mags["S22"] = np.abs(np.abs(S_this[1, 1, ii])
                             - np.asarray(base["s22_abs"], dtype=float)[jj_leg])
    else:
        out["not_computable"].append("|S22| (baseline has no s22_abs)")
    if s_abs and jj_ext is not None and "S00" in s_abs:
        mags["S00"] = np.abs(np.abs(S_this[0, 0, ii])
                             - np.asarray(s_abs["S00"], dtype=float)[jj_ext])
    else:
        out["not_computable"].append("|S00| (baseline has no ext_589.s_abs.S00)")
    if "col_msl_driven_power" in base:
        col_this = np.abs(S_this[0, 1, ii]) ** 2 + np.abs(S_this[1, 1, ii]) ** 2
        mags["col_msl_driven_power"] = np.abs(
            col_this - np.asarray(base["col_msl_driven_power"], dtype=float)[jj_leg])
    else:
        out["not_computable"].append("col_msl_driven_power (absent from baseline)")
    if isinstance(ext, dict) and "col_coax_driven_power" in ext and jj_ext is not None:
        col_this = np.abs(S_this[0, 0, ii]) ** 2 + np.abs(S_this[1, 0, ii]) ** 2
        mags["col_coax_driven_power"] = np.abs(
            col_this - np.asarray(ext["col_coax_driven_power"], dtype=float)[jj_ext])
    else:
        out["not_computable"].append("col_coax_driven_power (baseline has no ext_589)")
    out["magnitude_deltas"] = {k: v.tolist() for k, v in mags.items()}
    mag_max = float(max(float(np.max(v)) for v in mags.values())) if mags else None
    out["magnitude_max_delta"] = mag_max

    if not same_fixture_and_steps:
        out["verdict"] = ("NOT COMPARABLE for the f64 rule (predeclared for the SAME fixture "
                          "and n_steps); ratios/deltas above are informational only")
        return out
    if out["ratio_S10"] is None:
        part1 = out["not_computable"][0]
        part1 = part1.replace("|S10|/|S01| 2x rule:", "|S10|/|S01| 2x rule NOT computable:")
    elif ratio_parts:
        part1 = ("FLOOR (precision/extractor): |S10| or |S01| moved > 2x between f32 and f64 "
                 "at " + ", ".join(ratio_parts)
                 + f" (max ratio {out['s10_s01_max_ratio']:.3g})")
    else:
        part1 = (f"|S10|/|S01| within 2x between f32 and f64 at all committed bins (max ratio "
                 f"{out['s10_s01_max_ratio']:.3g}): NOT floor by this rule")
    names = "/".join(f"|{k}|" if k.startswith("S") else k for k in mags) or "<none>"
    if mag_max is None:
        part2 = "no magnitude (|S22|/|S00|/col_power) is comparable against this baseline"
    elif mag_max <= A0_REPRODUCED_MAX:
        part2 = f"{names} reproduce within the A0 reproduced tier (max delta {mag_max:.3g} <= 1e-3)"
    elif mag_max <= A0_STOP_MIN:
        part2 = (f"{names} reproduce within the A0 GPU-spread tier (max delta {mag_max:.3g}, "
                 "1e-3 < delta <= 1e-2)")
    else:
        part2 = (f"{names} do NOT reproduce within the A0 budget (max delta {mag_max:.3g} > "
                 "1e-2): the predeclared rule requires them to; report, do not pin, no "
                 "attribution")
    out["verdict"] = part1 + " ; " + part2
    return out

def _a0_compare(baseline_path, *, freqs_all, committed, S, n_steps, fixture,
                legacy, x64_enabled):
    """Two-tier reproduction comparison against a baseline JSON.

    Compares what the baseline carries: full complex S when it has
    ext_589.s_complex, otherwise the derived scalars of the tracked
    369367252283 record. The reproduction TIER is applied only when this run
    and the baseline share n_steps, fixture AND precision (jax_enable_x64);
    otherwise the comparison is labeled NOT COMPARABLE and the deltas are
    informational. Across a precision mismatch the predeclared f64-replicate
    rule (review required change 2) is computed instead. Returns a JSON-able
    dict (never raises on a missing/odd baseline -- the comparison is
    reported, not enforced).
    """
    out = {"baseline_path": str(baseline_path), "status": None, "tier": None,
           "compared": {}, "not_comparable": [], "notes": [], "precision": None,
           "f64_replicate": None}
    try:
        base = json.loads(Path(baseline_path).read_text())
    except Exception as exc:
        out["status"] = f"baseline unreadable: {exc}"
        return out
    f_this = np.asarray(freqs_all)[list(committed)]
    f_base = np.asarray(base.get("freqs_hz", []), dtype=float)
    if len(f_base) == 0:
        out["status"] = "baseline has no freqs_hz"
        return out
    ext = base.get("ext_589") or {}


    match_leg = _match_bins(f_this, f_base)
    f_ext = ext.get("freqs_hz_all") if isinstance(ext, dict) else None
    match_ext = _match_bins(f_this, f_ext) if f_ext else list(match_leg)
    unmatched = [float(f) for f, j in zip(f_this, match_leg) if j is None]
    if unmatched:
        out["notes"].append(f"committed bins absent from baseline: {unmatched}")
    pairs = [(committed[k], jl, match_ext[k]) for k, jl in enumerate(match_leg)
             if jl is not None and match_ext[k] is not None]
    if not pairs:
        out["status"] = "no shared bins"
        return out
    ii = [i for i, _, _ in pairs]
    jj = [j for _, j, _ in pairs]
    jj_ext = [j for _, _, j in pairs]

    x64_base, x64_source = _baseline_precision(base)
    out["precision"] = {
        "this_run_jax_enable_x64": bool(x64_enabled),
        "baseline_jax_enable_x64": bool(x64_base),
        "baseline_source": x64_source,
    }
    reasons = []
    if base.get("n_steps") != n_steps:
        reasons.append(f"n_steps this run {n_steps} vs baseline {base.get('n_steps')}")
    if base.get("fixture", "attempt2") != fixture:
        reasons.append(f"fixture this run {fixture} vs baseline {base.get('fixture', 'attempt2')}")
    if bool(x64_enabled) != bool(x64_base):
        reasons.append(f"precision this run jax_enable_x64={bool(x64_enabled)} vs baseline "
                       f"jax_enable_x64={bool(x64_base)} ({x64_source}); the A0 tier is only "
                       "meaningful at the record's own precision")
    for r in reasons:
        out["notes"].append("NOT COMPARABLE as a reproduction test: " + r)
    comparable = not reasons

    deltas = {}
    if "s_complex" in ext:
        sb = np.asarray(ext["s_complex"]["re"]) + 1j * np.asarray(ext["s_complex"]["im"])
        d = np.abs(S[:, :, ii] - sb[:, :, jj_ext])
        deltas["max_abs_delta_S_complex"] = float(np.max(d))
        out["compared"]["complex_S_per_bin_max_abs_delta"] = np.max(d, axis=(0, 1)).tolist()
        tier_value = float(np.max(d))
    else:
        out["not_comparable"] += [
            "complex S (re/im)", "|S00|", "|S10|", "|S01| (only derivable as "
            "col_power - |S22|^2)", "fit/recurrence residuals", "a_inc/b_out ratios",
            "raw cond_a", "lambda_min(I - S^H S)", "preflight output",
        ]
        tier_terms = []
        for key in ("s22_abs", "col_msl_driven_power"):
            if key in base:
                bv = np.asarray(base[key], dtype=float)[jj]
                tv = np.asarray(legacy[key], dtype=float)
                d = np.abs(tv - bv)
                deltas[key] = d.tolist()
                tier_terms.append(float(np.max(d)))
        if "max_abs_s" in base:
            d = abs(float(legacy["max_abs_s"]) - float(base["max_abs_s"]))
            deltas["max_abs_s"] = d
            tier_terms.append(d)
        tier_value = max(tier_terms) if tier_terms else None

    for key in ("gamma_ratio_coax_driven", "cond_a_equilibrated"):
        if key in base:
            bv = np.asarray(base[key], dtype=float)[jj]
            tv = np.asarray(legacy[key], dtype=float)
            deltas[key + "_info"] = np.abs(tv - bv).tolist()
    if "settling_db" in base:
        deltas["settling_db_info"] = (
            np.abs(np.asarray(legacy["settling_db"]) - np.asarray(base["settling_db"])).tolist()
        )
    if "reciprocity_worst_deviation" in base:
        deltas["reciprocity_worst_deviation_info"] = abs(
            float(legacy["reciprocity_worst_deviation"]["value"])
            - float(base["reciprocity_worst_deviation"]["value"])
        )
    out["deltas"] = deltas
    out["tier_value"] = tier_value
    if not comparable:
        out["tier"] = ("NOT COMPARABLE (" + "; ".join(r.split(";")[0] for r in reasons)
                       + "): reproduction tier NOT applied; tier_value/deltas are informational")
    elif tier_value is None:
        out["tier"] = "UNDETERMINED (baseline carries none of |S22|/col_power/max|S|/complex S)"
    elif tier_value <= A0_REPRODUCED_MAX:
        out["tier"] = "reproduced (<= 1e-3)"
    elif tier_value > A0_STOP_MIN:
        out["tier"] = "STOP (> 1e-2: fixture or extractor is not what the record says)"
    else:
        out["tier"] = ("GPU reproduction spread (1e-3 < delta <= 1e-2): report; do not pin "
                       "any new record field tighter than this spread")
    out["budget_status"] = "UNMEASURED before this run (no GPU repeat exists on any coax lane)"
    out["status"] = "compared" if comparable else "compared but NOT a reproduction test"

    if bool(x64_enabled) != bool(x64_base):
        same = (base.get("n_steps") == n_steps
                and base.get("fixture", "attempt2") == fixture)
        out["f64_replicate"] = _f64_replicate_rule(
            base=base, ext=ext, S=S, freqs_all=freqs_all, committed=committed, ii=ii,
            jj_leg=jj, jj_ext=jj_ext if ("s_abs" in ext or "col_coax_driven_power" in ext) else None,
            x64_this=bool(x64_enabled), x64_base=bool(x64_base), same_fixture_and_steps=same,
        )
    return out

FIXTURE_CHOICES = ("attempt2", "attempt2_wide", "attempt3", "attempt3b")

FluxFixtureSelection = collections.namedtuple(
    "FluxFixtureSelection", ("build", "kwargs", "fixture_geom", "banner"))

def _select_fixture(t, fixture: str, n_steps: int) -> "FluxFixtureSelection":
    """(build, kwargs, fixture_geom, banner) for one ``--fixture`` label.

    ``t`` is the imported ``tests/unit/sparams/test_coax_msl_transition.py`` module: the
    fixtures, their kwargs and their geometry constants live there and are
    reused verbatim, never re-declared here.
    """
    target = t.SETTLED_RUN_RECORD["target_n_steps"]
    geom_2 = {"LX_m": t.LX_2, "LY_m": t.LY, "LZ_m": t.LZ_2,
              "junction_x_m": t.JUNCTION_X, "feed_x_m": t.FEED_X_2, "y_c_m": t.Y_C}
    if fixture == "attempt2":
        return FluxFixtureSelection(
            t._build_coax_msl_transition_sim_attempt2,
            t._attempt2_kwargs(n_steps),
            dict(geom_2),
            f"attempt2 (same junction as attempt 1, longer MSL ladder, wider "
            f"x-CPML clearance), n_steps={n_steps} (record target: {target})",
        )
    if fixture == "attempt3":
        return FluxFixtureSelection(
            t._build_coax_msl_transition_sim_attempt3,
            t._attempt2_kwargs(n_steps),
            dict(geom_2),
            f"attempt3 (#589 fix: attempt 2 with the 0.4 mm ground clearance "
            f"hole REALIZED as {t.N_GROUND_BOXES_3} half-cell PEC boxes; "
            f"pec_mask differs from attempt2 in {t.HOLE_XOR_CELLS_3} cells at "
            f"the junction node only; kwargs = _attempt2_kwargs), "
            f"n_steps={n_steps} (record target: {target})",
        )
    if fixture == "attempt3b":
        return FluxFixtureSelection(
            t._build_coax_msl_transition_sim_attempt3b,
            t._attempt3b_kwargs(n_steps),
            dict(geom_2),
            f"attempt3b (#823: attempt 3's GEOMETRY byte-for-byte -- the "
            f"builder IS attempt 3's -- with the COMPLIANT MSL ladder "
            f"msl_probe_count={t.PROBE_COUNT_3B} / start_cells="
            f"{t.PROBE_START_3B} / spacing_cells={t.PROBE_SPACING_3B}, i.e. "
            f"probes at x = 2.5 ... 9.5 mm, every one at least "
            f"{t._msl_near_field_standoff_cells(t.DX, t.H_SUB)} cells = "
            f"5*h_sub from BOTH the port feed plane and the junction; "
            f"attempt 3's ladder violates that at 2 of its 9 probes), "
            f"n_steps={n_steps} (record target: {target})",
        )
    if fixture == "attempt2_wide":
        return FluxFixtureSelection(
            t._build_coax_msl_transition_sim_attempt2_wide,
            t._attempt2_wide_kwargs(n_steps),
            {"LX_m": t.LX_2W, "LY_m": t.LY_2W, "LZ_m": t.LZ_2,
             "junction_x_m": t.JUNCTION_X_2W, "feed_x_m": t.FEED_X_2W,
             "y_c_m": t.Y_C_2W},
            f"attempt2_wide (Step B falsifier for candidate (c): junction "
            f"cells byte-identical to attempt2, LY {t.LY_2W * 1e3:.1f} mm, "
            f"junction {t.JUNCTION_X_2W * 1e3:.1f} mm from the -x CPML inner "
            f"edge, LX {t.LX_2W * 1e3:.1f} mm, feed {t.FEED_X_2W * 1e3:.1f} "
            f"mm), n_steps={n_steps}",
        )
    raise ValueError(
        f"unknown --fixture {fixture!r}; expected one of {FIXTURE_CHOICES}")
