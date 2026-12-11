from __future__ import annotations

import numpy as np

SMOOTH_STEP = 1.3

DZ_FINE = 1.0e-3

N_FINE = 40

N_COARSE = 30

DXY = 1.5e-3

B_Y = 30e-3

A_X = 4.5e-3

def _ramp(d_from: float, d_to: float) -> list[float]:
    """Geometric ramp cells strictly between two band cell sizes with
    per-step ratio <= SMOOTH_STEP. Returns [] when the direct step is
    already within SMOOTH_STEP."""
    hi, lo = max(d_from, d_to), min(d_from, d_to)
    ratio = hi / lo
    if ratio <= SMOOTH_STEP * (1 + 1e-12):
        return []
    n = int(np.ceil(np.log(ratio) / np.log(SMOOTH_STEP)))
    rho = ratio ** (1.0 / n)
    cells = [lo * rho ** i for i in range(1, n)]
    if d_from > d_to:
        cells = cells[::-1]
    return cells

def pa_profile(r: float, variant: str = "abrupt",
               dz_fine: float = DZ_FINE,
               n_fine: int = N_FINE, n_coarse: int = N_COARSE) -> np.ndarray:
    """Symmetric 5-band fine/coarse/fine/coarse/fine z profile (P-A)."""
    f = [dz_fine] * n_fine
    c = [r * dz_fine] * n_coarse
    if variant == "abrupt":
        parts = f + c + f + c + f
    elif variant == "smooth":
        up = _ramp(dz_fine, r * dz_fine)
        dn = _ramp(r * dz_fine, dz_fine)
        parts = f + up + c + dn + f + up + c + dn + f
    else:
        raise ValueError(variant)
    return np.asarray(parts, dtype=np.float64)

N_FINE_RUNWAY = 140

N_COARSE_RUNWAY = 150

K_SRC = 85

K_PRB = 100

def single_transition_profile(r: float, variant: str = "abrupt",
                              dz_fine: float = DZ_FINE) -> np.ndarray:
    f = [dz_fine] * N_FINE_RUNWAY
    c = [r * dz_fine] * N_COARSE_RUNWAY
    ramp = _ramp(dz_fine, r * dz_fine) if variant == "smooth" else []
    return np.asarray(f + ramp + c, dtype=np.float64)

def uniform_reference_profile(n_extra_fine: int = 260,
                              dz_fine: float = DZ_FINE) -> np.ndarray:
    """Uniform-fine B-run profile for the 2-run differencing: identical
    fine runway (source+probe cells bit-identical), then fine cells
    continuing far enough that the far wall's return arrives later than
    the A-run gate."""
    return np.asarray([dz_fine] * (N_FINE_RUNWAY + n_extra_fine),
                      dtype=np.float64)

PB_NXY = 32

def pb_domain_xy() -> tuple[float, float]:
    return (PB_NXY * DXY, PB_NXY * DXY)

def w5_profile() -> np.ndarray:
    """Small fine-coarse-fine multiband dz vector (distinct per-cell
    perturbations added so jnp.min(dz) has no ties — the ledger's
    min-tie subgradient caveat).

    DELIBERATELY OUTSIDE THE 1.4 CAP, and deliberately unchanged
    (review 2026-08-29). The nominal band ratio is 0.42/0.30 = 1.4 —
    exactly the cap — and the 1 % anti-tie jitter carries the realized
    max adjacent ratio to 1.419, so the lane's own
    ``nu_grading_ratio_beyond_validated_cap`` advisory (added by WP6,
    after this profile was frozen) now flags it.

    Why it stays: this is the F-S5 witness, and F-S5 tests the AD path
    (``jax.grad`` of an observable w.r.t. the profile vector vs central
    FD), not an accuracy class — the cap is a statement about
    per-transition reflection and grading dispersion, neither of which
    enters a gradient-consistency check. Its verdict is frozen phase-1
    evidence (``results/w5_ad.json``); re-cutting the profile would
    re-take a settled falsifier for a cosmetic reason. The advisory
    firing on it is the advisory working: a profile 1.4 % over the cap
    gets a line of advisory noise and runs.
    """
    base = [0.30e-3] * 5 + [0.42e-3] * 4 + [0.30e-3] * 5
    rng = np.random.default_rng(20260829)
    jitter = 1.0 + 0.01 * rng.standard_normal(len(base))
    return np.asarray(base, dtype=np.float64) * jitter
