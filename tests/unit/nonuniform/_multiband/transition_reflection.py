from __future__ import annotations

import numpy as np

from rfx.nonuniform import run_nonuniform

from . import fixtures as fx

from .chain_model import bloch_kz, power_rt

from .harness import build_pec_fixture

F0 = 10e9

SIGMA_T = 64e-12

T0 = 5 * SIGMA_T

FS2_FLOOR = 3e-5

def gaussian_sine(n_steps: int, dt: float, sigma_t: float = SIGMA_T,
                  t0: float | None = None) -> np.ndarray:
    t = np.arange(n_steps) * dt
    t0 = 5 * sigma_t if t0 is None else t0
    return (np.exp(-((t - t0) / sigma_t) ** 2 / 2.0)
            * np.sin(2 * np.pi * F0 * (t - t0))).astype(np.float32)

def te10_sources(grid, k_src: int, waveform: np.ndarray):
    """Soft Ex sources over the transverse plane with the exact discrete
    TE10 sine profile (x-invariant: all physical i)."""
    ny = grid.ny
    dy = float(grid.dy)
    b = (ny - 1) * dy
    srcs = []
    for i in range(grid.nx - 1):
        for j in range(1, ny - 1):
            amp = float(np.sin(np.pi * (j * dy) / b))
            srcs.append((i, j, k_src, "ex", waveform * np.float32(amp)))
    return srcs

def dft_at(x: np.ndarray, dt: float, f: float, n0: int, n1: int) -> complex:
    n = np.arange(n0, n1)
    return complex(np.sum(x[n0:n1] * np.exp(-2j * np.pi * f * n * dt)))

def vg_of(dcell: float, dt: float, dy: float, b: float) -> float:
    df = F0 * 1e-6
    kp = bloch_kz(F0 + df, dt, dy, b, dcell)
    km = bloch_kz(F0 - df, dt, dy, b, dcell)
    return 2 * np.pi * 2 * df / (kp - km)

def run_probe(profile: np.ndarray, k_prb: int, n_steps: int, k_src: int,
              sigma_t: float = SIGMA_T, t0: float | None = None,
              b_y: float = fx.B_Y):
    grid, mats = build_pec_fixture(profile, (fx.A_X, b_y), fx.DXY)
    wf = gaussian_sine(n_steps, float(grid.dt), sigma_t, t0)
    srcs = te10_sources(grid, k_src, wf)
    out = run_nonuniform(grid, mats, n_steps, sources=srcs,
                         probes=[(1, grid.ny // 2, k_prb, "ex")])
    return grid, np.asarray(out["time_series"][:, 0], dtype=np.float64)

def w2_arm(r: float, variant: str, trace_b: np.ndarray, grid_b) -> dict:
    prof_a = fx.single_transition_profile(r, variant)
    n_steps = len(trace_b)
    grid_a, trace_a = run_probe(prof_a, fx.K_PRB, n_steps, fx.K_SRC)
    dt = float(grid_a.dt)
    assert abs(dt - float(grid_b.dt)) < 1e-20
    dy, b = float(grid_a.dy), fx.B_Y
    vg_f = vg_of(fx.DZ_FINE, dt, dy, b)

    z_src = fx.K_SRC * fx.DZ_FINE
    z_prb = fx.K_PRB * fx.DZ_FINE

    z_tr = fx.N_FINE_RUNWAY * fx.DZ_FINE
    t_r = T0 + (2 * z_tr - z_src - z_prb) / vg_f
    t_s = T0 + (z_src + 2 * z_tr - z_prb) / vg_f

    l_coarse = float(prof_a.sum()) - z_tr
    vg_c = vg_of(float(prof_a[-1]), dt, dy, b)
    t_f = T0 + (z_tr - z_src) / vg_f + 2 * l_coarse / vg_c + (z_tr - z_prb) / vg_f
    gate_end = min(t_s, t_f) - 4 * SIGMA_T
    assert t_r + 4 * SIGMA_T < gate_end, (t_r, t_s, t_f)

    diff = trace_a - trace_b
    n_gate = int(gate_end / dt)
    refl = dft_at(diff, dt, F0, 0, n_gate)
    t_echo_prb = T0 + (z_src + z_prb) / vg_f
    t_inc_end = min(T0 + (z_prb - z_src) / vg_f + 8 * SIGMA_T,
                    t_echo_prb - 4 * SIGMA_T)
    inc = dft_at(trace_b, dt, F0, 0, int(t_inc_end / dt))
    r_meas = abs(refl) / abs(inc)
    r_model, t_model, _ = power_rt(prof_a, 20, 20, F0, dt, dy, b)
    window = max(3.0 * r_model, FS2_FLOOR)
    return {
        "r": r, "variant": variant,
        "R_meas": r_meas, "R_meas_db": 20 * np.log10(max(r_meas, 1e-300)),
        "R_model": float(r_model), "window": float(window),
        "fs2_fired": bool(r_meas > window) if r <= 1.4 else None,
        "in_envelope_claim": r <= 1.4,
        "gates_ns": {"t_r": t_r * 1e9, "t_s": t_s * 1e9, "t_f": t_f * 1e9,
                     "gate_end": gate_end * 1e9},
    }
