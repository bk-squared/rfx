from __future__ import annotations

import numpy as np

C0 = 299792458.0

def s0_sy(freq: float, dt: float, dy: float, b: float):
    w = 2 * np.pi * freq
    s0 = 2 * np.sin(w * dt / 2) / (C0 * dt)
    ky = np.pi / b
    sy = 2 * np.sin(ky * dy / 2) / dy
    return s0, sy

def bloch_kz(freq: float, dt: float, dy: float, b: float, d: float) -> float:
    """Discrete propagation constant kz on a uniform-d region (real,
    propagating; raises if evanescent)."""
    s0, sy = s0_sy(freq, dt, dy, b)
    arg = d * np.sqrt(s0 ** 2 - sy ** 2) / 2
    if not (0 < arg <= 1):
        raise ValueError(f"evanescent/aliased: arg={arg}")
    return 2 * np.arcsin(arg) / d

def _inv_arrays(profile: np.ndarray):
    d = np.asarray(profile, dtype=np.float64)
    inv_h = 1.0 / d
    inv_e = np.empty_like(d)
    inv_e[0] = 1.0 / d[0]
    inv_e[1:] = 2.0 / (d[:-1] + d[1:])
    return inv_e, inv_h

def scattering(profile: np.ndarray, n_lead: int, n_tail: int,
               freq: float, dt: float, dy: float, b: float):
    """Solve the discrete scattering problem for an explicit z profile.

    `profile` must start with >= n_lead uniform cells (size d1) and end
    with >= n_tail uniform cells (size d2). Incident Bloch wave of unit
    amplitude enters from the d1 side. Returns (R, T) complex amplitude
    coefficients of the reflected (fine-side) and transmitted
    (coarse-side) Bloch waves.
    """
    d = np.asarray(profile, dtype=np.float64)
    n = len(d)
    d1, d2 = d[0], d[-1]
    assert np.allclose(d[:n_lead], d1) and np.allclose(d[-n_tail:], d2)
    inv_e, inv_h = _inv_arrays(d)
    s0, sy = s0_sy(freq, dt, dy, b)
    kz1 = bloch_kz(freq, dt, dy, b, d1)
    kz2 = bloch_kz(freq, dt, dy, b, d2)
    q1 = kz1 * d1
    q2 = kz2 * d2





    A = np.zeros((n + 2, n + 2), dtype=complex)
    rhs = np.zeros(n + 2, dtype=complex)
    gam = s0 ** 2 - sy ** 2
    for k in range(1, n - 1):
        A[k - 1, k + 1] += inv_e[k] * inv_h[k]
        A[k - 1, k] += -inv_e[k] * (inv_h[k] + inv_h[k - 1]) + gam
        A[k - 1, k - 1] += inv_e[k] * inv_h[k - 1]
    r = n - 2
    iR, iT = n, n + 1
    for k in (0, 1):
        A[r, k] = 1.0
        A[r, iR] = -np.exp(-1j * q1 * k)
        rhs[r] = np.exp(1j * q1 * k)
        r += 1
    for k in (n - 2, n - 1):
        A[r, k] = 1.0
        A[r, iT] = -np.exp(1j * q2 * (k - (n - 1)))
        r += 1




    row_scale = np.max(np.abs(A), axis=1)
    sol = np.linalg.solve(A / row_scale[:, None], rhs / row_scale)
    return sol[iR], sol[iT]

def power_rt(profile, n_lead, n_tail, freq, dt, dy, b):
    """(|R|, |T|, group-velocity-corrected |T|_power_amp) — the
    energy-normalized transmitted amplitude |T|*sqrt(vg2 dd2 /(vg1 dd1))
    is what should satisfy R^2 + T_pw^2 = 1 for a lossless junction;
    we report raw amplitudes and the flux-normalized one."""
    R, T = scattering(profile, n_lead, n_tail, freq, dt, dy, b)
    d1 = profile[0]
    d2 = profile[-1]

    def vg(dcell):
        f0 = freq
        df = freq * 1e-6
        k_p = bloch_kz(f0 + df, dt, dy, b, dcell)
        k_m = bloch_kz(f0 - df, dt, dy, b, dcell)
        return 2 * np.pi * 2 * df / (k_p - k_m)
    t_pw = abs(T) * np.sqrt(vg(d2) / vg(d1))
    return abs(R), abs(T), t_pw
