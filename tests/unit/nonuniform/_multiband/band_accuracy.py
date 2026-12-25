from __future__ import annotations

import warnings

import numpy as np

import jax.numpy as jnp

from scipy.optimize import brentq

from rfx import Box, GaussianPulse, Simulation

from rfx.auto_config import _make_dz_profile

from rfx.core.yee import MaterialArrays

from rfx.nonuniform import make_band_profile, make_nonuniform_grid, run_nonuniform

from .analytic_dispersion import C0, operator_eigenvalues

DF0 = 0.5e-3

DC0 = 0.7e-3

DXY0 = 0.25e-3

R_CAP = 1.4

T_CORE, T_THIN, T_AIR = 14e-3, 2e-3, 14e-3

A1_EDGES = [0.0, T_CORE, T_CORE + T_THIN, 2 * T_CORE + T_THIN,
            2 * T_CORE + T_THIN + T_AIR]

A1_EPS = [4.3, 3.0, 4.3, 1.0]

L_Z = A1_EDGES[-1]

A1_A_X = 30e-3

A1_B_Y = 3e-3

A1_M_X = 1

F_TRUE_DECLARED = 10_561_719_600.896

A1_FEATS = [(0.0, T_CORE, 4.3), (T_CORE, T_CORE + T_THIN, 3.0),
            (T_CORE + T_THIN, 2 * T_CORE + T_THIN, 4.3)]

Z_SRC = 16e-3

Z_PRB = 30e-3

FD_REL_H = 1e-3

AD1_DOMAIN_XY = (6e-3, 3e-3)

AD1_DX = 0.5e-3

AD1_SRC = (6, 3, 12)

AD1_PRB = (6, 3, 10)

A1_INTERFACE_TABLE = {
    ("uc", 0.5): (3.0, 4.3, 1.0), ("uc", 1.0): (3.0, 4.3, 1.0),
    ("uc", 2.0): (3.0, 4.3, 1.0),
    ("mb", 0.5): (3.0, 4.3, 1.0), ("mb", 1.0): (3.0, 4.3, 1.0),
    ("mb", 2.0): (3.0, 4.3, 1.0),
    ("az", 0.5): (3.0, 4.3, 1.0), ("az", 1.0): (3.0, 4.3, 1.0),
    ("az", 2.0): (3.0, 4.3, 1.0),
}

AD1_EPS_PATTERN = [4.3] * 10 + [3.0] * 2 + [4.3] * 11 + [1.0] * 10

CELL_TOL = 1e-12

DEFAULT_OUT = "multiband_results/w7_accuracy_ad.json"

RESULTS_DIR = "multiband_results/"

def lse_det(f: float, kx2: float, edges, eps) -> float:
    """psi(L) for psi(0) = 0, psi'(0) = 1 propagated through the stack.

    psi'' + (eps_i k0^2 - kx^2) psi = 0 per layer, psi and psi' continuous
    (Ey and Hx tangential, mu = 1), PEC at both ends. The 2 x 2 propagator
    is entire in q^2, so evanescent layers are handled by the complex sqrt
    and psi(L) is real.
    """
    k0 = 2 * np.pi * f / C0
    psi, dpsi = 0.0 + 0j, 1.0 + 0j
    for i in range(len(eps)):
        d = edges[i + 1] - edges[i]
        q = np.sqrt(eps[i] * k0 ** 2 - kx2 + 0j)
        c = np.cos(q * d)
        s = np.sin(q * d) / q if abs(q) > 1e-30 else d
        psi, dpsi = c * psi + s * dpsi, -q * q * s * psi + c * dpsi
    return float(psi.real)

def root_near(fn, f_guess: float, rel_span: float = 0.03, n: int = 400) -> float:
    """The root of fn nearest f_guess inside +-rel_span (sign scan + Brent)."""
    fs = np.linspace(f_guess * (1 - rel_span), f_guess * (1 + rel_span), n)
    v = np.array([fn(f) for f in fs])
    best = None
    for i in range(n - 1):
        if v[i] * v[i + 1] < 0:
            r = brentq(fn, fs[i], fs[i + 1], xtol=1e-6, rtol=1e-15, maxiter=200)
            if best is None or abs(r - f_guess) < abs(best - f_guess):
                best = r
    if best is None:
        raise RuntimeError(f"no root of the determinant within {rel_span:.0%} of {f_guess}")
    return best

def a1_f_true() -> float:
    kx2 = (A1_M_X * np.pi / A1_A_X) ** 2
    return root_near(lambda f: lse_det(f, kx2, A1_EDGES, A1_EPS), F_TRUE_DECLARED)

def a1_uc(s: float) -> np.ndarray:
    df = DF0 * s
    n = int(round(L_Z / df))
    assert abs(n * df - L_Z) < CELL_TOL
    return np.full(n, df, np.float64)

def a1_mb(s: float) -> np.ndarray:
    df, dc = DF0 * s, DC0 * s
    return np.asarray(make_band_profile(A1_EDGES, [dc, df, dc, dc],
                                        protected=[False, True, False, False],
                                        max_ratio=R_CAP), np.float64)

def a1_az(s: float) -> np.ndarray:
    return np.asarray(_make_dz_profile(A1_FEATS, L_Z, DC0 * s), np.float64)

def a1_profile(arm: str, s: float) -> np.ndarray:
    return {"uc": a1_uc, "mb": a1_mb, "az": a1_az}[arm](s)

def cell_eps(prof: np.ndarray, edges, eps) -> np.ndarray:
    """eps of every CELL by its midpoint (no cell straddles an interface)."""
    zn = np.concatenate([[0.0], np.cumsum(prof)])
    out = np.empty(len(prof))
    for k in range(len(prof)):
        zc = 0.5 * (zn[k] + zn[k + 1])
        hit = [eps[i] for i in range(len(eps)) if edges[i] <= zc < edges[i + 1]]
        out[k] = hit[0] if hit else eps[-1]
    return out

def dual_eps_nodes(prof: np.ndarray, edges=A1_EDGES, eps=A1_EPS) -> np.ndarray:
    """Dual-cell average at every interior node (note 1b); end nodes take
    their cell's eps (they are PEC for Ey anyway). Length N + 1."""
    ce = cell_eps(prof, edges, eps)
    n = len(prof)
    out = np.ones(n + 1)
    out[0] = ce[0]
    out[n] = ce[-1]
    for k in range(1, n):
        out[k] = (ce[k - 1] * prof[k - 1] + ce[k] * prof[k]) / (prof[k - 1] + prof[k])
    return out

def f32_values(arr) -> np.ndarray:
    """The float64 image of the float32 values the solver actually sees."""
    return np.asarray(np.asarray(arr, np.float32), np.float64)

def a1_production_column(prof: np.ndarray, s: float, f_true: float | None = None,
                         interface_eps: str = "sampled") -> dict:
    """The eps column the PRODUCTION path assembles for this profile (note
    1a): ``Simulation(boundary="pec", dz_profile=prof)`` with three ``Box``
    entries filling [0, 14), [14, 16), [16, 30) mm on the A1 transverse box,
    ``_build_nonuniform_grid`` + ``_assemble_materials_nu``, the column read
    at the central (i, j). Reported exactly as assembled (float32 values)."""
    f_true = a1_f_true() if f_true is None else f_true
    dx = DXY0 * s
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        sim = Simulation(freq_max=2 * f_true, domain=(A1_A_X, A1_B_Y, L_Z),
                         boundary="pec", dx=dx, dz_profile=np.asarray(prof, np.float64),
                         interface_eps=interface_eps)
        sim.add_material("w7_core", eps_r=4.3)
        sim.add_material("w7_thin", eps_r=3.0)
        sim.add(Box((0.0, 0.0, A1_EDGES[0]), (A1_A_X, A1_B_Y, A1_EDGES[1])), material="w7_core")
        sim.add(Box((0.0, 0.0, A1_EDGES[1]), (A1_A_X, A1_B_Y, A1_EDGES[2])), material="w7_thin")
        sim.add(Box((0.0, 0.0, A1_EDGES[2]), (A1_A_X, A1_B_Y, A1_EDGES[3])), material="w7_core")
        grid = sim._build_nonuniform_grid()
        mats, _, _, pec_mask, *_ = sim._assemble_materials_nu(grid)
    if interface_eps == "dual_average":
        from rfx.geometry.rasterize_grid import unpadded_high_walls
        from rfx.runners.nonuniform import assemble_interface_eps_nu
        eps = np.asarray(assemble_interface_eps_nu(
            sim, grid, mats, pec_mask=pec_mask, high_wall=unpadded_high_walls(grid))[1], np.float64)
    else:
        eps = np.asarray(mats.eps_r, np.float64)
    col = eps[grid.nx // 2, grid.ny // 2, :]
    zn = np.concatenate([[0.0], np.cumsum(np.asarray(prof, np.float64))])
    table = {}
    for z in (A1_EDGES[1], A1_EDGES[2], A1_EDGES[3]):
        k = int(np.argmin(np.abs(zn - z)))
        table[f"{z*1e3:.0f}mm"] = {"k": k, "node_coord_repr": repr(float(zn[k])),
                                   "eps": float(col[k]), "node_err_m": float(abs(zn[k] - z))}
    return {"column": col.tolist(), "grid_shape": list(grid.shape),
            "interface_table": table,
            "interior_transversely_uniform": bool(np.all(eps[:-1, :-1, :] == col[None, None, :])),
            "warnings": sorted({str(x.message)[:200] for x in w})}

def a1_key(arm: str, s: float, rule: str) -> str:
    return f"{arm}|{s:g}|{rule}"

def fit_line(points):
    """LS fit of log10|e| = p log10 h + b over (h, |e|) points."""
    h = np.log10([p[0] for p in points])
    e = np.log10([p[1] for p in points])
    p, b = np.polyfit(h, e, 1)
    return float(p), float(b)

def _ad_waveform(n_steps: int, dt):
    """The W5 pulse: exp(-((t - 15 dt) / (5 dt))^2)."""
    dt32 = jnp.asarray(dt, jnp.float32)
    t = jnp.arange(n_steps, dtype=jnp.float32) * dt32
    return jnp.exp(-(((t - 15.0 * dt32) / (5.0 * dt32)) ** 2)).astype(jnp.float32)

def _vacuum(shape):
    return MaterialArrays(eps_r=jnp.ones(shape, jnp.float32), mu_r=jnp.ones(shape, jnp.float32),
                          sigma=jnp.zeros(shape, jnp.float32))

def ad1_loss_factory(eps_col, n_steps: int):
    eps_col = jnp.asarray(np.asarray(eps_col, np.float64), jnp.float32)

    def loss(dz):
        grid = make_nonuniform_grid(domain_xy=AD1_DOMAIN_XY, dz_profile=dz, dx=AD1_DX, cpml_layers=0)
        shape = grid.shape
        mats = _vacuum(shape)._replace(eps_r=jnp.broadcast_to(eps_col[None, None, :], shape))
        wf = _ad_waveform(n_steps, grid.dt)
        out = run_nonuniform(grid, mats, n_steps,
                             sources=[(*AD1_SRC, "ey", wf)], probes=[(*AD1_PRB, "ey")])
        return jnp.sum(out["time_series"] ** 2)
    return loss
