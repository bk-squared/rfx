from __future__ import annotations

import jax.numpy as jnp

import numpy as np

from rfx.core.yee import MaterialArrays

from rfx.nonuniform import make_nonuniform_grid, run_nonuniform

N_CORE, N_THIN, N_AIR = 20, 4, 20

T_CORE, H0, T_AIR = 14e-3, 2e-3, 14e-3

L_Z = 2 * T_CORE + H0 + T_AIR

A_X, B_Y = 30e-3, 3e-3

DXY = 0.5e-3

DOMAIN_XY = (A_X, B_Y)

PARAMS0 = (2e-3, 3.0, 4.3)

PARAM_NAMES = ("h_thin", "eps_thin", "eps_core")

K_IFACE = (N_CORE, N_CORE + N_THIN, 2 * N_CORE + N_THIN)

K_SRC = N_CORE + N_THIN

K_PRB_L1 = N_CORE

N_CELLS = 2 * N_CORE + N_THIN + N_AIR

N1_STEPS = 120

def stackup(params):
    """params = (h_thin, eps_thin, eps_core) -> (dz [64], eps_node [65]).

    Pure jnp, smooth in every entry, topology fixed. The node eps is the
    dual-cell average (the fill fraction of the dual cell centred on the
    node); the last node is the bounding / PEC node."""
    p = jnp.asarray(params)
    h, et, ec = p[0], p[1], p[2]
    d_thin = h / N_THIN
    d_core = (T_CORE - (h - H0) / 2.0) / N_CORE
    d_air = jnp.asarray(T_AIR / N_AIR, p.dtype)
    dz = jnp.concatenate([jnp.full((N_CORE,), d_core), jnp.full((N_THIN,), d_thin),
                          jnp.full((N_CORE,), d_core), jnp.full((N_AIR,), d_air)])
    eps_cell = jnp.concatenate([jnp.full((N_CORE,), ec), jnp.full((N_THIN,), et),
                                jnp.full((N_CORE,), ec), jnp.full((N_AIR,), 1.0, p.dtype)])
    return dz, dual_eps_from_cells(dz, eps_cell)

def dual_eps_from_cells(dz, eps_cell):
    """Node eps (len N + 1) from cell eps and cell sizes: dual-cell average
    at interior nodes, the end cells' eps at the two end nodes."""
    inner = (eps_cell[:-1] * dz[:-1] + eps_cell[1:] * dz[1:]) / (dz[:-1] + dz[1:])
    return jnp.concatenate([eps_cell[:1], inner, eps_cell[-1:]])

def declared_jacobian_h() -> np.ndarray:
    return np.asarray([-1.0 / (2 * N_CORE)] * N_CORE + [1.0 / N_THIN] * N_THIN
                      + [-1.0 / (2 * N_CORE)] * N_CORE + [0.0] * N_AIR)

def _layout(domain_xy, dx):
    nx_cells = int(round(domain_xy[0] / dx))
    ny_cells = int(round(domain_xy[1] / dx))
    i1, i2 = nx_cells // 3, 2 * nx_cells // 3
    j = ny_cells // 2
    return i1, i2, j

def _materials(grid, eps_node):
    shape = grid.shape
    eps = jnp.broadcast_to(eps_node.astype(jnp.float32)[None, None, :], shape)
    return MaterialArrays(eps_r=eps, mu_r=jnp.ones(shape, jnp.float32),
                          sigma=jnp.zeros(shape, jnp.float32))

def _w5_waveform(n_steps: int):
    n = jnp.arange(n_steps, dtype=jnp.float32)
    return jnp.exp(-(((n - 15.0) / 5.0) ** 2)).astype(jnp.float32)

def _run(dz, eps_node, n_steps, waveform, k_prb, domain_xy, dx, checkpoint_every=None):
    grid = make_nonuniform_grid(domain_xy=domain_xy, dz_profile=dz, dx=dx, cpml_layers=0)
    i1, i2, j = _layout(domain_xy, dx)
    wf = waveform(n_steps, grid.dt)
    out = run_nonuniform(grid, _materials(grid, eps_node), n_steps,
                         sources=[(i1, j, K_SRC, "ey", wf), (i2, j, K_SRC, "ey", wf)],
                         probes=[(i1, j, k_prb, "ey")],
                         checkpoint_every=checkpoint_every)
    return out["time_series"][:, 0], grid.dt

def l1_from_dz_eps(dz, eps_node, n_steps=N1_STEPS, domain_xy=DOMAIN_XY, dx=DXY):
    ts, _ = _run(dz, eps_node, n_steps, lambda n, dt: _w5_waveform(n), K_PRB_L1, domain_xy, dx)
    return jnp.sum(ts ** 2)

def l1_factory(n_steps=N1_STEPS, domain_xy=DOMAIN_XY, dx=DXY):
    def loss(params):
        dz, eps_node = stackup(params)
        return l1_from_dz_eps(dz, eps_node, n_steps, domain_xy, dx)
    return loss
