from __future__ import annotations

import numpy as np

import jax

import jax.numpy as jnp

from rfx.core.yee import MaterialArrays

from rfx.nonuniform import make_nonuniform_grid, run_nonuniform

from . import fixtures as fx

N_STEPS = 60

FD_REL_H = 1e-3

DOMINANT_FRAC = 0.05

TOL = 0.15

def loss_from_dz(dz):
    grid = make_nonuniform_grid(
        domain_xy=(0.005, 0.005), dz_profile=dz, dx=0.5e-3, cpml_layers=4)
    nx, ny, nz = grid.shape
    shape = (nx, ny, nz)
    materials = MaterialArrays(
        eps_r=jnp.ones(shape, dtype=jnp.float32),
        mu_r=jnp.ones(shape, dtype=jnp.float32),
        sigma=jnp.zeros(shape, dtype=jnp.float32),
    )
    t = jnp.arange(N_STEPS, dtype=jnp.float32) * jnp.asarray(grid.dt, jnp.float32)
    t0 = 15.0 * jnp.asarray(grid.dt, jnp.float32)
    width = 5.0 * jnp.asarray(grid.dt, jnp.float32)
    wf = jnp.exp(-(((t - t0) / width) ** 2)).astype(jnp.float32)
    out = run_nonuniform(
        grid, materials, N_STEPS,
        sources=[(nx // 2, ny // 2, nz // 2, "ez", wf)],
        probes=[(nx // 2, ny // 2, nz // 2 - 2, "ez")])
    return jnp.sum(out["time_series"] ** 2)

def measure(label: str) -> dict:
    dz0 = fx.w5_profile()
    g_ad = np.asarray(jax.grad(loss_from_dz)(jnp.asarray(dz0)), dtype=np.float64)
    g_fd = np.zeros_like(dz0)
    for k in range(len(dz0)):
        h = FD_REL_H * dz0[k]
        dzp = dz0.copy(); dzp[k] += h
        dzm = dz0.copy(); dzm[k] -= h
        g_fd[k] = (float(loss_from_dz(jnp.asarray(dzp)))
                   - float(loss_from_dz(jnp.asarray(dzm)))) / (2 * h)
    gmax = np.abs(g_fd).max()
    dominant = np.abs(g_fd) > DOMINANT_FRAC * gmax
    rel = np.abs(g_ad - g_fd) / np.maximum(np.abs(g_fd), 1e-300)
    worst = float(rel[dominant].max())
    return {
        "label": label,
        "n_cells": len(dz0), "n_dominant": int(dominant.sum()),
        "worst_dominant_rel_err": worst,
        "median_dominant_rel_err": float(np.median(rel[dominant])),
        "fs5_fired": bool(worst > TOL),
        "g_ad_dominant": g_ad[dominant].tolist(),
        "g_fd_dominant": g_fd[dominant].tolist(),
    }
