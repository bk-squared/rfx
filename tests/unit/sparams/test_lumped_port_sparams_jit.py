"""JIT-integrated lumped-port S-parameter path (issue #72).

Validates the AD-friendly `Simulation.forward(port_s11_freqs=...)` path
introduced for issue #72:

1. PEC cavity (lossless) → |S11| ≈ 1 in the source bandwidth.
2. JIT path agrees with the same record accumulated by a Python loop.
3. `jax.grad` flows through `minimize_s11_at_freq_wave_decomp` to
   `eps_override` (the optimisation use case from issue #72).
"""

from __future__ import annotations

from rfx.geometry.rasterize_grid import unpadded_high_walls

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx.api import Simulation
from rfx.sources.sources import GaussianPulse


def _build_cavity_sim():
    """Closed PEC box with a single lumped port at the centre."""
    a, b, d = 0.05, 0.05, 0.025
    sim = Simulation(
        freq_max=5e9,
        domain=(a, b, d),
        dx=2.5e-3,
        boundary="pec",
    )
    sim.add_port(
        position=(a / 2, b / 2, d / 2),
        component="ez",
        impedance=50.0,
        waveform=GaussianPulse(f0=3e9, bandwidth=0.8, amplitude=1.0),
    )
    return sim


def test_pec_cavity_s11_magnitude_near_one():
    """Closed PEC cavity → all power reflected → |S11| ≈ 1 in band.

    A lossless box seen through a port has a purely reactive input impedance,
    so |S11| = 1 at every frequency. Before the lumped S-matrix became the
    wire decomposition at one live cell (PR 1162) this port read 0.93 at
    3 GHz, off resonance, independent of record length (#1196). Measured on
    the fixed extraction (VESSL 369367263684): 0.979 ... 0.9996 over the band
    at the test's 60 periods, 0.9931 ... 0.9994 at 960 (the 4.125 GHz point
    sits next to the TM110 at 4.24 GHz and needs the longer record).
    """
    sim = _build_cavity_sim()
    freqs = jnp.linspace(1.5e9, 4.5e9, 9, dtype=jnp.float32)

    result = sim.forward(
        num_periods=60,
        port_s11_freqs=freqs,
        skip_preflight=True,
    )

    s11 = np.array(result.s_params[0, 0])
    mag = np.abs(s11)
    assert np.all(mag > 0.85), f"|S11| dropped below 0.85 in band: {mag}"
    assert np.all(mag < 1.10), f"|S11| > 1.10 (unphysical overshoot): {mag}"


def test_jit_path_matches_python_loop_extractor():
    """The compiled record and a Python loop over the same steps give one S11 from the voltage and the drive."""
    from rfx.grid import Grid
    from rfx.core.yee import init_state, init_materials
    from rfx.stepping.yee import update_e, update_h
    from rfx.boundaries.pec import apply_pec
    from rfx.sources.sources import LumpedPort, setup_lumped_port, apply_lumped_port
    from rfx.measurement.port_waves import power_wave_matrix
    from rfx.measurement.probes import _eager_drives
    from rfx.probes.probes import (
        init_sparam_probe, update_lumped_drive_ref_probe,
        update_sparam_probe,
    )

    a, b, d = 0.05, 0.05, 0.025
    pulse = GaussianPulse(f0=3e9, bandwidth=0.8, amplitude=1.0)
    grid = Grid(freq_max=5e9, domain=(a, b, d), dx=2.5e-3, cpml_layers=0)
    port_pos = (a / 2, b / 2, d / 2)
    port = LumpedPort(
        position=port_pos, component="ez",
        impedance=50.0, excitation=pulse,
    )

    materials = init_materials(grid.shape)
    materials = setup_lumped_port(grid, port, materials)

    freqs = jnp.linspace(1.5e9, 4.5e9, 9, dtype=jnp.float32)
    n_steps = grid.num_timesteps(num_periods=60)
    sprobe = init_sparam_probe(grid, port, freqs, dft_total_steps=n_steps)
    state = init_state(grid.shape)
    dt, dx = grid.dt, grid.dx

    for n in range(n_steps):
        t = n * dt
        state = update_h(state, materials, dt, dx, high_wall=unpadded_high_walls(grid))
        state = update_e(state, materials, dt, dx, high_wall=unpadded_high_walls(grid))
        state = apply_pec(state)
        sprobe = update_lumped_drive_ref_probe(sprobe, state, grid, port, dt)
        state = apply_lumped_port(state, grid, port, t, materials)
        sprobe = update_sparam_probe(sprobe, state, grid, port, dt)

    source, average = _eager_drives([port], freqs, dt, n_steps, jnp.float32)
    s11_loop = power_wave_matrix(np.asarray(sprobe.v_dft)[None, None], source, [50.], average)[0, 0]

    sim = _build_cavity_sim()
    result = sim.forward(
        num_periods=60,
        port_s11_freqs=freqs,
        skip_preflight=True,
    )
    s11_jit = np.array(result.s_params[0, 0])

    diff = np.abs(s11_jit - s11_loop)
    assert np.max(diff) < 2e-3, (
        f"JIT vs Python-loop disagree more than 0.002: "
        f"max_diff={np.max(diff):.4f}, jit={s11_jit}, loop={s11_loop}"
    )


def test_gradient_flows_through_wave_decomp_objective():
    """`jax.grad` of the new objective wrt `eps_override` returns a finite gradient."""
    from rfx.optimize_objectives import minimize_s11_at_freq_wave_decomp

    sim = _build_cavity_sim()
    freqs = jnp.linspace(2.0e9, 4.0e9, 5, dtype=jnp.float32)
    target = 3.0e9
    obj = minimize_s11_at_freq_wave_decomp(target_freq=target, port_idx=0)

    grid = sim._build_grid()
    eps_base = jnp.ones(grid.shape, dtype=jnp.float32)

    GRADIENT_FINITE_RECORD_PERIODS = 20

    def loss_fn(eps_arr):
        result = sim.forward(
            eps_override=eps_arr,
            num_periods=GRADIENT_FINITE_RECORD_PERIODS,
            port_s11_freqs=freqs,
            skip_preflight=True,
        )
        return obj(result)

    grad_fn = jax.grad(loss_fn)
    g = grad_fn(eps_base)
    g_np = np.array(g)
    assert np.all(np.isfinite(g_np)), "gradient contains NaN/Inf"
    assert np.linalg.norm(g_np) > 0.0, "gradient is identically zero"
