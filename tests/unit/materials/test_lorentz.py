"""Tests for Lorentz/Drude dispersive materials via ADE.

Validates:
1. Coefficients match hand-computed values
2. Drude / Lorentz pole constructors
3. Energy bounded (no ADE instability)
4. Integration with the simulation runner (Lorentz-only + mixed Debye/Lorentz)
5. Poles stay scoped to their own material

The dispersive ε(ω) itself — that the Lorentz ADE reproduces the analytic
Lorentz permittivity, hence the below-resonance phase-velocity slowdown — is
NOT re-measured here. It is validated end-to-end (FDTD broadband R(f) of an
in-band-resonant Lorentz slab vs a rigorous transfer-matrix oracle fed the
identical ε(ω)) in
``tests/oracle/test_dispersive_fresnel_validation.py::test_dispersive_fresnel_lorentz``
(``slow_physics`` opt-in lane). A time-domain "slows propagation" gate is
deliberately NOT kept here: on a small PEC-walled cavity the pulse-arrival
peak is dominated by wall reflections (a domain-size-dependent artifact — the
global-argmax ratio measured 1.97× at nx=200 but 0.71× at nx=400), while the
true reflection-immune leading-edge slowdown is only ~1.19× — too weak to
gate. This file pins the ADE coefficient / stability / runner mechanics only.
"""

from rfx.geometry.rasterize_grid import unpadded_high_walls

import numpy as np
import jax.numpy as jnp

from rfx.api import Simulation
from rfx.grid import Grid, C0
from rfx.core.yee import init_state, init_materials, EPS_0, MU_0
from rfx.stepping.yee import update_h
from rfx.boundaries.pec import apply_pec
from rfx.geometry.csg import Box
from rfx.materials.lorentz import LorentzPole, drude_pole, lorentz_pole, init_lorentz
from rfx.stepping.poles import update_e_lorentz
from rfx.materials.debye import DebyePole, init_debye


def _total_energy(state, dx):
    e_sq = jnp.sum(state.ex**2 + state.ey**2 + state.ez**2)
    h_sq = jnp.sum(state.hx**2 + state.hy**2 + state.hz**2)
    return float(0.5 * EPS_0 * e_sq * dx**3 + 0.5 * MU_0 * h_sq * dx**3)


def test_lorentz_coefficients():
    """Verify ADE coefficients match hand-computed values.
    The c coefficient is per E component.
    """
    shape = (5, 5, 5)
    dt = 1e-12
    COEFFICIENT_RESONANCE_HZ = 10e9
    omega_0 = 2 * np.pi * COEFFICIENT_RESONANCE_HZ
    DAMPING_PER_SECOND = 1e9
    delta = DAMPING_PER_SECOND
    DIELECTRIC_STRENGTH = 3.0
    kappa = DIELECTRIC_STRENGTH * omega_0**2

    materials = init_materials(shape)
    poles = [LorentzPole(omega_0=omega_0, delta=delta, kappa=kappa)]
    coeffs, lstate = init_lorentz(poles, materials, dt, high_wall=(False, False, False))

    denom = 1.0 + delta * dt
    a_exp = 2.0 * delta * dt / denom
    b_exp = omega_0**2 * dt**2 / denom
    c_exp = EPS_0 * kappa * dt**2 / denom

    assert abs(float(coeffs.damping[0, 2, 2, 2]) - a_exp) < 1e-6
    assert abs(float(coeffs.restoring[0, 2, 2, 2]) - b_exp) < 1e-6
    for comp in range(3):
        assert abs(float(coeffs.c[comp][0, 2, 2, 2]) - c_exp) / abs(c_exp) < 1e-4

    assert float(jnp.max(jnp.abs(lstate.px))) == 0.0
    assert float(jnp.max(jnp.abs(lstate.vx))) == 0.0

    print(f"\nLorentz coefficients (ω₀={omega_0:.2e}, δ={delta:.2e}):")
    print(f"  a={a_exp:.6f}, b={b_exp:.6f}, c={c_exp:.4e}")


def test_drude_pole_constructor():
    """drude_pole should set omega_0=0 and delta=gamma/2."""
    omega_p = 2 * np.pi * 100e9
    gamma = 1e12
    pole = drude_pole(omega_p, gamma)

    assert pole.omega_0 == 0.0
    assert abs(pole.delta - gamma / 2.0) < 1e-6
    assert abs(pole.kappa - omega_p**2) < 1.0

    print(f"\nDrude pole: ω₀={pole.omega_0}, δ={pole.delta:.4e}, κ={pole.kappa:.4e}")


def test_lorentz_pole_constructor():
    """lorentz_pole should compute kappa = Δε·ω₀²."""
    delta_eps = 3.0
    omega_0 = 2 * np.pi * 10e9
    d = 1e9
    pole = lorentz_pole(delta_eps, omega_0, d)

    assert abs(pole.omega_0 - omega_0) < 1.0
    assert abs(pole.delta - d) < 1e-6
    assert abs(pole.kappa - delta_eps * omega_0**2) / (delta_eps * omega_0**2) < 1e-6


def test_lorentz_energy_bounded():
    """Lorentz ADE should not produce energy growth."""
    shape = (20, 20, 20)
    dx = 0.002
    dt = 0.99 * dx / (C0 * np.sqrt(3))

    ENERGY_RESONANCE_HZ = 10e9
    omega_0 = 2 * np.pi * ENERGY_RESONANCE_HZ
    MODERATE_DAMPING_PER_SECOND = 5e9
    delta = MODERATE_DAMPING_PER_SECOND
    kappa = 2.0 * omega_0**2

    materials = init_materials(shape)
    materials = materials._replace(
        eps_r=jnp.full(shape, 2.0, dtype=jnp.float32)
    )
    poles = [LorentzPole(omega_0=omega_0, delta=delta, kappa=kappa)]
    coeffs, lstate = init_lorentz(poles, materials, dt, high_wall=(False, False, False))

    Lx = (shape[0] - 1) * dx
    Ly = (shape[1] - 1) * dx
    x = np.arange(shape[0]) * dx
    y = np.arange(shape[1]) * dx
    ez_init = np.sin(np.pi * x[:, None, None] / Lx) * \
              np.sin(np.pi * y[None, :, None] / Ly) * \
              np.ones((1, 1, shape[2]))

    state = init_state(shape)
    state = state._replace(ez=jnp.array(ez_init, dtype=jnp.float32))
    initial_energy = _total_energy(state, dx)

    n_steps = 500
    max_energy = initial_energy
    for step in range(n_steps):
        state = update_h(state, materials, dt, dx, high_wall=(False, False, False))
        state, lstate = update_e_lorentz(state, coeffs, lstate, dt, dx)
        state = apply_pec(state)

        if step % 100 == 0 or step == n_steps - 1:
            final_energy = _total_energy(state, dx)
            assert np.isfinite(final_energy), f"Nonfinite energy at step {step}"
            max_energy = max(max_energy, final_energy)

    print("\nLorentz energy stability:")
    print(f"  Initial: {initial_energy:.4e}, Max: {max_energy:.4e}, Final: {final_energy:.4e}")

    assert max_energy < initial_energy * 2.0, \
        f"Energy grew: max={max_energy:.4e} > 2× initial={initial_energy:.4e}"


def test_lorentz_simulation_runner():
    """Lorentz dispersion works through the compiled simulation runner."""
    from rfx.simulation import run, make_source, SimResult

    grid = Grid(freq_max=15e9, domain=(0.02, 0.02, 0.02))
    materials = init_materials(grid.shape)

    omega_0 = 2 * np.pi * 10e9
    poles = [LorentzPole(omega_0=omega_0, delta=5e9, kappa=1.0 * omega_0**2)]
    lorentz = init_lorentz(poles, materials, grid.dt, high_wall=unpadded_high_walls(grid))

    from rfx.sources.sources import GaussianPulse
    center = (0.01, 0.01, 0.01)
    pulse = GaussianPulse(f0=7.5e9, bandwidth=0.8)
    n_steps = 50
    src = make_source(grid, center, "ez", pulse, n_steps)

    result = run(grid, materials, n_steps, lorentz=lorentz, sources=[src])

    assert isinstance(result, SimResult)
    assert result.state.ex.shape == grid.shape
    print(f"\nLorentz simulation runner: {n_steps} steps OK, shape={grid.shape}")


def test_mixed_debye_and_lorentz_runner():
    """A simulation with both Debye and Lorentz dispersion should run."""
    from rfx.simulation import run, make_source, SimResult

    grid = Grid(freq_max=12e9, domain=(0.02, 0.02, 0.02))
    materials = init_materials(grid.shape)
    materials = materials._replace(
        eps_r=jnp.full(grid.shape, 2.0, dtype=jnp.float32)
    )

    debye = init_debye(
        [DebyePole(delta_eps=1.5, tau=8e-12)],
        materials,
        grid.dt,
     high_wall=unpadded_high_walls(grid))
    lorentz = init_lorentz(
        [LorentzPole(omega_0=2 * np.pi * 9e9, delta=2e9, kappa=(2 * np.pi * 9e9) ** 2)],
        materials,
        grid.dt,
     high_wall=unpadded_high_walls(grid))

    from rfx.sources.sources import GaussianPulse

    src = make_source(
        grid,
        (0.01, 0.01, 0.01),
        "ez",
        GaussianPulse(f0=6e9, bandwidth=0.8),
        40,
    )
    result = run(grid, materials, 40, debye=debye, lorentz=lorentz, sources=[src])

    assert isinstance(result, SimResult)
    assert float(jnp.max(jnp.abs(result.state.ez))) > 0.0


def test_lorentz_poles_stay_scoped_to_their_material():
    """Distinct Lorentz poles should only apply inside their own materials.
    The c coefficient is per E component.
    """
    pole_a = lorentz_pole(1.0, 2 * np.pi * 3e9, 1e8)
    pole_b = lorentz_pole(2.0, 2 * np.pi * 5e9, 2e8)

    sim = Simulation(freq_max=8e9, domain=(0.02, 0.01, 0.01), boundary="pec")
    sim.add_material("mat_a", eps_r=2.0, lorentz_poles=[pole_a])
    sim.add_material("mat_b", eps_r=2.5, lorentz_poles=[pole_b])
    sim.add(Box((0.000, 0.000, 0.000), (0.009, 0.010, 0.010)), material="mat_a")
    sim.add(Box((0.011, 0.000, 0.000), (0.020, 0.010, 0.010)), material="mat_b")

    grid = sim._build_grid()
    _, _, lorentz = sim._build_materials(grid)
    coeffs, _ = lorentz

    mask_a = Box((0.000, 0.000, 0.000), (0.009, 0.010, 0.010)).mask(grid)
    mask_b = Box((0.011, 0.000, 0.000), (0.020, 0.010, 0.010)).mask(grid)
    ia = tuple(np.argwhere(np.array(mask_a))[0])
    ib = tuple(np.argwhere(np.array(mask_b))[0])

    for comp in range(3):
        c = coeffs.c[comp]
        assert float(c[0][ia]) > 0.0
        assert float(c[1][ia]) == 0.0
        assert float(c[0][ib]) == 0.0
        assert float(c[1][ib]) > 0.0


def test_a_direct_call_returns_whole_grid_coefficients():
    shape = (12, 8, 8)
    mask = jnp.zeros(shape, dtype=bool).at[6:9, 2:5, 2:5].set(True)
    coeffs, _ = init_lorentz([lorentz_pole(2.0, 2 * np.pi * 4e9, 1e9)], init_materials(shape), 1e-12,
                             mask=mask, high_wall=(False, False, False))
    assert coeffs.damping.shape == coeffs.restoring.shape == (1, *shape)
    assert all(c.shape == (1, *shape) for c in coeffs.c)
    assert float(coeffs.c[2][0, 1, 1, 1]) == 0.0
    assert float(coeffs.c[2][0, 7, 3, 3]) > 0.0
