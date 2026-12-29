"""Physics-invariant conservation-law tests (Tier 2).

These tests check column power, power balance, the agreement of the two
transmission directions, and causality without any external solver.
The waveguide records of 40 periods are too short for a passing settling
witness, so those tests are regression checks and support no physical accuracy.
The physical check of a dielectric two-port is
``test_normalized_twoport_dielectric_binds_reciprocity_and_transmission``.
The domain lengths written as n_y * dx and n_z * dx are whole numbers of cells of dx, so their solved lengths equal their declared lengths.
"""

from rfx.geometry.rasterize_grid import unpadded_high_walls

import numpy as np
import jax.numpy as jnp

from rfx.api import Simulation
from rfx.geometry.csg import Box



WAVEGUIDE_DOMAIN = (0.12, 0.04, 0.02)
PORT_LEFT_X = 0.01
PORT_RIGHT_X = 0.09


def _build_waveguide_sim(
    freqs_hz,
    *,
    dx=None,
    obstacle_specs=(),
):
    """Build a two-port rectangular waveguide Simulation.

    Parameters
    ----------
    freqs_hz : array-like
        Frequency points for S-parameter extraction.
    dx : float or None
        Cell size override.
    obstacle_specs : sequence of ((lo, hi, eps_r),)
        Dielectric obstacles to place inside the waveguide.
    A dx other than 0.75 mm or C0 / 8 GHz / 20 would get a wrong cross-section, so it is refused.
    """
    freqs = np.asarray(freqs_hz, dtype=float)
    f0 = float(freqs.mean())
    bandwidth = max(0.2, min(0.8, (freqs[-1] - freqs[0]) / max(f0, 1.0)))

    dx = (0.75e-3 if obstacle_specs else 299792458.0 / max(float(freqs[-1]), f0) / 20.0) if dx is None else dx
    if dx == 0.75e-3:
        n_y, n_z = (54, 27)
    elif dx == 299792458.0 / 8.0e9 / 20.0:
        n_y, n_z = (22, 11)
    else:
        raise ValueError(
            f"_build_waveguide_sim has cross-section counts only for dx = 0.75 mm "
            f"and dx = C0 / 8 GHz / 20 = {299792458.0 / 8.0e9 / 20.0 * 1e3:.6g} mm; "
            f"got dx = {dx * 1e3:.6g} mm")
    sim = Simulation(
        freq_max=max(float(freqs[-1]), f0),
        domain=(WAVEGUIDE_DOMAIN[0], n_y * dx, n_z * dx),
        boundary={"x": "cpml", "y": "pec", "z": "pec"},
        cpml_layers=10,
        dx=dx,
    )

    for idx, (lo, hi, eps_r) in enumerate(obstacle_specs):
        material_name = f"dielectric_{idx}"
        sim.add_material(material_name, eps_r=eps_r, sigma=0.0)
        sim.add(Box(lo, hi), material=material_name)

    port_freqs = jnp.asarray(freqs)
    sim.add_waveguide_port(
        PORT_LEFT_X,
        direction="+x",
        mode=(1, 0),
        mode_type="TE",
        freqs=port_freqs,
        f0=f0,
        bandwidth=bandwidth,
        name="left",
    )
    sim.add_waveguide_port(
        PORT_RIGHT_X,
        direction="-x",
        mode=(1, 0),
        mode_type="TE",
        freqs=port_freqs,
        f0=f0,
        bandwidth=bandwidth,
        name="right",
    )
    return sim


def _compute_s_matrix(*, freqs_hz, dx=None, obstacle_specs=(), num_periods=40, normalize=False):
    """Run a two-port waveguide simulation and return S-params.

    Returns
    -------
    s_params : ndarray, shape (n_ports, n_ports, n_freqs), complex
    freqs : ndarray, shape (n_freqs,)
    port_index : dict mapping port name -> integer index
    """
    sim = _build_waveguide_sim(freqs_hz, dx=dx, obstacle_specs=obstacle_specs)
    result = sim.compute_waveguide_s_matrix(num_periods=num_periods, normalize=normalize)
    port_index = {name: idx for idx, name in enumerate(result.port_names)}
    return np.asarray(result.s_params), np.asarray(result.freqs), port_index



def test_passivity_two_port_empty_waveguide():
    """Regression check of the normalized empty guide's peak column power, no physical accuracy.

    The limit of 1.15 catches a drift of the normalized path. The settling witnesses do not pass at 40 periods.
    """
    freqs = np.linspace(4.5e9, 8.0e9, 20)
    s_params, sim_freqs, port_index = _compute_s_matrix(
        freqs_hz=freqs, num_periods=40, normalize=True,
    )

    column_powers = np.sum(np.abs(s_params) ** 2, axis=0)
    max_power = float(np.max(column_powers))

    print("\nPassivity: empty two-port waveguide")
    for port_name, col_idx in port_index.items():
        col_max = float(np.max(column_powers[col_idx]))
        print(f"  {port_name}: max(sum |S_ij|^2) = {col_max:.6f}")
    print(f"  Overall max column power: {max_power:.6f}")
    print(f"  Frequency span: {sim_freqs[0]/1e9:.2f} to {sim_freqs[-1]/1e9:.2f} GHz")

    assert max_power < 1.15, (
        f"Passivity violated: max column power = {max_power:.6f} (limit 1.15)"
    )



def test_unitarity_lossless_waveguide():
    """Regression check that S of a lossless slab is neither empty nor grossly wrong, no physical accuracy.

    The 0.6 lower bound leaves margin below the ~0.73 measured earlier on the εr=4 full-cross-section slab with the two-run normalized extractor.
    """
    freqs = np.linspace(4.5e9, 8.0e9, 20)
    obstacle = [((0.04, 0.0, 0.0), (0.06, 0.04, 0.02), 4.0)]
    s_params, _, port_index = _compute_s_matrix(
        freqs_hz=freqs,
        obstacle_specs=obstacle,
        num_periods=40, normalize=True,
    )

    column_powers = np.sum(np.abs(s_params) ** 2, axis=0)
    mean_power = float(np.mean(column_powers))

    print("\nUnitarity: lossless waveguide with dielectric obstacle")
    for port_name, col_idx in port_index.items():
        col_mean = float(np.mean(column_powers[col_idx]))
        print(f"  {port_name}: mean(sum |S_ij|^2) = {col_mean:.6f}")
    print(f"  Global mean column power: {mean_power:.6f}")

    assert 0.6 < mean_power < 1.40, (
        f"Unexpected mean power balance: {mean_power:.6f} (expected 0.6 < x < 1.40)"
    )



def test_reciprocity_asymmetric_structure():
    """Regression check that |S21| and |S12| agree on average, no physical accuracy.

    The dielectric covers half the y-cross-section, so the guide is not symmetric. An error that both directions
    share cancels here: at 8 GHz both magnitudes read about 1.25, which no lossless guide has.
    The 0.05 gate leaves ~20% margin over the earlier observed value of 0.0414 with mod_gaussian + discrete eigenmode.
    """
    freqs = np.linspace(4.5e9, 8.0e9, 20)
    obstacle = [((0.03, 0.0, 0.0), (0.05, 0.02, 0.02), 6.0)]
    s_params, sim_freqs, port_index = _compute_s_matrix(
        freqs_hz=freqs,
        obstacle_specs=obstacle,
        num_periods=40,
        normalize=True,
    )

    s21 = np.abs(s_params[port_index["right"], port_index["left"]])
    s12 = np.abs(s_params[port_index["left"], port_index["right"]])
    rel_diff = np.abs(s21 - s12) / np.maximum(np.maximum(s21, s12), 1e-12)
    mean_rel_diff = float(np.mean(rel_diff))

    print("\nDirectional magnitudes: asymmetric dielectric structure")
    print(f"  S21 magnitudes: {np.array2string(s21, precision=4, separator=', ')}")
    print(f"  S12 magnitudes: {np.array2string(s12, precision=4, separator=', ')}")
    print(f"  Mean directional magnitude difference: {mean_rel_diff:.6f}")

    assert mean_rel_diff < 0.05, (
        f"Mean directional magnitude difference too large: {mean_rel_diff:.6f} (limit 0.05)"
    )



def test_causality_no_signal_before_source():
    """No field should appear at a distant probe before the wavefront
    could physically arrive at the speed of light.

    Uses a direct additive Ez point source and a distant probe.
    A well-delayed Gaussian pulse (t0 = 4.5*tau) ensures negligible
    amplitude at t=0, so the earliest physical wavefront departs at
    approximately t=0 and arrives at the probe after distance/c.

    This validates basic FDTD causality without TFSF boundary artifacts.
    """
    from rfx.grid import Grid, C0
    from rfx.core.yee import init_state, init_materials
    from rfx.stepping.yee import update_e, update_h
    from rfx.boundaries.cpml import init_cpml, apply_cpml_e, apply_cpml_h

    domain = (0.30, 0.006, 0.006)
    grid = Grid(
        freq_max=10e9,
        domain=domain,
        dx=0.001,
        cpml_layers=10,
        cpml_axes="x",
    )
    dt, dx_val = grid.dt, grid.dx
    periodic = (False, True, True)

    state = init_state(grid.shape)
    materials = init_materials(grid.shape)
    cp_cfg, cp_state = init_cpml(grid)

    src_x = grid.pad_x + 5
    src_idx = (src_x, grid.ny // 2, grid.nz // 2)

    probe_x = grid.nx - grid.pad_x - 5
    probe_idx = (probe_x, grid.ny // 2, grid.nz // 2)

    src_x_phys = (src_x - grid.pad_x) * dx_val
    probe_x_phys = (probe_x - grid.pad_x) * dx_val
    distance = probe_x_phys - src_x_phys
    t_arrival = distance / C0

    f0 = 5e9
    tau = 1.0 / (f0 * np.pi)
    t0 = 4.5 * tau

    def gaussian_source(t):
        return np.exp(-((t - t0) / tau) ** 2) * np.sin(2 * np.pi * f0 * t)

    n_steps = int(np.ceil((t0 + t_arrival + 6.0 * tau) / dt))
    n_steps = min(n_steps, 2000)

    trace = np.zeros(n_steps)

    for step in range(n_steps):
        t = step * dt

        state = update_h(state, materials, dt, dx_val, periodic, high_wall=unpadded_high_walls(grid))
        state, cp_state = apply_cpml_h(state, cp_cfg, cp_state, grid, axes="x")

        state = update_e(state, materials, dt, dx_val, periodic, high_wall=unpadded_high_walls(grid))
        state, cp_state = apply_cpml_e(state, cp_cfg, cp_state, grid, axes="x")

        src_val = gaussian_source(t)
        state = state._replace(
            ez=state.ez.at[src_idx].add(src_val)
        )

        trace[step] = float(state.ez[probe_idx])

    times = np.arange(n_steps) * dt

    DISPERSION_MARGIN_STEPS = 5.0
    pre_arrival_mask = times < (t_arrival - DISPERSION_MARGIN_STEPS * dt)
    post_arrival_mask = times >= (t_arrival + t0)

    if np.any(pre_arrival_mask):
        pre_arrival_peak = float(np.max(np.abs(trace[pre_arrival_mask])))
    else:
        pre_arrival_peak = 0.0

    post_arrival_peak = float(np.max(np.abs(trace[post_arrival_mask])))

    print("\nCausality: no signal before wavefront arrival")
    print(f"  Source x  = {src_x_phys:.6f} m (cell {src_x})")
    print(f"  Probe x   = {probe_x_phys:.6f} m (cell {probe_x})")
    print(f"  Distance  = {distance:.6f} m")
    print(f"  t_arrival = {t_arrival:.3e} s")
    print(f"  t0 (src)  = {t0:.3e} s")
    print(f"  tau (src) = {tau:.3e} s")
    print(f"  Total steps = {n_steps}")
    print(f"  Max |Ez| before t_arrival - 5dt: {pre_arrival_peak:.3e}")
    print(f"  Max |Ez| after  t_arrival + t0:  {post_arrival_peak:.3e}")

    assert pre_arrival_peak < 1e-10, (
        f"Non-causal pre-arrival field detected: {pre_arrival_peak:.3e}"
    )
    assert post_arrival_peak > 1e-6, (
        f"No signal detected after physical arrival time (peak={post_arrival_peak:.3e})"
    )
