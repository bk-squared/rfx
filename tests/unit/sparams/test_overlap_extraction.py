"""TE10 mode normalization, S11 and S21 extraction, and mid-band passivity."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx.geometry.rasterize_grid import unpadded_high_walls
from rfx.measurement.dft import phase
from rfx.grid import C0
from rfx.core.yee import init_state, init_materials
from rfx.stepping.yee import update_e, update_h
from rfx.boundaries.pec import apply_pec
from rfx.boundaries.cpml import init_cpml, apply_cpml_e, apply_cpml_h
from rfx.sources.waveguide_port import (
    WaveguidePort,
    init_waveguide_port,
    inject_waveguide_port,
    update_waveguide_port_probe,
    extract_waveguide_sparams,
    cutoff_frequency,
    mode_self_overlap,
    overlap_modal_amplitude,
    init_overlap_dft,
    update_overlap_dft,
    extract_waveguide_sparams_overlap,
)


class _WgGrid:
    """Minimal grid object for waveguide simulations."""

    def __init__(self, length, a_wg, b_wg, dx, cpml_layers):
        self.dx = dx
        self.cpml_layers = cpml_layers
        self.dt = 0.99 * dx / (C0 * np.sqrt(3))
        self.nx = int(np.ceil(length / dx)) + 1 + 2 * cpml_layers
        self.ny = int(np.ceil(a_wg / dx)) + 1
        self.nz = int(np.ceil(b_wg / dx)) + 1
        self.shape = (self.nx, self.ny, self.nz)
        self.is_2d = False
        self.cpml_axes = "x"
        self.pad_x = cpml_layers
        self.pad_y = 0
        self.pad_z = 0
        self.axis_pads = (cpml_layers, 0, 0)
        self.interior = (
            slice(cpml_layers, self.nx - cpml_layers),
            slice(0, self.ny),
            slice(0, self.nz),
        )

    def boundary_cell(self, axis, side):
        """The face cell CPML calibrates against (constant here)."""
        return float(self.dx)

    def num_timesteps(self, num_periods):
        return int(num_periods / (10e9 * self.dt))


def _run_waveguide_sim_overlap(
    a_wg, b_wg, length, f0, dx, nc, freqs,
    num_periods=40, probe_offset=15, ref_offset=3,
):
    """Run a PEC waveguide simulation returning both V/I cfg and overlap accumulators."""
    grid = _WgGrid(length, a_wg, b_wg, dx, nc)
    dt = grid.dt

    a_actual = (grid.ny - 1) * dx
    b_actual = (grid.nz - 1) * dx

    port_x = nc + 5

    port = WaveguidePort(
        x_index=port_x,
        y_slice=(0, grid.ny - 1),
        z_slice=(0, grid.nz - 1),
        a=a_actual,
        b=b_actual,
        mode=(1, 0),
        mode_type="TE",
    )

    n_steps = grid.num_timesteps(num_periods=num_periods)
    port_cfg = init_waveguide_port(
        port, dx, freqs, f0=f0, bandwidth=0.5,
        amplitude=1.0, probe_offset=probe_offset, ref_offset=ref_offset,
        dft_total_steps=n_steps,
    )

    state = init_state(grid.shape)
    materials = init_materials(grid.shape)
    cp, cs = init_cpml(grid)
    overlap_acc = init_overlap_dft(freqs)

    for step in range(n_steps):
        t = step * dt

        state = update_h(state, materials, dt, dx, high_wall=unpadded_high_walls(grid))
        state, cs = apply_cpml_h(state, cp, cs, grid, axes="x")
        state = update_e(state, materials, dt, dx, high_wall=unpadded_high_walls(grid))
        state, cs = apply_cpml_e(state, cp, cs, grid, axes="x")
        state = apply_pec(state, axes="yz")

        state = inject_waveguide_port(state, port_cfg, t, dt, dx)

        port_cfg = update_waveguide_port_probe(port_cfg, state, dt, dx)
        overlap_acc = update_overlap_dft(overlap_acc, port_cfg, state, dt, dx)

    return port_cfg, overlap_acc, grid


def test_overlap_mode_normalization():
    """C_mode = ∫(e_mode × h*_mode) · n̂ dA should be real and |C_mode| ≈ 1 for TE10.

    For the stored normalized profiles where ∫(ey² + ez²) dA = 1 and
    h_mode = (-ez, ey), the magnitude |C_mode| = ∫(ey² + ez²) dA = 1.

    The sign of C_mode can be negative for y-normal ports (left-handed
    tangential frame with flipped H profiles), but the magnitude should
    be ~1 for all axes.
    """
    a_wg = 0.04
    b_wg = 0.02
    dx = 0.002
    freqs = jnp.array([6e9])

    ny_port = int(np.ceil(a_wg / dx))
    nz_port = int(np.ceil(b_wg / dx))

    for normal_axis, direction in [("x", "+x"), ("y", "+y"), ("z", "+z")]:
        port = WaveguidePort(
            x_index=10,
            y_slice=(0, ny_port) if normal_axis == "x" else None,
            z_slice=(0, nz_port) if normal_axis == "x" else None,
            a=a_wg,
            b=b_wg,
            mode=(1, 0),
            mode_type="TE",
            direction=direction,
            normal_axis=normal_axis,
            u_slice=(0, ny_port),
            v_slice=(0, nz_port),
        )

        cfg = init_waveguide_port(port, dx, freqs, f0=6e9)

        c_mode = mode_self_overlap(cfg, dx)
        abs_c_mode = abs(c_mode)

        print(f"\n  C_mode ({normal_axis}-normal): {c_mode:.6f}  |C_mode|: {abs_c_mode:.6f}")

        assert abs_c_mode > 0.5, \
            f"|C_mode| should be > 0.5 for {normal_axis}-normal, got {abs_c_mode}"

        assert abs(abs_c_mode - 1.0) < 0.15, \
            f"|C_mode| should be ~1.0 for normalized TE10, got {abs_c_mode:.4f} ({normal_axis}-normal)"

    port_x = WaveguidePort(
        x_index=10,
        y_slice=(0, ny_port),
        z_slice=(0, nz_port),
        a=a_wg, b=b_wg,
        mode=(1, 0), mode_type="TE", direction="+x",
    )
    cfg_x = init_waveguide_port(port_x, dx, freqs, f0=6e9)
    c_x = mode_self_overlap(cfg_x, dx)
    assert c_x > 0, f"C_mode for x-normal should be positive, got {c_x}"
    assert np.isfinite(c_x), "C_mode should be finite"


@pytest.mark.parametrize("axis", ["x", "y", "z"])
def test_one_instant_separates_the_waves_up_and_down_the_guide(axis):
    n, freq = 15, 8e9
    dx = .030 / n
    dt = .99 * dx / (299792458. * 3**.5)
    omega, across = 2 / dt * np.sin(np.pi * freq * dt), 2 / dx * np.sin(np.pi / (2 * n))
    beta = ((omega / 299792458.)**2 - across**2)**.5
    half, impedance = np.arcsin(beta * dx / 2), 4e-7 * np.pi * omega / beta
    normal = "xyz".index(axis)
    u, v = (a for a in range(3) if a != normal)
    cfg = init_waveguide_port(
        WaveguidePort(2, None, None, .030, .010, normal_axis=axis, direction="+" + axis, u_slice=(0, n), v_slice=(0, 5)),
        dx, jnp.array([freq]), f0=freq, dt=dt)
    shape = [n + 1] * 3
    shape[v] = 6
    at = np.indices(shape)
    turn = np.cross(np.eye(3)[v], np.eye(3)[u])[normal]

    def read(up, down, angle=0., read_mode=overlap_modal_amplitude):
        along = at[normal] - n // 2
        before = angle - np.pi * freq * dt
        electric = up * np.cos(angle - 2 * half * along) + down * np.cos(angle + 2 * half * along)
        magnetic = up * np.cos(before - half * (2 * along + 1)) - down * np.cos(before + half * (2 * along + 1))
        profile = np.sin(np.pi * at[u] / n)
        state = init_state(tuple(shape))._replace(**{
            "e" + "xyz"[v]: jnp.asarray(profile * electric), "h" + "xyz"[u]: jnp.asarray(turn * profile * magnetic / impedance)})
        return np.array(read_mode(state, cfg, n // 2, dx))

    one = read(1., 0.)[0]
    assert one > 0 and mode_self_overlap(cfg, dx) > 0
    for up, down in ((1., 0.), (0., 1.), (1., .5)):
        for angle in (0., .7, np.pi / 2, 2.6):
            np.testing.assert_allclose(
                read(up, down, angle), np.array([up, down]) * np.cos(angle) * one, atol=1e-4 * one)
    by_frequency = jax.vmap(lambda f, state: overlap_modal_amplitude(state, cfg, n // 2, dx, freq=f), (0, None))
    np.testing.assert_allclose(
        read(1., .5, .7, lambda state, *_: jax.jit(lambda s: overlap_modal_amplitude(s, cfg, n // 2, dx))(state)),
        read(1., .5, .7), rtol=1e-5)
    swept = read(1., .5, .7, lambda state, *_: by_frequency(jnp.array([4e9, freq]), state))
    assert np.isnan(swept[:, 0]).all()
    np.testing.assert_allclose(swept[:, 1], read(1., .5, .7), rtol=1e-5)
    with pytest.raises(ValueError, match="cutoff"):
        overlap_modal_amplitude(init_state(tuple(shape)), cfg, n // 2, dx, freq=4e9)


def test_instantaneous_split_frequency_gradient():
    dx = .002
    cfg = init_waveguide_port(
        WaveguidePort(2, (0, 15), (0, 5), .030, .010), dx, jnp.array([8e9]),
        f0=8e9, dt=.99 * dx / (C0 * np.sqrt(3)))
    ones = jnp.ones((6, 16, 6))
    state = init_state(ones.shape)._replace(ez=ones, hy=-.002 * ones)

    def forward(ghz):
        return overlap_modal_amplitude(state, cfg, 2, dx, freq=ghz * 1e9)[0]

    value, slope = jax.jvp(forward, (8.,), (1.,))
    difference = (forward(8.01) - forward(7.99)) / .02
    assert float(value) == pytest.approx(.015361566, rel=1e-5)
    assert float(difference) < 0.
    np.testing.assert_allclose([slope, jax.grad(forward)(8.)], difference, rtol=1e-3)


@pytest.fixture(scope="module")
def overlap_guide():
    """Run one guide for both independently sampled extraction paths."""
    a_wg = 0.04
    b_wg = 0.02
    length = 0.12
    f0 = 6e9
    dx = 0.002
    nc = 10

    freqs = jnp.linspace(5.5e9, 7e9, 15)
    assert np.all(np.asarray(freqs) > cutoff_frequency(a_wg, b_wg, 1, 0)), "The extraction band must lie above the TE10 cutoff."

    port_cfg, overlap_acc, _ = _run_waveguide_sim_overlap(
        a_wg, b_wg, length, f0, dx, nc, freqs,
        probe_offset=15, ref_offset=3,
        num_periods=40,
    )

    vi = tuple(map(np.asarray, extract_waveguide_sparams(port_cfg)))
    overlap = tuple(map(np.asarray, extract_waveguide_sparams_overlap(overlap_acc, port_cfg)))
    for spectrum in (*vi, *overlap):
        assert spectrum.shape == freqs.shape and np.all(np.isfinite(spectrum))
    assert np.max(np.abs(vi[0])) > 0
    return port_cfg, vi, overlap


def _s11_relative_error(overlap, vi):
    return np.max(np.abs(overlap - vi)) / max(np.max(np.abs(vi)), 1e-10)


def test_overlap_s11_matches_post_scan_vi(overlap_guide):
    """Compare the default complex S11 curves, allowing for cancellation.

    S11 = (V - ZI)/(V + ZI). Near a match, rounding V and ZI affects
    S11 on the incident amplitude scale. For this guide use one unit
    roundoff times sqrt(steps) as an absolute regression allowance for
    the different summation orders. This empirical scale assumes weakly
    correlated errors. The independent same-order test retains 1e-4 of peak.
    """
    cfg, vi, overlap = overlap_guide
    peak = np.max(np.abs(vi[0]))
    unit_roundoff = np.finfo(vi[0].real.dtype).eps / 2
    allowance = unit_roundoff * np.sqrt(int(cfg.n_steps_recorded))
    limit = max(1e-4 * peak, allowance)
    error = np.max(np.abs(overlap[0] - vi[0]))
    assert error < limit, f"Overlap S11 differs from post-scan V/I by {error:.3e} (limit {limit:.3e})"


def test_overlap_s11_matches_time_ordered_vi(overlap_guide):
    """Compare S11 converters with independent V/I samples added in streaming order."""
    cfg, _, overlap = overlap_guide

    def spectrum(samples, kind):
        weights = phase(jnp.arange(len(samples)), cfg.freqs, cfg.dt, kind)
        terms = np.asarray(samples[:, None] * weights)
        return jnp.asarray(np.cumsum(terms, axis=0)[-1])

    s11, _ = extract_waveguide_sparams(
        cfg,
        v_ref_dft=spectrum(cfg.v_ref_t, "E"),
        i_ref_dft=spectrum(cfg.i_ref_t, "H"),
        v_probe_dft=spectrum(cfg.v_probe_t, "E"),
        i_probe_dft=spectrum(cfg.i_probe_t, "H"),
    )
    reference = np.asarray(s11)
    assert reference.shape == overlap[0].shape and np.max(np.abs(reference)) > 0
    error = _s11_relative_error(overlap[0], reference)
    assert error < 1e-4, f"Overlap S11 differs from time-ordered V/I by {error:.2e}"


def test_overlap_passivity(overlap_guide):
    """Require S21 agreement to 1e-4 of peak and best-half power below 1.15."""
    _, (_, s21_vi_arr), (s11_ov_arr, s21_ov_arr) = overlap_guide
    s21_rel_err = np.max(np.abs(s21_ov_arr - s21_vi_arr)) / np.max(np.abs(s21_vi_arr))
    assert s21_rel_err < 1e-4, \
        f"Overlap S21 differs from V/I by {s21_rel_err:.2e}, expected < 1e-4"

    s21_mag = np.abs(s21_ov_arr)
    s11_mag = np.abs(s11_ov_arr)
    passivity = s11_mag**2 + s21_mag**2

    s21_deviation = np.abs(s21_mag - 1.0)
    best_mask = s21_deviation < np.median(s21_deviation)
    passivity_best = passivity[best_mask]

    print(f"  |S21| range: {np.min(s21_mag):.4f} - {np.max(s21_mag):.4f}")
    print(f"  |S11| range: {np.min(s11_mag):.4f} - {np.max(s11_mag):.4f}")
    print(f"  Passivity (best half): mean={np.mean(passivity_best):.4f}, "
          f"max={np.max(passivity_best):.4f}")
    print(f"  Passivity (all): mean={np.mean(passivity):.4f}, "
          f"max={np.max(passivity):.4f}")

    assert np.max(passivity_best) < 1.15, \
        f"Passivity violated in best band: max = {np.max(passivity_best):.4f}, expected < 1.15"

    assert np.all(np.isfinite(s11_ov_arr)), "S11 contains non-finite values"
    assert np.all(np.isfinite(s21_ov_arr)), "S21 contains non-finite values"
