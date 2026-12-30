"""Regression test for issue #32: maximize_directivity gradient non-zero.

Prior to the ratio-based fix, `maximize_directivity` used absolute
|E|^2 at the target direction (~1e-27 in rfx's spectral NTFF
convention), which produced zero gradient in `topology_optimize`.

The ratio-based formulation U(target)/P_rad is scale-invariant and
must give a non-zero gradient through the NTFF accumulation.
Every domain length written as ``7 * (299792458.0 / 5e9 / 20.0)`` is a whole number of cells of dx, so the solved domain equals the declared one.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx.grid import Grid
from rfx.core.yee import init_materials
from rfx.sources.sources import GaussianPulse
from rfx.simulation import make_source, run
from rfx.farfield import make_ntff_box
from rfx.optimize_objectives import (
    maximize_directivity,
    maximize_directivity_ratio,
    maximize_directivity_logratio,
)


def _forward(eps_scale: jnp.ndarray):
    """Minimal NTFF-enabled forward that is jax.grad-compatible."""
    grid = Grid(freq_max=5e9, domain=(7 * (299792458.0 / 5e9 / 20.0), 7 * (299792458.0 / 5e9 / 20.0), 7 * (299792458.0 / 5e9 / 20.0)), cpml_layers=0)
    materials_base = init_materials(grid.shape)
    materials = materials_base._replace(eps_r=materials_base.eps_r * eps_scale)

    pulse = GaussianPulse(f0=3e9, bandwidth=0.5)
    src = make_source(grid, (0.01, 0.01, 0.01), "ez", pulse, 30)
    ntff = make_ntff_box(
        grid,
        (0.003, 0.003, 0.003),
        (0.017, 0.017, 0.017),
        freqs=jnp.array([3e9]),
    )
    return run(grid, materials, 30, sources=[src], ntff=ntff)


def test_maximize_directivity_alias():
    assert maximize_directivity_ratio is maximize_directivity


def test_s11_target_db_clamps_at_linear_power_threshold():
    from types import SimpleNamespace
    from rfx.optimize_objectives import minimize_s11

    target_db = -10.0
    threshold = 10.0 ** (target_db / 10.0)
    objective = minimize_s11(np.array([3e9]), target_db=target_db)
    for power, expected in ((threshold * 0.5, 0.0), (threshold * 1.5, threshold * 0.5)):
        result = SimpleNamespace(s_params=jnp.asarray([[[np.sqrt(power)]]]),
                                 freqs=jnp.asarray([3e9]))
        assert float(objective(result)) == pytest.approx(expected, abs=1e-7)


def test_maximize_directivity_gradient_nonzero():
    """Gradient of the directivity objective w.r.t. a scalar eps scale
    must be non-trivially non-zero.

    This pins the fix for issue #32: the absolute-power objective
    returned ~1e-27 values and 0.0 gradients; the ratio-based one
    should give |dD/dα| >> 1e-12 in single precision.
    Scale invariance makes a derivative at alpha=1.0 pathological, so the finite-gradient witness includes another probe point.
    """
    obj = maximize_directivity(theta_target=np.pi / 2, phi_target=0.0)

    def loss(alpha):
        return obj(_forward(alpha))

    value = float(loss(jnp.array(1.0)))
    assert np.isfinite(value)

    grad = float(jax.grad(loss)(jnp.array(1.0)))
    assert np.isfinite(grad)
    grad_off = float(jax.grad(loss)(jnp.array(1.2)))
    assert np.isfinite(grad_off)
    GRADIENT_NOISE_BAR = 1e-6
    assert abs(grad) + abs(grad_off) > GRADIENT_NOISE_BAR, (
        f"directivity gradient collapsed to noise: grad(1.0)={grad:.2e}, "
        f"grad(1.2)={grad_off:.2e} (issue #32 would show ~0.0)"
    )


LOSSY_BLOCK_SCALE = 50.0
CENTRAL_FD_HALF_STEP = 5.0
_S0, _H = LOSSY_BLOCK_SCALE, CENTRAL_FD_HALF_STEP


def _forward_lossy(sigma_scale):
    """NTFF forward with a POWER-CHANGING DoF: a lossy sigma block near the source.

    Adding conductivity dissipates power, so P_rad moves with the DoF — the regime
    where the legacy stop_gradient objective is wrong (#129).
    """
    grid = Grid(freq_max=5e9, domain=(7 * (299792458.0 / 5e9 / 20.0), 7 * (299792458.0 / 5e9 / 20.0), 7 * (299792458.0 / 5e9 / 20.0)), cpml_layers=0)
    mb = init_materials(grid.shape)
    sx, sy, sz = grid.shape
    mask = np.zeros(grid.shape, dtype=np.float32)
    mask[sx // 2:sx // 2 + 4, sy // 2 - 2:sy // 2 + 2, sz // 2 - 2:sz // 2 + 2] = 1.0
    materials = mb._replace(sigma=mb.sigma + sigma_scale * jnp.asarray(mask))
    pulse = GaussianPulse(f0=3e9, bandwidth=0.5)
    src = make_source(grid, (0.01, 0.01, 0.01), "ez", pulse, 40)
    ntff = make_ntff_box(grid, (0.003, 0.003, 0.003), (0.017, 0.017, 0.017),
                         freqs=jnp.array([3e9]))
    return run(grid, materials, 40, sources=[src], ntff=ntff)


def _u_target_and_p_rad(result):
    """Value-only (no AD) U(target) and full-sphere P_rad — for the ground-truth FD."""
    from rfx.measurement.farfield import compute_far_field
    th = np.array([np.pi / 2])
    ph = np.array([0.0])
    th_h = np.linspace(0.0, np.pi, 37)
    ph_h = np.linspace(0.0, 2 * np.pi, 73)
    ff = compute_far_field(result.ntff_data, result.ntff_box, result.grid, th, ph)
    u = float(jnp.abs(ff.E_theta[0, 0, 0]) ** 2 + jnp.abs(ff.E_phi[0, 0, 0]) ** 2)
    ffh = compute_far_field(result.ntff_data, result.ntff_box, result.grid, th_h, ph_h)
    uh = jnp.abs(ffh.E_theta) ** 2 + jnp.abs(ffh.E_phi) ** 2
    st = jnp.asarray(np.sin(th_h))
    p = float(jnp.trapezoid(jnp.trapezoid(uh * st[None, :, None], th_h, axis=1),
                            ph_h, axis=1)[0])
    return u, p


def test_directivity_logratio_sign_correct_vs_fd_power_changing_dof():
    """#129: log_ratio is sign-correct + matches FD where legacy flips sign."""
    rm, rp = _forward_lossy(_S0 - _H), _forward_lossy(_S0 + _H)
    um, pm = _u_target_and_p_rad(rm)
    up, pp = _u_target_and_p_rad(rp)
    d_dir = ((up / pp) - (um / pm)) / (2 * _H)
    assert abs(d_dir) > 1e-9, "setup: directivity must vary with the DoF"
    true_loss_grad = -d_dir

    LOG_RATIO_POWER_FLOOR = 1e-37
    e = LOG_RATIO_POWER_FLOOR
    def _log_loss(u, p):
        return -(np.log(max(u, e)) - np.log(max(p, e)))
    g_log_fd = (_log_loss(up, pp) - _log_loss(um, pm)) / (2 * _H)

    g_log = float(jax.grad(
        lambda s: maximize_directivity(np.pi / 2, 0.0, log_ratio=True)(_forward_lossy(s))
    )(jnp.asarray(_S0)))

    assert np.isfinite(g_log)
    assert abs(g_log) > 1e-7, "log_ratio gradient collapsed to noise"
    assert np.sign(g_log) == np.sign(true_loss_grad), (
        f"log_ratio sign {g_log:+.3e} != true loss grad {true_loss_grad:+.3e}")
    rel = abs(g_log - g_log_fd) / (abs(g_log_fd) + 1e-30)
    assert rel < 0.05, f"log_ratio AD {g_log:+.3e} vs FD {g_log_fd:+.3e} rel_err {rel:.3f}"


def test_directivity_logratio_floors_numerator_and_power_independently():
    result = _forward_lossy(_S0)
    intensity, power = _u_target_and_p_rad(result)
    assert intensity > 0 and power > 0
    thresholds = [min(intensity, power) / 2,
                  (intensity + power) / 2,
                  2 * max(intensity, power)]
    for threshold in thresholds:
        objective = maximize_directivity(np.pi / 2, 0.0, eps=threshold)
        expected = -(np.log(max(intensity, threshold)) - np.log(max(power, threshold)))
        assert float(objective(result)) == pytest.approx(expected, abs=1e-4)


def test_directivity_default_is_logratio_and_prad_full_sphere():
    """A+B: the default objective is now the sign-correct log-ratio (A), and its
    P_rad spans the FULL sphere (B) — not the upper hemisphere, which would be
    ~2x smaller (+3 dB inflation) for a free-space radiator."""
    from rfx.measurement.farfield import compute_far_field
    r = _forward_lossy(_S0)

    v_def = float(maximize_directivity(np.pi / 2, 0.0)(r))
    v_log = float(maximize_directivity(np.pi / 2, 0.0, log_ratio=True)(r))
    assert v_def == v_log, "default objective is no longer the log-ratio"

    ff_t = compute_far_field(r.ntff_data, r.ntff_box, r.grid,
                             np.array([np.pi / 2]), np.array([0.0]))
    u_t = float(jnp.abs(ff_t.E_theta[0, 0, 0]) ** 2 + jnp.abs(ff_t.E_phi[0, 0, 0]) ** 2)

    def _prad(theta_hi):
        th = np.linspace(0.0, theta_hi, 37)
        ph = np.linspace(0.0, 2 * np.pi, 73)
        ff = compute_far_field(r.ntff_data, r.ntff_box, r.grid, th, ph)
        u = jnp.abs(ff.E_theta) ** 2 + jnp.abs(ff.E_phi) ** 2
        st = jnp.asarray(np.sin(th))
        return float(jnp.trapezoid(
            jnp.trapezoid(u * st[None, :, None], th, axis=1), ph, axis=1)[0])

    p_full, p_hemi = _prad(np.pi), _prad(np.pi / 2)
    assert abs(p_full - p_hemi) / p_full > 0.1, "setup: full/hemi P_rad must differ"
    ratio_obj = np.exp(-v_def)
    assert abs(ratio_obj - u_t / p_full) / (u_t / p_full) < 0.02, \
        "objective P_rad is not full-sphere (regressed to hemisphere?)"


def test_maximize_directivity_logratio_factory_matches_flag():
    """The factory == maximize_directivity(log_ratio=True) (value + finite grad)."""
    r = _forward_lossy(_S0)
    fac = maximize_directivity_logratio(np.pi / 2, 0.0)
    flag = maximize_directivity(np.pi / 2, 0.0, log_ratio=True)
    assert float(fac(r)) == float(flag(r))
    g = float(jax.grad(lambda s: maximize_directivity_logratio(np.pi / 2, 0.0)(_forward_lossy(s)))(jnp.asarray(_S0)))
    assert np.isfinite(g) and abs(g) > 1e-7


@pytest.mark.parametrize("periodic", (False, True))
def test_value_and_slope_do_not_depend_on_the_drive(periodic):
    from rfx import Simulation
    from rfx.boundaries.spec import BoundarySpec

    objective = maximize_directivity(0.0, 0.0)
    corners = (((0., 0., .004), (.02, .02, .016)) if periodic else ((.004,) * 3, (.016,) * 3))

    def read(amplitude):
        boundary = BoundarySpec(x="periodic", y="periodic", z="cpml") if periodic else "cpml"
        sim = Simulation(freq_max=10e9, domain=(.02,) * 3, dx=2e-3, boundary=boundary, cpml_layers=4)
        sim.add_source((.01,) * 3, "ex", waveform=GaussianPulse(f0=6e9, bandwidth=.6, amplitude=amplitude))
        sim.add_ntff_box(corner_lo=corners[0], corner_hi=corners[1], freqs=np.array([6e9]))
        shape = sim.freeze_mesh().shape

        def loss(value):
            eps = jnp.ones(shape, jnp.float32).at[5:8, 5:8, 9:].set(value)
            return objective(sim.forward(eps_override=eps, n_steps=150, skip_preflight=True))

        return np.array(jax.value_and_grad(loss)(jnp.float32(2.0)))

    strong, weak = read(1.0), read(2.0 ** -40)
    assert strong[1] != 0
    np.testing.assert_allclose(weak, strong, rtol=1e-6)
