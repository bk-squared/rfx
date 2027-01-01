"""Differentiable oblique COMPLEX Fresnel Γ(θ) — magnitude AND PHASE (#423, follow-up to #422).

`oblique_reflection_coefficient` recovers the reflected PHASE (the RIS phase-steering knob) that
`oblique_reflection_magnitude` (#422) could not: the de-rotation slope is measured from the
INCIDENT wave itself (self-calibrating → the exact discrete k_x), so the complex mean no longer
cancels. Two gates:

  • FAST synthetic contract (no FDTD): a two-run signal with a planted complex Γ and a planted
    phase ramp — the helper recovers Γ (amplitude+phase) and stays on the AD tape.
  • SLOW FDTD: oblique forward() reflection off a dielectric slab vs analytic ``fresnel_r_te``:
    |Γ| ~4-7% and ∠Γ ~180° (up to the ~11° Yee reference-plane offset) at θ=30°/45°; the
    complex-target RIS loss |Γ-Γ_target|² is differentiable (AD==FD).

"""
import numpy as np
import jax
import jax.numpy as jnp
import pytest

from rfx.api import Simulation
from rfx.grid import Grid
from rfx.probes import fresnel_r_te, fresnel_reflection_coefficient, oblique_reflection_coefficient

F0, BW = 5e9, 0.15
DOMAIN = (0.60, 0.12, 0.006)
DX = 0.002
X_IFACE, X_SLAB_END = 0.15, 0.50
PLATEAU = (0.05, 0.13)
C0 = 299792458.0
EPS_R = 4.0


def _synth(gamma_true, kx, idx, iface, f0=F0, n_periods=6, spp=24):
    """Envelopes exp(-jωt + j k_x x) towards +x, with Γ planted for the phasor convention exp(+jωt)."""
    dt = 1.0 / (f0 * spp)
    n = n_periods * spp
    env = np.exp(-1j * 2 * np.pi * f0 * np.arange(n) * dt)
    ip = np.exp(1j * kx * idx)
    rp = np.conj(gamma_true) * np.exp(1j * kx * (2 * iface - idx))
    inc = ip[None, :] * env[:, None]
    tot = (ip + rp)[None, :] * env[:, None]
    return jnp.asarray(tot), jnp.asarray(inc), dt


def test_oblique_phase_recovers_planted_complex_gamma():
    """Helper recovers a planted complex Γ (amplitude+phase) and is grad-safe."""
    idx = np.arange(6, dtype=float)
    iface = 14.0
    kx = 0.35
    for g_true in (-0.4 + 0j, 0.3j, 0.25 - 0.15j):
        tot, inc, dt = _synth(g_true, kx, idx, iface)
        g = complex(oblique_reflection_coefficient(
            tot, inc, f0=F0, dt=dt, probe_index=idx, interface_index=iface))
        assert abs(g - g_true) < 2e-2, f"Γ={g:.4f} vs planted {g_true:.4f}"

    tot, inc, dt = _synth(-0.4 + 0j, kx, idx, iface)
    refl = tot - inc
    g_target = 0.2 + 0.1j

    def loss(theta):
        g = oblique_reflection_coefficient(inc + theta * refl, inc, f0=F0, dt=dt,
                                           probe_index=idx, interface_index=iface)
        return jnp.abs(g - g_target) ** 2

    g_ad = float(jax.grad(loss)(1.0))
    h = 1e-3
    g_fd = (float(loss(1.0 + h)) - float(loss(1.0 - h))) / (2 * h)
    assert np.isfinite(g_ad), "NaN/Inf gradient (P0)"
    assert abs(g_ad - g_fd) < 1e-2 * abs(g_fd) + 1e-6, f"AD={g_ad:.4e} vs FD={g_fd:.4e}"

    with pytest.raises(ValueError):
        oblique_reflection_coefficient(tot[:, 0], inc[:, 0], f0=F0, dt=dt,
                                       probe_index=idx, interface_index=iface)


def test_banked_complex_phase_and_index_shape():
    idx = np.arange(16).reshape(2, 8).T.ravel()
    gamma = .25 - .15j
    total, incident, dt = _synth(gamma, np.pi / 4, idx, 24.)
    opts = dict(f0=F0, dt=dt, interface_index=24.)
    got = oblique_reflection_coefficient(total, incident, probe_index=idx, **opts)
    assert complex(got) == pytest.approx(gamma, rel=1e-4)
    for bad in (idx[:-1], idx[:, None], np.arange(17)):
        with pytest.raises(ValueError, match="probe_index"):
            oblique_reflection_coefficient(total, incident, probe_index=bad, **opts)


@pytest.mark.parametrize("n,cycles", [(24, 8), (32, 4), (32, 8), (32, 16), (64, 8)])
def test_permuted_real_reflection_and_material_gradient(n, cycles):
    gate = 48 * cycles
    x = np.arange(2*n) + n//2
    face = 3*n
    a = np.cos(np.pi/6)
    phase = 2*np.pi*a*(x-face)/n
    t = 2*np.pi*np.arange(gate+7)[:, None]/48
    incident = jnp.asarray(np.cos(t - phase))
    back = jnp.asarray(np.cos(t + phase))

    @jax.jit
    def fit(order):
        def read(total):
            return oblique_reflection_coefficient(
                total[:, order], incident[:, order], f0=F0, dt=1/(48*F0),
                probe_index=jnp.asarray(x)[order], n_gate=gate, interface_index=float(face),
            )

        def slab(er):
            b = jnp.sqrt(er - .25)
            return read(incident + (a-b)/(a+b)*back)

        gamma, tangent = jax.jvp(slab, (4.,), (1.,))
        gradient = jax.grad(lambda er: jnp.abs(slab(er) - (.2+.1j))**2)(4.)
        return read(incident - back), gamma, tangent, gradient

    b = np.sqrt(4. - .25)
    gamma = (a-b)/(a+b)
    slope = -a/(b*(a+b)**2)
    expected = [-1., gamma, slope, 2*(gamma-.2)*slope]
    ids = np.arange(2*n)
    for order in (ids, ids[::-1], ids.reshape(2, n).T.ravel(), np.roll(ids, n//2)):
        got = fit(jnp.asarray(order))
        np.testing.assert_allclose(np.asarray(got), expected, rtol=1e-4, atol=0.)


def _real_records(gamma, kx, x, face, periods=12, spp=32):
    """Real incident and total waves; phasor of cos(wt - kx (x - face)) is exp(-j kx (x - face))."""
    t = 2*np.pi*np.arange(periods*spp)[:, None]/spp
    phase = kx*(x - face)
    incident = np.cos(t - phase)
    total = incident + np.abs(gamma)*np.cos(t + phase + np.angle(gamma))
    return jnp.asarray(total), jnp.asarray(incident), 1/(F0*spp)


def test_coated_metal_phase_matches_the_normal_reader():
    with jax.enable_x64():
        x, face, dx = np.arange(40, 60), 80, .002
        k = 2*np.pi*F0/C0
        n = np.sqrt(2.2)
        y = -1j*n/np.tan(k*n*.006)
        exact = (1 - y)/(1 + y)
        total, incident, dt = _real_records(exact, k*dx, x, face)
        normal = fresnel_reflection_coefficient(
            total, incident, f0=F0, dt=dt, probe_distances=(face - x)*dx)
        oblique = oblique_reflection_coefficient(
            total, incident, f0=F0, dt=dt, probe_index=x, interface_index=face)
        np.testing.assert_allclose([normal, oblique], [exact, exact], rtol=0., atol=1e-10)


def test_mirror_moved_back_turns_the_phase_negative():
    with jax.enable_x64():
        x, face, dx = np.arange(40, 60), 80, .002
        kx = 2*np.pi*F0/C0*np.cos(np.pi/6)
        for back in (.002, .004):
            incident_phase = -2*kx*back
            total, incident, dt = _real_records(-np.exp(1j*incident_phase), kx*dx, x, face)
            got = oblique_reflection_coefficient(
                total, incident, f0=F0, dt=dt, probe_index=x, interface_index=face)
            np.testing.assert_allclose(np.angle(-got), incident_phase, rtol=0., atol=1e-10)


def _build(theta):
    """The 223-step delay corresponds to 2 tau at f0 = 5 GHz, bandwidth = 0.15 and dt = 3.81 ps."""
    grid = Grid(freq_max=10e9, domain=DOMAIN, dx=DX, cpml_layers=10)
    xi = grid.position_to_index((X_IFACE, 0.06, 0.003))[0]
    xe = grid.position_to_index((X_SLAB_END, 0.06, 0.003))[0]
    xprobes = np.arange(PLATEAU[0], PLATEAU[1], DX)
    probe_idx = np.array([grid.position_to_index((float(xp), 0.06, 0.003))[0] for xp in xprobes], float)
    n = np.sqrt(EPS_R)
    t_back = (2 * (X_IFACE - PLATEAU[1]) / C0) + (2 * (X_SLAB_END - X_IFACE) / (C0 / n))
    BLOCH_TWO_TAU_DELAY_STEPS = 223
    ns = min(int(0.9 * t_back / grid.dt), 1700) + BLOCH_TWO_TAU_DELAY_STEPS
    sim = Simulation(freq_max=10e9, domain=DOMAIN, dx=DX, boundary="cpml", cpml_layers=10, mode="3d")
    sim.add_tfsf_source(f0=F0, bandwidth=BW, polarization="ez", direction="+x",
                        angle_deg=theta, waveform="modulated_gaussian")
    for xp in xprobes:
        sim.add_probe((float(xp), 0.06, 0.003), component="ez")
    return sim, grid.shape, xi, xe, probe_idx, grid.dt, ns


def _build_lean(theta):
    """Small oblique cell for the GRADIENT test only (AD=FD is config-independent). The
    full-size reverse tape OOMs the GPU (~5.6GB); this keeps the AD peak under GPU memory.
    Its count is not lengthened for the Bloch pulse peaking 2 tau later since #1831 (that would
    grow the tape by a third): the record ends 0.4 ns after the source peak and holds about the
    leading half of the reflected pulse, so AD = FD is checked on that truncated quantity, not on
    the reflection coefficient."""
    dom = (0.40, 0.08, 0.006)
    xif, xend, plat = 0.10, 0.30, (0.04, 0.08)
    yc, zc = dom[1] / 2, dom[2] / 2
    grid = Grid(freq_max=10e9, domain=dom, dx=DX, cpml_layers=10)
    xi = grid.position_to_index((xif, yc, zc))[0]
    xe = grid.position_to_index((xend, yc, zc))[0]
    xprobes = np.arange(plat[0], plat[1], DX)
    n = np.sqrt(EPS_R)
    t_back = (2 * (xif - plat[1]) / C0) + (2 * (xend - xif) / (C0 / n))
    ns = min(int(0.9 * t_back / grid.dt), 1000)
    sim = Simulation(freq_max=10e9, domain=dom, dx=DX, boundary="cpml", cpml_layers=10, mode="3d")
    sim.add_tfsf_source(f0=F0, bandwidth=BW, polarization="ez", direction="+x",
                        angle_deg=theta, waveform="modulated_gaussian")
    for xp in xprobes:
        sim.add_probe((float(xp), yc, zc), component="ez")
    probe_idx = np.array([grid.position_to_index((float(xp), yc, zc))[0] for xp in xprobes], float)
    return sim, grid.shape, xi, xe, probe_idx, grid.dt, ns


def _series(sim, eps_arr, ns, ckpt=False):
    return sim.forward(eps_override=eps_arr, n_steps=ns, checkpoint=ckpt,
                       skip_preflight=True).time_series


def _eps_slab(shape, xi, xe, eps):
    a = jnp.ones(shape, jnp.float32)
    return a if eps == 1.0 else a.at[xi:xe, :, :].set(eps)


@pytest.mark.parametrize("theta,magtol", [(30.0, 0.10), (45.0, 0.08)])
def test_oblique_complex_gamma_vs_analytic(theta, magtol):
    """|Γ| and ∠Γ from oblique forward() match analytic Fresnel (phase up to the Yee offset)."""
    sim, shape, xi, xe, idx, dt, ns = _build(theta)
    inc = _series(sim, _eps_slab(shape, xi, xe, 1.0), ns)
    tot = _series(sim, _eps_slab(shape, xi, xe, EPS_R), ns)
    g = complex(oblique_reflection_coefficient(
        tot, inc, f0=F0, dt=dt, probe_index=idx, interface_index=float(xi), n_gate=ns))
    ga = fresnel_r_te(theta, EPS_R)
    assert abs(g) < 1.0, f"nonphysical |Γ|={abs(g):.3f} (θ={theta})"
    assert abs(abs(g) - abs(ga)) / abs(ga) < magtol, f"|Γ|={abs(g):.3f} vs {abs(ga):.3f} (θ={theta})"
    dph = abs(((np.degrees(np.angle(g)) - 180.0 + 180) % 360) - 180)
    assert dph < 20.0, f"∠Γ={np.degrees(np.angle(g)):.1f}° vs 180° (θ={theta}, off {dph:.1f}°)"


@pytest.mark.slow
@pytest.mark.highmem
def test_oblique_complex_gamma_differentiable():
    """The complex-target RIS loss |Γ-Γ_target|² is differentiable through oblique forward()."""
    sim, shape, xi, xe, idx, dt, ns = _build_lean(30.0)
    inc = _series(sim, _eps_slab(shape, xi, xe, 1.0), ns, ckpt=True)
    g_target = 0.30 * np.exp(1j * 2.5)

    def loss(eps):
        tot = _series(sim, jnp.ones(shape, jnp.float32).at[xi:xe, :, :].set(eps), ns, ckpt=True)
        g = oblique_reflection_coefficient(tot, inc, f0=F0, dt=dt, probe_index=idx,
                                           interface_index=float(xi), n_gate=ns)
        return jnp.abs(g - g_target) ** 2

    g_ad = float(jax.grad(loss)(EPS_R))
    h = 0.05
    g_fd = (float(loss(EPS_R + h)) - float(loss(EPS_R - h))) / (2 * h)
    assert np.isfinite(g_ad), "NaN/Inf gradient (P0)"
    assert abs(g_ad - g_fd) < 0.08 * abs(g_fd) + 1e-6, f"AD={g_ad:.4e} vs FD={g_fd:.4e}"
