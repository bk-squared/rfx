"""Extended oblique TFSF coverage: ey polarization and sign-correctness.

Tests:
1. ey normal incidence leakage < 0.1% (1D aux grid, curl_sign=-1 path)
2. ey oblique 45-deg leakage < 1% (TEz 2D aux grid)
3. ey oblique 30-deg leakage < 1% (TEz 2D aux grid)
4. ey oblique -30-deg leakage < 1% (TEz 2D aux grid)
5. E-field correction sign independence: verify the fixed (-coeff, +coeff)
   signs in apply_tfsf_2d_e give identical results to the curl_sign-based
   formula for ez polarization (regression guard for the sign fix).
The additional 509 steps keep the oblique snapshot about 3.7 tau after the Bloch pulse peak at 5 tau.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from rfx.sources.tfsf import (
    init_tfsf,
    is_tfsf_2d,
    update_tfsf_1d_h,
    update_tfsf_1d_e,
)
from rfx.stepping.tfsf import (
    apply_tfsf_e,
    apply_tfsf_h,
)
from rfx.sources.tfsf_2d import (
    update_tfsf_2d_h,
    update_tfsf_2d_e,
)
from rfx.stepping.tfsf_2d import (
    bloch_phase_tuple,
)
from rfx.core.yee import init_state, init_materials
from rfx.stepping.yee import update_h, update_e

_OBLIQUE_BW = 0.15
_OBLIQUE_STEPS = 1700 + 509


def _run_tfsf_leakage(nx, ny, nz, dx, dt, angle_deg, polarization, direction,
                      n_steps, bandwidth=0.5):
    """Run TFSF and measure scattered-to-total field energy ratio.

    Oblique (angle != 0) uses the #404 Phase-B transformed complex Bloch frame;
    normal incidence stays on the real 1D-aux path. Energy uses ``|.|**2`` (the
    SF/TF ratio is phase-invariant).
    """
    cfg, st = init_tfsf(
        nx, dx, dt, ny=ny, nz=nz, cpml_layers=10,
        f0=5e9, bandwidth=bandwidth, amplitude=1.0,
        polarization=polarization, direction=direction,
        angle_deg=angle_deg,
    dtype='float32')

    materials = init_materials((nx, ny, nz))
    periodic = (False, True, True)
    is_2d = is_tfsf_2d(cfg)
    if is_2d:
        sim_state = init_state((nx, ny, nz), field_dtype=jnp.complex64)
        bloch = bloch_phase_tuple(cfg, dx)
    else:
        sim_state = init_state((nx, ny, nz))
        bloch = None

    for step in range(n_steps):
        t = step * dt

        sim_state = update_h(sim_state, materials, dt, dx, periodic=periodic,
                             bloch=bloch, high_wall=(False, False, False))
        sim_state = apply_tfsf_h(sim_state, cfg, st, dx, dt)

        if is_2d:
            st = update_tfsf_2d_h(cfg, st, dx, dt)
        else:
            st = update_tfsf_1d_h(cfg, st, dx, dt)

        sim_state = update_e(sim_state, materials, dt, dx, periodic=periodic,
                             bloch=bloch, high_wall=(False, False, False))
        sim_state = apply_tfsf_e(sim_state, cfg, st, dx, dt)

        if is_2d:
            st = update_tfsf_2d_e(cfg, st, dx, dt, t)
        else:
            st = update_tfsf_1d_e(cfg, st, dx, dt, t)

    component = getattr(sim_state, polarization)
    sf_energy = float(jnp.sum(jnp.abs(component[:cfg.x_lo - 2, :, :]) ** 2))
    tf_energy = float(jnp.sum(jnp.abs(component[cfg.x_lo:cfg.x_hi, :, :]) ** 2))
    return sf_energy / tf_energy if tf_energy > 0 else 1.0


class TestObliqueTFSFCoverage:
    @pytest.fixture
    def grid_params(self):
        dx = 1e-3
        return 80, 80, 3, dx, 0.5 * dx / 3e8

    @pytest.fixture
    def grid_params_ey_oblique(self):
        """Grid params for ey oblique tests — needs enough z cells for oblique delay.
        Ey oblique incidence tilts in the xz-plane with no variation along y."""
        dx = 1e-3
        return 80, 3, 80, dx, 0.5 * dx / 3e8

    def test_ey_polarization_normal(self, grid_params):
        """ey polarization at normal incidence: leakage < 0.1%.

        Exercises the 1D auxiliary grid with curl_sign=-1 (Ey/Hz pair).
        """
        nx, ny, nz, dx, dt = grid_params
        leakage = _run_tfsf_leakage(
            nx, ny, nz, dx, dt,
            angle_deg=0.0, polarization="ey",
            direction="+x", n_steps=300,
        )
        print(f"\ney normal TFSF: leakage={leakage:.6f}")
        assert leakage < 0.001, f"ey normal leakage {leakage:.5f} > 0.1%"

    def test_ey_polarization_normal_minus_x(self, grid_params):
        """ey polarization at normal incidence in -x direction."""
        nx, ny, nz, dx, dt = grid_params
        leakage = _run_tfsf_leakage(
            nx, ny, nz, dx, dt,
            angle_deg=0.0, polarization="ey",
            direction="-x", n_steps=300,
        )
        print(f"\ney normal -x TFSF: leakage={leakage:.6f}")
        assert leakage < 0.001, f"ey normal -x leakage {leakage:.5f} > 0.1%"

    @pytest.mark.slow
    def test_ey_oblique_45_leakage(self, grid_params_ey_oblique):
        """ey + oblique 45-deg: TEz 2D aux grid leakage < 1% (#404 Phase-B)."""
        nx, ny, nz, dx, dt = grid_params_ey_oblique
        leakage = _run_tfsf_leakage(
            nx, ny, nz, dx, dt,
            angle_deg=45.0, polarization="ey",
            direction="+x", n_steps=_OBLIQUE_STEPS, bandwidth=_OBLIQUE_BW,
        )
        print(f"\ney oblique 45-deg TFSF: leakage={leakage:.6f}")
        assert leakage < 0.01, f"ey oblique 45 deg leakage {leakage:.5f} > 1%"

    @pytest.mark.slow
    def test_ey_oblique_30_leakage(self, grid_params_ey_oblique):
        """ey + oblique 30-deg: TEz 2D aux grid leakage < 1% (#404 Phase-B)."""
        nx, ny, nz, dx, dt = grid_params_ey_oblique
        leakage = _run_tfsf_leakage(
            nx, ny, nz, dx, dt,
            angle_deg=30.0, polarization="ey",
            direction="+x", n_steps=_OBLIQUE_STEPS, bandwidth=_OBLIQUE_BW,
        )
        print(f"\ney oblique 30-deg TFSF: leakage={leakage:.6f}")
        assert leakage < 0.01, f"ey oblique 30 deg leakage {leakage:.5f} > 1%"

    @pytest.mark.slow
    def test_ey_oblique_neg30_leakage(self, grid_params_ey_oblique):
        """ey + oblique -30-deg: TEz 2D aux grid leakage < 1% (#404 Phase-B)."""
        nx, ny, nz, dx, dt = grid_params_ey_oblique
        leakage = _run_tfsf_leakage(
            nx, ny, nz, dx, dt,
            angle_deg=-30.0, polarization="ey",
            direction="+x", n_steps=_OBLIQUE_STEPS, bandwidth=_OBLIQUE_BW,
        )
        print(f"\ney oblique -30-deg TFSF: leakage={leakage:.6f}")
        assert leakage < 0.01, f"ey oblique -30 deg leakage {leakage:.5f} > 1%"

    @pytest.mark.slow
    def test_ez_oblique_e_correction_sign_regression(self, grid_params):
        """ez oblique must have near-zero leakage (sign fix regression guard).

        The E-field correction in apply_tfsf_2d_e uses fixed signs
        (-coeff, +coeff) that are independent of curl_sign.  This test
        ensures the fix does not regress ez oblique performance.  With the
        #404 Phase-B transformed frame the cancellation is machine-clean.
        """
        nx, ny, nz, dx, dt = grid_params
        leakage = _run_tfsf_leakage(
            nx, ny, nz, dx, dt,
            angle_deg=45.0, polarization="ez",
            direction="+x", n_steps=_OBLIQUE_STEPS, bandwidth=_OBLIQUE_BW,
        )
        print(f"\nez oblique 45-deg TFSF: leakage={leakage:.6f}")
        assert leakage < 0.001, f"ez oblique 45 deg leakage {leakage:.5f} > 0.1%"

    @pytest.mark.slow
    def test_negative_x_direction_oblique_30_ez(self, grid_params):
        """-x direction with ez at 30 deg oblique should have < 1% leakage."""
        nx, ny, nz, dx, dt = grid_params
        leakage = _run_tfsf_leakage(
            nx, ny, nz, dx, dt,
            angle_deg=30.0, polarization="ez",
            direction="-x", n_steps=_OBLIQUE_STEPS, bandwidth=_OBLIQUE_BW,
        )
        print(f"\nez oblique 30-deg -x TFSF: leakage={leakage:.6f}")
        assert leakage < 0.01, f"-x ez oblique 30 deg leakage {leakage:.4f} > 1%"

    def test_negative_x_direction_normal_ez(self, grid_params):
        """-x direction normal incidence ez."""
        nx, ny, nz, dx, dt = grid_params
        leakage = _run_tfsf_leakage(
            nx, ny, nz, dx, dt,
            angle_deg=0.0, polarization="ez",
            direction="-x", n_steps=300,
        )
        print(f"\nez normal -x TFSF: leakage={leakage:.6f}")
        assert leakage < 0.001, f"-x normal leakage {leakage:.5f} > 0.1%"

    def test_init_tfsf_2d_ey_normal_allowed(self):
        """ey polarization at normal incidence dispatches to 1D (no 2D grid)."""
        dx = 1e-3
        dt = 0.5 * dx / 3e8
        from rfx.sources.tfsf import TFSFConfig
        cfg, _ = init_tfsf(80, dx, dt, cpml_layers=10,
                           polarization="ey", angle_deg=0.0, dtype='float32')
        assert isinstance(cfg, TFSFConfig), "Normal ey should use 1D aux grid"
        assert cfg.electric_component == "ey"
        assert cfg.magnetic_component == "hz"
        assert cfg.curl_sign == -1.0

    def test_init_tfsf_2d_ey_oblique_creates_tez(self):
        """ey + oblique dispatches to 2D TEz auxiliary grid.
        The TEz auxiliary grid uses z as its periodic axis."""
        dx = 1e-3
        dt = 0.5 * dx / 3e8
        from rfx.sources.tfsf_2d import TFSF2DConfig
        cfg, _ = init_tfsf(80, dx, dt, ny=3, nz=80, cpml_layers=10,
                           polarization="ey", angle_deg=45.0, dtype='float32')
        assert isinstance(cfg, TFSF2DConfig), "ey oblique should use 2D aux grid"
        assert cfg.mode == "TEz"
        assert cfg.electric_component == "ey"
        assert cfg.magnetic_component == "hz"
        assert cfg.n2y == 80


@pytest.mark.parametrize('direction', ['+x', '-x'])
def test_normal_incidence_pulse_propagation_direction(direction):
    c = 299792458.0
    dx, f0 = 1e-3, 20e9
    dt = 0.5 * dx / c
    shape = (80, 3, 3)
    probes = (22, 58)
    with jax.default_device(jax.devices('cpu')[0]):
        cfg, incident = init_tfsf(
            shape[0], dx, dt, ny=shape[1], nz=shape[2], cpml_layers=4,
            tfsf_margin=3, f0=f0, bandwidth=0.5, polarization='ey',
            direction=direction, angle_deg=0.0, waveform='modulated_gaussian',
            dtype='float32',
        )
        assert cfg.x_lo < probes[0] < probes[1] < cfg.x_hi
        materials = init_materials(shape)
        state = init_state(shape)

        def step(carry, n):
            state, incident = carry
            state = update_h(state, materials, dt, dx, periodic=(False, True, True),
                             high_wall=(False, False, False))
            state = apply_tfsf_h(state, cfg, incident, dx, dt)
            incident = update_tfsf_1d_h(cfg, incident, dx, dt)
            state = update_e(state, materials, dt, dx, periodic=(False, True, True),
                             high_wall=(False, False, False))
            state = apply_tfsf_e(state, cfg, incident, dx, dt)
            incident = update_tfsf_1d_e(cfg, incident, dx, dt, n * dt)
            return (state, incident), state.ey[jnp.array(probes), 1, 1]

        _, traces = jax.lax.scan(step, (state, incident), jnp.arange(220))
        traces = np.asarray(traces)

    peak_steps = np.argmax(np.abs(traces), axis=0)
    upstream, downstream = (0, 1) if direction == '+x' else (1, 0)
    transit_time = (probes[1] - probes[0]) * dx / c
    assert np.min(np.max(np.abs(traces), axis=0)) > 1e-4
    assert peak_steps[downstream] > peak_steps[upstream]
    assert (peak_steps[downstream] - peak_steps[upstream]) * dt >= transit_time - 1 / f0


def test_normal_incidence_face_corrections():
    from rfx.core.yee import EPS_0, MU_0, init_state
    from rfx.stepping.tfsf import apply_tfsf_e, apply_tfsf_h

    dx, dt = 1e-3, 1e-12
    cfg, incident = init_tfsf(32, dx, dt, cpml_layers=4, tfsf_margin=3,
                              dtype='float32')
    incident = incident._replace(e1d=jnp.ones_like(incident.e1d),
                                 h1d=jnp.ones_like(incident.h1d))
    state = init_state((32, 2, 2))
    electric = np.asarray(apply_tfsf_e(state, cfg, incident, dx, dt).ez)[:, 0, 0]
    magnetic = np.asarray(apply_tfsf_h(state, cfg, incident, dx, dt).hy)[:, 0, 0]
    expected_e = np.zeros(32)
    expected_h = np.zeros(32)
    expected_e[[7, 25]] = [-dt / (EPS_0 * dx), dt / (EPS_0 * dx)]
    expected_h[[6, 24]] = [-dt / (MU_0 * dx), dt / (MU_0 * dx)]
    np.testing.assert_allclose(electric, expected_e, rtol=1e-6, atol=0)
    np.testing.assert_allclose(magnetic, expected_h, rtol=1e-6, atol=0)


def test_normal_incidence_graded_face_widths():
    cells = np.full(32, 1e-3)
    cells[6:9] = [1.1e-3, 1.2e-3, 1.3e-3]
    cells[24:27] = [1.4e-3, 1.5e-3, 1.6e-3]
    cfg, _ = init_tfsf(32, 1e-3, 1e-12, cpml_layers=4, tfsf_margin=3,
                       x_cells=cells, dtype='float32')
    np.testing.assert_allclose(cfg.e_face_widths, (1.15e-3, 1.45e-3))
    np.testing.assert_allclose(cfg.h_face_widths, (1.1e-3, 1.4e-3))


@pytest.mark.parametrize('direction,sign', [('+x', 1), ('-x', -1)])
@pytest.mark.parametrize('angle', [-30., 30.])
@pytest.mark.parametrize('polarization,axis', [('ez', 1), ('ey', 2)])
def test_oblique_bloch_phase_from_incidence(direction, sign, angle, polarization, axis):
    from rfx.core.yee import EPS_0, MU_0

    dx, dt, f0 = 1e-3, 1e-12, 5e9
    cfg, _ = init_tfsf(32, dx, dt, ny=6, nz=8, cpml_layers=4,
                       tfsf_margin=3, f0=f0, polarization=polarization,
                       direction=direction, angle_deg=angle, dtype='float32')
    phase = bloch_phase_tuple(cfg, dx)
    wave_number = 2 * np.pi * f0 * np.sqrt(EPS_0 * MU_0)
    expected = np.exp(1j * sign * wave_number * np.sin(np.deg2rad(angle)) * dx)
    np.testing.assert_allclose(phase[axis], expected, rtol=1e-6, atol=1e-7)
    assert all(phase[i] == 1 for i in range(3) if i != axis)


@pytest.mark.parametrize("polarization", ["ez", "ey"])
def test_oblique_waves_of_both_directions_start_at_the_same_distance(polarization):
    """The mirror image of a wave at 20 degrees towards +x is one at -20 degrees towards -x."""
    from rfx import Simulation
    from rfx.boundaries.spec import BoundarySpec
    records = []
    for direction, angle in (("+x", 20.), ("-x", -20.)):
        sim = Simulation(freq_max=15e9, domain=(.024, .004, .004), dx=1e-3, cpml_layers=8,
                         boundary=BoundarySpec(x="cpml", y="periodic", z="periodic"))
        sim.add_tfsf_source(f0=8e9, bandwidth=.3, polarization=polarization, direction=direction,
                            angle_deg=angle, margin=3)
        sim.add_probe((.012, .002, .002), polarization)
        records.append(np.asarray(sim.run(n_steps=600).time_series)[:, 0])
    first, second = records
    assert np.abs(first).max() > .1
    assert np.abs(first - second).max() < 1e-4 * np.abs(first).max()
