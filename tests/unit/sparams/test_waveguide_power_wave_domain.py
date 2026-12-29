"""Every modal S assembler applies both ports' strict propagation domain."""
from types import SimpleNamespace
import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx.core.scale import Scaled
from rfx.measurement import waveguide_modal as wm, waveguide_power, waveguide_s as ws
from rfx.measurement.waveguide_power import REFLECTION_FROM_POWER, WaveguideCutoffWarning
from rfx.model.waveguide_modes import PortMedium


FLUX_REFLECTION_RTOL = .5 * (REFLECTION_FROM_POWER / .25)**4


class Record(SimpleNamespace):
    def _replace(self, **kw):
        return Record(**(vars(self) | kw))


def record(cutoff=6e9, **kw):
    z = jnp.zeros(4)
    return Record(**(dict(
        freqs=jnp.array([5e9, 6e9, 7e9, 9e9]), f_cutoff=cutoff,
        mode_type="TE", mode_indices=(1, 0), medium=PortMedium(),
        direction="+x", dt=0., dx=.001, a=.025, b=.012,
        normal_axis="x", probe_x=3, ref_x=2, x_index=1,
        u_lo=0, u_hi=3, v_lo=0, v_hi=3, src_amp=1.,
        v_ref_t=z, i_ref_t=z, v_probe_t=z, i_probe_t=z, v_inc_t=z,
        n_steps_recorded=4, probe_medium_matches=True,
    ) | kw))


def check_warning(caught, ports=2):
    notices = [w for w in caught if issubclass(w.category, WaveguideCutoffWarning)]
    assert len(notices) == 1
    assert notices[0].filename == __file__
    msg = str(notices[0].message)
    assert "below cutoff" in msg and "no power wave" in msg
    assert "TE10" in msg and "bins [0, 1]" in msg
    if ports == 2:
        assert "port 1" in msg and "bins [0, 1, 2]" in msg


@pytest.fixture
def manufactured(monkeypatch):
    import rfx.stepping.uniform_loop as loop
    import rfx.measurement as measurement
    import rfx.measurement.flux_weights as flux_weights
    import rfx.boundaries.pec as pec

    def run(grid, materials, n_steps, *, waveguide_ports, **kw):
        ref = materials == "reference"
        cfgs = [c._replace(v_ref_t=jnp.full(4, .5 if ref else 1.)) for c in waveguide_ports]
        mons = [Record(e1_dft=jnp.full(4, 4. if ref else 1.)) for c in cfgs]
        return Record(waveguide_ports=cfgs, flux_monitors=mons)

    monkeypatch.setattr(loop, "run", run)
    monkeypatch.setattr(ws, "resolve_cpml_axes", lambda grid, axes: axes)
    monkeypatch.setattr(ws, "_s_matrix_port_waves", lambda cfg, **kw: (jnp.full(4, 2.), cfg.v_ref_t))
    monkeypatch.setattr(ws, "_modal_net_power", lambda cfg: Scaled(np.full(4, 4. if float(cfg.v_ref_t[0]) == .5 else 1.), np.zeros(4, int)))
    monkeypatch.setattr(pec, "resolve_wall_faces", lambda *a: ((), ()))
    monkeypatch.setattr(measurement, "grid_flux_monitor", lambda *a, **kw: Record(
        index=kw["index"],
        **{k: jnp.zeros(4, complex) for k in ("e1_dft", "e2_dft", "h1_dft", "h2_dft")}))
    monkeypatch.setattr(flux_weights, "scaled_flux", lambda mon: Scaled(
        mon.e1_dft, jnp.zeros(4, int)))
    return [record(), record(7e9)]


def power_factor(receiving, driving, f=9e9):
    """sqrt(Z_driving / Z_receiving) of two TE modes, from the closed form."""
    zi, zj = (np.sqrt(1.25663706212e-6 / (8.8541878128e-12 * cfg.medium.eps_r)) / np.sqrt(1 - (cfg.f_cutoff / f) ** 2)
              for cfg in (receiving, driving))
    return np.sqrt(zj / zi)


@pytest.mark.parametrize("lane", ["single", "unequal", "multi", "flux", "multi_flux", "normalized"])
def test_matrix_assemblers(lane, manufactured):
    """The reflected wave made up here is 0.25 where the power says sqrt(0.75), so the flux lanes show the wave's small weight."""
    cfgs = manufactured
    if lane == "unequal":
        cfgs[1] = cfgs[1]._replace(medium=PortMedium(2., 1.))
    grid = Record(shape=(5, 4, 4))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        if lane in ("single", "unequal"):
            got = ws.extract_waveguide_s_matrix(grid, "device", cfgs, 4, cpml_axes="x")
        elif lane == "multi":
            got, _ = ws.extract_multimode_s_matrix(grid, "device", [[c] for c in cfgs], 4, cpml_axes="x")
        elif lane == "multi_flux":
            got, _ = ws.extract_multimode_s_matrix_flux(grid, "device", "reference", [[c] for c in cfgs], 4, cpml_axes="x")
        else:
            fn = ws.extract_waveguide_s_matrix_flux if lane == "flux" else ws.extract_waveguide_s_params_normalized
            got = fn(grid, "device", "reference", cfgs, 4, cpml_axes="x")
    got = np.asarray(got)
    check_warning(caught)
    for i in range(2):
        for j in range(2):
            defined = np.array([False, False, i == j == 0, True])
            assert np.isnan(got[i, j, ~defined]).all()
            expected = .25 if lane == "normalized" and i == j else .5
            if lane in ("flux", "multi_flux") and i == j:
                expected = np.sqrt(.75)
            if lane in ("single", "unequal", "multi", "normalized") and i != j:
                expected *= power_factor(cfgs[i], cfgs[j])
            rtol = FLUX_REFLECTION_RTOL if lane in ("flux", "multi_flux") and i == j else 2e-6
            np.testing.assert_allclose(got[i, j, defined], expected, rtol=rtol)


def test_flux_transmission_excludes_power_dissipated_before_the_receiver(manufactured, monkeypatch):
    """Four units enter, one reflects, one transmits, and two heat the load; the reference guide reflects none."""
    import rfx.stepping.uniform_loop as loop

    def run(grid, materials, n_steps, *, waveguide_ports, flux_monitors, **kw):
        sign = 1 if waveguide_ports[0].src_amp else -1
        own = 0. if materials == "reference" else -1.
        if materials == "reference":
            power = {2: 4., 5: 4., 7: 4.}
        elif sign == 1:
            power = {2: 3., 5: 1., 7: 1.}
        else:
            power = {2: 1., 5: 3., 7: 3.}
        monitors = [m._replace(e1_dft=jnp.full(4, sign * power[m.index])) for m in flux_monitors]
        cfgs = [c._replace(v_ref_t=jnp.full(4, own if c.src_amp else 1.)) for c in waveguide_ports]
        return Record(waveguide_ports=cfgs, flux_monitors=monitors)

    monkeypatch.setattr(loop, "run", run)
    cfgs = [
        record(4e9, x_index=1, ref_x=2, probe_x=5),
        record(4e9, x_index=8, ref_x=7, probe_x=5, direction="-x"),
    ]
    got = ws.extract_waveguide_s_matrix_flux(
        Record(shape=(10, 4, 4)), "device", "reference", cfgs, 4, cpml_axes="x",
    )
    expected = np.array([[-.5, .5], [.5, -.5]])
    np.testing.assert_allclose(got, np.repeat(expected[:, :, None], 4, axis=2), atol=2e-6)


@pytest.mark.parametrize("lane", ["pair", "s11", "s21", "overlap"])
def test_scalar_extractors(lane, monkeypatch):
    cfg = record()
    monkeypatch.setattr(ws, "_extract_port_waves_from_time_series", lambda *a: (jnp.full(4, 2.), jnp.ones(4)))
    monkeypatch.setattr(waveguide_power, "_compute_mode_impedance", lambda *a, **kw: jnp.ones(4))
    monkeypatch.setattr(wm, "mode_self_overlap", lambda *a: 1.)
    acc = Record(p1_ref_dft=jnp.full(4, 3.), p2_ref_dft=jnp.ones(4),
                 p1_probe_dft=jnp.full(4, 3.), p2_probe_dft=jnp.ones(4))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        got = {"pair": lambda: ws.extract_waveguide_sparams(cfg),
               "s11": lambda: (ws.extract_waveguide_s11(cfg),),
               "s21": lambda: (ws.extract_waveguide_s21(cfg),),
               "overlap": lambda: wm.extract_waveguide_sparams_overlap(acc, cfg)}[lane]()
    check_warning(caught, ports=1)
    for k, value in enumerate(got):
        assert np.isnan(np.asarray(value)[:2]).all()
        expected = 1. if lane == "s21" or k == 1 else .5
        np.testing.assert_array_equal(np.asarray(value)[2:], expected)


@pytest.mark.parametrize("lane", ["pair", "s11"])
@pytest.mark.parametrize("policy", ["mps", "gpu"])
def test_traced_cutoff_notice_without_host_callbacks(lane, policy, monkeypatch):
    from rfx import Simulation, _traced_check
    from rfx.backend import BackendClass

    sim = Simulation(freq_max=12e9, domain=(.12, .024, .012), dx=.002,
                     boundary={"x": "cpml", "y": "pec", "z": "pec"}, cpml_layers=8)
    sim.add_waveguide_port(.02, direction="+x", name="launch", f0=9e9,
                          freqs=np.array([5e9, 8e9, 10e9]), ref_offset=3, probe_offset=10)
    cfg = sim.forward(n_steps=200, skip_preflight=True).waveguide_ports["launch"]
    extract = (lambda c: ws.extract_waveguide_sparams(c)[0]) if lane == "pair" else ws.extract_waveguide_s11
    below = np.asarray(cfg.freqs) <= cfg.f_cutoff
    assert below.any() and (~below).any()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        reference = np.asarray(extract(cfg))
    np.testing.assert_array_equal(np.isnan(reference), below)
    assert np.isfinite(reference[~below]).all()
    notices = [w for w in caught if issubclass(w.category, WaveguideCutoffWarning)]
    assert len(notices) == 1
    assert "TE10" in str(notices[0].message) and "bins [0]" in str(notices[0].message)

    backend = (BackendClass("mps", True, "slab", "memory_stats_if_available", False)
               if policy == "mps" else BackendClass("gpu", True, "padded", "memory_stats", True))
    monkeypatch.setattr(_traced_check, "backend_class", lambda: backend)
    if policy == "gpu":
        def no_cpu():
            raise RuntimeError("No CPU device")
        monkeypatch.setattr(_traced_check, "host_cpu_device", no_cpu)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        got = np.asarray(jax.jit(lambda f: extract(cfg._replace(freqs=f)))(cfg.freqs))
        jax.effects_barrier()
    np.testing.assert_array_equal(np.isnan(got), below)
    np.testing.assert_array_equal(np.isnan(got), np.isnan(reference))
    assert np.isfinite(got[~below]).all()
    np.testing.assert_allclose(got[~below], reference[~below], rtol=1e-5)
    notices = [w for w in caught if issubclass(w.category, WaveguideCutoffWarning)]
    assert len(notices) == 1
    assert notices[0].filename == __file__
    assert str(notices[0].message) == (
        "Waveguide S: an entry whose mode is outside its propagation band is NaN; this backend "
        "cannot list those ports and bins inside compiled code")


def test_defined_objective_gradient(manufactured, monkeypatch):
    cfgs = manufactured
    INVALID_DENOMINATOR = 1e-25

    def objective(x):
        """The invalid denominator's squared reciprocal overflows in float32 reverse AD unless inputs are guarded first."""
        a = jnp.array([INVALID_DENOMINATOR, INVALID_DENOMINATOR, 2., 2.]) * x
        monkeypatch.setattr(ws, "_s_matrix_port_waves", lambda cfg, **kw: (a, jnp.ones(4)))
        s = ws.extract_waveguide_s_matrix(Record(shape=(5, 4, 4)), "device", cfgs, 4, cpml_axes="x")
        return jnp.real(s[:, :, -1]).sum()

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        got = jax.grad(objective)(jnp.float32(1.))
    assert np.isfinite(got)
    impedances = [1 / np.sqrt(1 - (cfg.f_cutoff / 9e9) ** 2) for cfg in cfgs]
    between = np.sqrt(impedances[0] / impedances[1])
    np.testing.assert_allclose(got, -(1. + between / 2 + 1 / between / 2), rtol=1e-6)


@pytest.mark.parametrize("normalize", [True, "flux"])
def test_nonuniform_assemblers(normalize, manufactured, monkeypatch):
    from rfx import Simulation
    import rfx.sparams.waveguide as calculator
    import rfx.runners.nonuniform as runner
    import rfx.preflight.waveguide as preflight
    import rfx.sources.waveguide_port as facade

    sim = Simulation(freq_max=9e9, domain=(.12, .024, .012), dx=.002,
                     dx_profile=np.full(60, .002), cpml_layers=8,
                     boundary={"x": "cpml", "y": "pec", "z": "pec"})
    for name, x, direction in [("left", .02, "+x"), ("right", .10, "-x")]:
        sim.add_waveguide_port(x, direction=direction, name=name, f0=8e9,
                              freqs=manufactured[0].freqs)
    monkeypatch.setattr(runner, "_build_waveguide_port_config_nu",
                        lambda sim, entry, *a: manufactured[entry.name == "right"])
    monkeypatch.setattr(preflight, "resolve_preflight_port_configs", lambda sim, grid, cfgs, **kw: cfgs)
    monkeypatch.setattr(calculator, "_empty_waveguide_reference", lambda *a: sim)
    monkeypatch.setattr(calculator, "_warn_if_ringdown_truncated", lambda *a, **kw: None)
    monkeypatch.setattr(calculator, "_waveguide_s21_phase_residual", lambda *a, **kw: (None, {}))
    monkeypatch.setattr(calculator, "resolve_reported_planes", lambda *a, **kw: Record(reference=0.))
    monkeypatch.setattr(facade, "waveguide_plane_positions", lambda cfg: {"reference": 0.})
    monkeypatch.setattr(ws, "_port_waves", lambda cfg, **kw: (jnp.full(4, 2.), cfg.v_ref_t))
    calls = []

    def run(*a, **kw):
        ref = bool(len(calls) % 2)
        calls.append(ref)
        cfgs = {name: cfg._replace(v_ref_t=jnp.full(4, .5 if ref else 1.))
                for name, cfg in zip(("left", "right"), manufactured)}
        grid = sim._build_realized_grid()
        materials, debye, lorentz, *_ = sim._assemble_materials_nu(grid)
        from rfx.measurement.echo_bound import runner_echo_bound
        echo_bound = runner_echo_bound(sim, grid, materials, debye=debye, lorentz=lorentz,
                                       waveguide_ports=cfgs)
        return Record(grid=grid, waveguide_ports=cfgs, settling_echo_bound=echo_bound,
                      waveguide_port_flux=[Scaled(jnp.full(4, 4. if ref else 1.), jnp.zeros(4, int))]*2)

    monkeypatch.setattr(runner, "run_nonuniform_path", run)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = calculator._compute_waveguide_s_matrix_nu(sim, n_steps=4, num_periods=1., normalize=normalize)
    check_warning(caught)
    assert result.incident_dc is None
    s = np.asarray(result.s_params)
    for drive, row in enumerate(result.settling_witness):
        np.testing.assert_array_equal(row["eligible_per_bin"], np.isfinite(s[:, drive]).any(axis=0))
        assert row["status"] == "undetermined"
    for i in range(2):
        for j in range(2):
            defined = np.array([False, False, i == j == 0, True])
            assert np.isnan(s[i, j, ~defined]).all()
            expected = .5 if i != j else (.25 if normalize is True else np.sqrt(.75))
            if normalize is True and i != j:
                expected *= power_factor(manufactured[i], manufactured[j])
            rtol = FLUX_REFLECTION_RTOL if normalize == "flux" and i == j else 2e-6
            np.testing.assert_allclose(s[i, j, defined], expected, rtol=rtol)


@pytest.mark.parametrize("entry", ["run", "forward"])
def test_declared_run_forward_records(entry, monkeypatch):
    from rfx.measurement.declared import package_declared_measurements
    import rfx.sparams._waveguide_planes as planes

    cfg = record()
    sim = Record(_flux_monitors=[], _waveguide_ports=[Record(name="launch", amplitude=1.0)])
    monkeypatch.setattr(ws, "_extract_port_waves_from_time_series", lambda *a: (jnp.full(4, 2.), jnp.ones(4)))
    monkeypatch.setattr(ws, "waveguide_plane_positions", lambda cfg: dict(source=0., reference=0., probe=.01))
    monkeypatch.setattr(planes, "resolve_reported_planes", lambda *a, **kw: (0., .01, "measured"))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        got = package_declared_measurements(sim, Record(), entry=entry, flux_monitors=[], waveguide_cfgs=[cfg])
    check_warning(caught, ports=1)
    assert got["waveguide_sparams"]["launch"].incident_dc is None
    for key, expected in [("s11", .5), ("s21", 1.)]:
        value = getattr(got["waveguide_sparams"]["launch"], key)
        assert np.isnan(value[:2]).all()
        np.testing.assert_array_equal(value[2:], expected)


def test_a_bin_between_the_guides_cutoff_and_that_of_the_time_step_carries_no_power():
    """sin(pi f dt)/(pi dt) must exceed the cutoff: 4.161 GHz over a 4.16 GHz cutoff does not travel on 7.7 ps steps."""
    from rfx.measurement.waveguide_power import power_wave_defined
    from rfx.model.waveguide_modes import _compute_beta, _compute_mode_impedance

    at = dict(medium=PortMedium(1.0, 1.0), dt=7.7e-12, dx=4e-3)
    freqs = jnp.array([4.1e9, 4.161e9, 4.17e9, 8e9])
    cfg = record(4.16e9, freqs=freqs, dt=at["dt"], dx=at["dx"])
    travels = np.real(np.asarray(_compute_beta(freqs, 4.16e9, **at))) > 0
    assert travels.tolist() == [False, False, True, True]
    assert np.asarray(power_wave_defined(cfg)).tolist() == travels.tolist()
    assert np.asarray(power_wave_defined(cfg._replace(dt=0.0))).tolist() == [False, True, True, True]
    impedance = np.real(np.asarray(_compute_mode_impedance(freqs, 4.16e9, "TE", **at)))
    assert impedance[0] == impedance[1] == np.float32(1e30) and np.all(impedance[2:] < 1e5)
    with pytest.raises(ValueError, match="not above the mode's cutoff"):
        wm.overlap_modal_amplitude(None, cfg, 1, 4e-3, freq=4.161e9)


def test_every_reader_of_a_guided_wave_uses_the_cutoff_of_the_time_step():
    """4167053312 Hz lies 1.3e-8 below what the 4.16 GHz cutoff asks for on 7.7 ps steps; float32 cannot tell."""
    from rfx.measurement.record_end import echo_group_factor
    from rfx.measurement.waveguide_power import power_wave_defined

    freqs = jnp.array([4.161e9, 4167053312., 4.17e9], jnp.float32)
    cfg = record(4.16e9, freqs=freqs, dt=7.7e-12, dx=4e-3, v_ref_t=jnp.eye(4)[0], i_ref_t=jnp.eye(4)[0])
    expected = [False, False, True]
    assert np.asarray(power_wave_defined(cfg)).tolist() == expected
    traced = jax.jit(lambda f: power_wave_defined(cfg._replace(freqs=f)))(freqs)
    assert np.asarray(traced).tolist() == expected
    with pytest.warns(WaveguideCutoffWarning, match=r"bins \[0, 1\]"):
        waves = np.asarray(ws.extract_waveguide_port_waves(cfg))
    assert np.isnan(waves[:, :2]).all() and np.all(abs(waves[:, 2]) < 1e6)
    stepped = np.sin(np.pi * 4.17e9 * cfg.dt) / (np.pi * cfg.dt)
    assert echo_group_factor([cfg]) == pytest.approx(np.sqrt(1 - (4.16e9 / stepped)**2), rel=.01)


@pytest.mark.parametrize("dt", [0., 7.7e-12])
def test_eager_and_compiled_calls_read_the_same_bins_beside_the_cutoff(dt):
    """Every single-precision frequency around the bound, given to the compiled call or closed over by it."""
    from rfx.measurement.waveguide_power import power_wave_defined

    start = 4.16e9 if dt == 0 else np.arcsin(np.pi * 4.16e9 * dt) / (np.pi * dt)
    freqs = jnp.asarray(np.float32(start) + np.spacing(np.float32(start)) * np.arange(-40, 60, dtype=np.float32))
    cfg = record(4.16e9, freqs=freqs, dt=dt, dx=4e-3, v_ref_t=jnp.eye(4)[0], i_ref_t=jnp.eye(4)[0])
    eager = np.asarray(power_wave_defined(cfg))
    assert not eager[:41].any() and eager[60:].all() and np.all(np.diff(eager.astype(int)) >= 0)
    np.testing.assert_array_equal(jax.jit(lambda f: power_wave_defined(cfg._replace(freqs=f)))(freqs), eager)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", WaveguideCutoffWarning)
        for waves in (ws.extract_waveguide_port_waves(cfg), jax.jit(lambda: ws.extract_waveguide_port_waves(cfg))(),
                      jax.jit(lambda f: ws.extract_waveguide_port_waves(cfg._replace(freqs=f)))(freqs)):
            np.testing.assert_array_equal(np.isnan(np.asarray(waves)), np.broadcast_to(~eager, (2, 100)))
            assert np.all(abs(np.asarray(waves)[:, eager]) < 1e9)


def test_mesh_stop_band_has_no_power_wave_or_delayed_echo():
    from rfx.measurement.waveguide_power import power_wave_defined
    from rfx.model.waveguide_modes import slowest_group_factor

    cfg = record(4.16e9, freqs=jnp.array([10e9, 45e9]), dt=7.5e-12, dx=.004, v_ref_t=jnp.eye(4)[0])
    with pytest.warns(WaveguideCutoffWarning, match=r"mesh limit.*bins \[1\]"):
        waves = np.asarray(ws.extract_waveguide_port_waves(cfg))
    assert np.all(np.isfinite(waves[:, 0])) and np.all(np.isnan(waves[:, 1]))
    with pytest.warns(WaveguideCutoffWarning, match=r"bins \[1\]"):
        s11 = ws.extract_waveguide_s11(cfg)
    assert np.isfinite(s11[0]) and np.isnan(s11[1])
    mask = jax.jit(lambda f: power_wave_defined(cfg._replace(freqs=f)))(cfg.freqs)
    np.testing.assert_array_equal(mask, [True, False])
    assert slowest_group_factor(cfg._replace(freqs=cfg.freqs[1:])) == 1.
    assert .8 < slowest_group_factor(cfg) < .9
    with pytest.raises(ValueError, match="mesh propagation limit"):
        wm.overlap_modal_amplitude(None, cfg, 1, .004, freq=45e9)


def test_graded_z_port_uses_axial_pitch_for_launch_split_shift_and_echo():
    from rfx import Simulation
    from rfx.core.yee import init_state
    from tests.unit.ports.test_waveguide_incident_tables import numpy_reference

    h, dx, f = .004, .002, 10e9
    sim = Simulation(freq_max=12e9, domain=(.04, .02, .12), dx=dx, dz_profile=np.full(30, h),
                     boundary=dict(x="pec", y="pec", z="cpml"), cpml_layers=8)
    sim.add_waveguide_port(.02, direction="+z", name="launch", f0=f, freqs=np.array([f]))
    result = sim.run(n_steps=400, skip_preflight=True)
    cfg = result.waveguide_ports["launch"]
    c, dt = 299792458., cfg.dt
    across = 2 / dx * np.sin(np.pi / 40)
    omega = 2 / dt * np.sin(np.pi * f * dt)
    along = np.sqrt((omega / c)**2 - across**2)
    half = np.arcsin(h / 2 * along)
    velocity = c**2 * along / omega * np.cos(half) / np.cos(np.pi * f * dt)
    assert float(result.settling_echo_bound["g"]) == pytest.approx(velocity / c, rel=1e-6)
    delay = 2 * np.linalg.norm([.04, .02, .12]) / velocity
    assert float(result.settling_echo_bound["tau_max"]) == pytest.approx(delay, rel=1e-6)

    _, magnetic = numpy_reference(dict(
        medium=cfg.medium, dt=dt, dx=h, f_c=c * across / (2 * np.pi), mode_type="TE",
        f0=f, t0=cfg.src_t0, tau=cfg.src_tau), length=2**16)
    np.testing.assert_allclose(cfg.h_inc_table, magnetic[:400], atol=1e-5 * abs(magnetic).max())
    one, zero = jnp.ones(1), jnp.zeros(1)
    s11, _ = ws.extract_waveguide_sparams(cfg, ref_shift=h, v_ref_dft=one, i_ref_dft=zero,
                                         v_probe_dft=one, i_probe_dft=zero)
    np.testing.assert_allclose(s11, np.exp(4j * half), atol=2e-6)

    z = 4e-7 * np.pi * omega / along
    k = jnp.arange(result.grid.shape[2]) - cfg.ref_x
    profile = jnp.sin(jnp.pi * jnp.arange(result.grid.shape[0]) / 20)[:, None, None]
    ey = profile * jnp.cos(2 * half * k)
    hx = -profile * jnp.cos(np.pi * f * dt + half * (2 * k + 1)) / z
    state = init_state(result.grid.shape)
    state = state._replace(ey=ey + state.ey, hx=hx + state.hx)
    forward, backward = wm.overlap_modal_amplitude(state, cfg, cfg.ref_x, dx)
    assert forward > 0 and abs(backward / forward) < 1e-5


def test_temporal_alias_has_no_travelling_wave():
    from rfx import Simulation
    from rfx.model.waveguide_modes import port_dispersion

    sim = Simulation(freq_max=540e9, domain=(.022, .016, .008), dx=.001,
                     boundary=dict(x="cpml", y="pec", z="pec"), cpml_layers=5)
    freqs = np.array([20e9, 1 / sim._build_grid().dt - 20e9])
    sim.add_waveguide_port(.005, name="src", f0=20e9, freqs=freqs, probe_offset=8)
    cfg = sim.run(n_steps=240, skip_preflight=True).waveguide_ports["src"]
    host = port_dispersion(cfg, host=True)
    traced = jax.jit(lambda f: port_dispersion(cfg, f).travels)(cfg.freqs)
    np.testing.assert_array_equal(host.travels, [True, False])
    np.testing.assert_array_equal(traced, [True, False])
    assert np.isnan(host.group_velocity[1])
    with pytest.warns(WaveguideCutoffWarning, match=r"bins \[1\]"):
        s11 = ws.extract_waveguide_s11(cfg)
    assert np.isfinite(s11[0]) and np.isnan(s11[1])
    assert any("Nyquist" in str(issue) for issue in sim.preflight())
