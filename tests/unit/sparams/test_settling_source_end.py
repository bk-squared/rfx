"""Post-source timing and unavailable-witness edge cases (#1426)."""
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx.api._sparams import settling_verdict
from rfx.grid import C0
from rfx.measurement.record_end import injection_end, source_end_step
from rfx.sources.waveguide_port import settling_db_from_named_records


def test_source_end_uses_last_lobe_own_peak_and_transit():
    first = np.array([0., 2., 0., 1., 0., 0., 0., 0., 0., 0.])
    second = np.array([0., 1e-12, 0., 0., 0., 0., 0., 0., 0., 0.])
    assert source_end_step([(first, C0 * .21), (second, 0.)], 10, .1) == 7
    assert source_end_step([(np.ones(10), 0.)], 10, .1) is None
    assert source_end_step([(np.zeros(10), 0.)], 10, .1) == 0


def test_callable_sampling_is_runner_float32_arithmetic():
    def waveform(t):
        return jnp.sin(t * 7.) * jnp.exp(-t * t)
    dt = .100000003
    samples = np.abs(np.asarray(jax.vmap(waveform)(jnp.arange(100, dtype=jnp.float32) * dt), dtype=np.float64))
    end, rows = source_end_step([(waveform, 0.)], 100, dt, return_detail=True)
    np.testing.assert_array_equal(rows[0][0], samples)
    assert end == int(np.flatnonzero(samples > 1e-6 * samples.max())[-1]) + 1


@pytest.mark.parametrize('end', [None, 90, 91, 100])
def test_missing_source_end_or_tail_is_never_a_pass(end):
    value, detail = settling_db_from_named_records(
        [('p', np.exp(-np.arange(100)/5))], source_end_index=end, return_detail=True,
        dt=1., freqs=[.1], freq_max=.1)
    assert np.isnan(value)
    assert settling_verdict(value) == 'absent'
    assert detail['reason']


@pytest.mark.parametrize("constant", [False, True])
def test_post_source_variation_with_large_drive(constant):
    record = np.full(100, 1e-100) if constant else np.linspace(1e-100, 2e-100, 100)
    record[0] = 1e200
    value, detail = settling_db_from_named_records(
        [('p', record)], source_end_index=1, dt=1., freqs=[.1], freq_max=.1, return_detail=True)
    if constant:
        assert value <= -40
        assert detail['status'] == 'pass'
        assert 'no post-source variation' in detail['reason']
    else:
        assert np.isnan(value)
        assert detail['status'] == 'undetermined'
        assert detail['reason']


def test_registered_drives_include_farthest_record_and_skip_passive_ports():
    def waveform(t):
        return jnp.where(t < 2., 1., 0.)
    sim = SimpleNamespace(_ports=[
        SimpleNamespace(impedance=0., waveform=waveform, position=(0.,0.,0.)),
        SimpleNamespace(impedance=50., excite=False, waveform=lambda t: 1., position=(0.,0.,0.))],
        _msl_ports=[], _waveguide_ports=[], _tfsf=None)
    probes = [SimpleNamespace(position=(0.,0.,0.)), SimpleNamespace(position=(2.5*C0,0.,0.))]
    assert injection_end(20, 1., records=probes, sim=sim) == 5


def test_waveguide_uses_incident_record_and_farthest_plane():
    """The incident E table is the table the port applies, not the analytic v_inc_t."""
    from rfx.sources.waveguide_port import settling_db_from_port_records

    record = np.exp(-np.arange(100)/20.)
    incident = np.zeros(100)
    incident[:5] = 1.
    cfg = SimpleNamespace(
        src_amp=1., e_inc_table=incident, dt=1., freqs=np.array([.1]), source_x_m=0.,
        reference_x_m=0., probe_x_m=2.5*C0,
        **{name: record for name in ('v_ref_t', 'i_ref_t', 'v_probe_t', 'i_probe_t')})
    actual = settling_db_from_port_records([cfg])
    expected = settling_db_from_named_records(
        [("p", record)], dt=1., freqs=[.1], freq_max=.1, source_end_index=8)
    assert actual == pytest.approx(expected)


def test_forward_result_preserves_source_end_through_jit():
    from rfx.api._spec import ForwardResult

    @jax.jit
    def recorded(x):
        return ForwardResult(time_series=x, settling_source_end_index=10, dt=1., freqs=jnp.array([.1]))

    x = jnp.exp(-jnp.arange(100)/10.)
    result = recorded(x)
    expected = settling_db_from_named_records([('p', x)], source_end_index=10,
                                            dt=1., freqs=np.array(result.freqs), freq_max=float(result.freqs[0]))
    assert result.settling_db == pytest.approx(expected)


def test_tfsf_uses_its_waveform_and_launch_to_box_reach():
    from rfx.grid import Grid
    from rfx.measurement.settling import tfsf_source_drive
    from rfx.sources.tfsf import init_tfsf, line_source_value

    grid = Grid(freq_max=10e9, domain=(.03, .03, .03), dx=.003, cpml_layers=4)
    cfg, _ = init_tfsf(grid.nx, grid.dx, grid.dt, cpml_layers=4,
                      ny=grid.ny, nz=grid.nz, closed_box=True, n_steps=300, dtype='float32')
    waveform, distance = tfsf_source_drive(cfg, grid)
    expected_distance = (cfg.x_hi - cfg.source_p) * grid.dx
    assert distance(None) == pytest.approx(expected_distance)
    time = jnp.arange(300, dtype=jnp.float32)*grid.dt
    actual = jax.vmap(waveform)(time)
    launched = jax.vmap(lambda t: line_source_value(cfg, t, cfg.src_amp))(time)
    np.testing.assert_array_equal(actual, launched)
    t = np.asarray(time, dtype=np.float64)
    c, u = cfg.src_t0 / cfg.src_tau, t / cfg.src_tau
    arg = (t - cfg.src_t0) / cfg.src_tau
    bare = -2.0 * arg * np.exp(-arg**2)
    onset = np.exp(-c**2 - u**2) * (
        2 * c + (4 * c**2 - 2) * u - 4 * c * u**2 - 4 * c**2 * u**3)
    expected = cfg.src_amp * np.where(t >= 0, bare - onset, 0.0)
    np.testing.assert_allclose(actual, expected, atol=1e-6 * np.max(np.abs(expected)), rtol=0)


def test_traced_waveguide_metadata_reports_no_witness():
    from rfx.sources.waveguide_port import settling_db_from_port_records

    @jax.jit
    def diagnostic(x):
        cfg = SimpleNamespace(
            src_amp=x[0], v_inc_t=x, dt=1., source_x_m=0.,
            reference_x_m=0., probe_x_m=1.,
            **{name: x for name in ('v_ref_t', 'i_ref_t', 'v_probe_t', 'i_probe_t')})
        return settling_db_from_port_records([cfg])

    assert np.isnan(diagnostic(jnp.ones(100)))


def test_recorded_wire_endpoint_contributes_to_transit():
    drive = SimpleNamespace(impedance=0., waveform=lambda t: jnp.where(t < 2., 1., 0.),
                            position=(0., 0., 0.))
    sim = SimpleNamespace(_ports=[drive], _msl_ports=[], _waveguide_ports=[], _tfsf=None)
    record = SimpleNamespace(position=(0., 0., 0.), component='ez', extent=3*C0)
    assert injection_end(20, 1., records=[record], sim=sim) == 5


def test_real_forward_probe_transit_and_legacy_fallback():
    from rfx import Simulation

    sim = Simulation(freq_max=10e9, domain=(.024, .006, .006), dx=.001, boundary="pec")
    sim.add_port((.001, .003, .003), "ez", impedance=50.,
                 waveform=lambda t: jnp.where(t < 50e-12, 1., 0.))
    sim.add_probe((.023, .003, .003), "ez")
    result = sim.forward(n_steps=64, skip_preflight=True, checkpoint=False,
                         port_s11_freqs=np.array([1e9]))
    dt = float(result.dt)
    off = int(np.count_nonzero(np.arange(64) * dt < 50e-12))
    assert result.settling_source_end_index == off
    assert result.settling_probe_source_end_index == off + int(np.ceil(.022 / (C0 * dt)))
    assert result.settling_probe_source_end_index >= 64
    assert "source end outside record" in result.settling_witness["reason"]
    fallback = result._replace(settling_probe_source_end_index=None)
    assert "source end outside record" not in fallback.settling_witness["reason"]
