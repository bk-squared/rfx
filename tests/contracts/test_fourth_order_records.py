import json

import jax.numpy as jnp
import numpy as np
import pytest

import rfx
from rfx.io import save_experiment_report
from rfx.measurement.plan import measurement_plan
from rfx.probes.sparam_driver import compute_lumped_wire_s_matrix_via_scan


_POINT = (.006,) * 3


def _cube():
    return rfx.Simulation(domain=(.012,) * 3, dx=.002, freq_max=40e9,
                          boundary="pec", stencil_order=4)


def test_default_scan_reaches_delayed_drive():
    sim = _cube()
    drive = rfx.CustomWaveform(lambda t: jnp.where(t >= .7e-9, 1., 0.))
    sim.add_port(_POINT, "ez", impedance=50., waveform=drive)
    freqs = np.array([5e9])
    explicit, _ = compute_lumped_wire_s_matrix_via_scan(sim, freqs, n_steps=230)
    default, _ = compute_lumped_wire_s_matrix_via_scan(sim, freqs)
    assert abs(explicit.item()) > .9
    np.testing.assert_array_equal(default, explicit)


def test_settling_window_starts_after_last_drive_sample():
    sim = _cube()
    drive = rfx.CustomWaveform(lambda t: jnp.where(t < .48e-9, 1., 0.))
    sim.add_port(_POINT, "ez", impedance=50., waveform=drive)
    _, _, detail = compute_lumped_wire_s_matrix_via_scan(
        sim, np.array([5e9]), n_steps=160, return_settling=True)
    assert detail["window_starts"][160][0] == 147


def test_mixed_scan_reaches_wire_drive_in_last_tenth_of_period():
    sim = rfx.Simulation(freq_max=10e9, domain=(.04, .012, .008), dx=.001,
                          boundary="pec", stencil_order=4)
    sim.add_material("sub", eps_r=2.2)
    sim.add(rfx.Box((0.,) * 3, (.04, .012, .002)), material="sub")
    trace = rfx.Box((.005, .004, .002), (.035, .008, .002))
    sim.add(trace, material="pec")
    drive = rfx.CustomWaveform(lambda t: jnp.where(t >= 95e-12, 1., 0.))
    sim.add_port((.005, .006, 0.), "ez", impedance=50., extent=.002,
                 terminates=trace, waveform=drive)
    sim.add_msl_port(position=(.035, .006, 0.), width=.004, height=.002, direction="-x",
                     impedance=50., eps_r_sub=2.2, n_probe_offset=5, n_probe_spacing=3)
    _, diagnostics = sim.compute_mixed_s_matrix(
        freqs=np.array([5e9]), num_periods=1., skip_preflight=True,
        magnitude_channel="wave", enforce_passivity=False, return_diagnostics=True)
    assert abs(diagnostics["v_lw"][0, 0, 0]) > 0.


@pytest.mark.parametrize("entry,skip", [("run", False), ("run", True), ("forward", True)])
def test_pulse_between_executed_samples_is_refused(entry, skip):
    sim = _cube()
    tau = .02 * sim._build_grid().dt
    pulse = rfx.ModulatedGaussian(f0=6e9, bandwidth=1 / (6e9 * np.pi * tau), cutoff=50)
    sim.add_source(_POINT, "ez", waveform=pulse, amplitude_kind="field")
    sim.add_probe(_POINT, "ez")
    with pytest.raises(ValueError, match="not resolved by dt"):
        getattr(sim, entry)(n_steps=3, skip_preflight=skip)


def test_measurement_times_match_executed_steps(tmp_path):
    sim = _cube()
    sim.add_source(_POINT, "ez")
    sim.add_probe(_POINT, "ez")
    clock = measurement_plan(sim, n_steps=3).time_base
    result = sim.forward(n_steps=3, skip_preflight=True)
    assert clock.time(0, "E") == result.dt
    assert clock.time(1, "H") == 1.5 * result.dt
    assert result.realized_geometry.dt == result.dt == sim.plan_mesh(n_steps=3).cfl["dt"]
    report = tmp_path / "report.json"
    save_experiment_report(report, sim, result)
    assert json.loads(report.read_text())["grid"]["dt"] == result.dt
