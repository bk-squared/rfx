"""An isolated lumped S scan leaves the declared excitation in the main record."""
import jax
import numpy as np
import pytest

from rfx import Box, GaussianPulse, Simulation
from rfx.runners._admission import default_run_forms_s


def _box(graded, drives, *, ignored=None):
    sim = Simulation(freq_max=20e9, domain=(.012, .008, .008), dx=.001, boundary="pec",
                     **({"dz_profile": np.full(8, .001)} if graded else {}))
    for x, driven in zip((.003, .009), drives):
        sim.add_port((x, .004, .003), "ez", impedance=50., excite=driven,
                     waveform=GaussianPulse(f0=8e9) if driven else ignored)
    sim.add_probe((.005, .004, .003), "ez")
    return sim


def _same_s(actual, expected):
    reference = np.asarray(expected)
    assert np.isfinite(reference).all() and np.max(np.abs(reference)) > 0
    np.testing.assert_allclose(actual, reference, rtol=0, atol=1e-4 * np.max(np.abs(reference)))


@pytest.mark.parametrize("graded", [False, True])
def test_jit_default_trace_and_matrix(graded):
    def solve(eps):
        sim = _box(graded, (True, True))
        sim.add_material("fill", eps_r=eps)
        sim.add(Box((0., 0., 0.), (.012, .008, .008)), material="fill")
        result = sim.run(n_steps=12, skip_preflight=True)
        return result.time_series, result.s_params

    trace, matrix = jax.jit(solve)(2.)
    reference, expected = solve(2.)
    assert trace.shape == (12, 1) and np.any(reference)
    assert matrix.shape == (2, 2, 50)
    np.testing.assert_allclose(trace, reference, rtol=0,
                               atol=9 * np.spacing(np.float32(np.max(np.abs(reference)))))
    _same_s(matrix, expected)


@pytest.mark.parametrize("graded", [False, True])
@pytest.mark.parametrize("drives", [(False,), (True, False)])
def test_passive_waveform_is_ignored_in_every_column(graded, drives):
    reference = _box(graded, drives).run(n_steps=32, skip_preflight=True)
    with pytest.warns(UserWarning, match="waveform is ignored"):
        sim = _box(graded, drives, ignored=lambda t: 0. * t)
    result = sim.run(n_steps=32, skip_preflight=True)
    assert np.isfinite(reference.s_params).all()
    np.testing.assert_array_equal(result.s_params, reference.s_params)
    np.testing.assert_array_equal(result.time_series, reference.time_series)
    if graded and len(drives) > 1:
        forward = sim.forward(n_steps=32, skip_preflight=True, port_s11_freqs=result.freqs)
        _same_s(forward.s_params, reference.s_params)


@pytest.mark.distributed
@pytest.mark.parametrize("graded", [False, True])
@pytest.mark.parametrize("drives", [(False,), (True, False), (False, False)])
def test_distributed_passive_scan_preserves_main_record(two_devices, graded, drives):
    one = _box(graded, drives).run(n_steps=32, skip_preflight=True)
    with pytest.warns(UserWarning, match="waveform is ignored"):
        sim = _box(graded, drives, ignored=lambda t: 0. * t)
    result = sim.run(n_steps=32, skip_preflight=True, devices=two_devices)
    assert default_run_forms_s(sim, devices=two_devices)
    assert result.s_params.shape == (len(drives), len(drives), 50)
    _same_s(result.s_params, one.s_params)
    assert len(result.sparam_time_records) == len(drives)
    for a, b in zip(result.sparam_time_records, one.sparam_time_records, strict=True):
        peak = np.max(np.abs(b.samples))
        np.testing.assert_allclose(a.samples, b.samples, rtol=0, atol=9 * np.spacing(np.float32(peak)))
    if not any(drives):
        assert not np.any(result.time_series)


def test_subgrid_passive_scan_uses_default_pulse():
    def solve(driven, waveform):
        sim = Simulation(freq_max=10e9, domain=(.012, .012, .020), dx=.002, boundary="pec")
        sim.add_refinement((0., .014), ratio=2, validation="research")
        sim.add_port((.004, .006, .004), "ez", impedance=50., excite=driven, waveform=waveform)
        return sim.run(n_steps=16, skip_preflight=True, compute_s_params=True,
                       s_param_freqs=np.array([5e9])).s_params

    expected = solve(True, GaussianPulse(f0=5e9, bandwidth=.8))
    assert np.isfinite(expected).all()
    for waveform in (None, lambda t: 0. * t):
        np.testing.assert_array_equal(solve(False, waveform), expected)


def test_mixed_scan_never_samples_a_passive_lumped_waveform(monkeypatch):
    from rfx.sparams import _mixed_stages
    from tests.unit.sparams.test_mixed_port_sparam import _base_sim, _add_msl

    sim, y = _base_sim()
    sim.add_port((.002, y, 0.), "ez", impedance=50., excite=False, waveform=lambda t: 0. * t)
    _add_msl(sim, y, n_probe_offset=10, n_probe_spacing=4)
    prepare = _mixed_stages._prepare_mixed_drive

    class DrivePrepared(Exception):
        pass

    def record_drive(*args, **kwargs):
        variant, _, _ = prepare(*args, **kwargs)
        raise DrivePrepared(variant._ports[0])

    monkeypatch.setattr(_mixed_stages, "_prepare_mixed_drive", record_drive)
    with pytest.raises(DrivePrepared) as caught:
        sim.compute_mixed_s_matrix(freqs=np.array([1e9, 2e9]), num_periods=2.,
                                   skip_preflight=True, magnitude_channel="wave")
    port, = caught.value.args
    assert port.excite
    expected = GaussianPulse(f0=sim._freq_max / 2, bandwidth=.8)
    times = np.linspace(0., 2e-9, 64)
    np.testing.assert_array_equal(port.waveform(times), expected(times))
