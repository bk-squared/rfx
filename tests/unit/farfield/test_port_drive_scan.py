"""Compare per-feed NTFFs with independent field-only runs on the same loads."""

import numpy as np
import pytest

from rfx import Simulation, compute_far_field
from rfx.measurement.drive_fields import normalized_far_fields

BINS = np.array([7e9, 9e9, 11e9], np.float32)
ANGLES = np.array([.4, 1.2, 2.1]), np.array([.3, 1.4])


def _scene(graded, kinds, order, active, box=True):
    options = {}
    if graded:
        options["dz_profile"] = np.array([.001] * 6 + [.0005] * 8 + [.001] * 6)
    sim = Simulation(domain=(.024, .018, .016), dx=.001, freq_max=18e9,
                     boundary="cpml", cpml_layers=8, **options)
    for physical in order:
        sim.add_port((.009 if physical == 0 else .015, .009, .007), "ez",
                     impedance=(50., 75.)[physical], excite=physical in active,
                     extent=.002 if kinds[physical] == "wire" else None)
    sim.add_probe((.012, .008, .008), "ez")
    if box:
        sim.add_ntff_box((.004, .004, .003), (.020, .014, .013), freqs=BINS[[2, 0]])
    return sim


def _same(actual, expected):
    actual, expected = np.asarray(actual), np.asarray(expected)
    assert actual.shape == expected.shape and np.isfinite(actual).all()
    peak = np.max(np.abs(expected))
    assert np.isfinite(peak) and peak > 0
    np.testing.assert_allclose(actual, expected, rtol=0., atol=1e-4 * peak)


def _waves(sim, result, index):
    """Incident and outgoing wave of port ``index`` from its gap voltage and its own drive."""
    port = sim._ports[index]
    record, = (r for r in result.sparam_time_records if r.id == f"port:{index}:mode:0")
    n = np.arange(len(record.samples))
    omega = 2 * np.pi * BINS.astype(float)[:, None]
    v = np.exp(-1j * omega * (n + 1) * result.dt) @ np.asarray(record["V_port" if port.extent else "V"]) * result.dt
    drive = np.array([float(port.waveform(k * result.dt)) for k in n]) if port.excite else np.zeros(len(n))
    w = -np.exp(-1j * omega * (n + .5) * result.dt) @ drive * result.dt
    c = np.cos(omega[:, 0] * result.dt / 2)
    scale = 2 * np.sqrt(port.impedance * c)
    return w / scale, (2 * c * v - w) / scale


@pytest.mark.parametrize("graded,kinds", [
    (False, ("lumped", "lumped")), (False, ("wire", "wire")),
    (True, ("lumped", "wire")), (True, ("wire", "wire")),
])
def test_each_feed_matches_separate_field_solve(graded, kinds, monkeypatch):
    from rfx.stepping import prepared
    advance, calls = prepared.advance, []

    def counted(*args, **kwargs):
        calls.append(1)
        return advance(*args, **kwargs)

    monkeypatch.setattr(prepared, "advance", counted)
    options = dict(n_steps=192, skip_preflight=True)
    scenes = [_scene(graded, kinds, (0, 1), (k,)) for k in range(2)]
    controls = [scene.run(**options, compute_s_params=False) for scene in scenes]
    expected = [compute_far_field(c.ntff_data, c.ntff_box, c.grid, *ANGLES) for c in controls]
    for order in ((0, 1), (1, 0)):
        calls.clear()
        sim = _scene(graded, kinds, order, (0,))
        result = sim.run(**options, compute_s_params=True, s_param_freqs=BINS)
        assert len(calls) == 3
        assert len(result.drive_fields) == 2
        axes = sorted(order, key=lambda k: kinds[k] != "wire")
        patterns = normalized_far_fields(result.drive_fields, result.grid, *ANGLES)
        for face, main in zip(result.ntff_data[:6], controls[0].ntff_data[:6], strict=True):
            _same(face, main)
        for column, k in enumerate(axes):
            field = result.drive_fields[column]
            assert (field.port_id, field.column) == (f"port:{order.index(k)}:mode:0", column)
            assert (field.step_start, field.n_steps, field.dt) == (0, 192, controls[k].dt)
            assert field.ntff_to_s == (2, 0)
            waves = [_waves(scenes[k], controls[k], r) for r in range(2)]
            incident = waves[k][0]
            _same(field.incident_wave, incident)
            for row, receiver in enumerate(axes):
                _same(result.s_params[row, column], waves[receiver][1] / incident)
            raw = compute_far_field(field.ntff_data, field.ntff_box, result.grid, *ANGLES)
            for value, unit, reference in zip(raw[:2], patterns[column][:2], expected[k][:2], strict=True):
                _same(value, reference)
                _same(unit, reference / incident[[2, 0], None, None])
    without = _scene(graded, kinds, order, (0,), box=False).run(
        **options, compute_s_params=True, s_param_freqs=BINS)
    assert without.drive_fields == () and without.ntff_data is None
    _same(result.s_params, without.s_params)


@pytest.mark.parametrize("graded,kind", [(False, "wire"), (True, "lumped")])
def test_one_drive_keeps_the_measured_main_record(graded, kind):
    sim = _scene(graded, (kind,), (0,), (0,))
    result = sim.run(
        n_steps=128, compute_s_params=True, s_param_freqs=BINS, skip_preflight=True)
    field, = result.drive_fields
    incident, _ = _waves(sim, result, 0)
    _same(field.incident_wave, incident)
    assert field.n_steps == 128
    for face, original in zip(field.ntff_data[:6], result.ntff_data[:6], strict=True):
        assert face is original


def test_short_main_record_with_two_drives_keeps_separate_scan_intervals():
    kinds, order = ("lumped", "lumped"), (0, 1)
    sim = _scene(False, kinds, order, order)
    result = sim.run(n_steps=96, s_param_n_steps=192, skip_preflight=True,
                     compute_s_params=True, s_param_freqs=BINS)
    assert len(result.time_series) == 96
    assert len(result.drive_fields) == 2
    for k, field in enumerate(result.drive_fields):
        scene = _scene(False, kinds, order, (k,))
        control = scene.run(n_steps=192, compute_s_params=False, skip_preflight=True)
        assert (field.step_start, field.n_steps) == (0, 192)
        for face, expected in zip(field.ntff_data[:6], control.ntff_data[:6], strict=True):
            _same(face, expected)
        wave, _ = _waves(scene, control, k)
        _same(field.incident_wave, wave)
