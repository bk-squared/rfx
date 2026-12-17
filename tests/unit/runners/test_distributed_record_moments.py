"""Owned volume sums and plain forward result propagation."""
import json
from time import perf_counter

import jax
from tests._multi_device_scene import host_devices
import numpy as np
import pytest

from rfx.current_moments import current_moment_far_field
from tests.unit.runners.test_distributed_record_planes import model, add_planes
from rfx.probes.probes import flux_spectrum


@pytest.mark.parametrize("n_devices", [2, 3])
@pytest.mark.parametrize("entry", ["run", "forward"])
def test_moments_and_forward(n_devices, entry, tmp_path):
    devices = host_devices(n_devices)
    sim, grid, seam = model("cpml", n_devices)
    sim.add_current_moment_monitor((3e-3, 2e-3, 2e-3), (9e-3, 7e-3, 6e-3),
                                   block_size=2e-3, freqs=[3e9, 7e9])
    plane_names = add_planes(sim, grid, seam)
    sim.add_flux_monitor(axis="x", coordinate=(seam - grid.pad_x_lo) * grid.dx,
                         freqs=[3e9, 7e9], name="seam")
    start = perf_counter()
    run = getattr(sim, entry)
    reference = run(n_steps=40, skip_preflight=True)
    actual = run(n_steps=40, skip_preflight=True, devices=devices,
                 **({"distributed": True} if entry == "forward" else {}))
    jax.block_until_ready(actual.current_moment_data)
    for result in (reference, actual):
        assert set(result.dft_planes) == plane_names
        assert set(result.flux_monitors) == {"seam"}
        accumulator, compensation = result.current_moment_data
        monitor = result.current_moment_monitor
        assert accumulator.shape == compensation.shape == (2, monitor.n_blocks, 3, monitor.n_weights)
        assert result.flux_monitors["seam"].index == seam
    theta, phi = np.linspace(0, np.pi, 9), np.linspace(0, 2 * np.pi, 11)
    expected_ff = current_moment_far_field(reference, theta, phi)
    actual_ff = current_moment_far_field(actual, theta, phi)
    for field in (expected_ff, actual_ff):
        assert field.E_theta.shape == field.E_phi.shape == (2, len(theta), len(phi))
    comparisons = {"accumulator": (actual.current_moment_data[0], reference.current_moment_data[0]),
                   "compensation": (actual.current_moment_data[1], reference.current_moment_data[1]),
                   "E_theta": (actual_ff.E_theta, expected_ff.E_theta),
                   "E_phi": (actual_ff.E_phi, expected_ff.E_phi)}
    measurements = {}
    for name, (a, b) in comparisons.items():
        a, b = np.asarray(a), np.asarray(b)
        assert a.shape == b.shape, name
        delta = float(np.max(np.abs(a.astype(np.complex128) - b.astype(np.complex128))))
        peak = float(np.max(np.abs(b)))
        measurements[name] = dict(max_abs=delta, peak=peak, relative=delta / peak if peak else delta)
    report = dict(boundary="cpml", devices=n_devices, grid_shape=grid.shape, n_steps=40,
                  entry=entry, seconds=perf_counter() - start, moments=measurements)
    (tmp_path / "measurements.json").write_text(json.dumps(report))
    print(report)
    for name, values in measurements.items():
        assert values["max_abs"] <= 1e-4 * values["peak"], (name, values)
    for name in plane_names:
        expected = reference.dft_planes[name].accumulator
        assert expected.size > 0
        assert np.array_equal(actual.dft_planes[name].accumulator, expected), name
    for component in ("e1_dft", "e2_dft", "h1_dft", "h2_dft"):
        expected = getattr(reference.flux_monitors["seam"], component)
        assert expected.size > 0
        assert np.array_equal(getattr(actual.flux_monitors["seam"], component), expected), component
    assert np.array_equal(flux_spectrum(actual.flux_monitors["seam"]),
                          flux_spectrum(reference.flux_monitors["seam"]))


def _weight_ownership(layout, monitor):
    ratios = {}
    for name in ("w_ex", "w_ey", "w_ez"):
        expected = np.sum(np.asarray(getattr(monitor, name)), axis=1)
        totals = [np.sum(np.asarray(getattr(part, name)), axis=1) for part in layout.parts]
        assert all(total.shape == expected.shape for total in totals), name
        actual = sum(totals)
        ratios[name] = float(np.sum(actual[0]) / np.sum(expected[0]))
        delta, peak = np.max(np.abs(actual - expected)), np.max(np.abs(expected))
        assert delta <= 1e-4 * peak, ("moment weight ownership", name, ratios[name], float(delta), float(peak))
    return ratios


def test_moment_weight_ownership(tmp_path):
    devices = host_devices(3)
    from jax.sharding import Mesh
    from rfx.runners._distributed_records import MomentRecords
    sim, _, seam = model("cpml", 3)
    sim.add_current_moment_monitor((3e-3, 2e-3, 2e-3), (9e-3, 7e-3, 6e-3),
                                   block_size=2e-3, freqs=[3e9, 7e9])
    native = sim.run(n_steps=4, skip_preflight=True)
    layout = MomentRecords(Mesh(np.array(devices), ("x",)),
                           native.current_moment_monitor, seam, native.state.ex.dtype)
    assert len(layout.parts) == 3
    report = dict(normal_ratios=_weight_ownership(layout, native.current_moment_monitor))
    (tmp_path / "measurements.json").write_text(json.dumps(report))
    print(report)


@pytest.mark.parametrize("n_devices", [2, 3])
def test_uniform_forward_moment_step_has_no_slab_consts(n_devices, monkeypatch, tmp_path):
    from rfx.stepping import sharded
    sim, grid, _ = model("cpml", n_devices)
    sim.add_current_moment_monitor((3e-3, 2e-3, 2e-3), (9e-3, 7e-3, 6e-3),
                                   block_size=2e-3, freqs=[3e9, 7e9])
    slab_cells = int(np.prod(grid.shape)) // n_devices
    original = sharded.recorded_sharded_call
    seen = []

    def inspect(fn, *args, **kwargs):
        body = getattr(fn, "__wrapped__", fn)
        if body.__name__ == "run_fn":
            consts = jax.make_jaxpr(body)(*args, **kwargs).consts
            seen.append([dict(shape=a.shape, size=int(np.size(a)), dtype=str(a.dtype))
                         for a in consts])
        return original(fn, *args, **kwargs)

    monkeypatch.setattr(sharded, "recorded_sharded_call", inspect)
    result = sim.forward(distributed=True, devices=host_devices(n_devices),
                         n_steps=8, skip_preflight=True)
    jax.block_until_ready(result.current_moment_data)
    report = dict(devices=n_devices, slab_cells=slab_cells, step_consts=seen)
    (tmp_path / "uniform-moment-consts.json").write_text(json.dumps(report))
    assert seen, "must inspect the compiled step"
    assert not [a for consts in seen for a in consts if a["size"] >= slab_cells], report
