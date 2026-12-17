"""Step 4u's exact NTFF bar, before changing the record adapter."""

import json
from time import perf_counter

import jax
from tests._multi_device_scene import host_devices
import numpy as np
import pytest

from tests.unit.runners.test_distributed_ntff import _model
from rfx.measurement.farfield import compute_far_field


def _check_records(result, n_devices, padded):
    box = result.ntff_box
    nx = result.grid.shape[0]
    if padded:
        width = (nx + n_devices - 1) // n_devices
        assert 0 < nx - (n_devices - 1) * width < width
        assert box.i_lo < box.i_hi == width
    ni, nj, nk = box.i_hi - box.i_lo, box.j_hi - box.j_lo, box.k_hi - box.k_lo
    assert min(ni, nj, nk) > 0
    np.testing.assert_array_equal(box.freqs, np.array([5e9, 10e9, 15e9], dtype=np.float32))
    fields = result.ntff_data._asdict()
    names = set()
    for axis, shape in (("x", (nj, nk)), ("y", (ni, nk)), ("z", (ni, nj))):
        for side in ("lo", "hi"):
            for prefix in ("", "c_"):
                name = f"{prefix}{axis}_{side}"
                names.add(name)
                assert fields[name].shape == (3, *shape, 4), name
    assert set(fields) == names
    return fields


@pytest.mark.parametrize("n_devices", [2, 3])
@pytest.mark.parametrize("case", ["cpml", "cpml_padded"])
def test_ntff_exact_one_device_baseline(n_devices, case, tmp_path):
    """Compare plain CPML and an upper x face on the first seam of a padded grid."""
    devices = host_devices(n_devices)
    assert len(devices) == n_devices
    sim = _model(case, n_devices)
    started = perf_counter()
    reference = sim.run(n_steps=160, skip_preflight=True)
    actual = sim.run(n_steps=160, devices=devices, skip_preflight=True)
    jax.block_until_ready((reference.ntff_data, actual.ntff_data))
    padded = case == "cpml_padded"
    expected_fields = _check_records(reference, n_devices, padded)
    fields = _check_records(actual, n_devices, padded)
    assert actual.grid.shape == reference.grid.shape
    for axis in "ijk":
        for side in ("lo", "hi"):
            key = f"{axis}_{side}"
            assert getattr(actual.ntff_box, key) == getattr(reference.ntff_box, key), key
    assert np.any(expected_fields["x_hi"])
    assert np.any(expected_fields["c_x_hi"])
    measurements = {}
    theta, phi = np.linspace(0, np.pi, 19), np.linspace(0, 2 * np.pi, 37)
    expected_ff = compute_far_field(reference.ntff_data, reference.ntff_box, reference.grid, theta, phi)
    actual_ff = compute_far_field(actual.ntff_data, actual.ntff_box, actual.grid, theta, phi)
    comparisons = [(name, fields[name], value) for name, value in expected_fields.items()]
    for name in ("E_theta", "E_phi"):
        value, expected = getattr(actual_ff, name), getattr(expected_ff, name)
        assert value.shape == expected.shape == (3, len(theta), len(phi))
        comparisons.append(("far_" + name, value, expected))
    for name, value, expected in comparisons:
        value, expected = np.asarray(value), np.asarray(expected)
        delta = float(np.max(np.abs(value.astype(np.complex128)
                                    - expected.astype(np.complex128)), initial=0))
        peak = float(np.max(np.abs(expected), initial=0))
        measurements[name] = {
            "equal": bool(np.array_equal(value, expected)),
            "bytes_equal": value.tobytes() == expected.tobytes(),
            "unequal_cells": int(np.count_nonzero(value != expected)),
            "max_abs": delta,
            "reference_peak": peak,
            "relative": delta / peak if peak else delta,
        }
    report = {"boundary": "cpml", "case": case, "devices": len(devices),
              "n_steps": 160, "grid_shape": reference.grid.shape,
              "x_bounds": [int(actual.ntff_box.i_lo), int(actual.ntff_box.i_hi)],
              "seconds": perf_counter() - started, "ntff": measurements}
    (tmp_path / "measurements.json").write_text(json.dumps(report, sort_keys=True))
    np.savez(tmp_path / "distributed-before.npz", **fields)
    print(json.dumps(report, sort_keys=True))
    assert all(row["equal"] for row in measurements.values()), (
        "4u NTFF np.array_equal bar", measurements)
