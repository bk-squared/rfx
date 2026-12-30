"""Distributed snapshot and time-plane records run with x64 enabled (#3926)."""
import numpy as np
import pytest

from rfx import Simulation, SnapshotSpec
from rfx.sources.sources import GaussianPulse
from tests._multi_device_scene import host_devices
from tests._x64_compat import enable_x64


def _model(graded):
    options = {"dz_profile": [.9e-3, 1.1e-3] * 4} if graded else {}
    sim = Simulation(freq_max=10e9, domain=(.012, .008, .008), dx=1e-3, boundary="pec", **options)
    centre = (.006, .004, .004)
    sim.add_source(centre, "ez", amplitude_kind="current",
                   waveform=GaussianPulse(f0=5e9, bandwidth=.8))
    sim.add_probe(centre, "ez")
    return sim


@pytest.mark.parametrize("graded", [False, True], ids=["uniform", "graded"])
@pytest.mark.parametrize("n_devices", [2, 3])
def test_snapshots_with_x64_match_one_device(n_devices, graded):
    devices = host_devices(n_devices)
    spec = SnapshotSpec(interval=5, components=("ez",))
    options = dict(n_steps=20, skip_preflight=True, compute_s_params=False, snapshot=spec)
    with enable_x64():
        sim = _model(graded)
        reference = sim.run(devices=devices[:1], **options)
        actual = sim.run(devices=devices, **options)
        expected = np.asarray(reference.snapshots["ez"])
        got = np.asarray(actual.snapshots["ez"])
    assert got.shape == expected.shape == (4, *got.shape[1:])
    assert np.max(np.abs(expected)) > 0
    np.testing.assert_array_equal(got, expected)


@pytest.mark.parametrize("graded", [False, True], ids=["uniform", "graded"])
@pytest.mark.parametrize("n_devices", [2, 3])
def test_time_plane_records_with_x64_match_one_device(n_devices, graded):
    devices = host_devices(n_devices)
    options = dict(n_steps=20, skip_preflight=True, compute_s_params=False)
    with enable_x64():
        sim = _model(graded)
        sim.add_dft_plane_probe(axis="z", coordinate=.004, component="ez", freqs=[5e9], name="plane")
        sim._time_recorded_dft_planes = {"plane"}
        reference = sim.run(devices=devices[:1], **options)
        actual = sim.run(devices=devices, **options)
        expected = np.asarray(reference.dft_time_records["plane"])
        got = np.asarray(actual.dft_time_records["plane"])
    assert got.shape == expected.shape and expected.shape[0] == 20
    assert np.max(np.abs(expected)) > 0
    np.testing.assert_array_equal(got, expected)
