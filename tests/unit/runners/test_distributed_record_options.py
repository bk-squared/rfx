"""Distributed record admission and named refusals for unimplemented records."""
import jax
import numpy as np
import pytest

from rfx import SnapshotSpec
from rfx.runners.distributed_v2 import run_distributed
from tests.unit.runners.test_distributed_record_planes import model


@pytest.mark.parametrize("graded", [False, True])
def test_global_zero_flux_is_native_only(graded):
    sim, grid, _ = model("pec", 2)
    if graded:
        sim._dz_profile = np.full(7, 1e-3)
    assert grid.pad_x_lo == 0
    sim.add_flux_monitor(axis="x", coordinate=0., freqs=[3e9], name="zero")
    result = sim.run(n_steps=4, skip_preflight=True)
    assert result.flux_monitors["zero"].index == 0
    print("A3: one-device x-normal flux at global x=0 admitted; 4 steps")
    with pytest.raises(NotImplementedError, match="x-normal flux at global x index 0"):
        sim.run(n_steps=4, devices=jax.devices("cpu")[:2], skip_preflight=True)


@pytest.mark.parametrize("entry,kind", [("run", "plane"), ("forward", "plane"), ("run", "snapshot")])
def test_graded_records_admitted(entry, kind):
    from tests._multi_device_scene import host_devices
    sim, _, _ = model("pec", 2)
    sim._dz_profile = np.full(7, 1e-3)
    kwargs = dict(n_steps=4, devices=host_devices(2), skip_preflight=True)
    if entry == "forward":
        kwargs["distributed"] = True
    if kind == "plane":
        sim.add_dft_plane_probe(axis="x", coordinate=6e-3, freqs=[3e9])
    else:
        kwargs["snapshot"] = SnapshotSpec(interval=1)
    result = getattr(sim, entry)(**kwargs)
    if kind == "plane":
        name = sim._dft_planes[0].name
        assert set(result.dft_planes) == {name}
        assert result.dft_planes[name].accumulator.shape == (1, *result.grid.shape[1:])
    else:
        assert set(result.snapshots) == {"ez"}
        assert result.snapshots["ez"].shape == (4, *result.grid.shape)


@pytest.mark.parametrize("name", ["record_dft", "dft_time_records", "dft_planes", "flux_monitors", "current_moments"])
def test_direct_record_options_refused_by_name(name):
    sim, _, _ = model("pec", 2)
    with pytest.raises(NotImplementedError, match=name):
        run_distributed(sim, n_steps=4, devices=jax.devices("cpu")[:2], **{name: True})


@pytest.mark.parametrize("graded", [False, True])
@pytest.mark.parametrize("entry", ["run", "forward"])
def test_internal_plane_time_records(graded, entry):
    sim, _, _ = model("pec", 2)
    sim.add_dft_plane_probe(axis="x", coordinate=6e-3, freqs=[3e9])
    sim.add_probe((6e-3, 4e-3, 3e-3), "ez")
    if graded:
        sim._dz_profile = np.full(7, 1e-3)
    sim._internal_probe_indices = {0}
    name = sim._dft_planes[0].name
    sim._time_recorded_dft_planes = {name}
    kwargs = dict(n_steps=4, devices=jax.devices("cpu")[:2], skip_preflight=True)
    if entry == "forward":
        with pytest.raises(NotImplementedError, match="dft_time_records.*record_dft"):
            sim.forward(distributed=True, **kwargs)
    else:
        result = sim.run(**kwargs)
        reference = sim.run(n_steps=4, skip_preflight=True)
        for output in (result, reference):
            assert set(output.dft_time_records) == {name}
            assert output.dft_time_records[name].shape == (4, *output.grid.shape[1:])
        np.testing.assert_array_equal(result.dft_time_records[name], reference.dft_time_records[name])
