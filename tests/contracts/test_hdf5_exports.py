"""Destination preservation and reader-visible data across HDF5 exports."""

from types import SimpleNamespace

import h5py
import numpy as np
import pytest

from rfx import Simulation, io, save_materials, save_snapshots, save_state
from rfx.core.yee import FDTDState, MaterialArrays


def _simulation():
    return Simulation(freq_max=1e9, domain=(0.04,) * 3, dx=0.002, boundary="pec")


def _far_field():
    return SimpleNamespace(E_theta=[3j], E_phi=[4.0], theta=[0.0], phi=[0.0], freqs=[1e9])


@pytest.mark.parametrize("existing", [True, False], ids=["overwrite", "new"])
@pytest.mark.parametrize("writer, error", [
    (io.save_optimization_result, TypeError),
    (io.save_far_field, TypeError),
    (io.save_simulation_dataset, TypeError),
    (io.save_optimization_trajectory, KeyError),
])
def test_failed_export_preserves_destination(tmp_path, existing, writer, error):
    path = tmp_path / "result.h5"
    if existing:
        with h5py.File(path, "w") as f:
            f["original"] = [42]
        before = path.read_bytes()

    bad_metadata = {"bad": object()}
    args = {
        io.save_optimization_result: (SimpleNamespace(eps_design=[2.0]), bad_metadata),
        io.save_far_field: (_far_field(), bad_metadata),
        io.save_simulation_dataset: (_simulation(), SimpleNamespace(time_series=np.array([object()]))),
        io.save_optimization_trajectory: ([{"iter": 0, "loss": 1.0}],),
    }
    with pytest.raises(error):
        writer(path, *args[writer])

    assert list(tmp_path.iterdir()) == ([path] if existing else [])
    if existing:
        assert path.read_bytes() == before


@pytest.mark.parametrize("writer", [save_state, save_snapshots, save_materials])
@pytest.mark.parametrize("existing", [True, False], ids=["overwrite", "new"])
@pytest.mark.parametrize("failure", [TimeoutError, TypeError])
def test_failed_checkpoint_preserves_destination(tmp_path, writer, existing, failure):
    path = tmp_path / "checkpoint.h5"
    fields = np.ones((2, 3, 4), dtype=np.float32)
    timeout = TimeoutError("interrupted checkpoint")

    class Interrupted:
        def __array__(self, dtype=None, copy=None):
            raise timeout

    def payload(last):
        if writer is save_state:
            return FDTDState(fields, fields, fields, fields, fields, last, np.int32(1))
        if writer is save_snapshots:
            return {"ez": fields, "hy": last}
        return MaterialArrays(fields, fields, last)

    if existing:
        writer(path, payload(fields))
        before = path.read_bytes()
    bad = Interrupted() if failure is TimeoutError else np.array([object()])
    with pytest.raises(failure) as caught:
        writer(path, payload(bad))
    if failure is TimeoutError:
        assert caught.value is timeout
    assert list(tmp_path.iterdir()) == ([path] if existing else [])
    if existing:
        assert path.read_bytes() == before


def test_relative_destination_is_bound_before_serialization(tmp_path, monkeypatch):
    other = tmp_path / "other"
    other.mkdir()
    monkeypatch.chdir(tmp_path)

    class Design:
        @property
        def eps_design(self):
            monkeypatch.chdir(other)
            return [2.0]

    io.save_optimization_result("result.h5", Design())
    assert not (other / "result.h5").exists()
    np.testing.assert_array_equal(io.load_optimization_result(tmp_path / "result.h5")["eps_design"], [2.0])


def test_optimization_overwrite_keeps_link_and_permissions(tmp_path):
    target = tmp_path / "result.h5"
    target.write_bytes(b"old result")
    target.chmod(0o600)
    link = tmp_path / "latest.h5"
    link.symlink_to(target.name)
    io.save_optimization_result(str(link), SimpleNamespace(eps_design=[2.0]), {"step": 3})

    assert link.is_symlink()
    assert target.stat().st_mode & 0o777 == 0o600
    result = io.load_optimization_result(target)
    np.testing.assert_array_equal(result["eps_design"], [2.0])
    assert result["metadata"]["step"] == 3


def test_far_field_export(tmp_path):
    path = tmp_path / "field.h5"
    io.save_far_field(path, _far_field(), {"step": 3})
    with h5py.File(path, "r") as f:
        np.testing.assert_array_equal(f["E_theta"][:], [3j])
        np.testing.assert_array_equal(f["power_pattern"][:], [25.0])
        assert f.attrs["step"] == 3


def test_simulation_dataset_export(tmp_path):
    path = tmp_path / "dataset.h5"
    io.save_simulation_dataset(path, _simulation(), SimpleNamespace(time_series=[1.0, 2.0]))
    with h5py.File(path, "r") as f:
        assert f["input"].attrs["boundary"] == "pec"
        np.testing.assert_array_equal(f["output/time_series"][:], [1.0, 2.0])


def test_trajectory_export(tmp_path):
    path = tmp_path / "trajectory.h5"
    io.save_optimization_trajectory(path, [{"iter": 0, "loss": 0.5, "eps_design": [2.0]}])
    with h5py.File(path, "r") as f:
        assert f.attrs["n_iterations"] == 1
        np.testing.assert_array_equal(f["losses"][:], [0.5])
        np.testing.assert_array_equal(f["iter_0000/eps_design"][:], [2.0])


@pytest.mark.parametrize("writer", ["design", "report", "dataset"])
@pytest.mark.parametrize("existing", [False, True])
def test_unreadable_result_does_not_replace_an_export(tmp_path, writer, existing):
    path = tmp_path / ("report.json" if writer == "report" else "result.h5")
    if existing:
        path.write_bytes(b"previous export")
    failure = AttributeError("result unavailable")
    reads = []

    class Result:
        eps_design = [2.0]
        grid = SimpleNamespace(shape=(1, 1, 1), dx=0.01, dt=0.5)
        history = [9.0]

        @property
        def loss_history(self):
            reads.append("loss_history")
            if len(reads) == 1:
                raise failure
            return [0.125]

        @property
        def dt(self):
            reads.append("dt")
            raise failure

    with pytest.raises(AttributeError) as caught:
        if writer == "design":
            io.save_optimization_result(path, Result())
        elif writer == "report":
            io.save_experiment_report(path, _simulation(), Result())
        else:
            io.save_simulation_dataset(path, _simulation(), Result())
    assert caught.value is failure
    assert reads == ["dt" if writer == "dataset" else "loss_history"]
    if existing:
        assert path.read_bytes() == b"previous export"
    else:
        assert not path.exists()


def test_export_selects_history_only_if_enabled_and_primary_absent(tmp_path):
    class Design:
        eps_design = [2.0]

        @property
        def history(self):
            reads.append("history")
            return [float(len(reads))]

    path = tmp_path / "design.h5"
    reads = []
    io.save_optimization_result(path, Design(), include_history=False)
    assert "loss_history" not in io.load_optimization_result(path)
    assert not reads
    io.save_optimization_result(path, Design())
    np.testing.assert_array_equal(io.load_optimization_result(path)["loss_history"], [1.0])
    assert reads == ["history"]


def test_export_reads_one_state_and_propagates_component_failure(tmp_path):
    failure = TimeoutError("field unavailable")
    reads = []

    class State:
        ex = [1.]

        @property
        def hz(self):
            raise failure

    class Result:
        @property
        def state(self):
            reads.append("state")
            return State()

    path = tmp_path / "fields.h5"
    with pytest.raises(TimeoutError) as caught:
        io.save_simulation_dataset(path, _simulation(), Result(), include_fields=True)
    assert caught.value is failure
    assert reads == ["state"]
    assert not path.exists()
