"""Batch datasets preserve case values, previous files and CSV compression."""

import csv
import gzip

import h5py
import numpy as np
import pytest

from rfx.batch import SimulationDataset


@pytest.mark.parametrize("reuse", [True, False], ids=["shared-buffer", "fresh-vector"])
def test_dataset_preserves_each_callback_result(tmp_path, reuse):
    loads = np.array([25.0, 75.0, 225.0])
    traces = np.array([
        [1.0, -0.875, 0.125],
        [1.0, -0.75, 0.375],
        [1.0, -0.5, 0.25],
    ], dtype=np.float32)
    cases = [({"R": load}, trace) for load, trace in zip(loads, traces, strict=True)]
    buffer = np.empty(2, dtype=np.float32) if reuse else None

    def sample(trace):
        return np.take(trace, [1, 2], out=buffer)

    dataset = SimulationDataset.from_results(cases, ["R"], sample)
    inputs, outputs = dataset.to_numpy()
    expected = traces[:, 1:]
    np.testing.assert_array_equal(inputs, loads[:, None], strict=True)
    np.testing.assert_array_equal(outputs, expected, strict=True)

    csv_path = tmp_path / "responses.csv"
    dataset.to_csv(str(csv_path))
    rows = np.loadtxt(csv_path, delimiter=",", skiprows=1)
    np.testing.assert_array_equal(rows, np.column_stack((loads, expected)))

    h5_path = tmp_path / "responses.h5"
    dataset.to_hdf5(str(h5_path))
    with h5py.File(h5_path, "r") as saved:
        np.testing.assert_array_equal(saved["inputs"][:], loads[:, None], strict=True)
        np.testing.assert_array_equal(saved["outputs"][:], expected, strict=True)


@pytest.mark.parametrize("existing", [True, False], ids=["overwrite", "new"])
@pytest.mark.parametrize("writer, suffix, dtype, key, error", [
    (SimulationDataset.to_hdf5, ".h5", object, "width", TypeError),
    (SimulationDataset.to_hdf5, ".h5", float, "width\0bad", ValueError),
    (SimulationDataset.to_csv, ".csv", str, "width", TypeError),
    (SimulationDataset.to_csv, ".csv.gz", str, "width", TypeError),
])
def test_failed_dataset_export_preserves_destination(
    tmp_path, existing, writer, suffix, dtype, key, error,
):
    path = tmp_path / ("sweep" + suffix)
    inputs = np.array([[1.0], [2.0]])
    if existing:
        writer(SimulationDataset(inputs, np.array([[3.0], [4.0]]), ["width"]), str(path))
        before = path.read_bytes()

    dataset = SimulationDataset(inputs, np.array([[5.0], [6.0]], dtype=dtype), [key])
    with pytest.raises(error):
        writer(dataset, str(path))

    assert list(tmp_path.iterdir()) == ([path] if existing else [])
    if existing:
        assert path.read_bytes() == before


def test_csv_compression_follows_requested_name_through_symlink(tmp_path):
    target = tmp_path / "data.bin"
    target.write_bytes(b"previous data")
    link = tmp_path / "sweep.csv.gz"
    link.symlink_to(target.name)
    dataset = SimulationDataset(
        np.array([[1.0], [2.0]]), np.array([[3.0, 4.0], [5.0, 6.0]]), ["width"],
    )
    dataset.to_csv(str(link))

    assert link.is_symlink()
    with gzip.open(target, "rt", newline="") as stream:
        rows = csv.reader(stream)
        assert next(rows) == ["width", "y0", "y1"]
        np.testing.assert_array_equal(np.array(list(rows), dtype=float), [[1, 3, 4], [2, 5, 6]])


@pytest.mark.parametrize("writer", [SimulationDataset.to_csv, SimulationDataset.to_hdf5])
@pytest.mark.parametrize("suffix", ["/", "/."])
def test_dataset_rejects_directory_syntax_on_regular_file(tmp_path, writer, suffix):
    path = tmp_path / "sweep"
    path.write_bytes(b"previous data")
    dataset = SimulationDataset(np.array([[1.0]]), np.array([[2.0]]), ["width"])

    with pytest.raises(OSError):
        writer(dataset, str(path) + suffix)
    assert path.read_bytes() == b"previous data"
