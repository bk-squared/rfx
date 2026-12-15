"""Batch dataset exports preserve previous files and CSV compression."""

import csv
import gzip

import numpy as np
import pytest

from rfx.batch import SimulationDataset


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
