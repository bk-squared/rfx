"""A sweep archive has one frequency label per S-parameter bin."""

import numpy as np
import pytest

from rfx import Result, SweepResult, export_training_data


def _sweep(first, second):
    rows = [
        Result(None, np.array([[i]], dtype=np.float32),
               np.array([[[0.1j, 0.2 + i * 0.1j]]]), axis)
        for i, axis in enumerate((first, second))
    ]
    return SweepResult(rows, "width", np.array([0.001, 0.002]))


@pytest.mark.parametrize("first, second, index", [
    ([1e9, 2e9], [1e9, 2e9 + 1], 1),
    ([1e9, 2e9 + 1], [1e9, 2e9], 1),
    ([1e9, 2e9], [2e9, 1e9], 1),
    ([1e9], [1e9], 0),
    ([[1e9, 2e9]], [[1e9, 2e9]], 0),
    (None, [1e9, 2e9], 0),
    ([1e9, 2e9], None, 1),
])
def test_incompatible_frequency_labels_preserve_archive(tmp_path, first, second, index):
    path = tmp_path / "sweep.npz"
    np.savez(path, previous=np.arange(2))
    before = path.read_bytes()

    with pytest.raises(ValueError, match=rf"results\[{index}\]\.freqs"):
        export_training_data(_sweep(first, second), output_path=tmp_path / "sweep")

    assert path.read_bytes() == before


@pytest.mark.parametrize("dtype", [np.float32, np.float64, None])
def test_compatible_frequency_labels_round_trip(tmp_path, dtype):
    first = None if dtype is None else np.array([1e9, 2e9], dtype=np.float64)
    second = None if dtype is None else first.astype(dtype)
    sweep = _sweep(first, second)
    path = export_training_data(sweep, output_path=tmp_path / "sweep.npz")

    with np.load(path) as data:
        np.testing.assert_array_equal(data["s_params"], [r.s_params for r in sweep.results])
        if dtype is None:
            assert "freqs" not in data
        else:
            np.testing.assert_array_equal(data["freqs"], second, strict=True)


@pytest.mark.parametrize("missing", [0, 1])
@pytest.mark.parametrize("existing", [False, True])
@pytest.mark.parametrize("axis", [None, [1e9, 2e9]])
def test_partial_spectra_preserve_destination(tmp_path, missing, existing, axis):
    sweep = _sweep(axis, axis)
    sweep.results[missing] = Result(None, sweep.results[missing].time_series, None, axis)
    path = tmp_path / "sweep.v1.npz"
    if existing:
        np.savez(path, previous=np.array([42]))
        previous = path.read_bytes()

    with pytest.raises(ValueError, match="s_params for 1 of 2 samples"):
        export_training_data(sweep, output_path=tmp_path / "sweep.v1")

    if existing:
        assert path.read_bytes() == previous
    else:
        assert not path.exists()
