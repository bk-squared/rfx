"""Training archives pair each output sample with one parameter value."""

import numpy as np
import pytest

from rfx import Result, SweepResult, VmapSweepResult, export_training_data


def _sweep(vmapped, values, outputs):
    if vmapped:
        return VmapSweepResult(outputs, "width", values)
    results = [Result(None, row, None, None) for row in outputs]
    return SweepResult(results, "width", values)


@pytest.mark.parametrize("vmapped", [False, True])
@pytest.mark.parametrize("count", [1, 3])
@pytest.mark.parametrize("existing", [False, True])
def test_unpaired_samples_leave_destination_untouched(tmp_path, vmapped, count, existing):
    path = tmp_path / "sweep.v1.npz"
    if existing:
        np.savez(path, inputs=[[1]], outputs=[[[2]]], param_name="width")
        before = path.read_bytes()
    sweep = _sweep(vmapped, np.arange(count), np.arange(6).reshape(2, 3, 1))

    with pytest.raises(ValueError, match=rf"parameter values={count}, output samples=2"):
        export_training_data(sweep, output_path=tmp_path / "sweep.v1")

    if existing:
        assert path.read_bytes() == before
    else:
        assert not path.exists()


def test_scalar_output_has_no_sample_axis(tmp_path):
    sweep = VmapSweepResult(np.array(2.0), "width", np.array([1.0]))
    with pytest.raises(ValueError, match="sample axis"):
        export_training_data(sweep, output_path=tmp_path / "scalar.npz")
    assert not (tmp_path / "scalar.npz").exists()


@pytest.mark.parametrize("vmapped", [False, True])
def test_repeated_parameters_keep_distinct_output_rows(tmp_path, vmapped):
    sweep = _sweep(vmapped, np.array([[7, 7]]), np.array([[[3]], [[5]]]))
    path = export_training_data(sweep, output_path=tmp_path / "paired")
    with np.load(path) as data:
        np.testing.assert_array_equal(data["inputs"], [[7], [7]])
        np.testing.assert_array_equal(data["outputs"], [[[3]], [[5]]])
