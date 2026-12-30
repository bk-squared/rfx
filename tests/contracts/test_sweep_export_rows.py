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
        assert "dt" not in data


@pytest.mark.parametrize("vmapped", [False, True])
def test_archive_keeps_one_time_step_per_row(tmp_path, vmapped):
    values = np.array([2., 5.])
    traces = np.array([[[3.], [4.]], [[5.], [6.]]])
    dt = np.array([1.36e-12, 9.53e-13])
    freqs = np.array([1e9, 2e9])
    spectra = np.array([[[[0.1j, 0.2]]], [[[0.3j, 0.4]]]])
    if vmapped:
        sweep = VmapSweepResult(traces, "eps_r", values, dt=dt)
    else:
        rows = [Result(None, traces[i], spectra[i], freqs, dt=dt[i]) for i in range(2)]
        sweep = SweepResult(rows, "eps_r", values)

    with np.load(export_training_data(sweep, output_path=tmp_path / "training")) as data:
        np.testing.assert_array_equal(data["dt"], dt, strict=True)
        np.testing.assert_array_equal(data["outputs"], traces, strict=True)
        if not vmapped:
            np.testing.assert_array_equal(data["freqs"], freqs, strict=True)
            np.testing.assert_array_equal(data["s_params"], spectra, strict=True)


@pytest.mark.parametrize("vmapped, steps", [
    (False, [1e-12, None]), (False, [0., 1e-12]),
    (True, [1e-12]), (True, [[1e-12], [1e-12]]), (True, [1e-12, np.nan]),
])
def test_invalid_dt_preserves_existing_archive(tmp_path, vmapped, steps):
    path = tmp_path / "training.npz"
    np.savez(path, previous=[42])
    before = path.read_bytes()
    sweep = _sweep(vmapped, np.array([2., 5.]), np.ones((2, 3, 1)))
    if vmapped:
        sweep.dt = np.asarray(steps)
    else:
        sweep.results = [row._replace(dt=dt) for row, dt in zip(sweep.results, steps, strict=True)]

    with pytest.raises(ValueError, match="dt"):
        export_training_data(sweep, output_path=path)
    assert path.read_bytes() == before


def test_traced_dt_preserves_the_host_conversion_error(tmp_path):
    import jax
    import jax.numpy as jnp

    path = tmp_path / "training.npz"

    def export(dt):
        sweep = VmapSweepResult(np.ones((2, 3, 1)), "width", np.arange(2), dt=dt)
        export_training_data(sweep, output_path=path)
        return dt

    steps = jnp.asarray([1e-12, 2e-12])
    with pytest.raises(jax.errors.TracerArrayConversionError):
        jax.jvp(export, (steps,), (jnp.ones_like(steps),))
    assert not path.exists()
