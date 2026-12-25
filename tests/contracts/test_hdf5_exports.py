"""Destination preservation and reader-visible data across HDF5 exports."""

from types import SimpleNamespace

import h5py
import jax
import numpy as np
import pytest

from rfx import (
    Simulation, io, load_materials, load_state, save_materials, save_snapshots, save_state,
)
from rfx.core.yee import FDTDState, MaterialArrays


@pytest.mark.parametrize("dataset", ["state/ez", "materials/sigma", "materials/sigma_lumped_ex"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_checkpoint_preserves_precision_or_refuses(tmp_path, dataset, dtype):
    path = tmp_path / "checkpoint.h5"
    values = np.array([1.0, 1.0 + 2**-30, 2.0], dtype=dtype).reshape(3, 1, 1)
    zeros = np.zeros(values.shape, dtype=np.float32)
    if dataset == "state/ez":
        save_state(path, FDTDState(zeros, zeros, values, zeros, zeros, zeros, np.int32(1)))
        read = load_state
    else:
        materials = MaterialArrays(np.ones_like(zeros), values, np.ones_like(zeros))
        if dataset == "materials/sigma_lumped_ex":
            materials = materials._replace(
                sigma=values.astype(np.float32), sigma_lumped=(values, None, None),
            )
        save_materials(path, materials)
        read = load_materials

    with jax.enable_x64(False):
        if dtype == np.float64:
            with pytest.raises(ValueError, match=rf"{dataset}.*float64.*float32.*enable_x64"):
                read(path)
            assert not jax.config.x64_enabled
        with jax.enable_x64(dtype == np.float64):
            restored = read(path)
            if dataset == "state/ez":
                actual = restored[0].ez
            elif dataset == "materials/sigma":
                actual = restored.sigma
            else:
                actual = restored.sigma_lumped[0]
            assert actual.dtype == dtype
            np.testing.assert_array_equal(np.asarray(actual), values)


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


@pytest.mark.parametrize("existing", [False, True], ids=["new", "overwrite"])
def test_material_checkpoint_refuses_attached_tensor(tmp_path, existing):
    from rfx import Grid, RfxUnsupported, load_materials
    from rfx.core.yee import init_materials
    from rfx.model.materials import with_components
    from rfx.model.tensor_operands import TensorOperands, attach_tensor

    grid = Grid(3e9, (0.002, 0.002, 0.001), dx=0.001, cpml_layers=0)
    cells = init_materials(grid.shape)
    plain = with_components(cells, grid, periodic=(False,) * 3, high_wall=(True,) * 3)
    eps = (cells.eps_r, cells.eps_r, 4 * cells.eps_r)
    realized = attach_tensor(plain, TensorOperands.of(eps))
    path = tmp_path / "saved" / "materials.h5"
    if existing:
        save_materials(path, plain)
        before = path.read_bytes()

    with pytest.raises(RfxUnsupported, match="save_materials.*tensor"):
        save_materials(path, realized)

    if existing:
        assert path.read_bytes() == before
        restored = load_materials(path)
        for name in ("eps_r", "sigma", "mu_r"):
            np.testing.assert_array_equal(getattr(restored, name), getattr(cells, name))
    else:
        assert not path.parent.exists()


def test_material_checkpoint_keeps_realized_lumped_edge(tmp_path):
    from rfx import Grid, load_materials
    from rfx.core.yee import init_materials, lumped_components
    from rfx.model.lumped_stamp import stamp_lumped_sigma
    from rfx.model.materials import with_components

    grid = Grid(3e9, (0.004,) * 3, dx=0.001, cpml_layers=0)
    cell = (2, 2, 2)
    cells = stamp_lumped_sigma(init_materials(grid.shape), cell, 20.0, "ez")
    realized = with_components(cells, grid, periodic=(False,) * 3, high_wall=(True,) * 3)
    path = tmp_path / "lumped.h5"
    save_materials(path, realized)
    restored = load_materials(path)

    for name in ("eps_r", "sigma", "mu_r"):
        np.testing.assert_array_equal(getattr(restored, name), getattr(cells, name), strict=True)
    ex, ey, ez = lumped_components(restored.sigma_lumped)
    assert ex is None and ey is None
    expected = np.zeros((3, *grid.shape), dtype=np.float32)
    expected[2][cell] = 20.0
    np.testing.assert_array_equal(ez, expected[2], strict=True)
    replay = with_components(restored, grid, periodic=(False,) * 3, high_wall=(True,) * 3)
    np.testing.assert_array_equal(np.stack(replay.components.sigma_update), expected, strict=True)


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


@pytest.mark.parametrize("latent, density, expected", [
    (False, False, set()),
    (True, False, {"density"}),
    (False, True, {"density", "density_projected", "pec_occupancy"}),
    (True, True, {"density", "density_projected", "pec_occupancy"}),
])
def test_topology_export_preserves_requested_design(tmp_path, latent, density, expected):
    import jax.numpy as jnp
    from rfx import TopologyResult

    eps = jnp.ones((2, 1, 1))
    for level in (0.25, 0.75):
        raw = jnp.full_like(eps, level)
        projected = (raw > 0.5).astype(raw.dtype)
        occupancy = jnp.array([0.125, 0.875]).reshape(eps.shape)
        result = TopologyResult(density=raw, density_projected=projected, eps_design=eps,
                                history=[1.0], beta_history=[2.0], pec_occupancy_design=occupancy)
        path = tmp_path / f"design-{level}.h5"
        io.save_optimization_result(path, result, include_latent=latent,
                                    include_density=density, include_history=False)
        saved = io.load_optimization_result(path)
        assert set(saved) == expected | {"eps_design", "metadata"}
        np.testing.assert_array_equal(saved["eps_design"], eps)
        arrays = {"density": raw, "density_projected": projected, "pec_occupancy": occupancy}
        for key in expected:
            np.testing.assert_array_equal(saved[key], arrays[key])


@pytest.mark.parametrize("include_latent", [False, True])
@pytest.mark.parametrize("include_density", [False, True])
def test_optimizer_latent_selection(tmp_path, include_latent, include_density):
    import jax.numpy as jnp
    from rfx import OptimizeResult

    result = OptimizeResult(eps_design=jnp.ones((1, 1, 1)), loss_history=[],
                            latent=jnp.full((1, 1, 1), -0.25))
    path = tmp_path / "design.h5"
    io.save_optimization_result(path, result, include_latent=include_latent,
                                include_density=include_density, include_history=False)
    saved = io.load_optimization_result(path)
    assert ("latent" in saved) == include_latent
    if include_latent:
        np.testing.assert_array_equal(saved["latent"], result.latent)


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


@pytest.mark.parametrize("iterations", [(27, 28, 29), (0, 7, 30)])
def test_trajectory_export(tmp_path, iterations):
    path = tmp_path / "trajectory.h5"
    rows = [
        {"iter": step, "loss": loss, "eps_design": [eps], "density": [rho]}
        for step, loss, eps, rho in zip(
            iterations, [0.5, 0.25, 0.125], [2.0, 4.0, 8.0], [0.2, 0.4, 0.8], strict=True
        )
    ]
    io.save_optimization_trajectory(path, rows)
    with h5py.File(path, "r") as f:
        assert f.attrs["n_iterations"] == len(rows)
        np.testing.assert_array_equal(f["losses"][:], [row["loss"] for row in rows])
        for index, row in enumerate(rows):
            group = f[f"iter_{index:04d}"]
            assert group.attrs["iter"] == row["iter"]
            assert group.attrs["loss"] == row["loss"]
            for key in ("eps_design", "density"):
                np.testing.assert_array_equal(group[key][:], row[key])


def test_trajectory_leaves_unknown_iteration_unset(tmp_path):
    path = tmp_path / "trajectory.h5"
    io.save_optimization_trajectory(path, [{"loss": 0.5, "eps_design": [2.0]}])
    with h5py.File(path, "r") as f:
        assert "iter" not in f["iter_0000"].attrs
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


@pytest.mark.parametrize("graded", [False, True])
def test_state_and_snapshots_keep_the_mesh_of_the_run(tmp_path, graded):
    from rfx import SnapshotSpec, load_snapshots

    widths = np.repeat([.0009, .0011], 6) if graded else None
    sim = Simulation(domain=(.012,) * 3, freq_max=4e9, dx=.001, boundary="pec", dz_profile=widths)
    sim.add_source((.006,) * 3, "ez", amplitude_kind="field")
    ran = sim.run(n_steps=8, snapshot=SnapshotSpec(interval=2, components=("ez", "hy")))
    save_state(tmp_path / "state.h5", ran.state, grid=ran.grid)
    save_snapshots(tmp_path / "frames.h5", ran.snapshots, grid=ran.grid, dt=ran.dt, axes=ran.snapshot_axes)
    state, mesh = load_state(tmp_path / "state.h5")
    frames, saved = load_snapshots(tmp_path / "frames.h5")
    for name in ("ex", "ey", "ez", "hx", "hy", "hz"):
        np.testing.assert_array_equal(getattr(state, name), getattr(ran.state, name))
    for name, values in ran.snapshots.items():
        np.testing.assert_array_equal(frames[name], values)
        np.testing.assert_array_equal(saved["axes"][name].times_s, ran.snapshot_axes[name].times_s)
    for metadata in (mesh, saved):
        assert metadata["shape"] == ran.grid.shape
        assert metadata["dt"] == pytest.approx(ran.dt)
        if graded:
            np.testing.assert_allclose(metadata["cells_z"][:12], widths, rtol=1e-6)
        else:
            assert metadata["freq_max"] == 4e9 and "cells_z" not in metadata
