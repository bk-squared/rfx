"""Snapshot timing, slices, full fields and public coordinate metadata."""
import json
from time import perf_counter

import jax
from tests._multi_device_scene import host_devices
import numpy as np
import pytest

from rfx import SnapshotSpec
from tests.unit.runners.test_distributed_record_planes import model


@pytest.mark.parametrize("n_devices,boundary", [(2, "pec"), (3, "pec"), (2, "cpml"), (3, "cpml")])
@pytest.mark.parametrize("interval,axis", [(1, None), (3, None), (1, 0), (3, 0), (1, 1), (3, 1)])
def test_snapshots(n_devices, boundary, interval, axis, tmp_path):
    devices = host_devices(n_devices)
    sim, grid, seam = model(boundary, n_devices)
    index = None if axis is None else seam if axis == 0 else grid.shape[1] // 2
    spec = SnapshotSpec(interval=interval, components=("ex", "ez", "hy"),
                        slice_axis=axis, slice_index=index)
    n_steps = 11
    start = perf_counter()
    reference = sim.run(n_steps=n_steps, snapshot=spec, skip_preflight=True)
    actual = sim.run(n_steps=n_steps, snapshot=spec, devices=devices,
                     skip_preflight=True)
    jax.block_until_ready(actual.snapshots)
    for result in (reference, actual):
        assert set(result.snapshots) == set(result.snapshot_axes) == set(spec.components)
    steps = np.arange(interval, n_steps + 1, interval)
    kept = tuple(name for i, name in enumerate("xyz") if i != axis)
    shape = (len(steps), *(n for i, n in enumerate(grid.shape) if i != axis))
    stagger = {"ex": (0.5, 0., 0.), "ez": (0., 0., 0.5), "hy": (0.5, 0., 0.5)}
    differences = {}
    for comp in spec.components:
        a, b = np.asarray(actual.snapshots[comp]), np.asarray(reference.snapshots[comp])
        assert a.shape == b.shape == shape, comp
        differences[comp] = dict(equal=bool(np.array_equal(a, b)),
                                 max_abs=float(np.max(np.abs(a - b))), peak=float(np.max(np.abs(b))))
        axes, expected = actual.snapshot_axes[comp], reference.snapshot_axes[comp]
        assert set(axes.coords) == set(expected.coords) == set(kept)
        assert expected.component == comp
        assert expected.dims == ("frame", *kept)
        assert expected.stagger == stagger[comp]
        assert expected.slice_axis == (None if axis is None else "xyz"[axis])
        assert expected.slice_index == index
        if axis is None:
            assert expected.slice_coord is None
        for i, name in enumerate("xyz"):
            nodes = np.array([grid.node_of(i, k) for k in range(grid.shape[i])])
            coords = nodes + stagger[comp][i] * grid.dx
            if i == axis:
                assert expected.slice_coord == coords[index]
            else:
                np.testing.assert_array_equal(expected.coords[name], coords)
                np.testing.assert_array_equal(axes.coords[name], expected.coords[name])
        assert expected.interval == interval and expected.n_steps == n_steps
        assert expected.dt == grid.dt
        np.testing.assert_array_equal(expected.steps, steps)
        np.testing.assert_array_equal(expected.times_s, (steps - (0.5 if comp == "hy" else 0)) * grid.dt)
        for name in vars(expected):
            if name != "coords":
                np.testing.assert_array_equal(getattr(axes, name), getattr(expected, name))
    report = dict(boundary=boundary, devices=n_devices, grid_shape=grid.shape, n_steps=n_steps,
                  interval=interval, axis=axis, seconds=perf_counter() - start, snapshots=differences)
    (tmp_path / "measurements.json").write_text(json.dumps(report))
    print(report)
    assert all(v["equal"] for v in differences.values()), ("snapshot array_equal", differences)


def _equations(value):
    """Visit shard maps, rank switches and nested jit wrappers in a scan body."""
    if hasattr(value, "jaxpr"):
        yield from _equations(value.jaxpr)
    elif hasattr(value, "eqns"):
        for equation in value.eqns:
            yield equation
            yield from _equations(equation.params)
    elif isinstance(value, dict):
        for item in value.values():
            yield from _equations(item)
    elif isinstance(value, (tuple, list)):
        for item in value:
            yield from _equations(item)


@pytest.mark.parametrize("n_devices,interval", [(2, 1), (3, 3)])
def test_snapshot_scan_does_not_rebuild_history(n_devices, interval, monkeypatch, tmp_path):
    """A local component history is much larger than all field/ghost temporaries."""
    from rfx.runners import _distributed_nu_wrapped
    from rfx.stepping import slab_wrap

    sim, grid, seam = model("pec", n_devices)
    frames = 19
    spec = SnapshotSpec(interval=interval, components=("ex", "ez", "hy"))
    history_size = frames * seam * grid.shape[1] * grid.shape[2]
    original = jax.lax.scan
    run_steps = slab_wrap.run_steps
    reports = []

    def inspect_scan(body, initial, xs, *args, **kwargs):
        """An earlier measurement of history passed through the rank conditional grew in cost with frames times steps."""
        if isinstance(initial, dict) and "snapshots" in initial.get("records", {}):
            traced = jax.make_jaxpr(body)(initial, jax.tree.map(lambda a: a[0], xs))
            equations = list(_equations(traced))
            rebuilt = [(e.primitive.name, v.aval.shape) for e in equations
                       if e.primitive.name in ("concatenate", "pad") for v in e.outvars
                       if np.prod(getattr(v.aval, "shape", ())) >= history_size]
            updates = [v.aval.shape for e in equations if e.primitive.name == "dynamic_update_slice"
                       for v in e.outvars if np.prod(v.aval.shape) >= history_size]
            through_cond = [(v.aval.shape) for e in equations if e.primitive.name == "cond"
                            for v in (*e.invars, *e.outvars)
                            if np.prod(getattr(v.aval, "shape", ())) >= history_size]
            report = dict(devices=n_devices, interval=interval, frames=frames,
                          local_history_elements=history_size, rebuilt=rebuilt, updates=updates,
                          through_cond=through_cond)
            reports.append(report)
            (tmp_path / "structure.json").write_text(json.dumps(report))
            assert not rebuilt, ("snapshot history rebuilt", rebuilt)
            assert not through_cond, ("snapshot history through the rank conditional", report)
            assert len(updates) == len(spec.components), report
        return original(body, initial, xs, *args, **kwargs)

    def observed_steps(*args, **kwargs):
        kwargs.setdefault('scan_loop', inspect_scan)
        return run_steps(*args, **kwargs)

    monkeypatch.setattr(jax.lax, "scan", inspect_scan)
    monkeypatch.setattr(slab_wrap, "run_steps", observed_steps)
    result = sim.run(n_steps=frames * interval + interval - 1, snapshot=spec,
                     devices=host_devices(n_devices), skip_preflight=True)
    jax.block_until_ready(result.snapshots)
    assert len(reports) == 1, "inspect the actual distributed scan body"
    print(reports[0])
