"""Frames equal STEP_END states observed in the same-length one-device run."""
import jax
import numpy as np
import pytest
from rfx import SnapshotSpec
from rfx.stepping import graded
from rfx.stepping.sequence import HookPoint
from tests._multi_device_scene import host_devices
from tests.unit.runners._graded_records_scene import model, measure, record, with_bars


def _compare_snapshots(sim, grid, n_devices, spec, steps, *, seam_control=False):
    interval, axis, index = spec.interval, spec.slice_axis, spec.slice_index
    expected = {c: [] for c in spec.components}
    original = graded.make_graded_step

    def observe(context, **kwargs):
        def capture(frame):
            def save(n, *fields):
                if (int(n) + 1) % interval == 0:
                    for c, value in zip(spec.components, fields, strict=True):
                        value = np.asarray(value)
                        expected[c].append(value.copy() if axis is None else np.take(value, index, axis=axis))
            jax.debug.callback(save, frame.step_idx, *(getattr(frame.st, c) for c in spec.components), ordered=True)
        return original(context, hooks={HookPoint.STEP_END: (capture,)}, **kwargs)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(graded, 'make_graded_step', observe)
        one = sim.run(n_steps=steps, skip_preflight=True)
        jax.block_until_ready(one.state)
        jax.effects_barrier()
    many = sim.run(n_steps=steps, devices=host_devices(n_devices), snapshot=spec, skip_preflight=True)
    jax.block_until_ready(many.snapshots)
    jax.effects_barrier()
    assert set(many.snapshots) == set(many.snapshot_axes) == set(spec.components)
    frame_steps = np.arange(interval, steps + 1, interval)
    kept = tuple(name for a, name in enumerate('xyz') if a != axis)
    values = {}
    for c in spec.components:
        axes = many.snapshot_axes[c]
        assert axes.component == c
        assert axes.dims == ('frame', *kept)
        assert set(axes.coords) == set(kept)
        assert axes.slice_axis == (None if axis is None else 'xyz'[axis])
        assert axes.slice_index == index
        if axis is None:
            assert axes.slice_coord is None
        for a, name in enumerate('xyz'):
            widths = np.asarray(one.grid.cells(a), np.float64)
            nodes = np.asarray([one.grid.node_of(a, i) for i in range(one.grid.shape[a])])
            staggered = (c == 'ez' and a == 2) or (c == 'hy' and a in (0, 2))
            expected_coords = nodes + (widths * .5 if staggered else 0.)
            if a == axis:
                assert axes.slice_coord == expected_coords[index]
            else:
                np.testing.assert_array_equal(axes.coords[name], expected_coords)
        np.testing.assert_array_equal(axes.steps, frame_steps)
        np.testing.assert_array_equal(axes.times_s, (frame_steps - (0.5 if c.startswith('h') else 0)) * grid.dt)
        frames = many.snapshots[c]
        assert len(frames) == len(expected[c]) == len(frame_steps)
        for step, actual, reference in zip(frame_steps.tolist(), frames, expected[c], strict=True):
            assert actual.shape == reference.shape, (c, step)
            value = measure(actual, reference)
            if seam_control:
                value['ulp'] = value['max_abs'] / float(np.spacing(np.float32(value['peak'])))
                delta = np.abs(np.asarray(actual, np.float64) - reference.astype(np.float64))
                value['cell'] = [int(v) for v in np.unravel_index(np.argmax(delta), delta.shape)]
                value.update(step=step, component=c)
            values[f'{c}/step{step}'] = value
    return values


@pytest.mark.parametrize('n_devices,boundary', [(2, 'pec'), (3, 'pec'), (2, 'cpml'), (3, 'cpml')])
@pytest.mark.parametrize('interval,axis', [(1, None), (3, 0), (3, 1)])
def test_snapshots(n_devices, boundary, interval, axis):
    """The 9-ULP snapshot bar allows CPML wrapped-step compile-form rounding with byte-equal operands."""
    sim, grid, seam = model(boundary, n_devices)
    index = None if axis is None else seam if axis == 0 else grid.shape[1] // 2
    spec = SnapshotSpec(interval=interval, components=('ez', 'hy'), slice_axis=axis, slice_index=index)
    values = _compare_snapshots(sim, grid, n_devices, spec, steps=7)
    with_bars(values, 'snapshot_ulp' if boundary == 'cpml' else 'array_equal')
    record('snapshots', dict(boundary=boundary, devices=n_devices, interval=interval, axis=axis), values)
    assert all(v['passed'] for v in values.values()), ('snapshot bar', values)


def test_cpml_seam_snapshots():
    """Compare every frame with the one-device run on the asymmetric CPML grid."""
    from tests.unit.runners.test_distributed_graded_records_ntff import ntff_model

    sim, grid = ntff_model('cpml', 2)
    sim._probes.clear()
    spec = SnapshotSpec(interval=1, components=('ez', 'hy'))
    values = _compare_snapshots(sim, grid, 2, spec, steps=24, seam_control=True)
    with_bars(values, 'snapshot_ulp')
    record('snapshot_seam_control', dict(devices=2, boundary='cpml'), values)
    assert all(v['passed'] for v in values.values()), ('snapshot control bar', values)
