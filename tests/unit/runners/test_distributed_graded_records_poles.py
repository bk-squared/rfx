"""Debye in CPML: DFT cross-trace bar and law C for every snapshot step."""
import jax
import numpy as np
import pytest
from rfx import SnapshotSpec
from tests._multi_device_scene import host_devices
from tests.unit.runners._graded_records_scene import radiating_model, measure, record
from tests.unit.runners.test_distributed_graded_records_planes import add_planes
from tests.unit.runners.test_distributed_graded_records_flux import add_flux
from tests.unit.runners.test_distributed_graded_records_ntff import add_box


@pytest.mark.parametrize('n_devices', [2, 3])
def test_debye_cpml(n_devices, monkeypatch):
    """Kahan pairs represent total minus compensation."""
    sim, grid, seam = radiating_model('cpml', n_devices, pole=True)
    add_planes(sim, grid, seam)
    add_flux(sim, grid, seam)
    add_box(sim)
    steps = 16
    components = ('ex', 'ey', 'ez', 'hx', 'hy', 'hz')
    frames = []
    from rfx.stepping import graded
    from rfx.stepping.sequence import HookPoint
    original = graded.make_graded_step
    def observe(context, **kwargs):
        def capture(frame):
            jax.debug.callback(lambda *fields: frames.append(tuple(np.array(f) for f in fields)),
                *(getattr(frame.st, c) for c in components), ordered=True)
        return original(context, hooks={HookPoint.STEP_END: (capture,)}, **kwargs)
    with monkeypatch.context() as patch:
        patch.setattr(graded, 'make_graded_step', observe)
        one = sim.run(n_steps=steps, skip_preflight=True)
        jax.block_until_ready(one.state)
        jax.effects_barrier()
    many = sim.run(n_steps=steps, skip_preflight=True, devices=host_devices(n_devices),
                   snapshot=SnapshotSpec(interval=1, components=components))
    flux_names = {f'0/{seam - 1}', f'0/{seam}', f'1/{grid.shape[1] // 2}'}
    plane_names = {f'{location}/{component}'
                   for location in flux_names | {f'2/{grid.shape[2] // 2}'}
                   for component in ('ez', 'hy')}
    for result in (one, many):
        assert set(result.dft_planes) == plane_names
        assert set(result.flux_monitors) == flux_names

    values = {}
    for key, p in one.dft_planes.items():
        actual = many.dft_planes[key].accumulator
        assert actual.shape == p.accumulator.shape, key
        values['plane/' + key] = measure(actual, p.accumulator)
    for key, m in one.flux_monitors.items():
        for name in ('e1_dft', 'e2_dft', 'h1_dft', 'h2_dft'):
            actual, expected = getattr(many.flux_monitors[key], name), getattr(m, name)
            assert actual.shape == expected.shape, (key, name)
            values[f'flux/{key}/{name}'] = measure(actual, expected)
    for name in ('x_lo', 'x_hi', 'y_lo', 'y_hi', 'z_lo', 'z_hi'):
        actual, expected = getattr(many.ntff_data, name), getattr(one.ntff_data, name)
        actual_c, expected_c = getattr(many.ntff_data, 'c_' + name), getattr(one.ntff_data, 'c_' + name)
        assert actual.shape == actual_c.shape == expected.shape == expected_c.shape, name
        values['ntff/' + name] = measure(actual - actual_c, expected - expected_c)
    assert len(frames) == steps
    assert set(many.snapshots) == set(components)
    snapshots = {}
    for i, c in enumerate(components):
        expected = np.stack([frame[i] for frame in frames])
        actual = np.asarray(many.snapshots[c])
        assert actual.shape == expected.shape, c
        delta = np.max(np.abs(actual.astype(np.float64) - expected), axis=(1, 2, 3))
        bound = 1.2e-7 * np.cumsum(np.max(np.abs(expected), axis=(1, 2, 3)), dtype=np.float64)
        snapshots[c] = dict(delta=delta.tolist(), law_c_bound=bound.tolist())
    record('poles', dict(devices=n_devices, boundary='cpml', medium='Debye'), dict(dfts=values, snapshots=snapshots))
    assert all(v['max_abs'] <= 1e-4*v['peak'] for v in values.values()), ('pole DFT bar', values)
    assert all(np.all(np.asarray(v['delta']) <= v['law_c_bound']) for v in snapshots.values()), ('pole snapshot law C', snapshots)
