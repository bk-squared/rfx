"""Explicit one-device selection keeps the pre-existing native record path."""
import jax
import numpy as np
import pytest
from tests._multi_device_scene import host_devices
from tests.unit.runners._graded_records_scene import radiating_model, measure, record
from tests.unit.runners.test_distributed_graded_records_ntff import add_box
from tests.unit.runners.test_distributed_graded_records_planes import add_planes
from tests.unit.runners.test_distributed_graded_records_flux import add_flux


def test_one_device(monkeypatch):
    from rfx.runners._distributed_records import SlabRecords
    monkeypatch.setattr(SlabRecords, '__init__', lambda *a, **kw: pytest.fail('one device reached slab adapter'))
    sim, grid, seam = radiating_model('cpml', 2, grading='z')
    add_planes(sim, grid, seam)
    add_flux(sim, grid, seam)
    add_box(sim)
    sim.add_current_moment_monitor((2e-3, 1e-3, 1e-3), (12e-3, 7e-3, 7e-3),
        block_size=2e-3, freqs=[3e9, 7e9])
    one = sim.run(n_steps=12, skip_preflight=True)
    explicit = sim.run(n_steps=12, devices=host_devices(1), skip_preflight=True)
    flux_keys = {f'0/{seam - 1}', f'0/{seam}', f'1/{grid.shape[1] // 2}'}
    plane_keys = {f'{location}/{component}'
                  for location in flux_keys | {f'2/{grid.shape[2] // 2}'}
                  for component in ('ez', 'hy')}
    for result in (one, explicit):
        assert set(result.dft_planes) == plane_keys
        assert set(result.flux_monitors) == flux_keys
        for plane in result.dft_planes.values():
            assert plane.accumulator.size > 0
        for monitor in result.flux_monitors.values():
            for field in ('e1_dft', 'e2_dft', 'h1_dft', 'h2_dft'):
                assert getattr(monitor, field).size > 0
        for face in ('x_lo', 'x_hi', 'y_lo', 'y_hi', 'z_lo', 'z_hi'):
            assert getattr(result.ntff_data, face).size > 0
        assert result.current_moment_data[0].size > 0
    values = {}
    for key in ('state', 'dft_planes', 'flux_monitors', 'ntff_data', 'current_moment_data'):
        a, explicit_tree = jax.tree.flatten(getattr(explicit, key))
        b, default_tree = jax.tree.flatten(getattr(one, key))
        assert explicit_tree == default_tree, key
        assert b, key
        for i, (got, expected) in enumerate(zip(a, b, strict=True)):
            if isinstance(expected, (jax.Array, np.ndarray)):
                values[f'{key}/{i}'] = measure(got, expected)
            else:
                assert got == expected
    record('one_device', dict(devices=1, boundary='cpml'), values)
    assert all(v['equal'] for v in values.values()), ('one-device byte equality', values)
