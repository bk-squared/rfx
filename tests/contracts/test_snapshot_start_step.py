"""Late snapshot windows retain the original global frames and bounded history."""

import jax
import numpy as np
import pytest

from rfx import Simulation, SnapshotSpec, snapshot_axes
from rfx.core.yee import init_materials
from rfx.grid import Grid
from rfx.simulation import make_source, run
from rfx.snapshots import snapshot_frame_steps, validate_snapshot_spec
from rfx.sources.sources import GaussianPulse


COMPS = ('ex', 'ey', 'ez', 'hx', 'hy', 'hz')


def scene(n=20):
    grid = Grid(freq_max=10e9, domain=(0.008, 0.009, 0.010), dx=1e-3,
                cpml_layers=0)
    materials = init_materials(grid.shape)
    source = make_source(grid, (0.003, 0.004, 0.005), 'ez',
                         GaussianPulse(f0=5e9, bandwidth=0.8), n)
    return grid, materials, [source]


def solve(spec, n=20, **kwargs):
    grid, materials, sources = scene(n)
    return run(grid, materials, n, boundary='pec', sources=sources,
               snapshot=spec, **kwargs)


def assert_window(full, late, start):
    if hasattr(full, 'state') and hasattr(late, 'state'):
        for c in COMPS:
            assert np.asarray(getattr(late.state, c)).tobytes() == np.asarray(getattr(full.state, c)).tobytes()
    assert np.asarray(late.time_series).tobytes() == np.asarray(full.time_series).tobytes()
    if hasattr(full, 'state') and hasattr(late, 'state'):
        assert int(late.state.step) == int(full.state.step)
    for c in full.snapshots:
        keep = full.snapshot_axes[c].steps > start
        expected = np.asarray(full.snapshots[c])[keep]
        actual = np.asarray(late.snapshots[c])
        assert actual.tobytes() == expected.tobytes()
        assert actual.shape == expected.shape
        np.testing.assert_array_equal(late.snapshot_axes[c].steps,
                                      full.snapshot_axes[c].steps[keep])
        np.testing.assert_array_equal(late.snapshot_axes[c].times_s,
                                      full.snapshot_axes[c].times_s[keep])


@pytest.mark.parametrize('m,start', [(1, 1), (1, 6), (3, 5), (3, 6), (3, 18), (3, 19)])
@pytest.mark.parametrize('options', [{}, {'checkpoint': True}, {'report_every': 7}, {'report_every': 19}])
def test_uniform_window_is_bitwise_original_frames(m, start, options):
    spec = SnapshotSpec(interval=m, components=COMPS)
    full = solve(spec, **options)
    assert np.max(np.abs(full.snapshots['ez'])) > 0
    late = solve(spec._replace(start_step=start), **options)
    assert_window(full, late, start)


def test_default_and_explicit_zero_are_identical():
    spec = SnapshotSpec(3, ('ez', 'hy'), 1, 4)
    full = solve(spec)
    zero = solve(spec._replace(start_step=0))
    assert_window(full, zero, 0)


@pytest.mark.parametrize('bad', [True, False, -1, 1.5, '3', 20, 21])
def test_invalid_start_is_refused_before_scan(bad, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail('stepping was reached')
    monkeypatch.setattr(jax.lax, 'scan', forbidden)
    with pytest.raises(ValueError, match='SnapshotSpec.start_step'):
        solve(SnapshotSpec(start_step=bad))


def test_global_frame_grid_and_empty_window():
    np.testing.assert_array_equal(snapshot_frame_steps(20, 3, 5), [6, 9, 12, 15, 18])
    assert snapshot_frame_steps(20, 3, 19).size == 0
    assert validate_snapshot_spec(SnapshotSpec(start_step=np.int64(5)), 20) == 10
    grid, _, _ = scene()
    axes = snapshot_axes(grid, SnapshotSpec(3, ('ez', 'hy'), start_step=5), 20)
    np.testing.assert_array_equal(axes['ez'].times_s, np.array([6, 9, 12, 15, 18]) * grid.dt)
    np.testing.assert_array_equal(axes['hy'].times_s, (np.array([6, 9, 12, 15, 18]) - .5) * grid.dt)


@pytest.mark.parametrize('options', [{'checkpoint_segments': 2}])
def test_segmented_refusal_before_scan(options, monkeypatch):
    monkeypatch.setattr(jax.lax, 'scan', lambda *a, **kw: pytest.fail('stepping was reached'))
    with pytest.raises(NotImplementedError, match='SnapshotSpec.start_step'):
        solve(SnapshotSpec(start_step=5), **options)


def test_distributed_refusal_before_buffer_allocation():
    from rfx.runners._distributed_records import SnapshotRecords
    grid, _, _ = scene()
    with pytest.raises(NotImplementedError, match='SnapshotSpec.start_step'):
        SnapshotRecords(None, grid, 4, SnapshotSpec(start_step=5), 20, np.float32)


def test_decay_refusal_before_scan(monkeypatch):
    sim = Simulation(freq_max=10e9, domain=(.008, .009, .010), dx=.001,
                     boundary='cpml', cpml_layers=4)
    sim.add_source((.003, .004, .005), 'ez')
    monkeypatch.setattr(jax.lax, 'scan', lambda *a, **kw: pytest.fail('stepping was reached'))
    with pytest.raises(NotImplementedError, match='SnapshotSpec.start_step'):
        sim.run(until_decay=.01, decay_max_steps=20, snapshot=SnapshotSpec(start_step=5),
                skip_preflight=True)


@pytest.mark.parametrize('graded', [False, True])
@pytest.mark.parametrize('interval', [1, 3])
def test_scan_history_and_compiled_output_are_sized_to_window(monkeypatch, graded, interval):
    from rfx.api._compiled_memory import _normalize_compiled_memory_analysis
    grid, materials, sources = scene()
    if graded:
        from rfx.nonuniform import run_nonuniform
        sim = Simulation(freq_max=10e9, domain=(.008, .009, .010), dx=.001,
                         boundary='pec', dy_profile=np.full(9, .001))
        grid = sim._build_nonuniform_grid()
        materials = init_materials(grid.shape)
        sources = [make_source(grid, (.003, .004, .005), 'ez',
                              GaussianPulse(f0=5e9, bandwidth=.8), 20)]
    original = jax.lax.scan
    histories = []

    def inspect(body, carry, xs, *args, **kwargs):
        if isinstance(carry, tuple) and len(carry) == 2 and isinstance(carry[0], dict):
            for value in carry[1]:
                if value.ndim == 4:
                    histories.append(value.shape)
        return original(body, carry, xs, *args, **kwargs)

    monkeypatch.setattr(jax.lax, 'scan', inspect)

    def compile_window(start):
        spec = SnapshotSpec(interval, ('ez', 'hy'), start_step=start)
        def f():
            if graded:
                return run_nonuniform(grid, materials, 20, sources=sources, snapshot=spec)['snapshots']
            return run(grid, materials, 20, sources=sources, boundary='pec',
                       snapshot=spec).snapshots
        compiled = jax.jit(f).lower().compile()
        actual = compiled()
        report = _normalize_compiled_memory_analysis(compiled)
        assert report.status == 'complete', report
        return report.fields['output_size_in_bytes'], sum(v.nbytes for v in actual.values())

    full, full_arrays = compile_window(0)
    histories.clear()
    late, late_arrays = compile_window(15)
    kept, total = 20 // interval - 15 // interval, 20 // interval
    assert histories and all(s[0] == kept for s in histories)
    assert late_arrays * total == full_arrays * kept
    assert full - full_arrays == late - late_arrays


def test_saved_axes_and_animation_keep_late_times(tmp_path):
    pytest.importorskip('h5py')
    from rfx.animation import _animation_frame_times
    from rfx.checkpoint import save_snapshots, load_snapshots
    late = solve(SnapshotSpec(3, ('ez', 'hy'), 1, 4, 5))
    path = tmp_path / 'frames.h5'
    save_snapshots(path, late.snapshots, grid=late.grid, dt=late.dt, axes=late.snapshot_axes)
    arrays, metadata = load_snapshots(path)
    for c in late.snapshots:
        np.testing.assert_array_equal(arrays[c], late.snapshots[c])
        np.testing.assert_array_equal(metadata['axes'][c].steps, [6, 9, 12, 15, 18])
        np.testing.assert_array_equal(_animation_frame_times(late, c, 2), late.snapshot_axes[c].times_s[::2])


@pytest.mark.parametrize('boundary', ['pec', 'cpml'])
@pytest.mark.parametrize('m,start', [(1, 5), (3, 5), (3, 6)])
def test_public_run_preserves_measurements(boundary, m, start):
    sim = Simulation(freq_max=10e9, domain=(.008, .009, .010), dx=.001,
                     boundary=boundary, cpml_layers=4)
    sim.add_source((.003, .004, .005), 'ez')
    sim.add_probe((.004, .005, .005), 'ez')
    sim.add_dft_plane_probe(axis='z', coordinate=.005, component='ez',
                           n_freqs=2, name='plane')
    sim.add_flux_monitor(axis='x', coordinate=.005, n_freqs=2, name='flux')
    spec = SnapshotSpec(m, COMPS)
    full = sim.run(n_steps=20, snapshot=spec, skip_preflight=True)
    late = sim.run(n_steps=20, snapshot=spec._replace(start_step=start), skip_preflight=True)
    assert_window(full, late, start)
    assert np.max(np.abs(full.time_series)) > 0
    for a, b in zip(jax.tree_util.tree_leaves(full.dft_planes),
                    jax.tree_util.tree_leaves(late.dft_planes)):
        np.testing.assert_array_equal(a, b)
    for name in ('e1_dft', 'e2_dft', 'h1_dft', 'h2_dft'):
        np.testing.assert_array_equal(getattr(full.flux_monitors['flux'], name),
                                      getattr(late.flux_monitors['flux'], name))


@pytest.mark.parametrize('graded', [False, True])
@pytest.mark.parametrize('entry', ['run', 'forward'])
@pytest.mark.parametrize('m,start', [(1, 1), (1, 6), (3, 5), (3, 6)])
def test_public_entries_keep_global_frames(graded, entry, m, start):
    profile = np.array([.001, .001, .0008, .0012, .001, .001, .001, .001, .001])
    sim = Simulation(freq_max=10e9, domain=(.008, .009, .010), dx=.001,
                     boundary='pec', **({'dy_profile': profile} if graded else {}))
    sim.add_source((.003, .004, .005), 'ez')
    sim.add_probe((.004, .005, .005), 'ez')
    sim.add_dft_plane_probe(axis='z', coordinate=.005, component='ez', n_freqs=2, name='plane')
    sim.add_flux_monitor(axis='x', coordinate=.005, n_freqs=2, name='flux')
    spec = SnapshotSpec(m, COMPS, 2, 4)
    execute = getattr(sim, entry)
    full = execute(n_steps=20, snapshot=spec, skip_preflight=True)
    late = execute(n_steps=20, snapshot=spec._replace(start_step=start), skip_preflight=True)
    assert_window(full, late, start)
    assert np.max(np.abs(full.time_series)) > 0
    np.testing.assert_array_equal(full.dft_planes['plane'].accumulator,
                                  late.dft_planes['plane'].accumulator)
    for name in ('e1_dft', 'e2_dft', 'h1_dft', 'h2_dft'):
        assert np.asarray(getattr(full.flux_monitors['flux'], name)).tobytes() == np.asarray(getattr(late.flux_monitors['flux'], name)).tobytes()
    if entry == 'forward':
        imperative = sim.run(n_steps=20, snapshot=spec._replace(start_step=start), skip_preflight=True)
        assert_window(imperative, late, 0)


@pytest.mark.parametrize('graded', [False, True])
def test_forward_window_under_jit(graded):
    sim = Simulation(freq_max=10e9, domain=(.008, .009, .010), dx=.001,
                     boundary='pec', **({'dy_profile': np.full(9, .001)} if graded else {}))
    sim.add_source((.003, .004, .005), 'ez')
    def execute(start):
        return jax.jit(lambda: sim.forward(n_steps=20, checkpoint=False,
            snapshot=SnapshotSpec(3, ('ez', 'hy'), start_step=start), skip_preflight=True))()
    full, late = execute(0), execute(5)
    assert_window(full, late, 5)


@pytest.mark.parametrize('option', [{'report_every': 7}, {'checkpoint_every': 5}, {'n_warmup': 2}])
def test_graded_unsupported_compositions_refuse_before_scan(option, monkeypatch):
    from rfx.nonuniform import run_nonuniform
    sim = Simulation(freq_max=10e9, domain=(.008, .009, .010), dx=.001,
                     boundary='pec', dy_profile=np.full(9, .001))
    grid = sim._build_nonuniform_grid()
    monkeypatch.setattr(jax.lax, 'scan', lambda *a, **kw: pytest.fail('stepping was reached'))
    with pytest.raises(NotImplementedError, match='SnapshotSpec.start_step'):
        if 'report_every' in option:
            sim.run(n_steps=20, snapshot=SnapshotSpec(start_step=5), skip_preflight=True, **option)
        else:
            run_nonuniform(grid, init_materials(grid.shape), 20,
                           snapshot=SnapshotSpec(start_step=5), **option)


@pytest.mark.parametrize('graded', [False, True])
@pytest.mark.parametrize('entry', ['run', 'forward'])
def test_public_distributed_late_window_refuses_before_step(graded, entry, monkeypatch):
    from tests._multi_device_scene import host_devices
    devices = host_devices(2)
    sim = Simulation(freq_max=10e9, domain=(.008, .009, .010), dx=.001,
                     boundary='pec', **({'dy_profile': np.full(9, .001)} if graded else {}))
    sim.add_source((.003, .004, .005), 'ez')
    from rfx.runners import _distributed_records
    original = _distributed_records.SlabRecords.initial
    monkeypatch.setattr(_distributed_records.SlabRecords, 'initial',
                        lambda *a, **kw: pytest.fail('record buffer allocation was reached'))
    with pytest.raises(NotImplementedError, match='SnapshotSpec.start_step'):
        getattr(sim, entry)(n_steps=20, devices=devices,
            snapshot=SnapshotSpec(start_step=5), skip_preflight=True,
            **({'distributed': True, 'checkpoint': False} if entry == 'forward' else {}))
    monkeypatch.setattr(_distributed_records.SlabRecords, 'initial', original)


@pytest.mark.parametrize('entry', ['run', 'forward'])
@pytest.mark.parametrize('start', [0, 5])
def test_oblique_bloch_snapshots_refuse_before_step(entry, start, monkeypatch):
    sim = Simulation(freq_max=10e9, domain=(.024, .012, .003), dx=.001,
                     boundary='cpml', cpml_layers=4)
    sim.add_tfsf_source(f0=5e9, bandwidth=.15, polarization='ez',
                        angle_deg=30, margin=3)
    monkeypatch.setattr(jax.lax, 'scan', lambda *a, **kw: pytest.fail('stepping was reached'))
    with pytest.raises(NotImplementedError, match='SnapshotSpec.start_step'):
        getattr(sim, entry)(n_steps=20, snapshot=SnapshotSpec(start_step=start), skip_preflight=True)


def test_subgridded_late_window_refuses_before_assembly(monkeypatch):
    sim = Simulation(freq_max=10e9, domain=(.008, .009, .010), dx=.001, boundary='pec')
    sim._refinement = {}
    monkeypatch.setattr(sim, '_auto_preflight', lambda *a, **kw: pytest.fail('assembly was reached'))
    with pytest.raises(NotImplementedError, match='SnapshotSpec.start_step'):
        sim.run(n_steps=20, snapshot=SnapshotSpec(start_step=5), skip_preflight=True)
