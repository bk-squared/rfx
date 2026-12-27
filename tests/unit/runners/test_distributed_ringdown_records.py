"""Scoped channels use the global column order and exactly one physical owner."""
from collections import Counter
import json

import numpy as np
import pytest

from rfx.measurement.identification import ringdown_probes
from rfx.ringdown import RingdownRun, _ringdown_probe_entries
from tests._multi_device_scene import host_devices
from tests._multidevice_ringdown import scene, record_length, evaluate, compare, legacy_step, BINS

pytestmark = pytest.mark.distributed


def expected_keys(sim, grid, identification):
    from rfx._internal._grid_metric import field_index
    legs = {'ex': (('hz', 1), ('hy', 2)), 'ey': (('hx', 2), ('hz', 0)), 'ez': (('hy', 0), ('hx', 1))}
    keys = []
    port = sim._ports[0]
    if port.extent is not None:
        component = port.component
        axis = 'xyz'.index(component[1])
        lo = field_index(grid, port.position, component)
        end = list(port.position)
        end[axis] += port.extent
        hi = field_index(grid, tuple(end), component)[axis]
        pad = int(getattr(grid, f'pad_{"xyz"[axis]}_lo', 0))
        for k in range(max(lo[axis] - 1, pad), hi + 1):
            index = list(lo)
            index[axis] = k
            index = tuple(index)
            keys.append((component, index))
            for h, back_axis in legs[component]:
                keys.append((h, index))
                back = list(index)
                back[back_axis] -= 1
                keys.append((h, tuple(back)))
    return tuple(dict.fromkeys((*keys, *identification)))


@pytest.mark.parametrize('entry', ['run', 'forward'])
@pytest.mark.parametrize('path', ['graded', 'uniform', 'legacy'])
def test_ordered_owner_join(path, entry, monkeypatch, record_property):
    devices = host_devices(2)
    if path == 'legacy':
        legacy_step(monkeypatch)
    sim, grid, spec, extra, seams = scene(path)
    n = record_length(path)
    plan = RingdownRun(sim, spec, lane='uniform' if path == 'uniform' else 'graded',
                       grid=grid, n_steps=n, bins=BINS if path != 'legacy' else None)
    internal = expected_keys(sim, grid, extra)
    assert plan.probe_keys == internal
    expected = (extra[0], *internal)
    observed = []
    from rfx.stepping import slab_wrap, slab_update
    original = slab_wrap.cut_probe_table
    def capture(table, layout, mesh):
        payload = original(table, layout, mesh)
        if table.n_channels == len(expected):
            mapping = {}
            owners = Counter()
            terms = payload[0]
            for term, (indices, ids, weights) in zip(table.components, terms):
                indices, ids, weights = tuple(np.asarray(a) for a in indices), np.asarray(ids), np.asarray(weights)
                for rank, row in enumerate(weights):
                    for local in np.flatnonzero(row):
                        column = int(ids[rank, local])
                        index = (int(indices[0][rank, local]) - layout.ghost_width + rank*layout.nx_per_rank,
                                 int(indices[1][rank, local]), int(indices[2][rank, local]))
                        assert layout.owned[rank][0] <= index[0] < layout.owned[rank][1]
                        assert column not in mapping
                        mapping[column] = (term.component, index)
                        owners[column] += 1
            observed.append((mapping, owners))
        return payload
    monkeypatch.setattr(slab_wrap, 'cut_probe_table', capture)
    sample = slab_update.sample_probes_shmap
    def capture_legacy(st, mesh, n_prb, local, owners, **kwargs):
        if n_prb == len(expected):
            nx_per = (grid.nx + len(devices) - 1) // len(devices)
            mapping = {column: (component, (i-1+int(rank)*nx_per, j, k))
                       for column, ((i, j, k, component), rank) in enumerate(zip(local, owners))}
            assert kwargs['reduce_devices'] is False
            observed.append((mapping, Counter({column: int(np.sum(np.arange(len(devices)) == owner))
                                               for column, owner in enumerate(owners)})))
        return sample(st, mesh, n_prb, local, owners, **kwargs)
    from rfx.stepping import slab_graded_legacy_loop
    monkeypatch.setattr(slab_graded_legacy_loop, 'sample_probes_shmap', capture_legacy)
    entries = _ringdown_probe_entries(grid, internal)
    def raw(selected):
        with ringdown_probes(sim._probes, entries, 'record contract'):
            return evaluate(sim, path, entry, n, selected)
    one = raw(None)
    multi = raw(devices)
    assert observed
    record_property('ringdown_channels', json.dumps(dict(
        path=path, entry=entry, devices=[str(d) for d in devices],
        process_count=1, shape=grid.shape, dt=float(grid.dt), n_steps=n,
        main=[plan.n_start, n], short=[plan.n_start, plan.n_split], early=[plan.n_long, n],
        seams=seams, global_keys=expected,
        owner_counts=[dict(owners) for _, owners in observed]),
        default=lambda value: value.item() if hasattr(value, 'item') else str(value)))
    for mapping, owners in observed:
        assert mapping == dict(enumerate(expected))
        assert owners == Counter({c: 1 for c in range(len(expected))})
    compare(one.time_series, multi.time_series, ulps=True)
    if path != 'legacy':
        from rfx.ringdown import _rebuild_channels
        pms, e, h = plan._rebuild_inputs(one, np.asarray(one.time_series), 1)
        ref = _rebuild_channels(plan.lane, pms, e, h)
        pms, e, h = plan._rebuild_inputs(multi, np.asarray(multi.time_series), 1)
        compare(ref, _rebuild_channels(plan.lane, pms, e, h), ulps=True)
        for a, b in zip(one.sparam_time_records, multi.sparam_time_records, strict=True):
            assert a.id == b.id
            compare(a.samples, b.samples, ulps=True)
        for (_, aa), (_, bb) in zip(one.wire_port_sparams, multi.wire_port_sparams, strict=True):
            for a, b in zip(aa, bb, strict=True):
                compare(a, b)
    data = np.asarray(multi.time_series)
    for key in extra:
        column = 1 + internal.index(key)
        for start, stop in ((plan.n_start, n), (plan.n_start, plan.n_split), (plan.n_long, n)):
            window = data[start:stop, column].astype(np.float64)
            assert np.isfinite(window).all() and np.mean(window**2) > 0, (key, start, stop)
    for seam in seams:
        for component in sorted({k[0] for k in extra}):
            left = next(k for k in extra if k[0] == component and k[1][0] == seam-1)
            right = next(k for k in extra if k[0] == component and k[1][0] == seam)
            a, b = data[:, 1+internal.index(left)], data[:, 1+internal.index(right)]
            peak = max(np.max(np.abs(a)), np.max(np.abs(b)))
            assert np.max(np.abs(a-b)) > 9 * np.spacing(np.float32(peak))


def test_identification_reaches_every_replica():
    import jax
    from jax.sharding import Mesh, NamedSharding, PartitionSpec
    from rfx.ringdown._jax import host_poles, STATUS_OK

    devices = host_devices(2)
    layout = NamedSharding(Mesh(np.array(devices), ('x',)), PartitionSpec())
    dt = 1e-12
    poles = np.array([-1e8 + 2j * np.pi * 7e9, -1e8 - 2j * np.pi * 7e9])
    samples = np.exp(np.arange(64)[:, None] * dt * poles).real.astype(np.float32)
    window = jax.device_put(samples, layout)
    outputs = host_poles(lambda _: poles, window, len(poles), dt, BINS)
    phase = dt * (poles[None, :] - 2j * np.pi * BINS.astype(np.float64)[:, None])
    for output in jax.tree.leaves(outputs):
        assert {s.device for s in output.addressable_shards} == set(devices)
        for shard in output.addressable_shards:
            np.testing.assert_array_equal(shard.data, np.asarray(output))
    kept, mask, status, phases, count = outputs
    for output, expected in ((kept, poles), (mask, np.ones(2)), (status, STATUS_OK), (phases.tail_arg, phase), (count, 2)):
        np.testing.assert_allclose(output, expected, rtol=1e-6, atol=1e-12)


@pytest.mark.parametrize('device_count', [2, 3])
def test_filtered_diagnostics_reach_every_replica(device_count):
    import jax
    from jax.sharding import Mesh, NamedSharding, PartitionSpec
    from rfx.measurement.ringdown_joint import conditional_diagnostics
    from rfx.ringdown._jax import traced_diagnostics

    devices = host_devices(device_count)
    layout = NamedSharding(Mesh(np.array(devices), ('x',)), PartitionSpec())
    dt = 1e-12
    poles = np.array([-1e8 + 2j*np.pi*7e9, -1e8 - 2j*np.pi*7e9], np.complex64)
    coefficients = np.array([[.5, 0.], [.5, 0.]], np.complex64)
    steps = np.arange(128)[:, None]
    samples = (np.exp(steps * dt * poles) @ coefficients).real.astype(np.float32)
    samples += np.float32(.002) * np.cos(steps).astype(np.float32)
    sigma, mask = conditional_diagnostics(samples, poles, dt, (2,), coefficients)
    assert np.isfinite(sigma).all() and (sigma > 0).all()
    assert mask[:, 0].all() and not mask[:, 1].any()
    window, s, c, active = jax.device_put((samples, poles, coefficients, np.ones(2, bool)), layout)
    outputs = traced_diagnostics(window, s, dt, (2,), c, active)
    for output, expected in zip(outputs, (sigma.astype(np.float32), mask), strict=True):
        assert {shard.device for shard in output.addressable_shards} == set(devices)
        for shard in output.addressable_shards:
            np.testing.assert_array_equal(shard.data, expected)
