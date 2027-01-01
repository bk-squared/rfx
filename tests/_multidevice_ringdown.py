"""Fixed ring-down scenes with records sized by source and echo bounds.

``graded`` and ``uniform`` drive one wire port; ``soft_source`` is the graded scene with a
field source, completed from its probes; ``magnetic_wall`` is that scene over a PMC z_lo face.
"""
from functools import lru_cache
import math

import numpy as np
from scipy.optimize import linear_sum_assignment

from rfx import Simulation, GaussianPulse, Box
from rfx.boundaries.spec import Boundary, BoundarySpec
from rfx._internal._grid_metric import field_index
from rfx.ringdown import RingdownSpec, RingdownRun
from rfx.sources.sources import _axis_node_position

SOFT_SOURCE = ('soft_source', 'magnetic_wall')
CANDIDATE = 1
CANDIDATES = (1, 2, 3)
BINS = np.array([6e9, 7e9, 8e9], np.float32)
BINS_TWO_WIRE = np.array([4e9, 7e9, 10e9], np.float32)
MODE_ESTIMATE_HZ = 299792458. / (2. * math.sqrt(12.)) * math.sqrt(
    (1. / .010)**2 + (1. / .008)**2)


def scene(path, *, user=True, ntff=False, two_wire=False, main_drive=0, precision='float32', profile=None):
    if CANDIDATE not in CANDIDATES:
        raise ValueError(f'unknown ringdown candidate {CANDIDATE}')
    widths = [np.array([.9, 1.1] * 12) * 1e-3,
              np.array([.9, 1.1] * 10) * 1e-3,
              np.array([.9, 1.1] * 7) * 1e-3]
    if CANDIDATE == 3:
        widths[2] = np.array([.5, .5, .5, 1, 1, 1, 1, 1, 1, 1]) * 1e-3
    for axis in widths[:2] if CANDIDATE == 3 else widths:
        axis[[0, -1]] = 1e-3
    sim = Simulation(freq_max=25e9, domain=tuple(float(a.sum()) for a in widths),
        dx=1e-3, boundary=BoundarySpec(x='cpml', y='cpml', z=Boundary('pmc', 'cpml'))
        if path == 'magnetic_wall' else 'cpml', cpml_layers=6, precision=precision,
        **(profile if profile is not None else
           {} if path == 'uniform' else dict(zip(('dx_profile', 'dy_profile', 'dz_profile'), widths))))
    if CANDIDATE in (1, 2):
        if not two_wire:
            sim.add_material('resonator', eps_r=12.)
            sim.add(Box((.007, .006, .004), (.017, .014, .010)), material='resonator')
        position, component, extent = (.009, .009, .004), 'ez', .002
        waveform = GaussianPulse(f0=7e9, bandwidth=.9)
        if CANDIDATE == 2:
            for lo, hi in (
                ((.003, .002, .001), (.004, .018, .013)),
                ((.020, .002, .001), (.021, .018, .013)),
                ((.003, .002, .001), (.021, .003, .013)),
                ((.003, .017, .001), (.021, .018, .013)),
                ((.003, .002, .001), (.021, .018, .002)),
            ):
                sim.add(Box(lo, hi), material='pec')
    else:
        sim.add_material('sub', eps_r=3.5)
        sim.add(Box((0., 0., 0.), (.024, .020, .0015)), material='sub')
        sim.add(Box((.00565, .00465, .0015), (.01835, .01535, .0015)), material='pec')
        position, component, extent = (.009, .010, 0.), 'ez', .0015
        waveform = GaussianPulse(f0=8e9, bandwidth=.9)
    if two_wire:
        if CANDIDATE != 1:
            raise ValueError('The two-wire vacuum fixture uses candidate 1')
        waveform = GaussianPulse(f0=MODE_ESTIMATE_HZ, bandwidth=math.sqrt(2.))
    bins = BINS_TWO_WIRE if two_wire else BINS
    if path in SOFT_SOURCE:
        sim.add_source(position, component, waveform=waveform, amplitude_kind='field')
    else:
        sim.add_port(position, component, impedance=50., waveform=waveform, extent=extent)
    if two_wire:
        if path != 'graded' or main_drive not in (0, 1):
            raise ValueError('two-wire qualification requires graded and main_drive 0 or 1')
        from dataclasses import replace
        sim.add_port((.014, .011, .005), 'ez', impedance=75., extent=.002, waveform=waveform)
        sim._ports = [replace(port, excite=i == main_drive)
                      for i, port in enumerate(sim._ports)]
    grid = sim._build_grid() if path == 'uniform' else sim._build_nonuniform_grid()
    if profile is not None:
        import jax
        with jax.ensure_compile_time_eval():
            _, _, spec, keys, seams = scene('graded')
        for (pos, component), (_, index) in zip(spec.identification_probes, keys, strict=True):
            assert tuple(field_index(grid, pos, component)) == index
        sim.add_probe(*spec.identification_probes[0])
        return sim, grid, spec, keys, seams
    cell = tuple(field_index(grid, (.011, .009, .004), 'ez'))
    seams = sorted({k * math.ceil(grid.nx / n) for n in (2, 3) for k in range(1, n)})
    keys = sorted({(component, (x, cell[1], cell[2]))
                   for seam in seams for x in (seam - 1, seam) for component in ('ez', 'hy')},
                  key=lambda key: (*key[1], key[0]))
    probes = []
    for component, index in keys:
        pos = tuple(_axis_node_position(grid, a, i) for a, i in enumerate(index))
        assert tuple(field_index(grid, pos, component)) == index
        for a, i in enumerate(index):
            assert getattr(grid, f'pad_{"xyz"[a]}_lo', 0) <= i
            assert i < grid.shape[a] - getattr(grid, f'pad_{"xyz"[a]}_hi', 0)
        probes.append((pos, component))
    if user:
        sim.add_probe(*probes[0])
    if ntff:
        lo = tuple(_axis_node_position(grid, a, int(getattr(grid, f'pad_{ax}_lo', 0)))
                   for a, ax in enumerate('xyz'))
        hi = tuple(_axis_node_position(grid, a, grid.shape[a] - int(getattr(grid, f'pad_{ax}_hi', 0)) - 1)
                   for a, ax in enumerate('xyz'))
        sim.add_ntff_box(lo, hi, freqs=bins)
    spec = RingdownSpec(freq_max=25e9, identification_probes=tuple(probes),
                        probe_freqs=bins if path in SOFT_SOURCE else None)
    return sim, grid, spec, tuple(keys), tuple(seams)


@lru_cache(None)
def _record_length(candidate, path, two_wire=False):
    return size_record(*scene(path, two_wire=two_wire)[:3], path=path, two_wire=two_wire)


def size_record(sim, grid, spec, *, path="graded", two_wire=False):
    from rfx.measurement.record_end import source_end_step, echo_delay_bound, ECHO_BOUND_FACTOR
    from rfx.sources._sampling import field_time_step
    from rfx.ringdown import decimation_plan, _check_run_identification_memory

    dt = field_time_step(grid.dt, sim._precision)
    waveforms = [p.waveform if p.waveform is not None else
                 GaussianPulse(f0=sim._freq_max / 2, bandwidth=.8) for p in sim._ports]
    size = 16
    while True:
        end, rows = source_end_step([(w, 0.) for w in waveforms], size, dt, return_detail=True)
        if end is not None and size * float(dt) > max(w.t0 + w.tau for w in waveforms):
            break
        size *= 2
    bins = BINS_TWO_WIRE if two_wire else BINS
    bound = echo_delay_bound(grid, sim=sim, freqs=bins)
    assert not bound.get('reason'), bound
    required = np.nextafter(np.float32(ECHO_BOUND_FACTOR * bound['tau_max']), np.float32(np.inf))
    def feasible(n):
        start, split, early = round(.5 * n), round(.9 * n), round(.25 * n)
        window = np.nextafter(np.float32(n - start) * np.float32(grid.dt), np.float32(-np.inf))
        return (0 < early < start < split < n and early >= end and window >= required
                and all(decimation_plan(length, float(grid.dt), 25e9)[1] >= 10
                        for length in (n-start, split-start, n-early)))
    n = 11
    while not feasible(n):
        n += 1
    assert not feasible(n - 1)
    end, rows = source_end_step([(w, 0.) for w in waveforms], n, dt, return_detail=True)
    assert end is not None
    assert all(max(row[0][round(.25*n):]) / row[1] <= spec.source_off_tol for row in rows)
    plan = RingdownRun(sim, spec, lane='uniform' if path == 'uniform' else 'graded',
                       grid=grid, n_steps=n, bins=bins if path not in SOFT_SOURCE else None)
    for start, stop in ((plan.n_start, n), (plan.n_start, plan.n_split), (plan.n_long, n)):
        _check_run_identification_memory(replace_plan(plan, start, stop))
    return n


def record_length(path, *, two_wire=False):
    return _record_length(CANDIDATE, path, two_wire)


def fixture_permittivity(sim, grid):
    return sim._assemble_materials_nu(grid)[0].eps_r


def replace_plan(plan, start, stop):
    from copy import copy
    result = copy(plan)
    result.n_start, result.n_steps = start, stop
    return result


def evaluate(sim, path, entry, n, devices=None, *, spec=None, **options):
    bins = BINS_TWO_WIRE if path == 'graded' and len(sim._ports) == 2 else BINS
    if entry == 'run':
        return sim.run(n_steps=n, devices=devices, skip_preflight=True,
            compute_s_params=path not in SOFT_SOURCE, s_param_freqs=bins if path not in SOFT_SOURCE else None,
            ringdown=spec, **options)
    return sim.forward(n_steps=n, distributed=devices is not None, devices=devices,
        skip_preflight=True, checkpoint=False, port_s11_freqs=bins if path not in SOFT_SOURCE else None,
        ringdown=spec, **options)


def compare(reference, candidate, *, ulps=False, whole=False):
    if isinstance(reference, dict):
        assert isinstance(candidate, dict) and reference.keys() == candidate.keys()
        for key in reference:
            compare(reference[key], candidate[key], ulps=ulps)
        return
    if reference is None or isinstance(reference, (str, bool)):
        assert reference == candidate
        return
    a, b = np.asarray(reference), np.asarray(candidate)
    assert a.shape == b.shape
    if a.dtype.kind not in 'biufc':
        np.testing.assert_array_equal(a, b)
        return
    assert np.array_equal(np.isnan(a), np.isnan(b))
    for part in ('real', 'imag') if np.iscomplexobj(a) else ('real',):
        aa, bb = getattr(a, part), getattr(b, part)
        assert np.array_equal(np.isnan(aa), np.isnan(bb))
        assert np.array_equal(np.isposinf(aa), np.isposinf(bb))
        assert np.array_equal(np.isneginf(aa), np.isneginf(bb))
    if a.ndim > 1 and not whole:
        for column in np.ndindex(a.shape[1:]):
            compare(a[(slice(None), *column)], b[(slice(None), *column)], ulps=ulps)
        return
    finite = np.isfinite(a)
    peak = np.max(np.abs(a[finite]), initial=0.)
    delta = np.max(np.abs(a[finite].astype(np.complex128) - b[finite]), initial=0.)
    bar = 9 * float(np.spacing(np.float32(peak))) if ulps and peak else 1e-4 * peak
    assert delta <= bar, (delta, bar, peak)


def paired_poles(reference, candidate):
    a, b = np.asarray(reference), np.asarray(candidate)
    assert a.shape == b.shape
    if not a.size:
        return
    assert np.isfinite(a).all() and np.isfinite(b).all()
    order = np.lexsort((a.imag, a.real))
    a = a[order]
    rows, columns = linear_sum_assignment(np.abs(a[:, None] - b[None, :]))
    compare(a[rows], b[columns])


def preserved_outputs(a, b):
    compare(a.s_params, b.s_params)
    compare(a.freqs, b.freqs)
    assert getattr(a, 'sparam_read_ids', None) == getattr(b, 'sparam_read_ids', None)
    for name in ('wire_port_sparams', 'lumped_port_sparams'):
        aa, bb = getattr(a, name, None), getattr(b, name, None)
        assert (aa is None) == (bb is None), name
        if aa is not None:
            assert len(aa) == len(bb), name
            for (_, va), (_, vb) in zip(aa, bb, strict=True):
                assert len(va) == len(vb), name
                for x, y in zip(va, vb, strict=True):
                    compare(x, y)
    aa, bb = getattr(a, 'sparam_time_records', None), getattr(b, 'sparam_time_records', None)
    assert (aa is None) == (bb is None)
    if aa is not None:
        assert len(aa) == len(bb)
        for x, y in zip(aa, bb, strict=True):
            assert (x.id, x.kind, x.identity, x.channels) == (y.id, y.kind, y.identity, y.channels)
            compare(x.samples, y.samples, ulps=True)
    sa, sb = getattr(a, 'state', None), getattr(b, 'state', None)
    if sa is not None and sb is not None:
        for field in ('ex', 'ey', 'ez', 'hx', 'hy', 'hz'):
            compare(getattr(sa, field), getattr(sb, field), ulps=True)
    elif type(a) is type(b):
        assert (sa is None) == (sb is None)


def observable_tail(result, channels, source_end, probes):
    from rfx.sparams._record_selection import s_read_records
    from rfx.sparams._tail_witness import port_record_witness, tail_share_witness
    from rfx.measurement.record_readers import result_port_s_reader

    if result.s_params is not None:
        records = s_read_records(result)
        assert records
        _, detail = port_record_witness(records, float(result.dt), source_end,
            result.ringdown.freqs, freq_max=25e9,
            reader=result_port_s_reader(result, records))
        return detail
    labels = ([f'probes[{i}]' for i in range(channels.shape[1])]
              if channels.shape[1] > 1 else ['probes'])
    reader = dict(entries={label: ({label: 1.},) for label in labels},
                  sampling={label: ('E' if component.startswith('e') else 'H', 1.)
                            for label, (_, component) in zip(labels, probes, strict=True)})
    return tail_share_witness((('probes', channels),), float(result.dt), source_end,
        result.ringdown.freqs, freq_max=25e9, reader=reader)._asdict()


def passing_tail(tail):
    assert tail['status'] == 'pass', tail
    assert tail['status_per_entry'] and all(
        status == 'pass' for status in tail['status_per_entry'].values()), tail
    for name in ('record_end_error_per_bin', 'error_per_bin'):
        values = np.asarray(tail[name])
        assert values.size and np.isfinite(values).all() and np.all(values <= 1e-2), (name, tail)
    for name in ('record_end_error_per_entry', 'record_end_error_second_per_entry'):
        assert tail[name], tail
        for values in tail[name].values():
            values = np.asarray(values)
            assert values.size and np.isfinite(values).all() and np.all(values <= 1e-2), (name, tail)
