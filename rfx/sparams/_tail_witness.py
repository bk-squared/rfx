"""Per-read-bin pole-tail witness for recorded values.

The record-end rules live in ``rfx.measurement.record_end``; the private
names imported here stay importable from this module.
"""

import numpy as np
from collections.abc import Mapping
from functools import partial
from typing import NamedTuple

import rfx.ringdown as _ringdown
from rfx.ringdown import (_identify, judge_growing_poles, _static_pole,
                          _fit_residues, _fit_host_residue_domain, RingdownPole)
from rfx.measurement.record_end import (IdentificationOps, TailShareWitness,
                                         _pole_contributions as _record_pole_contributions,
                                         _rounding_only_records, record_end_error)
from rfx.measurement.ringdown_resolution import merge_growing_poles
from rfx.measurement.ringdown_resolution import merge_undamped_poles

def _witness_memory_bound():
    """The identification bound read at call time, validated as identification validates it."""
    from rfx.ringdown._pencil import _validate_memory_bound

    bound = _ringdown.IDENTIFY_MEMORY_BOUND_BYTES
    _validate_memory_bound(bound)
    return bound


class _ThinnedReading:
    """Identify on the largest thinning that fits, and note whether that differs from the plan."""

    def __init__(self, identify):
        self._identify = identify
        self.changed = self.refused = False

    def identify(self, series, dt, n_start, n_stop, *, freq_max, **options):
        shape = int(n_stop) - int(n_start), float(dt), float(freq_max), np.atleast_2d(series.T).shape[0]
        plan = _ringdown._identification_plan
        thin = plan(*shape, thin=True)[0] != plan(*shape)[0]
        self.changed |= thin
        try:
            return self._identify(series, dt, n_start, n_stop, freq_max=freq_max,
                                  **options, **({'thin': True} if thin else {}))
        except Exception:
            self.refused |= thin
            raise


_IDENTIFICATION = IdentificationOps(
    partial(_identify, svd="partial"), judge_growing_poles, _static_pole, _fit_residues,
    RingdownPole, _fit_host_residue_domain, _witness_memory_bound, _ThinnedReading)
_pole_contributions = partial(_record_pole_contributions, identification=_IDENTIFICATION)


def tail_share_witness(records, dt, source_end, freqs, *, freq_max, rounding_groups=None,
                       _record_results=None, known_drives=None, n_record=None,
                       scale_groups=None, _channel_labels=None, reader=None, _modal_read=None,
                       echo_bound: Mapping[str, float | str | None] | None = None, closing_bound=None):
    """Delegate the record-end rule, retaining the identity reader by default."""
    result = record_end_error(
        records, dt, source_end, freqs, identification=_IDENTIFICATION, freq_max=freq_max,
        rounding_groups=rounding_groups, _record_results=_record_results,
        known_drives=known_drives, n_record=n_record, scale_groups=scale_groups,
        _channel_labels=_channel_labels, reader=reader, _modal_read=_modal_read,
        closing_bound=closing_bound if echo_bound is None else echo_bound)
    from rfx.measurement.record_end import with_echo_bound
    _, detail = with_echo_bound(result.db, result._asdict(), echo_bound, dt)
    return result._replace(**{key: value for key, value in detail.items() if key in result._fields})


def result_read_bins(result, *, fields_only=False):
    """Collect the frequency bins stored by a result's spectral channels.

    Each frequency once: in the order of ``result.freqs`` when no other output
    reads a further one, ascending otherwise.
    """
    from rfx.core.jax_utils import is_tracer

    values = []

    def add(value):
        if value is not None and not is_tracer(value):
            values.extend(np.asarray(value, dtype=float).reshape(-1))

    if not fields_only:
        add(getattr(result, 'freqs', None))
    for field in ('ntff_box', 'current_moment_monitor'):
        add(getattr(getattr(result, field, None), 'freqs', None))
    for field in ('dft_planes', 'flux_monitors'):
        for obj in (getattr(result, field, None) or {}).values():
            add(getattr(obj, 'freqs', None))
    if fields_only:
        return np.unique(values)
    for port in (getattr(result, 'waveguide_ports', None) or {}).values():
        add(getattr(port, 'freqs', None))
    for field in ('wire_port_sparams', 'lumped_port_sparams'):
        for meta, _ in (getattr(result, field, None) or ()):
            add(getattr(meta, 'freqs', None))
    ascending = np.unique(values)
    declared = getattr(result, 'freqs', None)
    if declared is None or is_tracer(declared):
        return ascending
    ordered = np.array(list(dict.fromkeys(np.asarray(declared, dtype=float).reshape(-1).tolist())))
    return ordered if ordered.size == ascending.size else ascending


class SettlingChannels(NamedTuple):
    """Named time channels and their spectral read coordinates."""

    records: tuple
    dt: float
    source_end: int | None
    freqs: object
    freq_max: float

    def witness(self, *, scale_groups=None, _channel_labels=None, reader=None):
        return tail_share_witness(self.records, self.dt, self.source_end,
                                  self.freqs, freq_max=self.freq_max,
                                  scale_groups=scale_groups, _channel_labels=_channel_labels, reader=reader)


def port_record_witness(records, dt, source_end, freqs, *, freq_max, reader=None,
                        echo_bound: Mapping[str, float | str | None] | None = None):
    """Judge recorded S-channel matrices, one matrix per port.

    Drive witnesses are host reports: their bound retains scalar values,
    including the exact float32 values returned by the realized reduction.
    """
    from rfx.measurement.port_time import recorded_values
    from rfx.sparams._settling_groups import port_column_groups

    records = tuple(records)
    groups, labels = port_column_groups(records)
    channels = SettlingChannels(
        tuple((record.id, recorded_values(record.samples)) for record in records),
        dt, source_end, freqs, freq_max)
    result = channels.witness(scale_groups=groups, _channel_labels=labels, reader=reader)
    from rfx.measurement.record_end import with_echo_bound
    if echo_bound is not None:
        import jax
        if any(isinstance(value, jax.core.Tracer) for value in jax.tree.leaves(echo_bound)):
            echo_bound = dict(tau_max=None, D=None, n_max=None, g=None,
                              reason='cannot judge: traced echo delay bound')
        else:
            echo_bound = {key: value.item() if value is not None and hasattr(value, 'item') else value
                          for key, value in echo_bound.items()}
    db, detail = with_echo_bound(result.db, result._asdict(), echo_bound, dt)
    return db, {**detail, 'route': 's_channels',
                       'worst_record': None, 'per_record_db': {},
                       'skipped_records': list(result.skipped_records), 'source_dominated': False,
                       'reader_frame': None if reader is None else reader.get('frame'),
                       'scored_port_record_ids': [r.id for r in records],
                       'skipped_port_records': [],
                       'source_dominated_records': [], 'qualifier': ''}


def msl_time_channels(plane_records, voltage_names, current_names, stencils,
                      metas, trace_planes, dz, directions, *, regions=None):
    """Project recorded planes onto the MSL voltage ladders and loop currents."""
    from types import SimpleNamespace

    from rfx.measurement.port_time import recorded_values
    from rfx.sparams._common import _collocated_msl_h, msl_modal_voltage
    from rfx.sources.msl_port import msl_loop_current

    regions = regions or {}
    plane_records = {name: recorded_values(value) for name, value in plane_records.items()}
    planes = {name: SimpleNamespace(accumulator=value) for name, value in plane_records.items()}
    records = []
    for p, meta in enumerate(metas):
        channels = []
        for name in voltage_names[p]:
            value = plane_records[name]
            region = regions.get(name)
            cropped = region is not None and value.shape[1:] == (region[1]-region[0], region[3]-region[2])
            channels.append(np.asarray(msl_modal_voltage(
                value, j_centre=0 if cropped else meta['j_centre'],
                k_lo=0 if cropped else meta['k_lo'],
                k_hi=region[3]-region[2] if cropped else trace_planes[p][0],
                dz_arr=dz[region[2]:region[3]] if cropped else dz, dtype=np.complex128)))
        ha, hb = _collocated_msl_h(planes, current_names[p], stencils[p]['weights'])
        ha, hb = np.asarray(ha), np.asarray(hb)
        region = regions.get(current_names[p][0][1])
        if region is not None and ha.shape[1:] == (region[1]-region[0], region[3]-region[2]):
            w0, w1, n0, n1 = region
        else:
            w0, w1, n0, n1 = 0, ha.shape[1], 0, ha.shape[2]
        j0, j1 = meta['j_lo']-w0, meta['j_hi']-w0
        k0, k1 = trace_planes[p][0]-n0, trace_planes[p][1]-n0
        if meta.get('a_is_width', True):
            da = meta.get('a_arr', meta.get('dy_arr'))
            db = meta.get('b_arr', dz)
            da, db = da[w0:w1], db[n0:n1]
        else:
            ha, hb = ha.transpose(0, 2, 1), hb.transpose(0, 2, 1)
            j0, j1, k0, k1 = k0, k1, j0, j1
            da, db = meta['a_arr'][n0:n1], meta['b_arr'][w0:w1]
        channels.append(np.asarray(msl_loop_current(
            ha, hb, j_lo=j0, j_hi=j1, k_trace_lo=k0, k_trace_hi=k1,
            dy_arr=da, dz_arr=db, direction=directions[p], half=meta.get('half'))))
        records.append((f'msl{p}/V_I', np.column_stack(channels)))
    return records


def combine_witness_details(*rows):
    """Combine witnesses for spectra assembled from multiple runs."""
    required = [row for row in rows if row.get('selection') != 'withheld']
    if not required:
        return {**rows[0], 'runs': rows}
    missing = [row for row in required if row['status'] in {'absent', 'undetermined'}]
    incomplete = [row for row in missing if not (row.get('modal_growth_only') or row.get('left_out_only'))]
    failures = [row for row in required if row['status'] == 'fail']
    if incomplete:
        worst = incomplete[0]
    elif failures:
        worst = max(failures, key=lambda row: row['db'])
    else:
        worst = missing[0] if missing else max(required, key=lambda row: row['db'])
    reasons = [row['reason'] for row in missing if worst['status'] != 'fail' or not row.get('left_out_only')]
    return {**worst, 'reason': '; '.join(reasons),
            'growing_poles': merge_growing_poles(*(row.get('growing_poles', ()) for row in rows)),
            'undamped_poles': merge_undamped_poles(*(row.get('undamped_poles', ()) for row in rows)),
            'runs': rows}
