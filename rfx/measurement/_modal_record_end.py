"""Modal compatibility records and delivery adapt to the common builder."""
from types import SimpleNamespace
import numpy as np


def modal_record_end(configs, *, grid, freqs, freq_max, reader, echo_bound, delivered=None, drive_index=None):
    """Judge modal records using delivery supplied by their owning result.

    Only standalone legacy record callers without a delivered array reconstruct
    their raw modal column. Calculator requests always supply final delivery.
    """
    from rfx.measurement.record_end import (
        applied_table_adapter, judge_record_end, apply_record_end_witness,
        _record_plan_rows, _record_end_traced, modal_drive_stage,
    )
    from rfx.sparams._tail_witness import _IDENTIFICATION
    if any(_record_end_traced(cfg._asdict() if hasattr(cfg, '_asdict') else vars(cfg)) for cfg in configs):
        return float('nan'), dict(status='cannot judge', reason='cannot judge: traced', db=None)
    bins = np.asarray(freqs if freqs is not None else configs[0].freqs if configs else ())
    n = len(configs[0].v_ref_t) if configs else 0
    result = SimpleNamespace(waveguide_ports=dict(enumerate(configs)))
    if grid is None:
        stage = modal_drive_stage(configs, n)
        rows = {}
        for i, cfg in enumerate(configs):
            for name in ('v_ref_t', 'i_ref_t', 'v_probe_t', 'i_probe_t'):
                coordinate = getattr(cfg, 'reference_x_m' if 'ref' in name else 'probe_x_m', None)
                point = [0., 0., 0.]
                point['xyz'.index(getattr(cfg, 'normal_axis', 'x'))] = coordinate or 0.
                rows[f'port{i}/{name}'] = dict(samples=getattr(cfg, name),
                    points=(tuple(point),) if coordinate is not None else ())

    else:
        stage = applied_table_adapter(SimpleNamespace(grid=grid), n_record=n, waveguide_ports=configs)
        rows = _record_plan_rows(result, stage, ())
    from rfx.measurement.waveguide_s import extract_waveguide_s_column
    drives = [i for i, cfg in enumerate(configs) if getattr(cfg, 'src_amp', 0)]
    have_domain = len(drives) == 1 and all(hasattr(cfg, 'ey_profile') for cfg in configs)
    values = extract_waveguide_s_column(configs, drives[0], [0.] * len(configs)) if delivered is None and have_domain else None
    if drive_index is None:
        drive_index = drives[0] if drives else 0
    from rfx.model.waveguide_modes import incident_tables_uncut
    try:
        known_drives = [table for cfg in configs for table in incident_tables_uncut(cfg) if len(table) > n] or None
    except ValueError as exc:
        known_drives = exc
    quantities = {}
    for i, cfg in enumerate(configs):
        mask = np.asarray(delivered[i], dtype=bool) if delivered is not None else (
            ~np.isnan(np.asarray(values[i])) if have_domain else np.ones(len(bins), bool))
        if len(mask) != len(bins):
            mask = mask[np.searchsorted(np.asarray(cfg.freqs), bins)]
        selected = reader
        if reader is not None:
            entries = list(reader.get('entries', {}).items())
            if len(entries) == len(configs):
                selected = {**reader, 'entries': dict(entries[i:i + 1])}
        quantities[f'S[{i},{drive_index}]'] = dict(
            freqs=bins, delivered=mask, records=tuple(rows), reader=selected,
            freq_max=freq_max if freq_max is not None else float(max(bins)) if len(bins) else 0.,
            echo_bound=echo_bound, known_drives=known_drives,
            scale_groups={name: '/'.join(name.split('/')[:1]) + '/' + name.split('/')[1][0] for name in rows})
    judgement = judge_record_end(stage, quantities, rows, identification=_IDENTIFICATION, n_record=n)
    detail = apply_record_end_witness({}, judgement)
    return detail.get('db') if detail.get('db') is not None else float('nan'), detail


class ModalRecordRequests(list):
    """Frame-owned requests survive extraction until the public S is final."""


def finish_modal_records(values, details, *, final=False, warn=False):
    """Use each final entry's NaN set once for every contributing run.

    Reference and device requests retain separate builders and are combined
    only after both have read the delivered mask of their shared output.
    """
    from rfx.core.jax_utils import is_tracer
    from rfx.sparams._tail_witness import combine_witness_details
    from rfx.measurement.record_end import warn_record_end_runs
    if isinstance(details, ModalRecordRequests) and not final:
        return np.full(len(details), np.nan)
    def finish(row, mask, drive):
        request = row.get('_modal_request')
        if request is not None:
            if mask is None:
                return dict(status='cannot judge', reason='cannot judge: traced', db=float('nan'))
            _, detail = modal_record_end(**request, delivered=mask, drive_index=drive)
            return detail
        if 'runs' in row:
            return combine_witness_details(*(finish(run, mask, drive) for run in row['runs']))
        return row
    for drive, row in enumerate(details):
        mask = None if is_tracer(values) else ~np.isnan(np.asarray(values[:, drive, :]))
        details[drive] = finish(row, mask, drive)
    if warn:
        def judgements(row):
            if 'runs' in row:
                return [j for run in row['runs'] for j in judgements(run)]
            return [row['record_end']] if row.get('record_end') is not None else []
        warn_record_end_runs([j for row in details for j in judgements(row)], 'S-parameters')
    return np.asarray([row.get('db') if row.get('db') is not None else float('nan') for row in details], dtype=float)
