"""Modal compatibility records and delivery adapt to the common builder."""
from types import SimpleNamespace
import numpy as np


def modal_record_end(configs, *, grid, freqs, freq_max, reader, echo_bound):
    """Use actual final modal records, applied tables and extracted NaN masks."""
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
    values = extract_waveguide_s_column(configs, drives[0], [0.] * len(configs)) if have_domain else None
    from rfx.model.waveguide_modes import incident_tables_uncut
    try:
        known_drives = [table for cfg in configs for table in incident_tables_uncut(cfg) if len(table) > n] or None
    except ValueError as exc:
        known_drives = exc
    quantities = {}
    for i, cfg in enumerate(configs):
        mask = ~np.isnan(np.asarray(values[i])) if have_domain else np.ones(len(bins), bool)
        if len(mask) != len(bins):
            mask = mask[np.searchsorted(np.asarray(cfg.freqs), bins)]
        selected = reader
        if reader is not None:
            entries = list(reader.get('entries', {}).items())
            if len(entries) == len(configs):
                selected = {**reader, 'entries': dict(entries[i:i + 1])}
        quantities[f'S[{i},{drives[0] if drives else 0}]'] = dict(
            freqs=bins, delivered=mask, records=tuple(rows), reader=selected,
            freq_max=freq_max if freq_max is not None else float(max(bins)) if len(bins) else 0.,
            echo_bound=echo_bound, known_drives=known_drives,
            scale_groups={name: '/'.join(name.split('/')[:1]) + '/' + name.split('/')[1][0] for name in rows})
    judgement = judge_record_end(stage, quantities, rows, identification=_IDENTIFICATION, n_record=n)
    from rfx.measurement.settling import settling_db_from_named_records
    settling_db_from_named_records(
        tuple((name, row['samples']) for name, row in rows.items()),
        dt=stage.dt, source_end_index=judgement.drive_end, freqs=bins,
        freq_max=freq_max, known_drives=known_drives, n_record=n,
        return_detail=True, reader=reader, echo_bound=echo_bound, _record_end=judgement)
    detail = apply_record_end_witness({}, judgement)
    return detail.get('db') if detail.get('db') is not None else float('nan'), detail
