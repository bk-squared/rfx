"""Settling uses a port record only when the returned S reads that port."""


from dataclasses import dataclass

import jax


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class SReadPorts:
    """Static ids of ports whose same-run accumulators formed returned S."""
    ids: tuple[str, ...] = ()
    drives: tuple = ()

    def tree_flatten(self):
        return self.drives, self.ids

    @classmethod
    def tree_unflatten(cls, ids, leaves):
        return cls(ids, tuple(leaves))


def read_ids(records, kind=None):
    return SReadPorts(tuple(r.id for r in records or ()
                           if kind is None or r.kind == kind))


def finish_forward(result):
    """Publish the ids selected by uniform forward's accumulator branch."""
    kinds = ('coax',) if result.coax_port_metadata else ('wire', 'lumped')
    selected = (SReadPorts(tuple(r.id for r in result.sparam_time_records or () if r.kind in kinds))
                if result.s_params is not None else SReadPorts())
    return result._replace(sparam_read_ids=selected)


def s_read_records(result):
    """Read only explicitly identified, same-run S records, in record order."""
    ids = getattr(result, 'sparam_read_ids', None)
    if getattr(result, 's_params', None) is None or ids is None:
        return ()
    records = tuple(r for r in getattr(result, 'sparam_time_records', None) or () if r.id in ids.ids)
    if hasattr(getattr(result, 'grid', None), 'dx_arr'):
        from rfx.measurement.time_records import _without_v_ref
        records = _without_v_ref(records)
    return records


def record_selection_detail(result):
    records = tuple(getattr(result, 'sparam_time_records', None) or ())
    scored = [r.id for r in s_read_records(result)]
    return {'scored_port_record_ids': scored,
            'skipped_port_records': [{'id': r.id, 'reason': 'S not read'}
                                     for r in records if r.id not in scored]}


def prior_drive_rows(result, bins, prior=None):
    """Score the isolated drives only on concrete reads, including after jit.

    Each drive is judged at ``result.freqs``; its per-frequency values are
    placed on ``bins`` by frequency, never by position or count.
    """
    import numpy as np
    from rfx.measurement.record_readers import port_s_reader
    from rfx.sparams._tail_witness import port_record_witness

    drives = getattr(getattr(result, 'sparam_read_ids', None), 'drives', ())
    if drives:
        scores = []
        for records, metadata, end, echo in drives:
            reader = None if metadata is None else port_s_reader(records, metadata, whole_port=True)
            scores.append(port_record_witness(
                records, result.dt, end, np.asarray(result.freqs, dtype=float),
                freq_max=result.settling_freq_max, reader=reader, echo_bound=echo))
        prior = drive_summary(scores)
    rows = []
    if prior:
        judged = getattr(result, "freqs", None)
        prior_bins = bins if judged is None else np.asarray(judged, dtype=float).reshape(-1)
        if not np.array_equal(prior_bins, bins):
            index = {value: i for i, value in enumerate(bins.tolist())}
            places = np.array([index[value] for value in prior_bins.tolist()], dtype=int)
            aligned: dict = {}
            for key in ('share_per_bin', 'error_per_bin', 'drive_share_per_bin',
                        'record_end_error_per_bin', 'kappa_per_bin', 'record_end_floor_per_bin'):
                if key not in ('share_per_bin', 'error_per_bin') and not len(prior.get(key, ())):
                    aligned[key] = ()
                    continue
                values = np.zeros(bins.size)
                if len(prior.get(key, ())):
                    np.maximum.at(values, places, prior[key])
                aligned[key] = values
            for key in ('record_end_error_per_entry', 'record_end_error_second_per_entry',
                        'tails_per_channel', 'second_tails_per_channel'):
                if prior.get(key):
                    aligned[key] = {}
                    for name, samples in prior[key].items():
                        values = np.zeros(bins.size, dtype=np.asarray(samples).dtype)
                        values[places] = samples
                        aligned[key][name] = values
            prior = {**prior, **aligned}
        rows.append(prior)
    return rows


def drive_summary(scores):
    import numpy as np
    missing = [score for score in scores if not np.isfinite(score[0])]
    db, detail = missing[0] if missing else max(scores, key=lambda score: score[0])
    return {**detail, "db": db, "per_drive": [row for _, row in scores]}


def forward_settling_witness(result):
    from rfx.model.realization_transport import forward_arrays_match
    if not forward_arrays_match(result):
        raise ValueError(
            "ForwardResult settling reads one primal result; its arrays are not the arrays "
            "it was built with (a vmap output, a Jacobian, or a sliced or mapped result). "
            "For a batch, take one element first: "
            "jax.tree_util.tree_map(lambda a: a[i], result).")
    from rfx.sparams._tail_witness import result_read_bins

    bins = result_read_bins(result)
    freq_max = (result.settling_freq_max or getattr(result.grid, 'freq_max', None)
                or (max(bins) if len(bins) else None))
    db, witness = build_settling_witness(
        result, bins=bins, dt=result.dt, freq_max=freq_max,
        probe_info=result.settling_probe_info,
        source_end=(result.settling_probe_source_end_index
                    if result.settling_probe_source_end_index is not None
                    else result.settling_source_end_index),
        port_source_end=result.settling_source_end_index, warn=False,
        prior_rows=prior_drive_rows(result, bins))
    from rfx.measurement.coverage import AccumulatorCoverage, with_coverage
    from rfx.measurement.record_end import with_echo_bound
    db, witness = with_coverage(db, witness, result.settling_coverage or AccumulatorCoverage())
    db, witness = with_echo_bound(db, witness, result.settling_echo_bound, result.dt)
    for diagnostic in result.diagnostics:
        if diagnostic.code == "settling.traced_waveform":
            witness = {**witness, "reason": diagnostic.message}
    return db, {key: value for key, value in witness.items() if key != 'groups'}


def build_settling_witness(result, *, bins, dt, freq_max, probe_info,
                           source_end, port_source_end, prior_rows=(), warn=True, coverage=None, drive_ratios=None):
    """Judge selected records once, retaining each contributing witness row.

    The caller supplies timing and any verdict from separately driven scans;
    record selection and aggregation are shared by both public entries.
    """
    import numpy as np
    from rfx.probes.settling import probe_record_settling_witness
    from rfx.sparams._tail_witness import port_record_witness, result_read_bins
    from rfx.measurement.settling_bins import aligned_detail
    from rfx.measurement.settling import settling_db_from_port_records

    rows = [{**row, 'reads': ('S-parameters',)} for row in prior_rows]
    db = rows[0]['db'] if rows else None
    records = s_read_records(result)
    coax = tuple(r for r in records if r.kind == 'coax')
    if coax:
        from rfx.measurement.coax_port import record_witness
        db, detail = record_witness(coax, dt, port_source_end, bins, freq_max)
        rows.append({**detail, 'reads': ('S-parameters',)})
    if records and not coax:
        from rfx.measurement.record_readers import result_port_s_reader
        db, detail = port_record_witness(
            records, dt, port_source_end, bins, freq_max=freq_max,
            reader=result_port_s_reader(result, records),
            echo_bound=getattr(result, 'settling_echo_bound', None))
        rows.append({**detail, 'reads': ('S-parameters',)})
    field_reads = field_outputs_read(result)
    field_bins = bins
    if getattr(result, 'waveguide_ports', None):
        db, detail = settling_db_from_port_records(
            result.waveguide_ports.values(), freqs=bins, _result_axis=True,
            freq_max=freq_max, return_detail=True,
            echo_bound=getattr(result, 'settling_echo_bound', None))
        rows.append({**detail, 'reads': ('S-parameters',)})
        if field_reads:
            field_bins = result_read_bins(result, fields_only=True)
    probe_db, probe_detail = probe_record_settling_witness(
        getattr(result, 'time_series', None), probe_info, warn=warn,
        source_end_index=source_end, dt=dt, freqs=field_bins, freq_max=freq_max,
        closing_bound=getattr(result, 'settling_echo_bound', None))
    if field_reads:
        from rfx.measurement.static_tail import with_sheet_shares
        if coverage is None:
            coverage = getattr(result, 'settling_coverage', None)
        probe_detail = with_sheet_shares(probe_detail, result, dt, field_bins, coverage,
                                         None if drive_ratios is None else drive_ratios(field_bins))
        probe_db = probe_detail['db']
    probe_detail = {k: v for k, v in probe_detail.items() if k not in ('moving_per_bin', 'probe_transforms')}
    if field_bins is not bins:
        probe_detail = aligned_detail(probe_detail, np.isin(bins, field_bins))
    probe_detail = {**probe_detail, 'reads': field_reads}
    if probe_info or (probe_info is None and probe_detail.get("status") != "absent"):
        db = probe_db
        rows.append(probe_detail)
    elif field_reads:
        rows.append({**probe_detail, 'status': 'absent', 'db': None,
                     'worst_freq_hz': None,
                     'share_per_bin': np.zeros(bins.size),
                     'error_per_bin': np.zeros(bins.size),
                     'reason': 'far-field or DFT-plane frequencies are read but no '
                               'probe records the fields they come from'})
    if not rows:
        return probe_db, {**probe_detail, 'groups': [probe_detail],
                          **record_selection_detail(result)}
    detail = {**_combine_rows(rows, bins), 'freqs_hz': bins}
    if len(rows) > 1:
        db = detail['db']
    by_reads: dict[tuple, list] = {}
    for row in rows:
        by_reads.setdefault(tuple(row.get('reads', ())), []).append(row)
    groups = [{**{k: v for k, v in _combine_rows(members, bins).items() if k != 'groups'},
               'reads': reads}
              for reads, members in by_reads.items()]
    return db, {**detail, 'groups': groups, **record_selection_detail(result)}


def _combine_rows(rows, bins):
    """One witness from rows: status by combine_witness_details, per-bin
    shares and errors by maximum, worst bin by the largest share."""
    import numpy as np
    from rfx.sparams._tail_witness import combine_witness_details

    detail = combine_witness_details(*rows) if len(rows) > 1 else rows[0]
    if len(rows) == 1:
        return detail

    def maximum(members, key):
        valid = np.array([row.get('eligible_per_bin', np.ones(len(row[key]), bool))
                          for row in members])
        active = valid.any(axis=0)
        values = np.where(valid, [row[key] for row in members], -np.inf)
        return np.where(active, values.max(axis=0), 0.), active, values.argmax(axis=0)

    def worst(values, active):
        if not active.any() or detail.get('modal_growth_only'):
            return None
        if np.any(values) or detail['status'] in {'pass', 'fail'}:
            return float(bins[np.argmax(np.where(active, values, -np.inf))])
        return float('nan')

    if bins.size:
        shares, active, winning = maximum(rows, 'share_per_bin')
        errors = maximum(rows, 'error_per_bin')[0]
        drives = np.array([row['drive_share_per_bin']
                           if len(row.get('drive_share_per_bin', ())) else np.zeros(bins.size)
                           for row in rows])
        drive_shares = np.where(active, drives[winning, np.arange(bins.size)], 0.)
        detail = {**detail, 'share_per_bin': shares, 'error_per_bin': errors,
                  'drive_share_per_bin': (drive_shares if any(
                      len(row.get('drive_share_per_bin', ())) for row in rows) else ()),
                  'worst_freq_hz': worst(shares, active)}
        if any('eligible_per_bin' in row for row in rows):
            detail['eligible_per_bin'] = active
    quantity_rows = [row for row in rows if len(row.get('record_end_error_per_bin', ()))]
    if quantity_rows:
        quantity, valid, _ = maximum(quantity_rows, 'record_end_error_per_bin')
        detail = {**detail, 'record_end_error_per_bin': quantity,
                  'kappa_per_bin': maximum(quantity_rows, 'kappa_per_bin')[0],
                  'record_end_floor_per_bin': maximum(quantity_rows, 'record_end_floor_per_bin')[0],
                  'status_per_entry': {key: value for row in quantity_rows
                                       for key, value in row['status_per_entry'].items()},
                  'record_end_error_per_entry': {key: value for row in quantity_rows
                                                for key, value in row['record_end_error_per_entry'].items()},
                  'record_end_error_second_per_entry': {key: value for row in quantity_rows
                                                for key, value in (row.get('record_end_error_second_per_entry') or {}).items()}}
        if bins.size and detail['status'] in {'pass', 'fail'}:
            detail['worst_freq_hz'] = worst(quantity, valid)
    return detail


def field_outputs_read(result):
    """Field outputs judged by the probe record, in reporting order."""
    return tuple(name for name, present in (
        ("NTFF far fields", getattr(result, 'ntff_box', None) is not None),
        ("field-DFT planes", bool(getattr(result, 'dft_planes', None))),
        ("flux monitors", bool(getattr(result, 'flux_monitors', None))),
        ("current-moment far fields", getattr(result, 'current_moment_monitor', None) is not None),
    ) if present)


def _reads_unrecorded_fields(result):
    """True when NTFF, DFT-plane, flux or current-moment outputs are read."""
    return bool(field_outputs_read(result))
