"""Settling uses a port record only when the returned S reads that port."""


from dataclasses import dataclass

import jax


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class SReadPorts:
    """Static ids of ports whose same-run accumulators formed returned S."""
    ids: tuple[str, ...] = ()

    def tree_flatten(self):
        return (), self.ids

    @classmethod
    def tree_unflatten(cls, ids, leaves):
        return cls(ids)


def read_ids(records, kind=None):
    return SReadPorts(tuple(r.id for r in records or ()
                           if kind is None or r.kind == kind))


def finish_forward(result):
    """Publish the ids selected by uniform forward's accumulator branch."""
    from rfx.measurement.port_s_contract import uniform_record_pairs
    pairs = uniform_record_pairs(result)
    kind = 'coax' if result.coax_port_metadata else 'wire' if pairs is result.wire_port_sparams else 'lumped'
    selected = read_ids(result.sparam_time_records, kind) if result.s_params is not None else SReadPorts()
    return result._replace(sparam_read_ids=selected)


def s_read_records(result):
    """Read only explicitly identified, same-run S records, in record order."""
    ids = getattr(result, 'sparam_read_ids', None)
    if getattr(result, 's_params', None) is None or ids is None:
        return ()
    records = tuple(r for r in getattr(result, 'sparam_time_records', None) or () if r.id in ids.ids)
    if hasattr(getattr(result, 'grid', None), 'dx_arr'):
        from dataclasses import replace
        records = tuple(replace(r, channels=r.channels[:-1], samples=r.samples[..., :-1])
                        if r.channels[-1:] == ('V_ref',) else r for r in records)
    return records


def record_selection_detail(result):
    records = tuple(getattr(result, 'sparam_time_records', None) or ())
    scored = [r.id for r in s_read_records(result)]
    return {'scored_port_record_ids': scored,
            'skipped_port_records': [{'id': r.id, 'reason': 'S not read'}
                                     for r in records if r.id not in scored]}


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
    from rfx.measurement.record_end import result_drive_region
    db, witness = build_settling_witness(
        result, bins=bins, dt=result.dt, freq_max=freq_max,
        probe_info=result.settling_probe_info,
        source_end=(result.settling_probe_source_end_index
                    if result.settling_probe_source_end_index is not None
                    else result.settling_source_end_index),
        port_source_end=result.settling_source_end_index, warn=False,
        drive_region=result_drive_region(result))
    from rfx.measurement.coverage import AccumulatorCoverage, with_coverage
    from rfx.measurement.record_end import with_echo_bound
    db, witness = with_coverage(db, witness, result.settling_coverage or AccumulatorCoverage())
    db, witness = with_echo_bound(db, witness, result.settling_echo_bound, result.dt)
    from rfx.measurement.record_end import judgement_for_result, apply_record_end_witness
    judgement = judgement_for_result(result, witness=witness)
    witness = apply_record_end_witness(witness, judgement)
    return witness.get('db', db), {key: value for key, value in witness.items()
                                 if key != 'groups'}


def build_settling_witness(result, *, bins, dt, freq_max, probe_info,
                           source_end, port_source_end, prior_rows=(), warn=True,
                           drive_region=None):
    """Read the central record-end builder through the shared entry adapter."""
    from rfx.measurement.record_end import build_record_end_witness
    return build_record_end_witness(
        result, bins=bins, dt=dt, freq_max=freq_max, probe_info=probe_info,
        source_end=source_end, port_source_end=port_source_end,
        prior_rows=prior_rows, warn=warn, drive_region=drive_region)


def _combine_rows(rows, bins):
    """One witness from rows: status by combine_witness_details, per-bin
    shares and errors by maximum, worst bin by the largest share."""
    import numpy as np
    from rfx.sparams._tail_witness import combine_witness_details

    detail = combine_witness_details(*rows) if len(rows) > 1 else rows[0]
    if len(rows) > 1 and bins.size:
        shares = np.maximum.reduce([row['share_per_bin'] for row in rows])
        errors = np.maximum.reduce([row['error_per_bin'] for row in rows])
        winning = np.argmax([row['share_per_bin'] for row in rows], axis=0)
        drive_shares = np.array([row['drive_share_per_bin']
                                 if len(row.get('drive_share_per_bin', ())) else np.zeros(bins.size)
                                 for row in rows])[winning, np.arange(bins.size)]
        detail = {**detail, 'share_per_bin': shares, 'error_per_bin': errors,
                  'drive_share_per_bin': (drive_shares if any(
                      len(row.get('drive_share_per_bin', ())) for row in rows) else ()),
                  'worst_freq_hz': (float(bins[np.argmax(shares)])
                                    if np.any(shares) or detail['status'] == 'pass'
                                    else float('nan'))}
    quantity_rows = [row for row in rows if len(row.get('record_end_error_per_bin', ()))]
    if quantity_rows:
        quantity = np.maximum.reduce([row['record_end_error_per_bin'] for row in quantity_rows])
        detail = {**detail, 'record_end_error_per_bin': quantity,
                  'kappa_per_bin': np.maximum.reduce([row['kappa_per_bin'] for row in quantity_rows]),
                  'record_end_floor_per_bin': np.maximum.reduce([
                      row['record_end_floor_per_bin'] for row in quantity_rows]),
                  'status_per_entry': {key: value for row in quantity_rows
                                       for key, value in row['status_per_entry'].items()},
                  'record_end_error_per_entry': {key: value for row in quantity_rows
                                                for key, value in row['record_end_error_per_entry'].items()},
                  'record_end_error_second_per_entry': {key: value for row in quantity_rows
                                                for key, value in (row.get('record_end_error_second_per_entry') or {}).items()}}
        if bins.size and detail['status'] in {'pass', 'fail'}:
            detail['worst_freq_hz'] = float(bins[np.argmax(quantity)])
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
