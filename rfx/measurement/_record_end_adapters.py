"""Supporting record-end operands; physical judgement stays in record_end."""
from __future__ import annotations
import numpy as np
from types import MappingProxyType, SimpleNamespace

def _stage_for_result(result, sim=None, n_record=None):
    """Read the execution snapshot, without rebuilding a declared drive."""
    geometry = getattr(result, 'realized_geometry', None)
    stage = getattr(geometry, '_record_end_inputs', None)
    if stage is None:
        stage = getattr(result, '_record_end_inputs', None)
    if stage is None:
        raise ValueError('cannot judge: realized applied drive tables unavailable')
    return drive_end_stage(stage, n_record=n_record)


def _result_record_length(result, n_record=None):
    series = getattr(result, 'time_series', None)
    lengths = [getattr(series, 'shape', (0,))[0]]
    lengths.extend(r.samples.shape[0] for r in getattr(result, 'sparam_time_records', None) or ())
    for cfg in (getattr(result, 'waveguide_ports', None) or {}).values():
        samples = getattr(cfg, 'v_ref_t', None)
        if samples is not None:
            lengths.append(len(samples))
    for diagnostic in getattr(result, 'diagnostics', ()):
        if diagnostic.code == 'until_decay.stop':
            lengths.append(int(diagnostic.values['stop_step']))
    stage = getattr(getattr(result, 'realized_geometry', None), '_record_end_inputs', None)
    stage = stage or getattr(result, '_record_end_inputs', None)
    length = max(lengths) or n_record or getattr(stage, 'n_record', None)
    if length is None:
        raise ValueError('cannot judge: execution record length unavailable')
    return length


def result_drive_region(result, sim=None):
    return _stage_for_result(result, sim).drive_region


def result_probe_info(sim, result):
    """Classify declared probe cells against every applied drive footprint."""
    from rfx.probes.settling import probe_record_info, source_dominated_columns
    region = result_drive_region(result, sim)
    grid = getattr(result, 'grid', None)
    probes = getattr(sim, '_probes', ())
    dominated = source_dominated_columns(grid, probes, region)
    return probe_record_info(getattr(result, 'time_series', None), probes,
                             getattr(sim, '_internal_probe_indices', ()) or (), dominated, grid)


def result_source_end(sim, result, records=None):
    """Timing for all readers comes from the retained applied-drive stage."""
    stage = _stage_for_result(result, sim, _result_record_length(result))
    if _record_end_traced(stage.grid):
        return None
    info = result_probe_info(sim, result)
    rows = _record_plan_rows(result, stage, info)
    points = [p for row in rows.values() for p in row.get('points', ())]
    if records is not None:
        extra = _record_points(tuple(records), stage.grid)
        if extra is TRACED or extra is None:
            return None
        points.extend(extra)
    return _record_end_at_points(stage, points)


def _record_plan_rows(result, stage, probe_info, port_records=None):
    """Physical record nodes come from the same plan that sampled the fields."""
    from rfx.sparams._record_selection import s_read_records
    rows = {}
    owners = {owner.id: owner for owner in getattr(stage.plan, 'owners', ())}
    for record in s_read_records(result) if port_records is None else port_records:
        owner = owners.get(record.id)
        for k, channel in enumerate(record.channels):
            nodes = next((c.nodes for c in owner.channels if c.name == channel), ()) if owner else ()
            points = tuple(tuple(_cell_center(stage.grid, a, getattr(node, b)) for a, b in zip('xyz', 'ijk'))
                           for node in nodes)
            if not points and record.identity is not None:
                points = (tuple(_cell_center(stage.grid, a, i) for a, i in zip('xyz', record.identity[1:])),)
            name = f'{record.id}[{channel}]'
            rows[name] = dict(samples=record.samples[:, k], points=points,
                              source_dominated=any((node.i, node.j, node.k) in stage.drive_region for node in nodes))
    series = getattr(result, 'time_series', None)
    if series is not None:
        components = ('ex', 'ey', 'ez', 'hx', 'hy', 'hz')
        for item in probe_info or ():
            col, code, flag = map(int, item[:3])
            cell = tuple(map(int, item[3:6])) if len(item) >= 6 else ()
            label = components[code] if 0 <= code < len(components) else '?'
            name = f'probe{col}({label})'
            points = (tuple(_cell_center(stage.grid, a, i) for a, i in zip('xyz', cell)),) if cell else ()
            rows[name] = dict(samples=series[:, col] if len(series.shape) > 1 else series,
                              points=points, source_dominated=bool(flag or cell in stage.drive_region))
    configs = tuple((getattr(result, 'waveguide_ports', None) or {}).values())
    from rfx.measurement.modal import recorded
    for k, cfg in enumerate(configs):
        for name in ('v_ref_t', 'i_ref_t', 'v_probe_t', 'i_probe_t'):
            coordinate = cfg.reference_x_m if 'ref' in name else cfg.probe_x_m
            point = np.zeros(3)
            index = cfg.ref_x if 'ref' in name else cfg.probe_x
            coordinate = _cell_center(stage.grid, cfg.normal_axis, index)
            point['xyz'.index(cfg.normal_axis)] = float(coordinate)
            cells = next((d.region.points() for d in stage.drives if d.kind == 'waveguide'), np.empty((0, 3)))
            if len(cells):
                point = cells[0].copy()
                point['xyz'.index(cfg.normal_axis)] = float(coordinate)
            rows[f'port{k}/{name}'] = dict(samples=recorded(cfg, name), points=(point,))
    return rows


def _quantity_plan(result, stage, rows, witness, bins=None, delivered=None, drive_index=0):
    """Temporary C09 adapter reads each returned entry's own NaN decision."""
    from rfx.sparams._tail_witness import result_read_bins
    from rfx.sparams._record_selection import s_read_records
    from rfx.measurement.record_readers import result_port_s_reader, waveguide_s_reader
    quantities = {}
    read_bins = np.asarray(result_read_bins(result) if bins is None else bins, dtype=float)
    bound = getattr(result, 'settling_echo_bound', None)
    freq_max = getattr(stage, 'freq_max', None) or getattr(result, 'settling_freq_max', None) or (max(read_bins) if len(read_bins) else 0.)
    def add(key, freqs, names, mask=None, reader=None, reason=None, detail=None):
        quantities[key] = dict(freqs=freqs, records=tuple(names),
            delivered=np.ones(len(freqs), bool) if mask is None else mask,
            reader=reader, reason=reason, witness=detail, freq_max=freq_max,
            echo_bound=bound, known_drives=_known_drives(stage, result), source_end=_record_end_at_points(stage, [p for name in names for p in rows[name]['points']]))
    records = s_read_records(result)
    s = getattr(result, 's_params', None)
    if s is not None and not (witness or {}).get('record_end_runs'):
        freqs = np.asarray(result.freqs, dtype=float)
        names = [f'{record.id}[{channel}]' for record in records for channel in record.channels]
        if records and records[0].kind != 'coax':
            reader = result_port_s_reader(result, records)
        else:
            reader = dict(entries={name: ({name: 1.},) for name in names},
                          sampling={name: ('E', 1.) for name in names})
        for i in range(s.shape[0]):
            for j in range(s.shape[1]):
                selected = reader
                entries = list(reader.get('entries', {}).items())
                if len(entries) == s.shape[0]:
                    selected = {**reader, 'entries': dict(entries[i:i+1])}
                add(f'S[{i},{j}]', freqs, names, ~np.isnan(np.asarray(s[i, j])), selected, detail=witness)
                quantities[f'S[{i},{j}]']['known_drives'] = _known_drives(stage, result)
    configs = tuple((getattr(result, 'waveguide_ports', None) or {}).values())
    spectra = getattr(result, 'waveguide_sparams', None) or {}
    driven = [i for i, cfg in enumerate(configs) if cfg.src_amp]
    if configs and spectra:
        reader = waveguide_s_reader(configs, driven[0]) if len(driven) == 1 else None
        names = [name for name in rows if name.startswith('port')]
        known = _known_drives(stage, result)
        for i, spectrum in enumerate(spectra.values()):
            values = spectrum.s_driven if spectrum.s_driven is not None else spectrum.s11
            selected = reader
            if reader is not None:
                selected = {**reader, 'entries': {f'S{i+1}{driven[0]+1}': reader['entries'][f'S{i+1}{driven[0]+1}']}}
            key = f'S[{i},{driven[0] if driven else i}]'
            add(key, np.asarray(spectrum.freqs), names, ~np.isnan(np.asarray(values)), selected, detail=witness)
            quantities[key]['known_drives'] = known
    probe_names = [name for name in rows if name.startswith('probe')]
    independent = [name for name in probe_names if not rows[name].get('source_dominated')]
    selected_probes = independent or probe_names
    groups = {name: ('E' if name.endswith(('ex)', 'ey)', 'ez)')) else 'H', tuple(rows[name]['points'])) for name in probe_names}
    scales = {name: name.split('(')[-1].rstrip(')') for name in probe_names}
    for name in selected_probes:
        add('probe:' + name, read_bins, selected_probes)
        quantities['probe:' + name].update(rounding_groups=groups, scale_groups=scales)
    for key, label, output in (
            ('ntff', 'NTFF far fields', getattr(result, 'ntff_box', None)),
            ('current_moment', 'current-moment far fields', getattr(result, 'current_moment_monitor', None))):
        if output is not None:
            freqs = np.asarray(getattr(output, 'freqs', read_bins), dtype=float)
            add(key, freqs, independent,
                reason=None if independent else f'cannot judge: no time-domain record of {label} outside the drive region')
    for field_name, prefix, label in (('flux_monitors', 'flux:', 'flux'), ('dft_planes', 'dft:', 'DFT plane')):
        for name, output in (getattr(result, field_name, None) or {}).items():
            freqs = np.asarray(getattr(output, 'freqs', read_bins), dtype=float)
            add(prefix + name, freqs, independent,
                reason=None if independent else f'cannot judge: no time-domain record of {label} outside the drive region')
    if delivered is not None:
        quantities = {key: value for key, value in quantities.items() if not key.startswith(('S[', 'dft:', 'probe:'))}
        mask = np.asarray(delivered, dtype=bool)
        if mask.ndim == 1:
            mask = mask[None]
        for i, entry in enumerate(mask):
            names = tuple(name for name, row in (witness or {}).get('_record_end_records', {}).items() if not row.get('arrival_only'))
            add(f'S[{i},{drive_index}]', read_bins, names, entry, detail=witness)
            quantities[f'S[{i},{drive_index}]'].update(
                scale_groups=(witness or {}).get('_record_end_scale_groups'),
                channel_labels=(witness or {}).get('_record_end_channel_labels'),
                known_drives=_known_drives(stage, result),
                arrival_records=tuple((witness or {}).get('_record_end_records', {})))
    for key, quantity in quantities.items():
        if not key.startswith('S['):
            quantity.update(rounding_groups=groups, scale_groups=scales)
    return quantities


def judgement_for_result(result, *, sim=None, witness=None, n_record=None, bins=None, delivered=None, drive_index=0, probe_info=None):
    """Build once per host result; driver reads supply their final returned mask."""
    from rfx.sparams._tail_witness import _IDENTIFICATION
    from rfx.core.jax_utils import is_tracer
    if (_record_end_traced(getattr(result, 'grid', None))
            or _record_end_traced(getattr(result, 'state', None))
            or _record_end_traced(getattr(result, 'dft_planes', None))
            or _record_end_traced(getattr(result, 'ntff_box', None))
            or is_tracer(getattr(result, 'time_series', None)) or is_tracer(delivered)
            or is_tracer(getattr(result, 's_params', None))
            or any(is_tracer(r.samples) for r in getattr(result, 'sparam_time_records', None) or ())
            or any(is_tracer(cfg.src_amp) or is_tracer(cfg.v_ref_t)
                   for cfg in (getattr(result, 'waveguide_ports', None) or {}).values())):
        return None
    cached = ((witness or {}).get('record_end') or getattr(result, 'record_end', None)
              or getattr(result, '_record_end_judgement', None))
    if cached is not None and delivered is None:
        return cached
    n = _result_record_length(result, n_record)
    stage = _stage_for_result(result, sim, n)
    if probe_info is None:
        probe_info = (result_probe_info(sim, result) if sim is not None else
                      getattr(result, 'settling_probe_info', None))
    rows = _record_plan_rows(result, stage, probe_info)
    driver_rows = (witness or {}).get('_record_end_records', {})
    if driver_rows:
        owners = {owner.id: owner for owner in getattr(stage.plan, 'owners', ())}
        for name, row in driver_rows.items():
            if row.get('port_channel'):
                owner_id, channel_name = name.rsplit('/', 1)
                owner = owners.get(owner_id)
                nodes = next((c.nodes for c in owner.channels if c.name == channel_name), ()) if owner else ()
                row = {**row, 'points': tuple(tuple(_cell_center(stage.grid, a, getattr(node, b)) for a, b in zip('xyz', 'ijk')) for node in nodes)}
            rows[name] = row
    quantities = _quantity_plan(result, stage, rows, witness, bins, delivered, drive_index)
    judgement = judge_record_end(stage, quantities, rows, identification=_IDENTIFICATION, n_record=n)
    if (witness or {}).get('record_end_runs'):
        judgement = _merge_record_end_runs(judgement, witness['record_end_runs'])
    if delivered is None and hasattr(result, '__dict__'):
        result._record_end_judgement = judgement
    return judgement


def apply_record_end_witness(witness, judgement):
    """Keep legacy diagnostics while making every headline read delivered bins."""
    detail = dict(witness or {})
    if judgement is None:
        return detail
    tails = [tail for row in judgement.diagnostics.values() for tail in row.get('bins', ())]
    if tails:
        detail = {**tails[0], **detail}
    per_record = {name: value for row in judgement.diagnostics.values()
                  for name, value in row.get('per_record_db', {}).items()}
    finite = {name: value for name, value in per_record.items() if np.isfinite(value)}
    detail.update(per_record_db=per_record, n_witnessed=len(finite),
                  worst_record=max(finite, key=finite.get) if finite else None,
                  skipped_records=detail.get('skipped_records', []))
    coordinates = np.unique([f for verdict in judgement.verdict.values() for f in verdict.freqs])
    shares = np.zeros(len(coordinates))
    errors = np.zeros(len(coordinates))
    seen = np.zeros(len(coordinates), bool)
    reasons = []
    for key, verdict in judgement.verdict.items():
        idx = np.searchsorted(coordinates, verdict.freqs)
        mask = np.asarray(verdict.delivered)
        values = np.asarray(judgement.error_per_bin[key])
        finite = mask & np.isfinite(values)
        np.maximum.at(shares, idx[finite], values[finite])
        seen[idx[mask]] = True
        drive = np.asarray(judgement.drive_share_per_bin[key])
        np.maximum.at(errors, idx[mask], drive[mask])
        reasons.extend(r for r, keep in zip(verdict.reasons, mask) if keep and r.startswith('cannot judge'))
    shares[~seen] = 0.
    worst = int(np.argmax(np.where(seen, shares, -np.inf))) if seen.any() else None
    db = (float(20*np.log10(max(shares[worst], np.finfo(float).tiny)))
          if worst is not None and judgement.status in ('pass', 'fail') else
          float('nan') if per_record or isinstance(detail.get('db'), (float, np.floating)) else None)
    probe_names = [name for key, row in judgement.diagnostics.items() if key.startswith('probe:') for name in row.get('per_record_db', {})]
    dominated = bool(probe_names) and all(name in judgement.source_dominated for name in probe_names)
    from rfx.probes.settling import SOURCE_DOMINATED_QUALIFIER
    detail.update(source_dominated=dominated, qualifier=SOURCE_DOMINATED_QUALIFIER if dominated else '',
                  status=judgement.status, record_end=judgement,
                  source_end_index=judgement.drive_end, share_per_bin=shares,
                  record_end_error_per_bin=shares, drive_share_per_bin=errors,
                  error_per_bin=np.zeros(len(coordinates)),
                  worst_freq_hz=float(coordinates[worst]) if worst is not None else None,
                  db=db, reason='; '.join(dict.fromkeys(reasons)),
                  source_dominated_records=list(judgement.source_dominated))
    return detail


def finish_record_end(result, *, sim=None, witness=None, n_record=None, warn=True):
    """Publish the run judgement and one warning for each requested reader."""
    judgement = judgement_for_result(result, sim=sim, witness=witness, n_record=n_record)
    if judgement is None:
        return result
    detail = apply_record_end_witness(witness, judgement)
    updates = {}
    if 'record_end' in result._fields:
        updates.update(record_end=judgement, settling_db=detail['db'], settling_witness=detail)
    result = result._replace(**updates) if updates else result
    if hasattr(result, '__dict__'):
        result._record_end_judgement = judgement
    if not warn or getattr(sim, '_record_end_warning_scope', None) == 'driver':
        return result
    import warnings
    from rfx.errors import AccuracyWarning
    from rfx._warning_origin import user_stacklevel
    s_keys = [key for key in judgement.verdict if key.startswith('S[')]
    if s_keys:
        selected = _quantity_judgement(judgement, s_keys)
        s_detail = apply_record_end_witness({}, selected)
        worst = s_detail.get('worst_freq_hz')
        suffix = f' worst bin {worst:.12g} Hz.' if worst is not None else ''
        warn_record_end(selected, 'S-parameters', suffix=suffix)
    labels = {'ntff': 'NTFF far fields', 'current_moment': 'current-moment far fields'}
    for key in judgement.verdict:
        if key.startswith('probe:') or key.startswith('S['):
            continue
        label = labels.get(key, 'flux monitors' if key.startswith('flux:') else 'field-DFT planes')
        suffix = (' A far-field verdict needs time-domain records on the NTFF box; '
                  'a probe judges its own record only.') if key == 'ntff' else ''
        warn_record_end(_quantity_judgement(judgement, (key,)), label, suffix=suffix)
    for diagnostic in getattr(result, 'diagnostics', ()):
        if diagnostic.code == 'until_decay.stop' and diagnostic.values.get('criterion') == 'cap':
            n = diagnostic.values['stop_step']
            status = judgement.status
            if status == 'cannot judge':
                status = 'cannot judge: record-end judgement unavailable'
            warnings.warn(f'rfx record end [until_decay cap n={n}]: {status}', AccuracyWarning,
                          stacklevel=user_stacklevel())
    return result


def _quantity_judgement(judgement, keys):
    from dataclasses import replace
    verdict = {key: judgement.verdict[key] for key in keys}
    status = _record_status(reason for value in verdict.values()
                            for reason, keep in zip(value.reasons, value.delivered) if keep)
    return replace(judgement, verdict=MappingProxyType(verdict), status=status)


def warn_record_end_runs(judgements, reader):
    """One driver warning, with measured failure preceding missing judgement."""
    judgements = [j for j in judgements if j is not None]
    if not judgements:
        return
    worst = next((j for j in judgements if j.status == 'fail'), None)
    worst = worst or next((j for j in judgements if j.status == 'cannot judge'), judgements[0])
    warn_record_end(worst, reader)


def judge_rcs_record(result, grid, tfsf, ntff_box, freqs, n_steps, *, stage=None):
    """RCS has no NTFF face time records until sampled-node records land."""
    from rfx.sparams._tail_witness import _IDENTIFICATION
    stage = stage or applied_table_adapter(SimpleNamespace(grid=grid), n_record=n_steps, tfsf=tfsf)
    return judge_record_end(stage, {'rcs': dict(freqs=freqs, records=(),
        reason='cannot judge: no time-domain record of RCS outside the drive region')}, {},
        identification=_IDENTIFICATION, n_record=n_steps)


def _known_drives(stage, result=None):
    """Read all known applied remainders, including the uncut modal companion."""
    tables = [row.samples for row in stage.drives if row.samples is not None and row.peak != 0]
    configs = tuple((getattr(result, 'waveguide_ports', None) or {}).values()) if result is not None else ()
    if configs:
        from rfx.model.waveguide_modes import incident_tables_uncut
        try:
            tables.extend(table for cfg in configs for table in incident_tables_uncut(cfg))
        except ValueError as exc:
            return exc
    unique = {}
    for table in tables:
        array = np.asarray(table)
        unique.setdefault((array.dtype.str, array.shape, array.tobytes()), array)
    return tuple(unique.values()) or None


def build_record_end_witness(result, *, bins, dt, freq_max, probe_info,
                              source_end, port_source_end, prior_rows=(), warn=True,
                              drive_region=None):
    """The legacy witness fields are views of the single host judgement."""
    from rfx.sparams._record_selection import record_selection_detail
    prior = dict(prior_rows[0]) if prior_rows else {}
    judgement = judgement_for_result(result, witness=prior, bins=bins, probe_info=probe_info)
    detail = apply_record_end_witness(prior, judgement)
    if judgement is None:
        return None, detail
    probe_rows = [row for key, row in judgement.diagnostics.items() if key.startswith('probe:')]
    per_record = {name: value for row in probe_rows for name, value in row.get('per_record_db', {}).items()}
    detail.update(per_record_db=per_record, **record_selection_detail(result))
    return detail.get('db'), detail


def driver_record_inputs(detail, channels, grid, variant, probe_entries,
                           voltage_names, current_names, metas, trace_planes,
                           scale_groups, channel_labels):
    """Preserve the exact scored driver channels and their realized planes.

    Modal V columns read their voltage ladders; I reads the closed Ampere loop
    on every plane in its interpolation stencil. Arrival rows for those planes
    remain separate even when the scalar channel combines several planes.
    """
    from rfx.probes.settling import _cell_of
    planes = {entry.name: entry for entry in variant._dft_planes}
    rows, groups, labels = {}, {}, {}
    def at_cells(cells):
        return tuple(tuple(_cell_center(grid, a, i) for a, i in zip('xyz', cell)) for cell in cells)
    def plane_nodes(name, meta, current=False, p=0):
        entry = planes[name]
        position = [0., 0., 0.]
        axis = 'xyz'.index(entry.axis)
        position[axis] = float(entry.coordinate)
        index = _cell_of(grid, position)[axis]
        wa = 'xyz'.index(meta['width_axis'])
        na = 'xyz'.index(meta['normal_axis'])
        if current:
            klo, khi = trace_planes[p]
            if entry.component == 'h' + meta['width_axis']:
                transverse = [(w, k) for w in range(meta['j_lo'], meta['j_hi'] + 1) for k in (klo - 1, khi)]
            else:
                transverse = [(w, k) for w in (meta['j_lo'] - 1, meta['j_hi']) for k in range(klo, khi + 1)]
        else:
            transverse = [(meta['j_centre'], k) for k in range(meta['k_lo'], trace_planes[p][0])]
        cells = []
        for w, k in transverse:
            cell = [0, 0, 0]
            cell[axis], cell[wa], cell[na] = index, w, k
            cells.append(tuple(cell))
        return at_cells(cells)
    for name, samples in channels:
        if name.startswith('msl') and name.endswith('/V_I'):
            p = int(name[3:].split('/')[0])
            values = np.asarray(samples)
            keys = (scale_groups or {}).get(name, [None] * values.shape[1])
            column_names = (channel_labels or {})[name]
            for col, label in enumerate(column_names):
                key = f'{name}[{label}]'
                if col < len(voltage_names[p]):
                    points = plane_nodes(voltage_names[p][col], metas[p], p=p)
                else:
                    points = []
                    for pair in current_names[p]:
                        for plane in pair:
                            plane_points = plane_nodes(plane, metas[p], current=True, p=p)
                            rows[f'{key}@{plane}'] = dict(samples=samples[:, col], points=plane_points, arrival_only=True)
                            points.extend(plane_points)
                rows[key] = dict(samples=samples[:, col], points=tuple(points))
                groups[key] = keys[col]
        elif name.startswith('probe') and name[5:].isdigit():
            entry = probe_entries[int(name[5:])]
            cell = _cell_of(grid, entry.position, entry.component)
            rows[name] = dict(samples=samples, points=at_cells((cell,)) if cell is not None else ())
            groups[name] = (scale_groups or {}).get(name)
        else:
            rows[name] = dict(samples=samples, points=(), port_channel=True)
            groups[name] = (scale_groups or {}).get(name)
    return {**detail, '_record_end_records': rows,
            '_record_end_scale_groups': groups, '_record_end_channel_labels': labels}


def port_driver_witness(raw, grid, sim, receivers, n_steps, freqs, reader):
    """Defer a driven scan's judgement until its returned S mask is available."""
    return None, {'_record_end_request': (raw, grid, sim, tuple(receivers), n_steps, freqs, reader)}


def finish_port_driver_witness(s, freqs, runs):
    """Judge each driven record against the exact entries returned to its user."""
    from rfx.sparams._tail_witness import _IDENTIFICATION
    from rfx.sparams._record_selection import SReadPorts
    judgements = []
    details = []
    for drive, (_, request) in enumerate(runs):
        raw, grid, sim, receivers, n_steps, read_bins, reader = request['_record_end_request']
        records = tuple(raw.get('sparam_time_records', ()))
        result = SimpleNamespace(**{**raw, 'grid': grid,
            'sparam_read_ids': SReadPorts(tuple(r.id for r in records)),
            'wire_port_sparams': raw.get('wire'), 'lumped_port_sparams': raw.get('lumped')})
        stage = _stage_for_result(result, sim, n_steps)
        rows = _record_plan_rows(result, stage, (), port_records=records)
        names = tuple(rows)
        quantities = {}
        entries = list((reader or {}).get('entries', {}).items())
        for receive in range(s.shape[0]):
            selected = reader
            if len(entries) == s.shape[0]:
                selected = {**reader, 'entries': dict(entries[receive:receive + 1])}
            quantities[f'S[{receive},{drive}]'] = dict(
                freqs=freqs, delivered=~np.isnan(np.asarray(s[receive, drive])), records=names,
                reader=selected, source_end=_record_end_at_points(stage, [p for row in rows.values() for p in row['points']]),
                freq_max=sim._freq_max, echo_bound=raw.get('settling_echo_bound'),
                known_drives=_known_drives(stage, result))
        judgement = judge_record_end(stage, quantities, rows, identification=_IDENTIFICATION, n_record=n_steps)
        judgements.append(judgement)
        details.append(apply_record_end_witness({}, judgement))
    if not judgements:
        return dict(status='cannot judge', db=None, reason='cannot judge: no delivered bin',
                    share_per_bin=np.zeros(len(freqs)), error_per_bin=np.zeros(len(freqs)), record_end_runs=())
    combined = _merge_record_end_runs(judgements[0], judgements[1:])
    detail = apply_record_end_witness({}, combined)
    detail.pop('record_end', None)
    detail.update(per_drive=details, record_end_runs=tuple(judgements), error_per_bin=np.zeros(len(freqs)))
    return detail


def _merge_record_end_runs(primary, others):
    """User results assembled from isolated drive records retain those verdicts."""
    from dataclasses import replace
    verdict = dict(primary.verdict)
    arrivals = dict(primary.arrival)
    errors, shares, diagnostics = dict(primary.error_per_bin), dict(primary.drive_share_per_bin), dict(primary.diagnostics)
    ends = [primary.drive_end]
    drives = list(primary.drives)
    drive_reason = primary.drive_end_reason
    for k, other in enumerate(others):
        shared = set(verdict) & set(other.verdict)
        for key, value in other.verdict.items():
            verdict[key] = _combine_bin_verdicts(verdict[key], value) if key in shared else value
        arrivals.update((f'drive{k}/{name}', row) for name, row in other.arrival.items())
        for key, value in other.error_per_bin.items():
            errors[key] = _readonly(np.fmax(errors[key], value)) if key in shared else value
        for key, value in other.drive_share_per_bin.items():
            shares[key] = _readonly(np.fmax(shares[key], value)) if key in shared else value
        for key, value in other.diagnostics.items():
            if key in shared:
                old = diagnostics[key]
                diagnostics[key] = {**old, 'per_record_db': {
                    **old.get('per_record_db', {}),
                    **{f'drive{k}/{name}': db for name, db in value.get('per_record_db', {}).items()}}}
            else:
                diagnostics[key] = value
        ends.append(other.drive_end)
        if other.drive_end is None and not drive_reason:
            drive_reason = other.drive_end_reason
        drives.extend(replace(row, name=f'drive{k}/{row.name}') for row in other.drives)
    reasons = [reason for value in verdict.values() for reason, keep in zip(value.reasons, value.delivered) if keep]
    return replace(primary, verdict=MappingProxyType(verdict), arrival=MappingProxyType(arrivals),
                   bins=MappingProxyType({key: (value.freqs, value.delivered) for key, value in verdict.items()}),
                   error_per_bin=MappingProxyType(errors), drive_share_per_bin=MappingProxyType(shares),
                   diagnostics=MappingProxyType(diagnostics), status=_record_status(reasons),
                   drive_end=max(ends) if all(end is not None for end in ends) else None,
                   drive_end_reason=drive_reason, drives=tuple(drives))


def record_end_accumulator_coverage(result, *, n_steps=None, tfsf=None):
    """Accumulator coverage reads the same applied-drive snapshot as judgement."""
    from rfx.measurement.coverage import AccumulatorCoverage, accumulator_records
    from rfx.core.jax_utils import is_tracer
    records = accumulator_records(result)
    if not records:
        return AccumulatorCoverage()
    n = _result_record_length(result, n_steps)
    stage = (applied_table_adapter(SimpleNamespace(grid=result.grid), n_record=n, tfsf=tfsf)
             if tfsf is not None else _stage_for_result(result, n_record=n))
    entries = []
    for name, points in records:
        if any(is_tracer(value) for point in points for value in point):
            end, reason = None, TRACED
        else:
            end = _record_end_at_points(stage, points)
            reason = stage.drive_end_reason
        verdict = (reason or 'cannot judge: source end unavailable') if end is None else (
            'covered' if 0 <= end < n else
            f"cannot judge: the record ends at step {n}, before the drive has passed {name} (step {end}: the drive's end plus a light-speed transit)")
        entries.append((name, end, n, verdict))
    return AccumulatorCoverage(tuple(entries))


def run_with_record_end_stage(stepper, grid, materials, n_steps, **inputs):
    """Standalone measurement runs read the same stage without changing stepping."""
    stage = applied_table_adapter(SimpleNamespace(grid=grid), n_record=n_steps, **inputs)
    return stepper(grid, materials, n_steps, **inputs), stage


from rfx.measurement.record_end import (
    TRACED, _cell_center, _combine_bin_verdicts, _readonly, _record_end_at_points, _record_end_traced,
    _record_points, _record_status, applied_table_adapter, drive_end_stage,
    judge_record_end, warn_record_end,
)
