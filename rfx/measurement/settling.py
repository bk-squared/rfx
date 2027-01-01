"""Settling measurements from named port records."""

from __future__ import annotations
from collections.abc import Mapping
from rfx._warning_origin import user_stacklevel

from rfx.errors import AccuracyWarning
from rfx.measurement._drive_reach import shared_drive_samples
import math

import numpy as np


_SETTLING_RECORD_NAMES = ("v_probe_t", "v_ref_t", "i_probe_t", "i_ref_t")
S_MATRIX_RECORDS = ("v_ref_t", "i_ref_t")
_LONE_PROBE_NOTE = (
    " (no other component of its field (E or H) is recorded at its cell: a probe on a field null "
    "holds only rounding and cannot be judged alone; record the co-located "
    "components, e.g. add_vector_probe(), so the check can tell rounding "
    "from signal)")


def settling_db_from_named_records(named_records, *, dt=None, freqs=None,
                                   freq_max=None, source_end_index=None,
                                   record_noun="port records", return_detail=False,
                                   rounding_groups=None, _warn_stacklevel=2,
                                   known_drives=None, n_record=None,
                                   scale_groups=None, _channel_labels=None, reader=None,
                                   _modal_read=None, closing_bound=None,
                                   echo_bound: Mapping[str, float | str | None] | None = None):
    """Adapt the per-bin pole-tail value witness to legacy dB report fields.

    ``rounding_groups`` maps record names to co-located same-kind groups
    compared for rounding-only peaks.
    ``scale_groups`` maps names to same-quantity keys (or per-column keys).
    ``closing_bound`` is an echo bound the caller applies to the returned row itself.
    sensitivities are judged by a separate witness
    """
    from rfx.sparams._tail_witness import tail_share_witness

    named = tuple(named_records)
    per_record = {}
    result = tail_share_witness(named, dt, source_end_index, freqs, freq_max=freq_max,
                                rounding_groups=rounding_groups,
                                scale_groups=scale_groups, _channel_labels=_channel_labels,
                                known_drives=known_drives, n_record=n_record, _modal_read=_modal_read,
                                closing_bound=closing_bound if echo_bound is None else echo_bound,
                                _record_results=per_record if return_detail else None, reader=reader)
    from rfx.measurement.record_end import with_echo_bound
    db, detail = with_echo_bound(result.db, result._asdict(), echo_bound, dt)
    if _modal_read is not None:
        db, detail = _modal_read.apply(db, detail)
    if not return_detail:
        return db
    finite = {name: value for name, value in per_record.items() if np.isfinite(value)}
    return db, {**detail, "per_record_db": per_record,
                       "n_witnessed": len(finite),
                       "worst_record": max(finite, key=finite.get) if finite else None,
                       "skipped_records": list(result.skipped_records)}


def _port_plane_points(cfgs, positions):
    """Points on the recorded planes of all ports; the transit is read along the axis of the driven port.

    A plane across another axis spans its aperture along that one. The configs hold the aperture in cells, so its ends
    are placed from the port on that axis by the widest cell known there.
    """
    axes = {getattr(cfg, "normal_axis", "x"): cfg for cfg in cfgs}
    points = []
    for cfg in cfgs:
        normal = getattr(cfg, "normal_axis", "x")
        ends = np.zeros((2, 3))
        for axis, port in axes.items():
            if axis == normal:
                continue
            side = "uv"[("xyz".replace(normal, "")).index(axis)]
            cell = max(float(np.max(np.asarray(getattr(cfg, f"{side}_widths")))), float(port.normal_pitch or port.dx))
            for end, name in zip(ends, ("lo", "hi")):
                end["xyz".index(axis)] = (float(port.source_x_m)
                                          + (getattr(cfg, f"{side}_{name}") - port.x_index) * cell)
        for field in positions:
            for end in ends if len(axes) > 1 else ends[:1]:
                point = end.copy()
                point["xyz".index(normal)] = float(getattr(cfg, field))
                points.append(point)
    return points


def settling_db_from_port_records(final_cfgs, *, freqs=None, freq_max=None,
                                   return_detail: bool = False, reader=None,
                                   drive_index=None, reference_only=False, _result_axis=False, port_of=None,
                                   echo_bound: Mapping[str, float | str | None] | None = None,
                                   names=_SETTLING_RECORD_NAMES):
    """Judge reference planes and each driven port's own transmission probe.

    An S-matrix reads only :data:`S_MATRIX_RECORDS` of ``names``. The auxiliary plane is left out of
    its verdict: a stronger record there would hide the reference records as too weak to count.

    A matrix column reads only reference planes. Its normalization run
    contributes the modes of the driven physical port. Timing uses every plane.
    Sensitivities are judged by a separate witness.
    """
    from rfx.core.jax_utils import is_tracer
    from rfx.measurement.modal import recorded as _recorded
    from rfx.measurement.record_end import injection_end
    from rfx.model.waveguide_modes import incident_tables_uncut

    final_cfgs = tuple(final_cfgs)
    names = tuple(names)
    named = [
        (f"port{port_index}/{name}", _recorded(cfg, name))
        for port_index, cfg in enumerate(final_cfgs)
        for name in names
    ]
    n_record = len(named[0][1]) if named else 0
    positions = tuple(field for field, records in (
        ("reference_x_m", ("v_ref_t", "i_ref_t")),
        ("probe_x_m", ("v_probe_t", "i_probe_t")),
    ) if any(name in names for name in records))
    timing_fields = ("e_inc_table", "src_amp", "source_x_m", "dt", *positions)
    timing_available = all(
        hasattr(cfg, name) and not is_tracer(getattr(cfg, name))
        for cfg in final_cfgs for name in timing_fields)
    source_end = None
    if final_cfgs and timing_available:
        planes = _port_plane_points(final_cfgs, positions)
        source_end = injection_end(n_record, final_cfgs[0].dt, records=planes,
                                   waveguide_ports=final_cfgs)
    try:
        known_drives = [table for cfg in final_cfgs for table in incident_tables_uncut(cfg)
                        if len(table) > n_record]
    except ValueError as exc:
        known_drives = exc
    bins = freqs if freqs is not None else (
        getattr(final_cfgs[0], "freqs", None) if final_cfgs else None)
    if freq_max is None and bins is not None and not is_tracer(bins):
        freq_max = float(np.max(np.asarray(bins))) if np.size(bins) else None
    from rfx.measurement.settling_bins import (
        ModalRead, aligned_detail, select_reader, undriven_reference_rounding, waveguide_read_masks)
    from jax import ensure_compile_time_eval
    with ensure_compile_time_eval():
        selection = waveguide_read_masks(final_cfgs, bins, drive_index, reference_only, _result_axis, port_of)
    modal_read, rounding = None, ()
    if selection is not None:
        masks, own = selection
        selected = np.logical_or.reduce(list(masks.values()))
        channel_bins = {name: masks[name.split('/')[0]][selected] for name, _ in named}
        named = [(name, y) for name, y in named if channel_bins[name].any()
                 and (name.endswith('_ref_t') or name.split('/')[0] in own)]
        bins = np.asarray(bins).reshape(-1)[selected]
        if not _result_axis:
            bins = bins.astype(np.asarray(final_cfgs[0].freqs).dtype)
        if reference_only and reader is None and named:
            with ensure_compile_time_eval():
                rounding = undriven_reference_rounding(
                    named, final_cfgs, drive_index, channel_bins, bins, float(final_cfgs[0].dt))
            named = [(name, y) for name, y in named if name not in {row['name'] for row in rounding}]
        reader = select_reader(reader, selected, channel_bins)
        modal_read = ModalRead(channel_bins, {
            f"port{i}/{name}": float(cfg.f_cutoff)
            for i, cfg in enumerate(final_cfgs) for name in _SETTLING_RECORD_NAMES})
    result = settling_db_from_named_records(
        named, source_end_index=source_end,
        scale_groups={name: f"{name.split('/')[0]}/{name.split('/')[1][0]}"
                      for name, _ in named},
        dt=getattr(final_cfgs[0], "dt", None) if final_cfgs else None,
        freqs=bins, freq_max=freq_max, record_noun="port records",
        known_drives=known_drives if isinstance(known_drives, ValueError) else (known_drives or None),
        n_record=n_record, _modal_read=modal_read,
        return_detail=return_detail, _warn_stacklevel=3, reader=reader, echo_bound=echo_bound)
    if selection is None:
        return result
    if not return_detail:
        return result if selected.any() else None
    db, detail = result
    detail = aligned_detail(detail, selected)
    detail['skipped_records'] += rounding
    detail['eligible_per_port'] = masks
    detail['withheld_bins'] = {port: np.flatnonzero(~mask).tolist()
                               for port, mask in masks.items() if not mask.all()}
    if not selected.any():
        return None, {**detail, 'selection': 'withheld', 'status': 'absent', 'db': None,
                      'worst_freq_hz': None, 'reason': 'no waveguide S entry is delivered'}
    return db, detail


def _warn_growing_probes(sim, result, series) -> bool:
    """Warn when a probe record grows after the drive has ended; True when it was named."""
    from rfx.measurement.late_growth import growing_probe_poles
    from rfx.sparams._settling_warning import growing_pole_text

    dt = getattr(result, "dt", None)
    if dt is None:
        dt = getattr(getattr(result, "grid", None), "dt", None)
    if dt is None or series.ndim > 2:
        return False
    poles = growing_probe_poles(series, float(dt), lambda: drive_end_index(sim, result), sim._freq_max)
    if not poles:
        return False
    import warnings

    warnings.warn(
        "probe record: " + growing_pole_text(poles)
        + "A dielectric near an absorber can hold such a field: compare with a deeper absorber, or end the record "
        "before the growth matters. Two steady modes closer in frequency than the record can resolve can look the "
        "same. One check run with twice the record length tells them apart: growth is then named again, two steady "
        "modes are not.",
        AccuracyWarning, stacklevel=user_stacklevel())
    return True


def warn_postrun_energy_witness(
    sim,
    result,
    *,
    fixed_num_periods: bool,
    until_decay: float | None,
) -> None:
    """Warn about measured late energy or an exactly zero excitation.

    Tracer-safe: a no-op under a JAX transformation.
    """
    from rfx.core.jax_utils import is_tracer
    from rfx.sources.sources import GaussianPulse

    import warnings

    time_series = getattr(result, "time_series", None)
    if is_tracer(time_series):
        return
    series = None if time_series is None else np.asarray(time_series)
    _internal = getattr(sim, "_internal_probe_indices", None)
    if series is not None and series.ndim == 2 and _internal:
        _keep = [i for i in range(series.shape[1]) if i not in _internal]
        series = series[:, _keep] if _keep else None
    has_probe_series = series is not None and series.size > 0

    if has_probe_series:
        magnitude = np.abs(series)
        peak = float(np.max(magnitude))
        if peak == 0.0:
            warnings.warn(
                "no field energy was recorded — the source may not have "
                "coupled (position off-grid, wrong component, or zero "
                "amplitude)", AccuracyWarning,
                stacklevel=user_stacklevel(),
            )
            return

        if _warn_growing_probes(sim, result, series):
            return
        pulsed = any(
            isinstance(getattr(source, "waveform", None), GaussianPulse)
            for source in (*sim._ports, *sim._msl_ports)
        )
        open_boundary = sim._boundary_spec.absorber_type == "cpml"
        has_s = (getattr(result, 's_params', None) is not None
                 or bool(getattr(result, 'waveguide_sparams', None)))
        if (open_boundary and pulsed and fixed_num_periods and until_decay is None
                and sim._ntff is None and not sim._dft_planes and not has_s):
            tail_samples = max(1, math.ceil(magnitude.shape[0] * 0.05))
            tail = float(np.max(magnitude[-tail_samples:]))
            tail_db = -math.inf if tail == 0.0 else 20.0 * math.log10(tail / peak)
            from rfx.api._sparams import settling_verdict as _verdict
            if _verdict(tail_db) == "fail":
                warnings.warn(
                    f"run ended at {tail_db:.1f} dB of peak — ring-down "
                    "truncated; Harminv/DFT/NTFF quantities may carry "
                    "transient error; consider until_decay or more periods"
                    "", AccuracyWarning,
                    stacklevel=user_stacklevel(),
                )
        return

    state = getattr(result, "state", None)
    fields = [
        np.asarray(field)
        for name in ("ex", "ey", "ez", "hx", "hy", "hz")
        if (field := getattr(state, name, None)) is not None
    ]
    if fields and all(field.size > 0 and float(np.max(np.abs(field))) == 0.0
                      for field in fields):
        warnings.warn(
            "no field energy was recorded — the source may not have "
            "coupled (position off-grid, wrong component, or zero "
            "amplitude)", AccuracyWarning,
            stacklevel=user_stacklevel(),
        )



def drive_end_index(sim, result):
    """Record sample after the last drive; the record's length when a drive goes on, None when unknown."""
    from rfx.api._settling import settling_source_end
    end, _, rows = settling_source_end(sim, result, return_detail=True)
    if end is None and any(kind == "still_on" for _, kind, _ in rows):
        end = result.time_series.shape[0]
    return end


@shared_drive_samples()
def attach_run_settling_witness(sim, result, *, n_steps=None,
                                 num_periods=None, context="run"):
    """Attach the value witness and warn for requested spectral outputs."""
    from rfx.api._spec import ForwardResult

    from rfx.measurement.coverage import accumulator_coverage, warn_uncovered, warn_windowed_flux, with_coverage
    forward_result = isinstance(result, ForwardResult)
    if not forward_result and (not hasattr(result, "_replace") or not hasattr(result, "settling_witness")):
        return result
    result = warn_windowed_flux(sim, result, n_steps=n_steps)
    coverage = accumulator_coverage(result, sim=sim, n_steps=n_steps)
    from rfx.measurement.record_end import with_echo_bound
    from rfx.sparams._tail_witness import result_read_bins
    bound = getattr(result, 'settling_echo_bound', None)
    if bound is None:
        bound = dict(D=None, g=None, n_max=None, tau_max=None,
                     reason='cannot judge: runner supplied no realized echo bound')
    result = result._replace(settling_echo_bound=bound)
    if forward_result:
        from rfx.api._settling import settling_source_end
        from rfx.core.jax_utils import is_tracer
        from rfx.measurement.record_end import TRACED_WAVEFORM
        from rfx.sparams._record_selection import s_read_records
        port_end = sim._settling_source_end(
            result, records=sim._ports if s_read_records(result) else None)
        probe_end, reason, _ = settling_source_end(sim, result, return_detail=True)
        if reason.startswith(TRACED_WAVEFORM):
            import warnings
            from rfx.diagnostic_records import Diagnostic
            warnings.warn(f"settling witness {reason}", AccuracyWarning, stacklevel=user_stacklevel())
            diagnostic = Diagnostic("settling.traced_waveform", "warning", None, reason, {})
            result = result._replace(diagnostics=(*result.diagnostics, diagnostic))
        result = result._replace(
            settling_probe_info=sim._settling_probe_selection(result),
            settling_freq_max=sim._freq_max,
            settling_echo_bound=bound,
            settling_accumulator_end_index=coverage.max_end(),
            settling_coverage=coverage,
            settling_source_end_index=port_end,
            settling_probe_source_end_index=probe_end)
        if is_tracer(result.time_series) or is_tracer(bound.get('tau_max')):
            return result
    else:
        result = result._replace(source_end_index=drive_end_index(sim, result))
    from types import SimpleNamespace
    from rfx.sparams._record_selection import field_outputs_read

    has_s = (getattr(result, 's_params', None) is not None
             or bool(getattr(result, 'waveguide_sparams', None)))
    declared = field_outputs_read(SimpleNamespace(
        ntff_box=sim._ntff, dft_planes=sim._dft_planes,
        flux_monitors=sim._flux_monitors,
        current_moment_monitor=sim._current_moments))
    outputs_read = set(declared) | set(field_outputs_read(result))
    if has_s:
        outputs_read.add("S-parameters")
    if (forward_result and not outputs_read
            and all(row["verdict"] == "covered" for row in coverage.rows())):
        return result
    from rfx.measurement import decay_stop_first
    settling_db, witness = decay_stop_first(result, *sim._run_settling_witness(result))
    tail_status = witness["status"]
    settling_db, witness = with_coverage(settling_db, witness, coverage)
    dt = getattr(result, 'dt', None)
    settling_db, witness = with_echo_bound(settling_db, witness, bound,
                                          getattr(result.grid, 'dt', None) if dt is None else dt)
    groups = witness.get("groups") if isinstance(witness, dict) else None
    if not forward_result:
        witness = {key: value for key, value in witness.items() if key != 'groups'}
        result = result._replace(settling_db=settling_db,
                                 settling_witness=witness, settling_echo_bound=bound)
    if getattr(sim, "_internal_probe_indices", None):
        return result
    if tail_status in {"pass", "absent"} and warn_uncovered(witness):
        return result

    from rfx.api._sparams import _warn_if_ringdown_truncated

    if not outputs_read:
        return result
    every_output = (("S-parameters",) if has_s else ()) + tuple(
        name for name in field_outputs_read(SimpleNamespace(
            ntff_box=True, dft_planes=True, flux_monitors=True, current_moment_monitor=True))
        if name in outputs_read)

    series = getattr(result, "time_series", None)
    realized_n_steps = (len(series) if series is not None
                        else getattr(getattr(result, "state", None), "step", None))
    if realized_n_steps is None:
        realized_n_steps = next(
            (diagnostic.values["stop_step"]
             for diagnostic in getattr(result, "diagnostics", ())
             if diagnostic.code == "until_decay.stop"
             and diagnostic.values.get("stop_step") is not None), n_steps)

    operation = "forward() call" if context == "forward" else "run"
    groups = _warning_groups(result, witness, every_output, groups)
    fields = ", ".join(name for name in every_output if name != "S-parameters")
    if fields and "static_reason" not in witness:
        from rfx.measurement.static_tail import drive_static_sentence
        from rfx.sparams._tail_witness import result_read_bins
        left = drive_static_sentence(sim, dt, realized_n_steps, result_read_bins(result, fields_only=True), fields)
        if left:
            import warnings
            warnings.warn(f"static field on this {operation}: {left}.", AccuracyWarning, stacklevel=user_stacklevel())
    s_untagged = has_s and not any("S-parameters" in g.get("reads", ()) for g in groups)
    for row in groups:
        if row.get('selection') == 'withheld':
            continue
        reads = tuple(row.get("reads", ())) or declared
        if s_untagged:
            reads = ("S-parameters",) + reads
        if not outputs_read.intersection(reads):
            continue
        status = row['status']
        if status == 'pass' and not row.get('source_dominated'):
            continue
        names = ", ".join(reads)
        sentence = f" Outputs read from this record: {names}."
        if "S-parameters" in reads and status in {'fail', 'undetermined'}:
            worst = row.get('worst_freq_hz')
            bin_label = (f"worst bin {worst:.9g} Hz"
                         if worst is not None and np.isfinite(worst)
                         else "worst bin undetermined")
            from rfx.measurement.settling_bins import eligible_values
            shares = eligible_values(row, 'share_per_bin')
            peak = float(np.max(shares)) if shares.size else float("nan")
            errors = eligible_values(row, 'record_end_error_per_bin')
            kappas = eligible_values(row, 'kappa_per_bin')
            quantity = (f", e_Q {np.max(errors):.9g}, kappa_Q {np.max(kappas):.9g}"
                        if errors.size and kappas.size else "")
            reason = row.get("reason") or ""
            explain = (row.get('echo_bound_refused') or row.get('modal_growth_only')
                       or "rfx.ringdown.IDENTIFY_MEMORY_BOUND_BYTES" in reason)
            warning_witness = {**row, "reason": reason if explain else f"share {peak:.9g}"}
            _warn_if_ringdown_truncated(
                [np.nan if row.get('db') is None else row['db']], (), witnesses=[warning_witness],
                n_steps=realized_n_steps,
                num_periods=None if realized_n_steps is not None else num_periods,
                drive_labels=(f"S-channel {bin_label}, share {peak:.9g}{quantity}",),
                consequence="S-parameter truncation is suspect",
                outputs_sentence=sentence)
        elif status == 'fail':
            _warn_if_ringdown_truncated(
                [row['db']], (), witnesses=[row],
                n_steps=realized_n_steps,
                num_periods=None if realized_n_steps is not None else num_periods,
                drive_labels=(
                    _worst_label(row),),
                consequence=(
                    f"every DFT-derived quantity of this {operation} — {names}, "
                    "Harminv modes — integrates a cut transient"),
                quoted_thing="any of them", outputs_sentence=sentence,
            )
        elif status in {'undetermined', 'absent'}:
            import warnings
            detail = ("The echo check withheld a settling pass." if row.get("echo_bound_refused")
                      else "settling_db is None, which is not a pass.")
            warnings.warn(
                f"no ring-down settling witness on this {operation}: "
                f"{row['reason']}. This {operation} requests {names}, "
                f"so its truncation is unguarded. {detail}{sentence}", AccuracyWarning,
                stacklevel=user_stacklevel(),
            )
        elif row.get("source_dominated"):
            import warnings
            warnings.warn(
                f"ring-down settling witness on this {operation} is "
                f"source-dominated: {row['qualifier']} Reported "
                f"{row['worst_record']} = {float(row['db']):+.1f} dB "
                "is a source turn-off measurement, so this "
                f"{operation}'s {names} output is effectively "
                "unguarded." + sentence, AccuracyWarning,
                stacklevel=user_stacklevel(),
            )
    return result


def _worst_label(row):
    """What the warning names: the probe whose static field fails, else the worst probe record."""
    where = row.get("static_where") or row.get("worst_record")
    return f"worst probe record {where}" + (_LONE_PROBE_NOTE if where in row.get("lone_records", ()) else "")


def _warning_groups(result, witness, every_output, groups=None):
    """The record-end groups one warning each speaks for (DESIGN Addendum 2).

    A witness from ``build_settling_witness`` carries ``groups`` (rows of one
    ``reads`` tuple, combined). One group is the witness itself, so the
    whole witness's later edits (decay stop line) stay in its text. A witness
    handed in whole with tagged ``runs`` is grouped from them; with neither,
    it is one group that reads every output (the conservative side).
    """
    from rfx.measurement import decay_stop_first
    from rfx.sparams._record_selection import _combine_rows

    if not groups:
        runs = witness.get("runs") or ()
        if runs and all("reads" in run for run in runs):
            by_reads: dict[tuple, list] = {}
            for run in runs:
                by_reads.setdefault(tuple(run["reads"]), []).append(run)
            groups = [{**_combine_rows(members, np.empty(0)), "reads": reads}
                      for reads, members in by_reads.items()]
        else:
            return [{**witness, "reads": every_output}]
    if len(groups) == 1:
        return [{**witness, "reads": tuple(groups[0].get("reads", ()))}]
    return [decay_stop_first(result, None, group)[1] for group in groups]


def tfsf_source_drive(cfg, grid):
    """TF/SF waveform and reach from its realized launch through the box."""
    import jax.numpy as jnp

    def waveform(t):
        custom = getattr(cfg, "custom_waveform", None)
        if custom is not None:
            return cfg.src_amp * custom(t)
        arg = (t - cfg.src_t0) / cfg.src_tau
        env = jnp.exp(-(arg ** 2))
        kind = getattr(cfg, "src_waveform", "analytic")
        if kind == "modulated_gaussian":
            return cfg.src_amp * env * jnp.cos(2 * jnp.pi * cfg.src_fcen * (t - cfg.src_t0))
        if kind == "continuous_wave":
            ramp = .5 * (1 - jnp.cos(jnp.pi * jnp.clip(t / cfg.src_t0, 0., 1.)))
            return cfg.src_amp * ramp * jnp.sin(2 * jnp.pi * cfg.src_fcen * t)
        if kind == "analytic":
            return cfg.src_amp * env * jnp.exp(-1j * 2 * jnp.pi * cfg.src_fcen * (t - cfg.src_t0))
        from rfx.sources.tfsf import line_source_value
        return line_source_value(cfg, t, cfg.src_amp)

    is_traced = getattr(grid, "is_traced", None)
    if is_traced is not None and any(is_traced(axis) for axis in "xyz"):
        from rfx.measurement.record_end import TRACED
        return None, ("traced", TRACED)
    from rfx.measurement.tfsf_reach import tfsf_reach
    return waveform, tfsf_reach(cfg, grid)
