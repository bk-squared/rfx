"""Settling measurements from named port records."""

from __future__ import annotations
from collections.abc import Mapping
from rfx._warning_origin import user_stacklevel

from rfx.errors import AccuracyWarning
import math

import numpy as np


_SETTLING_RECORD_NAMES = ("v_probe_t", "v_ref_t", "i_probe_t", "i_ref_t")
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
                                   echo_bound: Mapping[str, float | str | None] | None = None,
                                   _record_end=None):
    """Adapt the per-bin pole-tail value witness to legacy dB report fields.

    ``rounding_groups`` maps record names to co-located same-kind groups
    compared for rounding-only peaks.
    ``scale_groups`` maps names to same-quantity keys (or per-column keys).
    sensitivities are judged by a separate witness
    """
    if _record_end is not None:
        from rfx.measurement.record_end import apply_record_end_witness
        detail = apply_record_end_witness({}, _record_end)
        db = detail.get('db') if detail.get('db') is not None else float('nan')
        return (db, detail) if return_detail else db
    from rfx.sparams._tail_witness import tail_share_witness

    named = tuple(named_records)
    per_record = {}
    result = tail_share_witness(named, dt, source_end_index, freqs, freq_max=freq_max,
                                rounding_groups=rounding_groups,
                                scale_groups=scale_groups, _channel_labels=_channel_labels,
                                known_drives=known_drives, n_record=n_record,
                                _record_results=per_record if return_detail else None, reader=reader)
    from rfx.measurement.record_end import with_echo_bound
    db, detail = with_echo_bound(result.db, result._asdict(), echo_bound, dt)
    if not return_detail:
        return db
    finite = {name: value for name, value in per_record.items() if np.isfinite(value)}
    return db, {**detail, "per_record_db": per_record,
                       "n_witnessed": len(finite),
                       "worst_record": max(finite, key=finite.get) if finite else None,
                       "skipped_records": list(result.skipped_records)}


def settling_db_from_port_records(final_cfgs, *, freqs=None, freq_max=None,
                                   return_detail: bool = False, reader=None, grid=None, _defer=False,
                                   echo_bound: Mapping[str, float | str | None] | None = None):
    """Legacy modal diagnostics read the common host judgement.

    Production readers supply the realized grid. Older direct callers retain
    their physical modal plane coordinates and the same numerical budget.
    ``_defer`` retains operands for a calculator frame to judge with final S.
    """
    from rfx.measurement._modal_record_end import modal_record_end
    if _defer:
        detail = dict(status="cannot judge", reason="cannot judge: delivery pending", db=float("nan"),
                      _modal_request=dict(configs=tuple(final_cfgs), grid=grid, freqs=freqs,
                                          freq_max=freq_max, reader=reader, echo_bound=echo_bound))
        return (float("nan"), detail) if return_detail else float("nan")
    db, detail = modal_record_end(tuple(final_cfgs), grid=grid, freqs=freqs,
                                  freq_max=freq_max, reader=reader, echo_bound=echo_bound)
    return (db, detail) if return_detail else db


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

    from rfx.measurement.record_end import _record_end_traced
    if any(_record_end_traced(getattr(result, name, None))
           for name in ('state', 'dft_planes', 'ntff_box', 'flux_monitors')):
        return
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

        pulsed = any(
            isinstance(getattr(source, "waveform", None), GaussianPulse)
            for source in (*sim._ports, *sim._msl_ports)
        )
        open_boundary = sim._boundary_spec.absorber_type in ("cpml", "upml")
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



def attach_run_settling_witness(sim, result, *, n_steps=None,
                                 num_periods=None, context="run"):
    """Attach the value witness and warn for requested spectral outputs."""
    from rfx.api._spec import ForwardResult

    from rfx.measurement.coverage import accumulator_coverage, warn_uncovered, with_coverage
    forward_result = isinstance(result, ForwardResult)
    if not forward_result and (not hasattr(result, "_replace") or not hasattr(result, "settling_witness")):
        return result
    coverage = accumulator_coverage(result, sim=sim, n_steps=n_steps)
    from rfx.measurement.record_end import with_echo_bound
    from rfx.sparams._tail_witness import result_read_bins
    bound = getattr(result, 'settling_echo_bound', None)
    if bound is None:
        bound = dict(D=None, g=None, n_max=None, tau_max=None,
                     reason='cannot judge: runner supplied no realized echo bound')
    result = result._replace(settling_echo_bound=bound)
    if forward_result:
        from rfx.core.jax_utils import is_tracer
        from rfx.sparams._record_selection import s_read_records
        result = result._replace(
            settling_probe_info=sim._settling_probe_selection(result),
            settling_freq_max=sim._freq_max,
            settling_echo_bound=bound,
            settling_accumulator_end_index=coverage.max_end(),
            settling_coverage=coverage,
            settling_source_end_index=sim._settling_source_end(
                result, records=sim._ports if s_read_records(result) else None),
            settling_probe_source_end_index=sim._settling_source_end(result))
        from rfx.measurement.record_end import _record_end_traced
        if (is_tracer(result.time_series) or is_tracer(bound.get('tau_max'))
                or any(_record_end_traced(getattr(result, name, None))
                       for name in ('state', 'dft_planes', 'ntff_box', 'flux_monitors'))):
            return result
    from rfx.measurement import decay_stop_first
    settling_db, witness = decay_stop_first(result, *sim._run_settling_witness(result))
    settling_db, witness = with_coverage(settling_db, witness, coverage)
    settling_db, witness = with_echo_bound(settling_db, witness, bound,
                                          getattr(result, 'dt', None) or getattr(result.grid, 'dt', None))
    from rfx.measurement.record_end import finish_record_end
    return finish_record_end(result, sim=sim, witness=witness,
                             n_record=n_steps, warn=True)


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
