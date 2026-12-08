"""The known drive beyond a record: one input of the record-end judgement.

A drive whose samples are known past the record (a waveguide port's H companion
near cutoff decays as t^-3/2 and outlives any practical record) adds, to every
recorded quantity, the response to its own beyond-record part. By causality that
response lies wholly after the record, and its share of a record's in-record DFT
per bin is ``|DFT d[N:K]| / |DFT d[:N]|``: the structure's transfer cancels, so
it is a property of the drive alone. The record check adds it to the pole tail
in one per-bin budget (rfx.sparams._tail_witness); until_decay waits for it
(rfx.measurement.decay).

Limits: the max over a port's E and H drives
bounds the combined share where their responses add, downstream of a one-way
source (there it is about 2x high); behind the source they cancel and it is not
a bound. Every scored plane of a waveguide port is downstream of its source.
The power-sum allowance 2s + s^2 built on this share is an estimate (e = s per
S entry), adopted after a check against settled records, not a proven bound.

The source end has one rule (``source_end_step``) and one collector
(``applied_table_adapter``) here. ``injection_end`` remains a legacy
compatibility adapter; execution readers consume the retained drive stage.
The collector reads the drive tables the time step applies: the sampled port,
MSL and point waveforms, the Floquet table its runner builds, a driven
waveguide port's ``e_inc_table`` (never the analytic ``v_inc_t``; its H
companion does not set the end, its beyond-record part is
``drive_tail_share``'s), coaxial E and H tables, and TF/SF's waveform plus
its launch-to-box reach. Ring-down's source-off check reads a closed-box
plane wave instead by the level its faces read from the incident line
(``plane_wave_face_level``), because it asks whether the box still injects
inside the identification windows, while the record-end judgement keeps the
waveform plus its launch-to-box reach, because it asks whether the drive's
response can reach the record end.
"""
from __future__ import annotations

from rfx._internal._precision import resolve_coefficient_dtype

import numpy as np

TRACED = "cannot judge: traced"
STILL_ON = "cannot judge: {source} still injecting at the record end"
_COMPONENT_AXIS = {"ex": 0, "ey": 1, "ez": 2}

ECHO_BOUND_FACTOR = 2.05
"""Minimum longest round trips inside an identification window."""


def _echo_bound_unavailable_reason(exc):
    """Keep tracer refusals independent of the trace's argument names."""
    from jax.errors import JAXTypeError

    detail = "traced operands" if isinstance(exc, JAXTypeError) else str(exc)
    return f"cannot judge: echo delay bound unavailable: {detail}; pass echo_bound="


def echo_group_factor(configs):
    """Only each guide's propagating read bins carry its delayed echo."""
    g = 1.0
    for cfg in configs:
        read = np.asarray(cfg.freqs, dtype=np.float64)
        cutoff = float(cfg.f_cutoff)
        propagating = read[read > cutoff]
        if propagating.size:
            g = min(g, float(np.sqrt(1 - (cutoff / np.min(propagating))**2)))
    return g


def echo_delay_bound(grid, *, sim=None, materials=None, freqs=None, waveguide_ports=(),
                     debye=None, lorentz=None):
    """Compatibility entry: realize cells before reading the device quantity.

    Production runners attach their own bound. A raw ADE coefficient tuple
    carries no physical susceptibility spec and is explicitly refused here.
    """
    from rfx.measurement.echo_bound import realized_echo_bound, runner_echo_bound
    try:
        if sim is not None:
            materials, debye, lorentz, *_ = sim._assemble_materials(grid)
            from rfx.measurement.read_bins import declared_read_bins
            return runner_echo_bound(sim, grid, materials, freqs=declared_read_bins(sim, freqs, waveguide_ports=waveguide_ports),
                debye=debye, lorentz=lorentz, waveguide_ports=waveguide_ports)
        if materials is None:
            raise ValueError('realized volume arrays are unavailable')
        if debye is not None or lorentz is not None:
            raise ValueError('low-level dispersive physical pole specs are unavailable')
        return realized_echo_bound(grid, materials, freqs=freqs, waveguide_ports=waveguide_ports)
    except (TypeError, ValueError, AttributeError, OverflowError) as exc:
        return dict(tau_max=None, D=None, n_max=None, g=None,
                    reason=_echo_bound_unavailable_reason(exc))


def echo_delay_bound_on_grid(grid, bound):
    """Compatibility regridding of a supplied realized bound, without transport."""
    from rfx.measurement.echo_bound import bound_on_grid
    if bound.get('reason'):
        return bound
    return bound_on_grid(grid, bound['n_max'], group=bound['g'])


def echo_bound_reason(bound):
    """Explain a refused identification window using the shared bound."""
    if bound.get('reason'):
        return bound['reason']
    return (f"cannot judge: the record ends less than {ECHO_BOUND_FACTOR:g} longest round trips "
            f"({ECHO_BOUND_FACTOR:g}·τ_max = {ECHO_BOUND_FACTOR * bound['tau_max'] * 1e9:.6g} ns) "
            "after the identification window starts; a reflection still on its way, "
            "or one seen fewer than twice, is not visible in the record")


def with_echo_bound(db, witness, bound, dt):
    """Close every passing row using its own recorded identification windows.

    Coverage may already have demoted a pass; its reason is retained. Synthetic
    records with no geometry explicitly carry ``echo_bound=None``.
    """
    row = {**witness, 'echo_bound': bound}
    refused = bool(row.get('echo_bound_refused'))
    reasons: list[str | None] = []
    descendants = False
    for key in ('runs', 'groups'):
        if row.get(key):
            descendants = True
            children = [with_echo_bound(child.get('db'), child, bound, dt)[1]
                        for child in row[key]]
            row[key] = children
            refused |= any(child.get('echo_bound_refused') for child in children)
            reasons.extend(child.get('echo_bound_reason') for child in children
                           if child.get('echo_bound_refused'))
            entries = {name: status for child in children
                       for name, status in (child.get('status_per_entry') or {}).items()}
            if entries:
                row['status_per_entry'] = entries
    tail_status = row.get('tail_status', row.get('status'))
    if not descendants and bound is not None and (tail_status == 'pass' or
                              'pass' in (row.get('status_per_entry') or {}).values()):
        windows = row.get('window_starts') or {}
        unavailable = bound.get('reason') or dt is None or not windows
        short = unavailable or any((int(n) - starts[0]) * float(dt)
                                   < ECHO_BOUND_FACTOR * bound['tau_max']
                                   for n, starts in windows.items())
        if short:
            refused = True
            reasons.append(echo_bound_reason(bound) if not unavailable or bound.get('reason') else
                           'cannot judge: echo delay bound identification window unavailable')
    if refused:
        reason = row.get('reason') or ''
        for extra in dict.fromkeys(r for r in reasons if r):
            if extra not in reason:
                reason = '; '.join(filter(None, (reason, extra)))
        row.update(reason=reason, echo_bound_refused=True,
                   echo_bound_reason=next((r for r in reasons if r), row.get('echo_bound_reason')))
        if tail_status == 'pass':
            row.update(status='undetermined', db=float('nan'))
            db = float('nan')
        if not descendants and row.get('status_per_entry'):
            row['status_per_entry'] = {name: 'undetermined' if value == 'pass' else value
                                       for name, value in row['status_per_entry'].items()}
    return db, row


def drive_tail_share(drives, dt, n_record, freqs) -> np.ndarray:
    """Known drive beyond a record / inside it, per bin, maximized over drives.

    Host-only float64 plain DFTs; the tail's time-origin phase cancels in abs.
    A drive ending at the record contributes zero, including an all-zero drive.
    """
    from rfx.measurement.ringdown_tail import plain_dft

    bins = np.asarray(freqs, dtype=np.float64).reshape(-1)
    if int(n_record) != n_record or n_record < 0:
        raise ValueError("n_record must be a nonnegative integer")
    n_record = int(n_record)
    share = np.zeros(bins.size, dtype=np.float64)
    for raw in drives:
        drive = np.asarray(raw, dtype=np.float64)
        if drive.ndim != 1 or len(drive) < n_record or not np.isfinite(drive).all():
            raise ValueError("known drives must be finite 1-D samples of length >= n_record")
        if len(drive) == n_record:
            continue
        denominator = np.abs(plain_dft(drive[:n_record], dt, bins))
        numerator = np.abs(plain_dft(drive[n_record:], dt, bins))
        ratio = np.zeros(bins.size, dtype=np.float64)
        np.divide(numerator, denominator, out=ratio, where=denominator != 0)
        ratio[(denominator == 0) & (numerator != 0)] = np.inf
        share = np.maximum(share, ratio)
    return share


def plane_wave_face_level(i_h, i_e) -> np.ndarray:
    """The two-scale face-read level ``r(n)`` of a closed-box plane wave, on the host.

    ``r(n) = max(I_E(n) / P_E, I_H(n) / P_H)``: each kind's per-step maxima
    (from ``rfx.stepping.incident_line.face_read_maxima``) divided by its own
    peak ``P_k = max_n I_k(n)``, in float64, the peak cast from the input's
    dtype. A kind with no operand (an empty array) or a zero peak is left out;
    with both left out ``r`` is zero. ``r`` enters :func:`source_end_step` as a
    precomputed table, whose peak is 1 when a kind is kept.
    """
    terms = []
    for raw in (i_e, i_h):
        values = np.asarray(raw)
        if values.size == 0:
            continue
        peak = np.float64(np.max(values))
        if peak == 0.0:
            continue
        terms.append(values.astype(np.float64) / peak)
    if not terms:
        return np.zeros(max(np.size(i_h), np.size(i_e)), dtype=np.float64)
    return terms[0] if len(terms) == 1 else np.maximum(terms[0], terms[1])


def source_end_step(drives, n_steps, dt, *, tolerance=1e-6,
                    return_detail=False):
    """Last active drive sample + 1 + free-space transit, or no source end.

    ``drives`` contains ``(waveform_or_samples, distance_metres)`` pairs.
    Callables are sampled exactly like the runners: float32(n) * dt.
    Precomputed incident tables use the same threshold on their own peak.
    Detail has one row per drive (None when unavailable), retaining sampled
    magnitudes for ringdown's window checks;
    those checks intentionally retain their configurable tolerance and no
    transit delay. An all-zero drive ends at step zero.
    """
    import jax
    import jax.numpy as jnp
    from rfx.core.jax_utils import is_tracer
    from rfx.grid import C0

    if dt is None or is_tracer(dt) or not np.isfinite(dt) or dt <= 0:
        return (None, [None for _ in drives]) if return_detail else None
    times = None
    rows = []
    end = 0
    available = True
    for waveform, distance in drives:
        if callable(waveform):
            with jax.ensure_compile_time_eval():
                if times is None:
                    times = jnp.arange(n_steps, dtype=jnp.float32) * dt
                samples = jax.vmap(waveform)(times)
        else:
            samples = waveform
        if samples is None or is_tracer(samples):
            rows.append(None)
            available = False
            continue
        raw = np.asarray(samples)
        w = (np.abs(raw.astype(np.complex128)) if np.iscomplexobj(raw)
             else np.abs(np.asarray(raw, dtype=np.float64)))
        if w.ndim != 1 or not n_steps - 1 <= len(w) <= n_steps:
            rows.append(None)
            available = False
            continue
        if not np.isfinite(w).all():
            available = False
        peak = float(np.max(w)) if w.size else 0.0
        on = np.flatnonzero(w > float(tolerance) * peak)
        off = int(on[-1]) + 1 if on.size else 0
        rows.append((w, peak, off))
        if off >= len(w) and peak > 0:
            available = False
        if distance is None or not np.isfinite(distance) or distance < 0:
            available = False
        else:
            end = max(end, off + int(np.ceil(float(distance) / (C0 * float(dt)))))
    value = end if available else None
    return (value, rows) if return_detail else value


def injection_end(n_steps, dt, *, records=None, grid=None, sim=None,
                  sources=(), mag_sources=(), waveguide_ports=(), tfsf=None, tfsf_angle_deg=None,
                  return_detail=False):
    """The step after which every applied drive has ended, plus transit.

    ``records=None`` reads incident transit through TF/SF boxes (zero for other drives). Each
    drive adds the free-space transit from its farthest injecting point to
    the farthest record (an object with ``position`` and optional ``extent``,
    a low-level probe with ``i, j, k``, or a point). Drives:

    * ``sources``, ``mag_sources``: built tables (``.waveform`` or entry 4),
      zero padded or cut to ``n_steps`` as the loops read them, at their nodes;
    * ``waveguide_ports`` (sequence or mapping of configs): a driven port's
      ``e_inc_table``, held at its last entry past its end, from its source
      plane;
    * ``tfsf``: a built TF/SF config, its waveform plus launch and scattered transit;
    * ``sim``: what a run builds from the declarations: port and MSL
      waveforms sampled as the runners sample them (a port without one gets
      the default pulse), each Floquet port's table from its runner's builder,
      the TF/SF built from the declaration. A declared waveguide port needs
      its built config in ``waveguide_ports``; coaxial ports use their realized
      TEM source plane and declared pulse.

    Returns the step, or None when it cannot be judged. ``return_detail``
    returns ``(step, reason, rows)``, a row ``(name, kind, value)`` per drive,
    kind "ok", "still_on", "traced" or "unavailable". On a traced mesh (a
    design variable) a record at a realized node and the TF/SF box cannot be
    judged; declared positions still can.
    """
    from rfx.core.jax_utils import is_tracer

    from rfx.sources._sampling import field_time_step
    dt = field_time_step(dt, getattr(sim, "_precision", None))
    drives = []

    def refuse(name, kind, reason):
        drives.append((name, None, (kind, reason)))

    for kind, entries in (("source", sources), ("magnetic source", mag_sources)):
        for index, src in enumerate(entries or ()):
            table = src.waveform if hasattr(src, "waveform") else src[4]
            if table is not None and not is_tracer(table):
                table = np.asarray(table)[:n_steps]
                table = np.pad(table, (0, n_steps - len(table)))
            drives.append((f"{kind}[{index}]", table, _node_reach(grid, src)))
    if tfsf is not None:
        from rfx.measurement.settling import tfsf_source_drive
        if is_tracer(tfsf_angle_deg):
            refuse("TF/SF source", "traced", TRACED)
        else:
            if tfsf_angle_deg is not None:
                from rfx.sources.tfsf_2d import with_angle
                tfsf = with_angle(tfsf, tfsf_angle_deg)
            drives.append(("TF/SF source", *tfsf_source_drive(tfsf, grid)))
    configs = (list(waveguide_ports.values()) if hasattr(waveguide_ports, "values")
               else list(waveguide_ports or ()))
    for index, cfg in enumerate(configs):
        name = f"waveguide port[{index}]"
        table = getattr(cfg, "e_inc_table", None)
        if any(is_tracer(v) for v in (cfg.src_amp, table, getattr(cfg, "source_x_m", 0.))):
            refuse(name, "traced", TRACED)
            continue
        if not cfg.src_amp:
            continue
        if table is None or np.shape(table)[0] <= 1:
            refuse(name, "unavailable", f"cannot judge: {name} was initialised without dt, "
                   "so the incident table it applies is not available")
            continue
        table = np.asarray(table)[:n_steps]
        drives.append((name, np.pad(table, (0, n_steps - len(table)), mode="edge"),
                       _plane_reach("xyz".index(getattr(cfg, "normal_axis", "x")),
                                    float(getattr(cfg, "source_x_m", 0.)))))
    if sim is not None:
        _declared_drives(sim, n_steps, grid, bool(configs), drives, refuse, tfsf_angle_deg)

    rows, reasons = [], []
    points = None if records is None else _record_points(records, grid)
    if points is TRACED:
        reasons.append(TRACED)
        points = None
    elif records is not None and not points:
        reasons.append("cannot judge: a record has no position")
    end = 0
    for name, samples, reach in drives:
        if samples is None and isinstance(reach, tuple):
            rows.append((name, reach[0], None))
            reasons.append(reach[1])
            continue
        distance = (reach if not callable(reach) else
                    (reach(None) if name == "TF/SF source" else 0.0)
                    if points is None else reach(points) if points else None)
        value, detail = source_end_step([(samples, distance)], n_steps, dt, return_detail=True)
        if value is not None:
            rows.append((name, "ok", value))
            end = max(end, value)
        else:
            if (detail and detail[0] is not None and detail[0][1] > 0 and detail[0][2] >= len(detail[0][0])
                    and np.isfinite(detail[0][0]).all()):
                kind, why = "still_on", STILL_ON.format(source=name)
            elif is_tracer(dt) or is_tracer(samples):
                kind, why = "traced", TRACED
            else:
                kind, why = "unavailable", (
                    f"cannot judge: the end of {name} cannot be computed (its samples or "
                    "position are missing, nonfinite or of the wrong length)")
            rows.append((name, kind, None))
            reasons.append(why)
    if not rows:
        reasons.append("cannot judge: no drive")
    step = None if reasons else end
    reason = reasons[0] if reasons else ""
    return (step, reason, rows) if return_detail else step



def drive_end(grid, max_steps, *, sources=(), mag_sources=(), tfsf=None,
              waveguide_ports=()):
    """The until_decay reader: incident TF/SF transit, zero for other drives.

    Point, port and Floquet drives (``sources``, ``mag_sources``) and a
    driven waveguide port's applied incident table (``cfg.e_inc_table``,
    held at its last entry past its end, as the port reads it) are read at
    distance zero; TF/SF uses its waveform and incident transit through the box
    (``tfsf`` is the runner's (config, state) pair). Returns None when a
    drive has not ended by ``max_steps`` (the stop then never fires). Raises
    ValueError naming a drive whose end cannot be computed before the loop.
    """
    if hasattr(grid, "drives") and hasattr(grid, "drive_region"):
        return grid.drive_end
    configs = tuple(waveguide_ports.values()) if hasattr(waveguide_ports, 'values') else tuple(waveguide_ports)
    if configs and not sources and not mag_sources and tfsf is None and (
            not hasattr(grid, 'shape') or any(not hasattr(cfg, 'normal_axis') for cfg in configs)):
        stage = modal_drive_stage(configs, max_steps, dt=grid.dt)
    else:
        stage = applied_table_adapter(SimpleNamespace(grid=grid), n_record=max_steps,
                                      sources=sources, mag_sources=mag_sources,
                                      tfsf=tfsf, waveguide_ports=waveguide_ports)
    for row in stage.drives:
        if row.sets_end and row.samples is None:
            name = row.name.rsplit(' ', 1)[0] if row.kind == 'waveguide' else row.name
            raise ValueError(f'until_decay: {name} was initialised without dt or its samples are unavailable')
    return stage.drive_end


from dataclasses import dataclass, field, replace
from types import MappingProxyType, SimpleNamespace
from typing import Callable, NamedTuple
from rfx.measurement.ringdown_resolution import in_window_shares, pole_classes

_ROUNDING_ONLY_EPS_MULTIPLE = 2e4
_ROUNDING_TAIL_EPS_MULTIPLE = 2.4e3
_MINUS_40_DB_AMPLITUDE = 1e-2


_POLE_RULE = (
    "The symmetric resolution edge is |Re(s) dt| = log1p(unit_tol)/D. "
    "Unresolved poles of either sign use the judge's tail bound, never an aggregate tail. "
    "Kept non-static growing poles use judge_growing_poles: tail share through "
    "twice the model decay horizon (at least the record length), bar 1e-2, "
    "with (1 + unit_tol)^(2H/D) <= 2. For each discarded growing or non-decaying "
    "sinusoidal pole: abs(DFT of its fitted term inside the identification "
    "window) / abs(whole-record plain DFT), per read bin and channel; "
    "> 1e-2 is undetermined. Static poles are exempt from these checks."
)


_SETTLING_WITNESS_DB = -40.0


def warn_record_end(judgement, reader, *, suffix=""):
    """Emit one scoped host warning for a nonpassing record judgement."""
    if judgement.status == 'pass':
        return
    import warnings
    from rfx.errors import AccuracyWarning
    from rfx._warning_origin import user_stacklevel
    status = judgement.status
    if status == 'cannot judge':
        reasons = [reason for verdict in judgement.verdict.values()
                   for reason, keep in zip(verdict.reasons, verdict.delivered)
                   if keep and reason.startswith('cannot judge:')]
        status = reasons[0] if reasons else 'cannot judge: no delivered bin'
    warnings.warn(f'rfx record end [{reader}]: {status}{suffix}', AccuracyWarning,
                  stacklevel=user_stacklevel())


@dataclass(frozen=True)
class BinVerdict:
    """A quantity's own delivered bins and ordered host judgements."""
    freqs: object
    delivered: object
    reasons: tuple[str, ...]
    judged: object
    status: str
    detail: tuple[tuple[str, ...], ...] = ()


@dataclass(frozen=True)
class RecordEnd:
    """One host judgement over the outputs read from one execution.

    The decay trigger reads the drive stage only; it does not change stepping.
    Bin status is fail first, then cannot judge, then pass, over delivered bins.
    """
    drive_end: int | None
    drive_end_reason: str
    drives: tuple
    drive_region: object
    arrival: object
    bins: object
    verdict: object
    status: str
    error_per_bin: object = field(default_factory=dict)
    drive_share_per_bin: object = field(default_factory=dict)
    echo_bound: object = None
    source_dominated: tuple[str, ...] = ()
    diagnostics: object = field(default_factory=dict, compare=False, repr=False)

    def __reduce__(self):
        """Persist immutable mappings through ordinary Result pickle."""
        values = dict(vars(self))
        for name in ('arrival', 'bins', 'verdict', 'error_per_bin', 'drive_share_per_bin', 'diagnostics'):
            values[name] = dict(values[name])
        return (_restore_record_end, (values,))

    @staticmethod
    def drive_end_stage(realized, n_record=None):
        stage = drive_end_stage(realized, n_record=n_record)
        drive_end(stage, stage.n_record)
        return stage


def _combine_bin_verdicts(left, right):
    """An output reading both records keeps every delivered-bin obligation."""
    if not np.array_equal(left.freqs, right.freqs):
        raise ValueError('cannot combine record-end quantities with different read bins')
    delivered = np.asarray(left.delivered) & np.asarray(right.delivered)
    reasons = []
    detail = []
    for index, (a, b, keep) in enumerate(zip(left.reasons, right.reasons, delivered)):
        status = _record_status((a, b))
        reason = ('not delivered' if not keep else 'fail' if status == 'fail' else
                  next(r for r in (a, b) if r.startswith('cannot judge'))
                  if status == 'cannot judge' else 'pass')
        reasons.append(reason)
        a_detail = left.detail[index] if left.detail else (a,)
        b_detail = right.detail[index] if right.detail else (b,)
        detail.append(tuple(dict.fromkeys((*a_detail, *b_detail))))
    return BinVerdict(left.freqs, _readonly(delivered), tuple(reasons),
        _readonly([keep and r in ('pass', 'fail') for keep, r in zip(delivered, reasons)]),
        _record_status(r for r, keep in zip(reasons, delivered) if keep), tuple(detail))


def _record_status(reasons):
    reasons = tuple(reasons)
    if 'fail' in reasons:
        return 'fail'
    if not reasons or any(r.startswith('cannot judge') for r in reasons):
        return 'cannot judge'
    return 'pass'


def _readonly(value, dtype=None):
    result = np.array(value, dtype=dtype, copy=True)
    result.setflags(write=False)
    return result


def _slice_reader(reader, mask):
    if reader is None:
        return None
    return {**reader, 'entries': {
        key: tuple({name: np.asarray(weight)[mask] if np.ndim(weight) else weight
                    for name, weight in operand.items()} for operand in operands)
        for key, operands in reader['entries'].items()}}


def judge_record_end(realized, plan, records, *, identification, n_record):
    """Judge realized drives and each quantity's own returned delivery decision.

    The C09 adapter supplies a mapping of quantity keys to read bins, delivery,
    record names, and linear readers. Records map names to samples and realized
    physical points. Identification and its budget remain record_end_error.
    """
    from rfx.core.jax_utils import is_tracer
    from rfx.grid import C0

    stage = drive_end_stage(realized, n_record=n_record)
    identification = _cached_identification(identification)
    quantities = plan.get('quantities', plan) if isinstance(plan, dict) else plan.quantities
    record_rows = dict(records)
    scored = {name for quantity in quantities.values() for name in quantity.get('arrival_records', quantity.get('records', ()))}
    run_end = _record_end_at_points(stage, [p for name in scored for p in record_rows[name].get('points', ())])
    drive_traced = stage.drive_end_reason == TRACED or _record_end_traced(stage.grid)
    arrivals = {}
    for name, row in record_rows.items():
        points = row.get('points', ())
        candidates = []
        for drive in () if drive_traced else stage.drives:
            if drive.peak == 0 or drive.n_half is None or not len(points):
                continue
            distance = drive.region.distance(points, stage.grid)
            if distance is not None and np.isfinite(distance):
                candidates.append(int(drive.n_half) + int(np.ceil(distance / (C0 * float(stage.dt)))))
        earliest = min(candidates) if candidates else None
        reason = (TRACED if drive_traced or is_tracer(row.get('samples')) else
                  f'cannot judge: the wave has not reached {name} by the record end'
                  if earliest is not None and n_record < earliest else
                  'cannot judge: drive not finished at the record end' if stage.drives and earliest is None else 'pass')
        arrivals[name] = ArrivalRow(earliest, None, reason)
    verdicts, errors, shares, bins, diagnostics = {}, {}, {}, {}, {}
    dominated = tuple(name for name, row in record_rows.items() if row.get('source_dominated'))
    for key, quantity in quantities.items():
        freqs = np.asarray(quantity.get('freqs', ()), dtype=float).reshape(-1)
        delivered = np.asarray(quantity.get('delivered', np.ones(len(freqs), bool)), dtype=bool)
        if delivered.shape != freqs.shape:
            raise ValueError(f'{key}: delivered mask does not match its read bins')
        names = tuple(quantity.get('records', ()))
        traced = drive_traced or any(is_tracer(record_rows[name].get('samples')) for name in names)
        details = [[] for _ in freqs]
        arrival_names = tuple(quantity.get('arrival_records', names))
        wave_reason = next((arrivals[name].status for name in arrival_names
                            if arrivals[name].status.startswith('cannot judge: the wave')), None)
        unfinished = next((arrivals[name].status for name in arrival_names
                           if arrivals[name].status == 'cannot judge: drive not finished at the record end'), None)
        structural = quantity.get('reason')
        per_record = {name: float('nan') for name in names}
        tail = quantity.get('witness') or {}
        error = np.full(len(freqs), np.nan)
        drive_share = np.zeros(len(freqs))
        mask = delivered
        bin_tails = [tail for _ in freqs]
        if mask.any() and names and not traced and not wave_reason and stage.drive_end is not None and not structural:
            named = tuple((name, record_rows[name]['samples']) for name in names)
            for k in np.flatnonzero(mask):
                one_bin = np.zeros(len(freqs), bool)
                one_bin[k] = True
                record_db = {}
                result = record_end_error(
                    named, stage.dt, run_end, freqs[one_bin],
                    identification=identification, freq_max=quantity.get('freq_max', float(np.max(freqs))),
                    known_drives=quantity.get('known_drives'), n_record=n_record,
                    scale_groups=quantity.get('scale_groups'),
                    _channel_labels=quantity.get('channel_labels'),
                    rounding_groups=quantity.get('rounding_groups'),
                    _record_results=record_db, reader=_slice_reader(quantity.get('reader'), one_bin))
                _, row = with_echo_bound(result.db, result._asdict(), quantity.get('echo_bound'), stage.dt)
                bin_tails[k] = row
                for name, value in record_db.items():
                    old = per_record.get(name, float('nan'))
                    per_record[name] = value if np.isnan(old) else max(old, value)
                values = row.get('record_end_error_per_bin', ())
                if not len(values):
                    values = row.get('share_per_bin', ())
                if len(values):
                    error[k] = values[0]
                values = row.get('drive_share_per_bin', ())
                if len(values):
                    drive_share[k] = values[0]
        elif tail:
            values = tail.get('record_end_error_per_bin', ())
            if not len(values):
                values = tail.get('share_per_bin', ())
            if len(values) == len(freqs):
                error[:] = values
        diagnostics[key] = {'bins': tuple(bin_tails), 'per_record_db': per_record}
        reasons = []
        for k in range(len(freqs)):
            tail = bin_tails[k]
            applicable = details[k]
            if traced:
                applicable.append(TRACED)
            if not delivered[k]:
                applicable.append('not delivered')
            if wave_reason:
                applicable.append(wave_reason)
            if unfinished and not stage.drive_end_reason:
                applicable.append(unfinished)
            if stage.drive_end is None:
                applicable.append(stage.drive_end_reason or 'cannot judge: drive still injecting at the record end')
            if structural:
                applicable.append(structural)
            if tail.get('status') in ('undetermined', 'absent', 'cannot judge'):
                reason = tail.get('reason') or 'identification unavailable'
                applicable.append(reason if reason.startswith('cannot judge:') else f'cannot judge: {reason}')
            if np.isfinite(error[k]) and tail.get('status') not in ('undetermined', 'absent', 'cannot judge'):
                applicable.append('fail' if error[k] > 1e-2 else 'pass')
            if not applicable:
                applicable.append('cannot judge: no time-domain record' if not names else 'cannot judge: identification unavailable')
            reasons.append(applicable[0])
        status = _record_status(r for r, keep in zip(reasons, delivered) if keep)
        if not delivered.any():
            status = 'cannot judge'
        verdicts[key] = BinVerdict(_readonly(freqs), _readonly(delivered), tuple(reasons),
                                   _readonly([keep and r in ('pass', 'fail') for keep, r in zip(delivered, reasons)]),
                                   status, tuple(tuple(row) for row in details))
        errors[key], shares[key] = _readonly(error), _readonly(drive_share)
        bins[key] = (verdicts[key].freqs, verdicts[key].delivered)
    reasons = [reason for value in verdicts.values() for reason, keep in zip(value.reasons, value.delivered) if keep]
    return RecordEnd(run_end, stage.drive_end_reason, stage.drives, stage.drive_region,
                     MappingProxyType(arrivals), MappingProxyType(bins), MappingProxyType(verdicts),
                     _record_status(reasons), MappingProxyType(errors), MappingProxyType(shares),
                     getattr(stage, 'echo_bound', None), dominated, MappingProxyType(diagnostics))


@dataclass(frozen=True)
class DriveRegion:
    """The realized cell union written by applied drives, including face layers."""
    cells: frozenset = frozenset()
    grid: object = field(default=None, compare=False, repr=False)
    physical_points: tuple = ()

    def __contains__(self, cell):
        return tuple(cell) in self.cells

    def __bool__(self):
        return bool(self.cells)

    def distance(self, points, grid=None):
        nodes = self.points()
        points = np.asarray(points, dtype=float).reshape(-1, 3)
        if not len(nodes) or not len(points):
            return float('inf')
        return min(float(np.min(np.linalg.norm(
            nodes[start:start + 4096, None] - points[None, other:other + 4096], axis=-1)))
            for start in range(0, len(nodes), 4096) for other in range(0, len(points), 4096))

    def points(self):
        if self.physical_points:
            return np.asarray(self.physical_points, dtype=float).reshape(-1, 3)
        return np.asarray([[_cell_center(self.grid, a, i) for a, i in zip('xyz', cell)]
                           for cell in sorted(self.cells)], dtype=float).reshape(-1, 3)


@dataclass(frozen=True)
class DriveRow:
    """One applied table; waveguide H contributes tail budget but not drive end."""
    name: str
    kind: str
    field: str
    region: DriveRegion
    end: int | None
    peak: float
    status: str
    samples: object = field(default=None, compare=False, repr=False)
    n_half: int | None = None
    sets_end: bool = True
    reach: float = 0.
    record_reach: object = field(default=None, compare=False, repr=False)


@dataclass(frozen=True)
class ArrivalRow:
    """Earliest main-content step of the nearest realized drive to a record."""
    earliest: int | None
    measured: object = None
    status: str = 'pass'

    @property
    def arrival(self):
        return self.earliest


def _cell_center(grid, axis, index):
    """Physical centre from the local primal cell width on either grid."""
    return grid.node_of(axis, int(index)) + grid.cells(axis)[int(index)] / 2


def _drive_region(grid, cells):
    return DriveRegion(frozenset(tuple(int(v) for v in c) for c in cells), grid)


def _plane_cells(grid, axis, index, spans=None):
    from itertools import product
    spans = spans or [(0, n) for n in grid.shape]
    ranges = [range(*span) for span in spans]
    ranges[axis] = (int(index),)
    return tuple(product(*ranges))


def _tfsf_cells(cfg, grid):
    """Read the applied correction tables when available, else their face layers."""
    tables = tuple(getattr(cfg, 'tables_e', ())) + tuple(getattr(cfg, 'tables_h', ()))
    if tables:
        cells = set()
        for table in tables:
            index = table.target_index
            if isinstance(index, tuple):
                values = np.broadcast_arrays(*index)
                cells.update(zip(*(v.reshape(-1).tolist() for v in values)))
            else:
                values = np.asarray(index)
                if values.ndim == 1 and np.issubdtype(values.dtype, np.integer):
                    cells.update(zip(*(axis.tolist() for axis in np.unravel_index(values, grid.shape))))
                elif values.ndim == 2 and values.shape[0] == 3:
                    cells.update(map(tuple, values.T))
                elif values.ndim == 2 and values.shape[1] == 3:
                    cells.update(map(tuple, values))
                else:
                    raise ValueError('cannot judge: TF/SF source unreadable target cells')
        return cells
    from rfx.sources.tfsf import tfsf_injection_planes
    planes = tfsf_injection_planes(cfg)
    if not planes:
        raise ValueError('cannot judge: TF/SF source unreadable correction planes')
    spans = [(planes[a][0], planes[a][1] + 1) if a in planes else (0, grid.shape[d])
             for d, a in enumerate('xyz')]
    cells = set()
    for name, (lo, hi) in planes.items():
        axis = 'xyz'.index(name)
        for index in (lo - 1, lo, hi, hi + 1):
            cells.update(_plane_cells(grid, axis, index, spans))
    return cells


def _sample_applied(waveform, n_record, dt, *, hold=False):
    import jax
    import jax.numpy as jnp
    from rfx.core.jax_utils import is_tracer
    if callable(waveform):
        with jax.ensure_compile_time_eval():
            waveform = jax.vmap(waveform)(jnp.arange(n_record, dtype=jnp.float32) * dt)
    if waveform is None or is_tracer(waveform):
        return None
    array = np.asarray(waveform)
    if array.ndim != 1 or not np.isfinite(array).all():
        return None
    array = array[:n_record]
    if len(array) < n_record:
        if hold and not len(array):
            return None
        array = np.pad(array, (0, n_record - len(array)), mode='edge' if hold else 'constant')
    array = array.copy()
    array.setflags(write=False)
    return array


def applied_table_adapter(realized, *, n_record=None, **inputs):
    """C05 adapter: only this boundary knows the runners' current drive layouts."""
    from rfx.core.jax_utils import is_tracer
    from rfx.sources._sampling import field_time_step
    prepared = getattr(realized, '_prepared_solve', None)
    grid = inputs.get('grid', getattr(realized, 'grid', None))
    grid = getattr(grid, 'global_grid', grid)
    sim = getattr(prepared, 'sim', None)
    dt = field_time_step(grid.dt, getattr(sim, '_precision', None))
    plan = getattr(prepared, 'measurement', None)
    if n_record is None:
        n_record = inputs.get('n_record') or inputs.get('max_steps') or inputs.get('n_steps')
    if n_record is None:
        raise ValueError('cannot judge: applied drive table record length unavailable')
    n_record = int(n_record)
    rows = []

    def add(name, kind, field_name, waveform, cells, *, sets_end=True, reach=0., hold=False):
        region = _drive_region(grid, cells)
        table = _sample_applied(waveform, n_record, dt, hold=hold)
        if table is None or is_tracer(dt):
            status = TRACED if is_tracer(waveform) or is_tracer(dt) else 'cannot judge: ' + name + ' unreadable'
            rows.append(DriveRow(name, kind, field_name, region, None, float('nan'), status,
                                 sets_end=sets_end, reach=reach))
            return
        end, detail = source_end_step(((table, reach),), n_record, dt, return_detail=True)
        peak = detail[0][1] if detail and detail[0] is not None else 0.
        half = np.flatnonzero(np.abs(table) >= .5 * peak) if peak else np.array([], dtype=int)
        status = 'pass' if end is not None else 'cannot judge: drive not finished at the record end'
        rows.append(DriveRow(name, kind, field_name, region, end, peak, status,
                             table, int(half[0]) if half.size else 0 if peak == 0 else None, sets_end, reach))

    port_cells = {(component, tuple(edge)): kind
                  for _, kind, component, edge, _ in getattr(realized, '_released_port_details', ())}
    floquet_cells = set()
    if sim is not None:
        from rfx._internal._grid_metric import field_index
        for entry in getattr(sim, '_floquet_ports', ()):
            center = [float(value) / 2 for value in sim._domain]
            center['xyz'.index(entry.axis)] = entry.position
            component = ({'z': 'ex', 'x': 'ey', 'y': 'ex'} if entry.polarization == 'te'
                         else {'z': 'ey', 'x': 'ez', 'y': 'ez'})[entry.axis]
            floquet_cells.add((component, tuple(field_index(grid, tuple(center), component))))
    for field_name, key in (('E', 'sources'), ('H', 'mag_sources')):
        for index, source in enumerate(inputs.get(key) or ()):
            try:
                if hasattr(source, 'waveform'):
                    table = source.waveform
                    cells = ((source.i, source.j, source.k),)
                else:
                    cells, table = (tuple(source[:3]),), source[4]
                component = source.component if hasattr(source, 'component') else source[3]
                kind = ('coax' if getattr(sim, '_coaxial_ports', ()) else
                        'Floquet' if (component, tuple(cells[0])) in floquet_cells else
                        port_cells.get((component, tuple(cells[0])),
                            'microstrip' if field_name == 'H' and getattr(sim, '_msl_ports', ()) else 'point'))
                add(f'{key}[{index}]', kind, field_name, table, cells)
            except (ValueError, TypeError, IndexError, AttributeError):
                add(f'{key}[{index}]', 'applied source', field_name, None, ())
    if getattr(plan, 'path', None) == 'run_subgridded':
        options = inputs.get('opts')
        for label in ('fine', 'coarse'):
            tables = getattr(options, 'sources_f' if label == 'fine' else 'sources_c', ()) or ()
            for index, source in enumerate(tables):
                name = f'subgridded {label} source[{index}]'
                samples = _sample_applied(source[4], n_record, dt)
                rows.append(DriveRow(name, 'subgridded', 'E', _drive_region(grid, ()), None,
                    float(np.max(np.abs(samples))) if samples is not None and len(samples) else 0.,
                    f'cannot judge: {name} realized multi-grid region unreadable', samples))
        if options is None:
            for index, mapping in enumerate(getattr((getattr(realized, 'kernel_context', None) or (None, None))[1], 'source_mappings', ())):
                name = f'disjoint source[{index}]'
                rows.append(DriveRow(name, 'subgridded', 'E', _drive_region(grid, ()), None, float('nan'),
                                     f'cannot judge: {name} applied samples unreadable'))
    configs = inputs.get('waveguide_ports') or ()
    configs = tuple(configs.values()) if hasattr(configs, 'values') else tuple(configs)
    for index, cfg in enumerate(configs):
        if not is_tracer(cfg.src_amp) and not cfg.src_amp:
            continue
        axis = 'xyz'.index(cfg.normal_axis)
        transverse = [a for a in range(3) if a != axis]
        spans = [(0, n) for n in grid.shape]
        spans[transverse[0]], spans[transverse[1]] = (cfg.u_lo, cfg.u_hi), (cfg.v_lo, cfg.v_hi)
        e_plane = cfg.x_index + (not cfg.direction.startswith('+'))
        h_plane = cfg.x_index - cfg.direction.startswith('+')
        add(f'waveguide port[{index}] E', 'waveguide', 'E',
            None if np.shape(cfg.e_inc_table)[0] <= 1 else cfg.e_inc_table,
            _plane_cells(grid, axis, e_plane, spans), hold=True)
        rows[-1] = replace(rows[-1], record_reach=(axis, float(getattr(cfg, 'source_x_m', 0.))))
        add(f'waveguide port[{index}] H', 'waveguide', 'H', cfg.h_inc_table,
            _plane_cells(grid, axis, h_plane, spans), sets_end=False, hold=True)
    tfsf = inputs.get('tfsf')
    if tfsf is not None:
        cfg = tfsf[0] if isinstance(tfsf, tuple) and not hasattr(tfsf, 'src_amp') else tfsf
        from rfx.measurement.settling import tfsf_source_drive
        waveform, reach = tfsf_source_drive(cfg, grid)
        distance = reach(None) if callable(reach) else 0.
        add('TF/SF source', 'TF/SF', 'E', waveform, _tfsf_cells(cfg, grid), reach=distance)
        rows[-1] = replace(rows[-1], record_reach=reach if callable(reach) else None)
    region = _drive_region(grid, (cell for row in rows for cell in row.region.cells))
    setting = tuple(row for row in rows if row.sets_end)
    reasons = [row.status for row in setting if row.end is None]
    end = None if reasons else max((row.end for row in setting), default=0)
    return SimpleNamespace(drive_end=end, drive_end_reason=reasons[0] if reasons else '',
                           drives=tuple(rows), drive_region=region, grid=grid, dt=dt,
                           plan=plan, n_record=n_record, echo_bound=inputs.get('echo_bound'),
                           freq_max=getattr(sim, '_freq_max', None))


def stage_applied_drives(realized, *, n_record=None, **inputs):
    """Retain actual applied drives on the execution-owned host metadata."""
    stage = applied_table_adapter(realized, n_record=n_record, **inputs)
    prepared = getattr(realized, '_prepared_solve', None)
    if prepared is not None:
        prepared.record_end_inputs = stage
    record = getattr(realized, '_realization_record', None)
    if record is not None:
        object.__setattr__(record, '_record_end_inputs', stage)
    return stage


def retain_record_end_inputs(realized, operands, inputs):
    """Observe stepping operands without changing the arrays handed to the stepper."""
    inputs = dict(inputs)
    if inputs.get('_operand_layout') == 'wrapped_uniform_slab':
        inputs['sources'] = operands[0]
    n = inputs.get('max_steps') or inputs.get('n_steps')
    prepared = getattr(realized, '_prepared_solve', None)
    if n is None:
        n = getattr(getattr(getattr(prepared, 'measurement', None), 'time_base', None), 'record_length', None)
    if n is None and len(operands) > 2 and isinstance(operands[2], (int, np.integer)):
        n = int(operands[2])
    if n is None:
        lengths = [len(s.waveform if hasattr(s, 'waveform') else s[4])
                   for s in inputs.get('sources') or ()]
        n = max(lengths, default=None)
    if n is not None:
        return stage_applied_drives(realized, n_record=n, **inputs)
    return None


def drive_end_stage(realized, n_record=None):
    """Read the builder's no-record stage from its execution-owned product."""
    if hasattr(realized, 'drive_region') and hasattr(realized, 'drives'):
        return realized if n_record is None else reframe_drive_stage(realized, n_record)
    prepared = getattr(realized, '_prepared_solve', None)
    stage = getattr(prepared, 'record_end_inputs', None)
    if stage is None:
        stage = getattr(realized, '_record_end_inputs', None)
    if stage is None:
        raise ValueError('cannot judge: realized applied drive tables unavailable')
    return stage if n_record is None else reframe_drive_stage(stage, n_record)


def reframe_drive_stage(stage, n_record):
    """Judge only the samples retained by an early-stopped record."""
    n_record = int(n_record)
    if n_record == stage.n_record:
        return stage
    rows = []
    for row in stage.drives:
        if row.samples is None:
            rows.append(row)
            continue
        table = row.samples[:n_record]
        end, detail = source_end_step(((table, row.reach),), n_record, stage.dt,
                                     return_detail=True)
        peak = detail[0][1] if detail and detail[0] is not None else 0.
        half = np.flatnonzero(np.abs(table) >= .5 * peak) if peak else np.array([], dtype=int)
        rows.append(replace(row, end=end, peak=peak, samples=table,
                            n_half=int(half[0]) if half.size else 0 if peak == 0 else None,
                            status='pass' if end is not None else
                            'cannot judge: drive not finished at the record end'))
    reasons = [row.status for row in rows if row.sets_end and row.end is None]
    return SimpleNamespace(**{**vars(stage), 'n_record': n_record, 'drives': tuple(rows),
                              'drive_end': None if reasons else max(
                                  (row.end for row in rows if row.sets_end), default=0),
                              'drive_end_reason': reasons[0] if reasons else ''})


def _record_end_at_points(stage, points):
    from rfx.grid import C0
    if stage.drive_end is None or not len(points):
        return stage.drive_end
    if _record_end_traced(points) or _record_end_traced(stage.grid):
        return None
    ends = []
    for drive in stage.drives:
        if not drive.sets_end:
            continue
        if drive.kind == 'waveguide':
            axis, coordinate = drive.record_reach
            distance = max(abs(float(point[axis]) - coordinate) for point in points)
            end = source_end_step(((drive.samples, distance),), stage.n_record, stage.dt)
            if end is None:
                return None
            ends.append(end)
            continue
        if drive.record_reach is not None:
            end = source_end_step(((drive.samples, drive.record_reach(points)),),
                                  stage.n_record, stage.dt)
            if end is None:
                return None
            ends.append(end)
            continue
        cells = drive.region.points()
        if not len(cells):
            return None
        record_points = np.asarray(points)
        distance = max(float(np.max(np.linalg.norm(
            cells[start:start + 4096, None] - record_points[None, other:other + 4096], axis=-1)))
            for start in range(0, len(cells), 4096) for other in range(0, len(record_points), 4096))
        ends.append(drive.end + int(np.ceil(distance / (C0 * float(stage.dt)))))
    return max(ends, default=stage.drive_end)


def _cached_identification(identification):
    """Reuse identical window fits while evaluating the unchanged rule per bin."""
    from dataclasses import replace
    from hashlib import blake2b
    cache = {}
    def identify(series, dt, start, stop, **kwargs):
        values = np.ascontiguousarray(series)
        key = (values.shape, values.dtype.str, blake2b(values.view(np.uint8), digest_size=32).digest(),
               float(dt), start, stop, tuple(sorted(kwargs.items())))
        if key not in cache:
            cache[key] = identification.identify(series, dt, start, stop, **kwargs)
        return cache[key]
    return replace(identification, identify=identify)


def _record_end_traced(value):
    """Inspect array leaves, including dataclass state and DFT containers."""
    import jax
    from dataclasses import fields, is_dataclass
    from rfx.core.jax_utils import is_tracer
    if is_tracer(value):
        return True
    if is_dataclass(value) and not isinstance(value, type):
        return any(_record_end_traced(getattr(value, f.name)) for f in fields(value))
    leaves = jax.tree_util.tree_leaves(value)
    return any(is_tracer(leaf) or (is_dataclass(leaf) and _record_end_traced(leaf))
               for leaf in leaves)


def join_drive_stages(stages):
    """An output formed by subtraction reads the drives of both actual runs."""
    from dataclasses import replace
    stages = tuple(stages)
    first = stages[0]
    drives = tuple(replace(row, name=f'run{index}/{row.name}')
                   for index, stage in enumerate(stages) for row in stage.drives)
    reason = next((stage.drive_end_reason for stage in stages if stage.drive_end is None), '')
    return SimpleNamespace(**{**vars(first), 'drives': drives,
        'drive_end': None if any(stage.drive_end is None for stage in stages) else max(stage.drive_end for stage in stages),
        'drive_end_reason': reason,
        'drive_region': _drive_region(first.grid, (cell for row in drives for cell in row.region.cells))})


def _restore_record_end(values):
    """Restore immutable mappings when a saved Result is unpickled."""
    values['verdict'] = {key: replace(value, freqs=_readonly(value.freqs),
        delivered=_readonly(value.delivered, bool), judged=_readonly(value.judged, bool))
        for key, value in values['verdict'].items()}
    values['bins'] = {key: (value.freqs, value.delivered) for key, value in values['verdict'].items()}
    for name in ('error_per_bin', 'drive_share_per_bin'):
        values[name] = {key: _readonly(value) for key, value in values[name].items()}
    values['drives'] = tuple(replace(row, samples=_readonly(row.samples)) if row.samples is not None else row
                             for row in values['drives'])
    for name in ('arrival', 'bins', 'verdict', 'error_per_bin', 'drive_share_per_bin', 'diagnostics'):
        values[name] = MappingProxyType(dict(values[name]))
    return RecordEnd(**values)

from rfx.measurement._record_end_legacy import (_declared_drives, _node, _node_reach, _plane_reach, _points_reach, _record_points)

from rfx.measurement._record_end_budget import (IdentificationOps, TailShareWitness, _channel_tail_witness, _group_growing_poles, _pole_contributions, _rounding_only_records, merge_growing_poles, record_end_error, settling_verdict)

from rfx.measurement._record_end_adapters import (_known_drives, _merge_record_end_runs, _quantity_judgement, _quantity_plan, _record_plan_rows, _result_record_length, _stage_for_result, apply_record_end_witness, build_record_end_witness, driver_record_inputs, finish_port_driver_witness, finish_record_end, judge_rcs_record, judgement_for_result, port_driver_witness, record_end_accumulator_coverage, result_drive_region, result_probe_info, result_source_end, run_with_record_end_stage, warn_record_end_runs)


def _bind_budget_namespace():
    """Keep public numerical monkeypatches in the original module namespace."""
    from types import FunctionType
    from rfx.measurement import _record_end_budget
    for name, value in vars(_record_end_budget).items():
        if isinstance(value, FunctionType) and value.__module__ == _record_end_budget.__name__:
            bound = FunctionType(value.__code__, globals(), name, value.__defaults__, value.__closure__)
            bound.__kwdefaults__ = value.__kwdefaults__
            bound.__annotations__ = value.__annotations__
            globals()[name] = bound


_bind_budget_namespace()


def modal_drive_stage(configs, n_record, *, dt=None):
    """Read legacy modal physical plane coordinates when no grid was supplied.

    Production adapters pass the realized grid. Legacy configurations retain
    physical source and record plane coordinates, which share the same frame.
    """
    rows = []
    dt = dt if dt is not None else getattr(configs[0], 'dt', None) if configs else None
    for index, cfg in enumerate(configs):
        if not getattr(cfg, 'src_amp', 0):
            continue
        axis = 'xyz'.index(getattr(cfg, 'normal_axis', 'x'))
        point = [0., 0., 0.]
        point[axis] = float(getattr(cfg, 'source_x_m', 0.))
        region = DriveRegion(physical_points=(tuple(point),))
        for name, field_name in (('e_inc_table', 'E'), ('h_inc_table', 'H')):
            if field_name == 'H' and not hasattr(cfg, name):
                continue
            raw = getattr(cfg, name, None)
            table = _sample_applied(raw if raw is not None and np.size(raw) > 1 else None,
                                    n_record, dt, hold=True)
            end, detail = source_end_step(((table, 0.),), n_record, dt, return_detail=True)
            peak = detail[0][1] if detail and detail[0] is not None else 0.
            half = np.flatnonzero(np.abs(table) >= .5 * peak) if peak else ()
            rows.append(DriveRow(f'waveguide port[{index}] {field_name}', 'waveguide', field_name,
                region, end, peak, 'pass' if end is not None else
                'cannot judge: drive not finished at the record end', table,
                int(half[0]) if len(half) else None, field_name == 'E',
                record_reach=(axis, float(getattr(cfg, 'source_x_m', 0.)))))
    setting = [row for row in rows if row.sets_end]
    reason = next((row.status for row in setting if row.end is None), '')
    if not setting:
        reason = 'cannot judge: source end is unavailable'
    return SimpleNamespace(drive_end=None if reason else max(row.end for row in setting),
        drive_end_reason=reason, drives=tuple(rows), drive_region=DriveRegion(),
        grid=None, dt=dt, n_record=n_record)
