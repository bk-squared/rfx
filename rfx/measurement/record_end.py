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
(``injection_end``) here; no other module computes a source end.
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
    _, _, rows = injection_end(
        max_steps, grid.dt, grid=grid, sources=sources, mag_sources=mag_sources,
        tfsf=None if tfsf is None else tfsf[0], waveguide_ports=waveguide_ports,
        return_detail=True)
    end = 0
    for name, kind, value in rows:
        if kind == "ok":
            end = max(end, value)
        elif kind == "still_on":
            return None
        elif name.startswith("waveguide port"):
            raise ValueError(
                f"until_decay: {name} was initialised without dt, so "
                "the incident table it applies is not available before the loop; "
                "initialise it with dt and dft_total_steps, or use a fixed n_steps")
        else:
            raise ValueError(
                f"until_decay: the drive end of {name} cannot be computed before the "
                "loop (its samples are missing, traced, nonfinite or of the wrong length)")
    return None if end > max_steps else end


def _declared_drives(sim, n_steps, grid, have_configs, drives, refuse, tfsf_angle_deg):
    """The drives a run builds from ``sim``'s declarations, for ``injection_end``."""
    from rfx.sources.sources import GaussianPulse
    from rfx.core.jax_utils import is_tracer

    if getattr(sim, "_waveguide_ports", ()) and not have_configs:
        refuse("waveguide port", "unavailable",
               "cannot judge: the waveguide port's built configuration is not available")
    for pe in (*getattr(sim, "_ports", ()), *getattr(sim, "_msl_ports", ())):
        if getattr(pe, "impedance", None) != 0 and not getattr(pe, "excite", True):
            continue
        waveform = pe.waveform
        if waveform is None:
            waveform = GaussianPulse(f0=sim._freq_max / 2, bandwidth=0.8)
        name = f"port at {getattr(pe, 'position', None)}"
        if getattr(pe, "position", None) is None:
            refuse(name, "unavailable", f"cannot judge: {name} has no position")
            continue
        starts = [np.asarray(pe.position, dtype=float)]
        if getattr(pe, "extent", None):
            end = starts[0].copy()
            end[_COMPONENT_AXIS[pe.component]] += pe.extent
            starts.append(end)
        drives.append((name, waveform, _points_reach(starts)))
    for index, pe in enumerate(getattr(sim, "_floquet_ports", ())):
        name = f"Floquet port[{index}]"
        if grid is None:
            refuse(name, "unavailable", f"cannot judge: {name} needs the grid its table is built on")
            continue
        import jax
        from rfx.floquet import floquet_port_source
        with jax.ensure_compile_time_eval():
            center, spec = floquet_port_source(grid, pe, sim._freq_max, sim._domain, n_steps, dtype=resolve_coefficient_dtype(sim._precision))
            table = np.asarray(spec.waveform)
        drives.append((name, table, _points_reach([np.asarray(center)])))
    tf = getattr(sim, "_tfsf", None)
    if tf is not None:
        if is_tracer(tfsf_angle_deg):
            refuse("TF/SF source", "traced", TRACED)
        elif grid is None:
            refuse("TF/SF source", "unavailable", "cannot judge: TF/SF needs the grid it is built on")
        else:
            from rfx.measurement.settling import tfsf_source_drive
            from rfx.sources.tfsf import tfsf_from_declaration
            cfg, _ = tfsf_from_declaration(tf, grid, sim._freq_max, line_steps=n_steps, dtype=resolve_coefficient_dtype(sim._precision))
            if tfsf_angle_deg is not None:
                from rfx.sources.tfsf_2d import with_angle
                cfg = with_angle(cfg, tfsf_angle_deg)
            drives.append(("TF/SF source", *tfsf_source_drive(cfg, grid)))
    for index, port in enumerate(getattr(sim, "_coaxial_ports", ()) or ()):
        from .coax_port import declared_drive
        if grid is None:
            refuse(f"coaxial port[{index}]", "unavailable", "coax drive needs its realized grid")
        else:
            for kind, (waveform, point) in zip(("E", "H"), declared_drive(sim, grid, port)):
                drives.append((f"coaxial port[{index}] {kind}", waveform, _points_reach([np.asarray(point)])))


def _record_points(records, grid):
    """Physical points of the named records (extents add their far end), None
    when one has no position, TRACED when a realized node is on a traced mesh."""
    from rfx.core.jax_utils import is_tracer

    points = []
    for record in records:
        if hasattr(record, "position"):
            if record.position is None:
                return None
            point = np.asarray(record.position, dtype=float)
            points.append(point)
            if getattr(record, "extent", None):
                end = point.copy()
                end[_COMPONENT_AXIS[record.component]] += record.extent
                points.append(end)
            continue
        values = ([grid.node_of(axis, getattr(record, index)) for axis, index in zip("xyz", "ijk")]
                  if all(hasattr(record, index) for index in "ijk") else list(record))
        if any(is_tracer(value) for value in values):
            return TRACED
        points.append(np.asarray(values, dtype=float))
    return points


def _node(grid, entry):
    return np.array([grid.node_of(axis, getattr(entry, index))
                     for axis, index in zip("xyz", "ijk")])


def _node_reach(grid, src):
    def reach(points):
        start = (_node(grid, src) if hasattr(src, "i")
                 else np.array([grid.node_of(axis, src[n]) for n, axis in enumerate("xyz")]))
        return max(float(np.linalg.norm(start - p)) for p in points)
    return reach


def _points_reach(starts):
    return lambda points: max(float(np.linalg.norm(start - p))
                              for start in starts for p in points)


def _plane_reach(axis, coordinate):
    return lambda points: max(abs(float(p[axis]) - coordinate) for p in points)


from dataclasses import dataclass, field, replace
from types import MappingProxyType, SimpleNamespace
from typing import Callable, NamedTuple
from rfx.measurement.ringdown_resolution import in_window_shares, pole_classes

_ROUNDING_ONLY_EPS_MULTIPLE = 2e4
_ROUNDING_TAIL_EPS_MULTIPLE = 2.4e3
_MINUS_40_DB_AMPLITUDE = 1e-2


def _rounding_only_records(records, groups):
    """Name finite records below the rounding margin of their co-located group.

    A record is skipped only when both its peak and its end-of-record level are
    at the rounding level of its cell; a weak record still ringing above that
    level is scored. Measured rounding records' peaks reach about 1.2e3 eps of
    the co-located same-kind peak, and ``_ROUNDING_TAIL_EPS_MULTIPLE`` (2.4e3)
    is twice that; their last-10 % levels on the box are 120 and 235 eps.
    Under float16 (precision='mixed') the margin reaches the peak itself and
    separates nothing, so those records are always scored.
    """
    from rfx.core.jax_utils import is_tracer

    peaks = []
    largest = {}
    for name, raw in records:
        if name not in groups or is_tracer(raw):
            continue
        y = np.asarray(raw)
        if not y.size or not np.isfinite(y).all():
            continue
        group = groups[name]
        peak = float(np.max(np.maximum(np.abs(y.real), np.abs(y.imag))))
        peaks.append((name, group, peak, y))
        largest[group] = max(largest.get(group, 0.), peak)
    skipped = []
    for name, group, peak, y in peaks:
        dtype = y.real.dtype
        if not np.issubdtype(dtype, np.floating):
            continue
        threshold = _ROUNDING_ONLY_EPS_MULTIPLE * float(np.finfo(dtype).eps)
        if threshold < 1. and peak < threshold * largest[group]:
            end = np.atleast_1d(y)
            end = end[-((len(end) + 9) // 10):]
            tail = float(np.max(np.maximum(np.abs(end.real), np.abs(end.imag))))
            if tail > _ROUNDING_TAIL_EPS_MULTIPLE * float(np.finfo(dtype).eps) * largest[group]:
                continue
            ratio = peak / largest[group]
            skipped.append(dict(
                name=name, group=group, peak_ratio=ratio, threshold=float(threshold),
                tail_ratio=tail / largest[group],
                reason=f"peak {ratio:.3g} of the largest co-located record ({group}), below "
                       f"{_ROUNDING_ONLY_EPS_MULTIPLE:g} x eps({dtype}): rounding only"))
    return tuple(skipped)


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


@dataclass(frozen=True)
class IdentificationOps:
    """Identification operations supplied by the caller above measurement."""

    identify: Callable
    judge_growing_poles: Callable
    _static_pole: Callable
    _fit_residues: Callable
    RingdownPole: Callable


def _pole_contributions(model, series, bins, denominator, record_s, *, identification: IdentificationOps, growth=None, growing_poles=None):
    """Return per-bin maxima and collect above-bar growing poles when requested."""
    from rfx.measurement.ringdown_tail import plain_dft

    judge_growing_poles = identification.judge_growing_poles
    _static_pole = identification._static_pole
    _fit_residues = identification._fit_residues
    RingdownPole = identification.RingdownPole

    window = series[model.n_ref:model.n_ref + model.n_window]
    indices = {'discarded growing': [], 'non-decaying sinusoidal': []}
    for k in range(len(model.s)):
        pole = model.pole(k)
        if _static_pole(pole, record_s, 1e-6):
            continue
        if abs(model.s[k].real * model.dt) < 1e-12:
            indices['non-decaying sinusoidal'].append(k)
    for k, pole_s in enumerate(model.s_growing):
        pole = RingdownPole(float(pole_s.imag / (2*np.pi)), 0.,
                            float(-pole_s.real), float(abs(np.exp(pole_s*model.dt))), 0.)
        if not _static_pole(pole, record_s, 1e-6):
            indices['discarded growing'].append(k)
    joint = None
    if indices['discarded growing']:
        joint = _fit_residues(window, np.concatenate([model.s, model.s_growing]),
                              model.dt, column_reference=True)[len(model.s):]
    time = np.arange(len(window)) * model.dt
    if growth is None:
        growth = judge_growing_poles(model, round(record_s / model.dt), bins, denominator)
    values = {"kept non-static growing": growth.growing_share_per_bin}

    def collect(pole_s, max_share, rule):
        if growing_poles is not None and max_share > 1e-2:
            rate = float(pole_s.real * model.dt)
            growing_poles.append(dict(
                frequency_hz=float(pole_s.imag / (2 * np.pi)),
                growth_per_step=rate, e_folding_steps=1 / rate,
                max_share=float(max_share), rule=rule))

    for rule, selected in indices.items():
        value = np.zeros(len(bins))
        if rule == 'non-decaying sinusoidal':
            if selected:
                value = np.max(in_window_shares(model, selected, bins, denominator), axis=(1, 2))
            values[rule] = value
            continue
        for k in selected:
            samples = np.exp((time - time[-1]) * model.s_growing[k])[:, None] * joint[k]
            with np.errstate(divide='ignore', invalid='ignore'):
                ratio = np.abs(plain_dft(samples, model.dt, bins)) / denominator
            collect(model.s_growing[k], np.max(ratio), rule)
            value = np.maximum(value, np.max(ratio, axis=1))
        values[rule] = value
    return values


def _group_growing_poles(poles):
    """Group physical poles across windows, channels and conjugate members.

    Absolute frequencies must agree within 1e-4 of their larger value and
    growth per step within 1e-2 of its larger value. The largest-share
    member supplies the nonnegative frequency; the largest growth supplies
    growth and reciprocal e-folding time. Any discarded member makes the
    group's rule discarded growing. Groups are ordered by descending growth.
    """
    groups: list[list[dict]] = []
    for pole in poles:
        matches = []
        for index, group in enumerate(groups):
            for member in group:
                f1, f2 = abs(pole['frequency_hz']), abs(member['frequency_hz'])
                g1, g2 = pole['growth_per_step'], member['growth_per_step']
                if (abs(f1 - f2) <= 1e-4 * max(f1, f2)
                        and abs(g1 - g2) <= 1e-2 * max(g1, g2)):
                    matches.append(index)
                    break
        members = [pole]
        for index in reversed(matches):
            members.extend(groups.pop(index))
        groups.append(members)
    grouped = []
    for members in groups:
        largest_share = max(members, key=lambda row: row['max_share'])
        growth = max(row['growth_per_step'] for row in members)
        grouped.append(dict(
            frequency_hz=abs(largest_share['frequency_hz']),
            growth_per_step=growth, e_folding_steps=1 / growth,
            max_share=largest_share['max_share'],
            rule=('discarded growing' if any(row['rule'] == 'discarded growing' for row in members)
                  else 'kept non-static growing')))
    return tuple(sorted(grouped, key=lambda row: row['growth_per_step'], reverse=True))


def merge_growing_poles(*groups):
    """Merge the growing-pole records of several runs by the grouping one run uses."""
    return _group_growing_poles(tuple(pole for group in groups for pole in group))


class TailShareWitness(NamedTuple):
    db: float
    share_per_bin: np.ndarray
    worst_freq_hz: float
    status: str
    reason: str
    error_per_bin: np.ndarray
    pole_contributions: dict | None = None
    pole_rule: str = _POLE_RULE
    skipped_records: tuple = ()
    drive_share_per_bin: tuple | np.ndarray = ()
    dropped_per_bin: list = []
    record_end_error_per_bin: object = ()
    kappa_per_bin: object = ()
    status_per_entry: object = None
    record_end_error_per_entry: object = None
    record_end_floor_per_bin: object = ()
    tails_per_channel: object = None
    second_tails_per_channel: object = None
    window_starts: object = None
    record_end_error_second_per_entry: object = None
    growing_poles: tuple = ()
    echo_bound: object = None


def _channel_tail_witness(records, dt, source_end, freqs, *, identification: IdentificationOps, freq_max, rounding_groups=None,
                       _record_results=None, known_drives=None, n_record=None,
                       scale_groups=None, _channel_labels=None, _tails=None,
                       _window_starts=None):
    """Judge per-bin pole tails by agreement between two source-free windows.

    ``rounding_groups`` names co-located same-kind records whose peaks share
    a rounding margin; ungrouped records are never skipped.
    ``scale_groups`` gives a same-quantity key, or one key per input column;
    a missing key or None keeps that column's own level.
    A column is dropped from a bin when its in-record DFT is below
    ``_MINUS_40_DB_AMPLITUDE`` of its group's largest: the -40 dB amplitude
    bar itself, not a tuned null cutoff. A null does not resolve an
    undetermined growing-pole verdict, even when the null's bound alone caused
    that verdict.
    sensitivities are judged by a separate witness
    """
    from dataclasses import replace

    from rfx.core.jax_utils import is_tracer
    from rfx.measurement.ringdown_tail import plain_dft, tail_dft
    from rfx.sparams._settling_groups import column_metadata

    identify = identification.identify
    judge_growing_poles = identification.judge_growing_poles
    _static_pole = identification._static_pole

    records = tuple(records)
    skipped = _rounding_only_records(records, rounding_groups or {})
    skipped_names = {row['name'] for row in skipped}
    if _record_results is not None:
        _record_results.update((name, float('nan')) for name in skipped_names)
    if is_tracer(freqs):
        return TailShareWitness(float('nan'), np.array([]), float('nan'),
                                'undetermined', 'read bins are traced', np.array([]),
                                skipped_records=skipped)
    bins = np.asarray([] if freqs is None else freqs, dtype=float).reshape(-1)
    share = np.zeros(bins.size)
    error = np.zeros(bins.size)
    contributions = {}
    growing_poles: list[dict] = []
    drive_share = np.zeros(bins.size)
    dropped_names = [[] for _ in bins]
    kept_count = np.zeros(bins.size, dtype=int)

    def dropped_rows():
        return ([dict(freq_hz=float(f), count=len(names), channels=names)
                 for f, names in zip(bins, dropped_names)]
                if any(dropped_names) else [])

    def unavailable(status, reason):
        return TailShareWitness(float('nan'), share + drive_share, float(bins[np.argmax(share + drive_share)]) if bins.size and np.any(share + drive_share) else float('nan'), status, reason, error, contributions, skipped_records=skipped, drive_share_per_bin=() if known_drives is None else drive_share, dropped_per_bin=dropped_rows(), growing_poles=_group_growing_poles(growing_poles))

    if records and len(skipped) == len(records):
        return unavailable('undetermined', 'every record is rounding only: ' + ', '.join(row['name'] for row in skipped))
    if not records or not bins.size:
        return unavailable('absent', 'no records or no read bins')
    if dt is None or freq_max is None or is_tracer(dt) or is_tracer(freq_max):
        return unavailable('undetermined', 'dt or identification freq_max is unavailable')
    if not np.isfinite(dt) or dt <= 0 or not np.isfinite(freq_max) or freq_max <= 0 or not np.isfinite(bins).all():
        return unavailable('undetermined', 'invalid time step, read bins, or identification freq_max')
    if isinstance(known_drives, ValueError):
        reason, known_drives = str(known_drives), ()
        return unavailable('undetermined', reason)
    if known_drives is not None:
        from rfx.measurement.record_end import drive_tail_share
        known_drives = tuple(known_drives)
        if n_record is None or is_tracer(n_record) or any(is_tracer(d) for d in known_drives):
            return unavailable('undetermined', 'known drives or record length are unavailable or traced')
        try:
            drive_share = drive_tail_share(known_drives, dt, n_record, bins)
        except (ValueError, FloatingPointError) as exc:
            return unavailable('undetermined', str(exc))
        if not np.isfinite(drive_share).all():
            return unavailable('undetermined', 'non-finite known drive tail or zero in-record DFT')
    if source_end is None or is_tracer(source_end):
        return unavailable('undetermined', 'source end is unavailable')
    reasons = []
    zero_reasons = []
    groups = {}
    for name, raw in sorted(records, key=lambda item: item[0]):
        if name in skipped_names:
            continue
        if _record_results is not None:
            _record_results[name] = float("nan")
        if is_tracer(raw):
            reasons.append(f"{name}: record is traced")
            continue
        try:
            y = np.asarray(raw)
            if y.ndim == 0 or not y.size or not np.isfinite(y).all():
                raise ValueError("empty or non-finite record")
            y = y.reshape(y.shape[0], -1).astype(np.complex128)
            groups.setdefault(len(y), []).append((name, y))
        except (ValueError, FloatingPointError) as exc:
            reasons.append(f"{name}: {exc}")

    for n, group in sorted(groups.items()):
        label = ", ".join(name for name, _ in group)
        n_reasons = len(reasons)
        try:
            if int(source_end) != source_end or not 0 <= source_end < n:
                raise ValueError("source end outside record")
            start = max(int(source_end), round(.5 * n))
            use_earlier = start // 2 >= source_end
            check_start = start // 2 if use_earlier else start
            check_stop = n if use_earlier else start + round(.9 * (n - start))
            if _window_starts is not None:
                _window_starts[n] = (start, check_start, check_stop)
            if min(n - start, check_stop - check_start) < 10:
                raise ValueError("post-source window too short for the identification check")
            filtered, keys, channel_names = [], [], []
            for name, array in group:
                column_keys, names = column_metadata(
                    name, array.shape[1], scale_groups, _channel_labels)
                active = np.any(array[int(source_end):] != array[int(source_end)], axis=0)
                if _tails is not None:
                    for channel in names:
                        _tails[channel] = (np.zeros(bins.size, complex), np.zeros(bins.size, complex))
                filtered.append((name, array[:, active]))
                keys.extend(key for key, keep in zip(column_keys, active) if keep)
                channel_names.extend(value for value, keep in zip(names, active) if keep)
            group = filtered
            y = np.concatenate([array for _, array in group], axis=1)
            if y.shape[1] == 0:
                zero_reasons.append(f"{label}: no post-source variation")
                if _record_results is not None:
                    for name, _ in group:
                        _record_results[name] = float("-inf")
                continue
            scale = np.max(np.maximum(np.abs(y.real), np.abs(y.imag)), axis=0)
            y = y / scale
            denom = np.abs(plain_dft(y, dt, bins))
            raw_dft = denom * scale
            group_scale = raw_dft.copy()
            columns_by_key = {}
            for col, key in enumerate(keys):
                if key is not None:
                    columns_by_key.setdefault(key, []).append(col)
            for columns in columns_by_key.values():
                group_scale[:, columns] = raw_dft[:, columns].max(axis=1)[:, None]
            dropped = raw_dft < _MINUS_40_DB_AMPLITUDE * group_scale
            kept_count += np.sum(~dropped, axis=1)
            for k in range(len(bins)):
                dropped_names[k].extend(channel_names[c] for c in np.flatnonzero(dropped[k]))

            def identify_window(lo, hi):
                centered = y - np.mean(y[lo:hi], axis=0)
                active = np.any(centered[lo:hi] != 0, axis=0)
                if not np.any(active):
                    raise ValueError("no post-source variation in identification window only")
                model = identify(centered[:, active], dt, lo, hi,
                                 freq_max=max(freq_max, float(np.max(bins))))
                residues = np.zeros((len(model.s), y.shape[1]), dtype=complex)
                residues[:, active] = model.c
                model = replace(model, c=residues)
                unmasked = np.where(active, denom, np.inf)
                return model, centered, np.where(dropped, np.inf, unmasked), unmasked

            main, main_series, main_denom, main_horizon = identify_window(start, n)
            other, other_series, other_denom, other_horizon = identify_window(check_start, check_stop)
            for model, series, window_denom, horizon_denom in (
                    (main, main_series, main_denom, main_horizon),
                    (other, other_series, other_denom, other_horizon)):
                if not len(model.s):
                    reasons.append(f"{label}: no kept poles identified")
                growth = judge_growing_poles(model, n, bins, window_denom,
                                             horizon_denominator=horizon_denom)
                growth_status = (judge_growing_poles(model, n, bins, horizon_denom)
                                 if np.any(dropped) else growth)
                if not growth_status.ok:
                    reasons.append(f"{label}: growing-pole judge {growth_status.status}: {growth_status.reason}")
                for rule, value in _pole_contributions(model, series, bins, window_denom, n*dt, identification=identification, growth=growth, growing_poles=growing_poles).items():
                    contributions[rule] = np.maximum(contributions.get(rule, np.zeros(len(bins))), value)
                    if rule == "kept non-static growing":
                        continue
                    for k in np.flatnonzero((value > 1e-2) | ~np.isfinite(value)):
                        comparison = '> 1e-2' if np.isfinite(value[k]) else 'is non-finite'
                        reasons.append(
                            f"{label}: {rule} pole at read bin {bins[k]:.12g} Hz; "
                            f"identification-window term DFT / whole-record DFT = {value[k]:.12g} {comparison}")
            def resolved_nonstatic(model):
                classes = pole_classes(model)
                keep = np.array([classes[k] != 0 and not _static_pole(model.pole(k), n*dt, 1e-6)
                                 for k in range(len(model.s))], dtype=bool)
                return replace(model, s=model.s[keep], c=model.c[keep])

            main, other = resolved_nonstatic(main), resolved_nonstatic(other)
            tail = tail_dft(main, n - 1, bins)
            alt = tail_dft(other, n - 1, bins)
            if _tails is not None:
                for col, channel in enumerate(channel_names):
                    _tails[channel] = (tail[:, col] * scale[col], alt[:, col] * scale[col])
            with np.errstate(divide="ignore", invalid="ignore"):
                per_channel = np.abs(tail) / main_denom
                other_channel = np.abs(alt) / other_denom
                err_channel = np.abs(tail - alt) / np.minimum(main_denom, other_denom)
            per_channel = np.where(dropped, 0., per_channel)
            other_channel = np.where(dropped, 0., other_channel)
            err_channel = np.where(dropped, 0., err_channel)
            if not np.isfinite(per_channel).all() or not np.isfinite(err_channel).all() or not np.isfinite(other_channel).all():
                reasons.append(f"{label}: non-finite tail or zero in-record DFT")
                continue
            share = np.maximum(share, per_channel.max(axis=1))
            error = np.maximum(error, err_channel.max(axis=1))
            uncertain = (per_channel > 1e-2) != (other_channel > 1e-2)
            if _record_results is not None and len(reasons) == n_reasons:
                offset = 0
                for name, array in group:
                    if array.shape[1] == 0:
                        _record_results[name] = float('-inf')
                        continue
                    columns = slice(offset, offset + array.shape[1])
                    peak = np.max(per_channel[:, columns])
                    if np.any(~dropped[:, columns]) and not np.any(uncertain[:, columns]):
                        _record_results[name] = float(20*np.log10(max(peak, np.finfo(float).tiny)))
                    offset += array.shape[1]
            if np.any(uncertain):
                for k in np.flatnonzero(np.any(uncertain, axis=1)):
                    reasons.append(f"{label}: identification windows disagree at {bins[k]:.12g} Hz")
        except (ValueError, np.linalg.LinAlgError, FloatingPointError) as exc:
            reasons.append(f"{label}: {exc}")
    for k in np.flatnonzero(kept_count == 0):
        if dropped_names[k]:
            reasons.append(f"every channel dropped at read bin {bins[k]:.12g} Hz")
    if reasons:
        return unavailable('undetermined', '; '.join(reasons))
    share = share + drive_share
    worst = int(np.argmax(share))
    db = float(20 * np.log10(max(share[worst], np.finfo(float).tiny)))
    return TailShareWitness(db, share, float(bins[worst]),
                            'pass' if share[worst] <= 1e-2 else 'fail', '; '.join(zero_reasons), error, contributions, skipped_records=skipped, drive_share_per_bin=() if known_drives is None else drive_share, dropped_per_bin=dropped_rows(), growing_poles=_group_growing_poles(growing_poles))



_SETTLING_WITNESS_DB = -40.0


def settling_verdict(settling_db) -> str:
    """The ONE -40 dB ring-down comparison in this codebase.

    Returns ``"pass"``, ``"fail"`` or ``"absent"``. ``"absent"`` covers
    ``None`` and every non-finite value (NaN, +/-inf) -- the states that mean
    "no witness was established", which a bare ``> -40`` comparison silently
    turns into a pass. That is not hypothetical: a campaign driver read a
    missing witness as ``np.nan`` through ``getattr(result, "settling_db",
    np.nan)``, compared it to the bar, and a completed 3-hour two-arm
    experiment came back INCONCLUSIVE for an instrument reason.

    Every caller that needs the decision calls this instead of writing the
    comparison again -- including the aggregate warner below and the
    ``run()`` post-run advisories in ``rfx/api/_execute.py``. A value exactly
    at the bar passes (the bar is the inclusive limit, unchanged).
    """
    if settling_db is None:
        return "absent"
    try:
        value = float(settling_db)
    except (TypeError, ValueError):
        return "absent"
    if not np.isfinite(value):
        return "absent"
    return "fail" if value > _SETTLING_WITNESS_DB else "pass"


def record_end_error(records, dt, source_end, freqs, *, identification: IdentificationOps, freq_max,
                     rounding_groups=None, _record_results=None, known_drives=None,
                     n_record=None, scale_groups=None, _channel_labels=None, reader=None):
    """One record-end rule, with an identity or linear/ratio quantity reader.

    Reader entries contain one linear operand, or (b, a) for a ratio. Each
    operand maps column names to weights. Identification and its channel
    diagnostics retain the original denominators, independently of the reader.
    Returned tails use the whole-record plain DFT origin, including exp(-iwNdt).
    A reader aligns each tail with the reader's transform of a unit impulse at
    slot zero, which carries the kernel's sampling-time factor without a second
    copy of its E/H phase formula.
    Identification operations are required; measurement imports no implementation.
    """
    from rfx.core.jax_utils import is_tracer
    from rfx.sparams._settling_groups import column_metadata
    from rfx.measurement.dft import transform

    records = tuple(records)
    tails: dict[str, tuple] = {}
    windows: dict[int, tuple] = {}
    result = _channel_tail_witness(
        records, dt, source_end, freqs, identification=identification, freq_max=freq_max,
        rounding_groups=rounding_groups if reader is None else None,
        _record_results=_record_results, known_drives=known_drives,
        n_record=n_record, scale_groups=scale_groups, _channel_labels=_channel_labels,
        _tails=tails, _window_starts=windows)
    result = result._replace(tails_per_channel={k: v[0] for k, v in tails.items()},
                             second_tails_per_channel={k: v[1] for k, v in tails.items()},
                             window_starts=windows)
    if reader is None:
        return result
    if reader.get('reason'):
        return result._replace(status='undetermined', db=float('nan'), reason=reader['reason'])
    if (is_tracer(freqs) or is_tracer(dt) or dt is None
            or any(is_tracer(raw) for _, raw in records)):
        return result
    bins = np.asarray(freqs, dtype=float).reshape(-1)
    if not bins.size or not windows:
        return result
    columns, groups = {}, {}
    for name, raw in records:
        y = np.asarray(raw)
        if not y.size or not np.isfinite(y).all():
            return result
        y = y.reshape(len(y), -1)
        keys, labels = column_metadata(name, y.shape[1], scale_groups, _channel_labels)
        for col, (key, label) in enumerate(zip(keys, labels)):
            columns[label] = y[:, col]
            groups[label] = key if key is not None else label
    skipped = _rounding_only_records(tuple(columns.items()), groups)
    skip = {row['name'] for row in skipped}
    peaks = {name: float(np.max(np.maximum(abs(y.real), abs(y.imag))))
             for name, y in columns.items()}
    largest = {key: max(peaks[name] for name in columns if groups[name] == key)
               for key in groups.values()}
    spectra, aligned_tails, sigma = {}, {}, {}
    for name, y in columns.items():
        kind, factor = reader['sampling'].get(name, ('E', 1.))
        spectra[name] = factor * np.asarray(transform(y, bins, dt, kind))
        stamp = factor * np.asarray(transform(np.ones(1, dtype=y.dtype), bins, dt, kind)) / dt
        pair = tails.get(name, (np.zeros(bins.size, complex),) * 2)
        aligned_tails[name] = tuple(stamp * t for t in pair)
        eps = np.finfo(y.real.dtype).eps
        nw = len(y) - windows[len(y)][0]
        sigma[name] = factor * _ROUNDING_TAIL_EPS_MULTIPLE * eps * largest[groups[name]] * dt * np.sqrt(nw)
    errors, second_errors, kappas, floors, statuses = {}, {}, {}, {}, {}
    drive = np.asarray(result.drive_share_per_bin)
    if not drive.size:
        drive = np.zeros(bins.size)
    reasons = []
    for entry, operands in reader['entries'].items():
        error, other, kappa, floor = (np.zeros(bins.size) for _ in range(4))
        for weights in operands:
            q = sum(w * spectra[name] for name, w in weights.items())
            numerator = sum(abs(w) * abs(aligned_tails[name][0])
                            for name, w in weights.items() if name not in skip)
            alternate = sum(abs(w) * abs(aligned_tails[name][1])
                            for name, w in weights.items() if name not in skip)
            with np.errstate(divide='ignore', invalid='ignore'):
                error += numerator / abs(q)
                other += alternate / abs(q)
                kappa += sum(abs(w) * abs(spectra[name]) for name, w in weights.items()) / abs(q)
                floor += sum(abs(w) * sigma[name] for name, w in weights.items()) / abs(q)
        error += kappa * drive
        other += kappa * drive
        errors[entry], kappas[entry], floors[entry] = error, kappa, floor
        second_errors[entry] = other
        entry_reason = ''
        if result.status in {'undetermined', 'absent'}:
            status = 'undetermined'
        elif not np.isfinite(error).all() or not np.isfinite(other).all():
            status = 'undetermined'
            entry_reason = 'non-finite tail or zero in-record DFT'
        elif np.any((error > 1e-2) != (other > 1e-2)):
            status = 'undetermined'
            entry_reason = 'windows disagree'
        else:
            status = 'fail' if np.any(error > 1e-2) else 'pass'
        if all(np.all(columns[name] == 0) for name, weight in operands[0].items()
               if np.any(np.asarray(weight) != 0)):
            entry_reason = ('no field recorded at the receiving port over the whole record; '
                            'the record cannot tell an isolated port from a wave that has not arrived')
        if entry_reason:
            reasons.append(f'{entry}: {entry_reason}')
        statuses[entry] = status
    if not statuses:
        return result._replace(status='undetermined', db=float('nan'), reason='no S reader entries')
    error = np.maximum.reduce(list(errors.values()))
    worst = int(np.argmax(error))
    status = max(statuses.values(), key=('pass', 'fail', 'undetermined').index)
    db = (float('nan') if status == 'undetermined' else
          float(20 * np.log10(max(error[worst], np.finfo(float).tiny))))
    return result._replace(
        status=status, db=db, worst_freq_hz=float(bins[worst]),
        reason='; '.join(filter(None, [result.reason, *reasons])), skipped_records=skipped,
        record_end_error_per_bin=error, kappa_per_bin=np.maximum.reduce(list(kappas.values())),
        record_end_floor_per_bin=np.maximum.reduce(list(floors.values())),
        record_end_error_per_entry=errors, status_per_entry=statuses,
        record_end_error_second_per_entry=second_errors,
        tails_per_channel={k: v[0] for k, v in aligned_tails.items()},
        second_tails_per_channel={k: v[1] for k, v in aligned_tails.items()})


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
                   for reason in verdict.reasons if reason.startswith('cannot judge:')]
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

    @staticmethod
    def drive_end_stage(realized, n_record=None):
        return drive_end_stage(realized, n_record=n_record)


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

    def __contains__(self, cell):
        return tuple(cell) in self.cells

    def __bool__(self):
        return bool(self.cells)

    def distance(self, points, grid=None):
        nodes = self.points()
        points = np.asarray(points, dtype=float).reshape(-1, 3)
        if not len(nodes) or not len(points):
            return float('inf')
        return min(float(np.min(np.linalg.norm(nodes[start:start + 4096, None] - points[None], axis=-1)))
                   for start in range(0, len(nodes), 4096))

    def points(self):
        return np.asarray([[self.grid.node_of(a, i) for a, i in zip('xyz', cell)]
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


@dataclass(frozen=True)
class ArrivalRow:
    """Earliest main-content step of the nearest realized drive to a record."""
    earliest: int | None
    measured: object = None
    status: str = 'pass'

    @property
    def arrival(self):
        return self.earliest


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
        add(f'waveguide port[{index}] H', 'waveguide', 'H', cfg.h_inc_table,
            _plane_cells(grid, axis, h_plane, spans), sets_end=False, hold=True)
    tfsf = inputs.get('tfsf')
    if tfsf is not None:
        cfg = tfsf[0] if isinstance(tfsf, tuple) and not hasattr(tfsf, 'src_amp') else tfsf
        from rfx.measurement.settling import tfsf_source_drive
        waveform, reach = tfsf_source_drive(cfg, grid)
        distance = reach(None) if callable(reach) else 0.
        add('TF/SF source', 'TF/SF', 'E', waveform, _tfsf_cells(cfg, grid), reach=distance)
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
    return max(lengths) or n_record or getattr(stage, 'n_record', 0)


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
        cells = drive.region.points()
        if not len(cells):
            return None
        distance = max(float(np.max(np.linalg.norm(cells[start:start + 4096, None] - np.asarray(points)[None], axis=-1)))
                       for start in range(0, len(cells), 4096))
        ends.append(drive.end + int(np.ceil(distance / (C0 * float(stage.dt)))))
    return max(ends, default=stage.drive_end)


def result_source_end(sim, result, records=None):
    """Timing for all readers comes from the retained applied-drive stage."""
    stage = _stage_for_result(result, sim, _result_record_length(result))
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
            points = tuple(tuple(stage.grid.node_of(a, getattr(node, b)) for a, b in zip('xyz', 'ijk'))
                           for node in nodes)
            if not points and record.identity is not None:
                points = (tuple(stage.grid.node_of(a, i) for a, i in zip('xyz', record.identity[1:])),)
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
            points = (tuple(stage.grid.node_of(a, i) for a, i in zip('xyz', cell)),) if cell else ()
            rows[name] = dict(samples=series[:, col] if len(series.shape) > 1 else series,
                              points=points, source_dominated=bool(flag or cell in stage.drive_region))
    configs = tuple((getattr(result, 'waveguide_ports', None) or {}).values())
    from rfx.measurement.modal import recorded
    for k, cfg in enumerate(configs):
        for name in ('v_ref_t', 'i_ref_t', 'v_probe_t', 'i_probe_t'):
            coordinate = cfg.reference_x_m if 'ref' in name else cfg.probe_x_m
            point = np.zeros(3)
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
        quantities = {key: value for key, value in quantities.items() if not key.startswith(('S[', 'dft:'))}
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
    if (is_tracer(getattr(result, 'time_series', None)) or is_tracer(delivered)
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
                row = {**row, 'points': tuple(tuple(stage.grid.node_of(a, getattr(node, b)) for a, b in zip('xyz', 'ijk')) for node in nodes)}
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
          if worst is not None and judgement.status in ('pass', 'fail') else None)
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
        return tuple(tuple(grid.node_of(a, i) for a, i in zip('xyz', cell)) for cell in cells)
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
    from dataclasses import replace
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
        verdict.update(other.verdict)
        arrivals.update((f'drive{k}/{name}', row) for name, row in other.arrival.items())
        errors.update(other.error_per_bin)
        shares.update(other.drive_share_per_bin)
        diagnostics.update(other.diagnostics)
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


def _record_end_traced(value):
    import jax
    from rfx.core.jax_utils import is_tracer
    return any(is_tracer(leaf) for leaf in jax.tree_util.tree_leaves(value))


def run_with_record_end_stage(stepper, grid, materials, n_steps, **inputs):
    """Standalone measurement runs read the same stage without changing stepping."""
    stage = applied_table_adapter(SimpleNamespace(grid=grid), n_record=n_steps, **inputs)
    return stepper(grid, materials, n_steps, **inputs), stage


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
