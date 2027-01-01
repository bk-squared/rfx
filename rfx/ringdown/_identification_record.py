"""Host-only provenance of ring-down identification inputs."""
from __future__ import annotations

from collections.abc import Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field, fields, replace
from hashlib import sha256
from inspect import signature
from types import MappingProxyType
from typing import NoReturn

import numpy as np


@dataclass(frozen=True)
class SeriesReference:
    """Half-open slice of the exported matrix passed to an identification call."""

    start: int
    stop: int


@dataclass(frozen=True)
class IdentificationChannel:
    """Column provenance and its physical leapfrog clock."""

    column: int
    quantity: str
    unit: str
    port_id: int | None
    probe_ordinal: int | None
    component: str
    snapped_index: tuple[int, int, int]
    sample_offset_steps: float


@dataclass(frozen=True)
class IdentificationWindow:
    """Absolute sample bounds, participation, and the producer fit clock."""

    name: str
    start: int | None
    stop: int | None
    usage: str
    reason: str | None
    fit_index_origin_steps: int | None


@dataclass(frozen=True)
class IdentificationCall:
    """A final completion fit expressed in the public identify signature.

    For forward, callee names the shared extraction interface. Only the
    arguments passed to pole extraction are listed. The completion horizon
    is the enclosing record's n_record.
    """

    window_name: str
    callee: str
    arguments: MappingProxyType

    def __reduce__(self):
        return (_rebuild_identification_call,
                (self.window_name, self.callee, _thaw_mapping(self.arguments)))


@dataclass(frozen=True)
class ProducerStatus:
    """Existing status for the completion or a named window."""

    scope: str
    availability: str
    code: int | None
    reason: str | None


@dataclass(frozen=True, eq=False)
class RingdownIdentificationRecord:
    """Schema-v1 host series with identification and sampling provenance."""

    schema_version: int
    entry: str
    lane: str
    mode: str
    series: np.ndarray = field(compare=False)
    dt: float
    n_record: int
    channels: tuple[IdentificationChannel, ...]
    windows: tuple[IdentificationWindow, ...]
    identification_options: tuple[IdentificationCall, ...]
    producer_status: tuple[ProducerStatus, ...]

    def __setstate__(self, state):
        state["series"].setflags(write=False)
        self.__dict__.update(state)

    def __eq__(self, other):
        if not isinstance(other, RingdownIdentificationRecord):
            return NotImplemented
        return (
            all(getattr(self, item.name) == getattr(other, item.name)
                for item in fields(self) if item.compare)
            and self.series.shape == other.series.shape
            and self.series.dtype == other.series.dtype
            and np.array_equal(self.series, other.series, equal_nan=True)
        )


def _refuse(item: str, detail: str = 'disagrees with the producer record') -> NoReturn:
    raise ValueError(f"ringdown.identification_record: {item} {detail}")


def _argument(value):
    if value is None or type(value) in (bool, int, float, str, SeriesReference):
        return value
    if isinstance(value, (np.bool_, np.integer, np.float64, np.float32, np.float16)):
        return value.item()
    if type(value) is tuple:
        return tuple(_argument(item) for item in value)
    if isinstance(value, Mapping) and all(type(k) is str for k in value):
        return MappingProxyType({k: _argument(v) for k, v in value.items()})
    raise ValueError("unrepresentable argument")


def _freeze_mapping(arguments):
    return MappingProxyType({key: _argument(value) for key, value in arguments.items()})


def _thaw_mapping(value):
    if isinstance(value, Mapping):
        return {key: _thaw_mapping(item) for key, item in value.items()}
    if type(value) is tuple:
        return tuple(_thaw_mapping(item) for item in value)
    return value


def _rebuild_identification_call(window_name, callee, arguments):
    return IdentificationCall(window_name, callee, _freeze_mapping(arguments))


def _bound(name, callee, ref, *args, **kwargs):
    bound = signature(callee).bind(ref, *args, **kwargs)
    bound.apply_defaults()
    return _named_call(name, f"{callee.__module__}.{callee.__qualname__}", bound.arguments)


def _named_call(name, callee, values):
    arguments = {}
    for key, value in values.items():
        try:
            value = _argument(value)
            if key in ("n_start", "n_stop"):
                if type(value) not in (int, float) or int(value) != value:
                    raise ValueError("expected an integral sample index")
                value = int(value)
            elif key in ("dt", "freq_max", "sv_rel", "unit_tol") or (
                    key == "guard" and value is not None):
                if type(value) not in (int, float):
                    raise ValueError("expected a real scalar")
                value = float(value)
            arguments[key] = value
        except (ValueError, OverflowError, RecursionError):
            _refuse(f"argument {key}", "is unrepresentable")
    return IdentificationCall(name, callee, MappingProxyType(arguments))


def _bits(array):
    a = np.asarray(array)
    digest = sha256()
    if a.nbytes and a.flags.c_contiguous:
        digest.update(memoryview(a).cast("B"))
    elif a.nbytes:
        with np.nditer(a, flags=["external_loop", "buffered"], op_flags=["readonly", "contig"],
                       order="C", buffersize=4096) as chunks:
            for chunk in chunks:
                digest.update(memoryview(chunk).cast("B"))
    return a.shape, a.dtype.str, digest.digest()


def _array_bytes(value):
    array = np.asarray(value)
    return array.shape, array.dtype.str, array.tobytes()


def _grid_identity(grid):
    from rfx.model.graded_admission import host_cells

    return (tuple(grid.shape), tuple(grid.periodic_axes),
            tuple(_array_bytes(host_cells(grid, axis, store=True)) for axis in "xyz"))


def _same(left, right):
    if type(left) is not type(right):
        return False
    if isinstance(left, float):
        return np.float64(left).tobytes() == np.float64(right).tobytes()
    if isinstance(left, MappingProxyType):
        return left.keys() == right.keys() and all(_same(left[k], right[k]) for k in left)
    if isinstance(left, tuple):
        return len(left) == len(right) and all(_same(a, b) for a, b in zip(left, right))
    return left == right


@dataclass(frozen=True)
class _Layout:
    keys: tuple
    columns: tuple
    ports: tuple
    layouts: tuple
    channels: tuple
    tables: tuple


def _layout(plan, pms):
    return _layout_from_keys(tuple(plan.probe_keys), tuple(plan._identification_columns()), pms)


def _layout_from_keys(keys, columns, pms):
    from rfx.measurement.projector import sample_table
    from rfx.ringdown import _channel_index, _port_layout

    index = _channel_index(keys)
    channels: list[IdentificationChannel] = []
    layouts, tables = [], []
    for pm in pms:
        port_id = int(pm.owner.id.split(":")[1])
        for quantity, unit, offset in (("voltage", "V", 1.0), ("current", "A", 0.5)):
            channels.append(IdentificationChannel(len(channels), quantity, unit, port_id,
                                                  None, pm.component, pm.mid, offset))
        e, h = _port_layout(pm, index)
        layouts.append((tuple(e), tuple(h)))
        owner = replace(pm.owner, channels=tuple(c for c in pm.owner.channels
                                                 if c.sample_stage == "post-injection"))
        table = sample_table((owner,), dtype=np.float64)
        terms = tuple((t.component, tuple(_array_bytes(i) for i in t.indices),
                       _array_bytes(t.channel_ids), _array_bytes(t.weights)) for t in table.components)
        tables.append((owner.id, owner.kind, table.channel_names, terms,
                       _array_bytes(table.order), _array_bytes(table.segment_ids)))
    for ordinal, column in enumerate(columns):
        comp, idx = keys[column]
        electric = comp.startswith("e")
        channels.append(IdentificationChannel(len(channels), comp, "V/m" if electric else "A/m",
                                              None, ordinal, comp,
                                              (int(idx[0]), int(idx[1]), int(idx[2])),
                                              1.0 if electric else 0.5))
    return _Layout(keys, columns, tuple(pms), tuple(layouts), tuple(channels), tuple(tables))


def _check_layout(actual, realized):
    if actual.tables != realized.tables:
        _refuse("port sample_table weights, indices or owners")
    if (actual.keys, actual.channels, actual.layouts, actual.columns) != (
            realized.keys, realized.channels, realized.layouts, realized.columns):
        _refuse("channel layout")


def _compact(pms):
    return tuple(pm._replace(accs=None, freqs=None, meta=None, z0=None) for pm in pms)


def _rebuild(lane, pms, layouts, raw, columns):
    from rfx.ringdown import _port_arrays, _rebuild_channels

    fields = np.asarray(raw[:, columns], dtype=np.float64)
    if not pms:
        return fields
    arrays = [_port_arrays(raw, layout) for layout in layouts]
    vi = _rebuild_channels(lane, pms, [a[0] for a in arrays], [a[1] for a in arrays])
    return np.concatenate((vi, fields), axis=1)


def _windows(plan):
    forward = getattr(plan, "caller", "run") == "forward"
    return (("main", plan.n_start, plan.n_steps),
            ("earlier_start", plan.n_long, plan.n_long_stop if forward else plan.n_steps),
            ("short", plan.n_start, plan.n_split))


def _identify_kwargs(spec, freq_max):
    return dict(freq_max=freq_max, guard=spec.guard, sv_rel=spec.sv_rel, unit_tol=spec.unit_tol)


def _status(scope, reason=None, code=None, *, known=True):
    return ProducerStatus(scope, "known" if known else "unavailable", code, reason)


_CAPTURE: ContextVar[_HostCapture | None] = ContextVar("ringdown_identification_capture", default=None)


@contextmanager
def _host_identify(name, callee, series, *args, **kwargs):
    capture = _CAPTURE.get()
    if capture is None:
        yield
        return
    try:
        call = _bound(name, callee, SeriesReference(0, len(series)), *args, **kwargs)
        capture.calls.append((call, _bits(series)))
    except (AttributeError, ValueError, TypeError) as exc:
        capture.error = str(exc)
    try:
        yield
    except Exception as exc:
        capture.status[name] = _status(name, str(exc))
        raise
    capture.status[name] = _status(name)


@dataclass
class _HostCapture:
    calls: list
    status: dict
    error: str | None = None


@dataclass(frozen=True)
class _RunCarrier:
    raw: np.ndarray
    raw_identity: tuple
    grid_identity: tuple | None
    port_boundary: object
    port_ids: tuple
    plan_windows: tuple
    layout: _Layout | None
    error: str | None
    calls: tuple
    status: tuple
    dt: float
    lane: str
    mode: str
    expected: tuple
    skipped_early: str | None


def _finish_host(plan, result, samples, n_user):
    from rfx import ringdown as rd

    capture = _HostCapture([], {})
    token = _CAPTURE.set(capture)
    try:
        values = plan._host_report(result, samples, n_user)
    finally:
        _CAPTURE.reset(token)
    _, report, _ = values
    raw = np.asarray(samples)[:, n_user:]
    raw.flags.writeable = False
    layout, expected, grid_identity = None, (), None
    error = capture.error
    try:
        pms = () if plan.probe_mode else rd._read_port_metas(
            plan.lane, result, result.grid, plan.port_boundary, plan.wire_port_ids)
        layout = _layout(plan, _compact(pms))
        grid_identity = _grid_identity(result.grid)
        by_name = {name: (a, b) for name, a, b in _windows(plan)}
        expected = tuple(_bound(
            call.window_name, rd.identify, SeriesReference(0, len(raw)),
            report.dt, *by_name[call.window_name], **_identify_kwargs(plan.spec, report.freq_max_hz))
            for call, _ in capture.calls)
    except (AttributeError, ValueError, RuntimeError, TypeError, KeyError, IndexError) as exc:
        error = f"metadata or arguments unavailable: {exc}"
    skipped = None
    if "earlier_start" not in capture.status:
        for witness in report.witnesses:
            if witness.name == "WE" and witness.note and (not witness.judged or not witness.ok):
                skipped = witness.note
                capture.status["earlier_start"] = _status("earlier_start", skipped, known=witness.judged)
                break
    status = (_status("completion", report.failure),
              *(capture.status.get(name, _status(name, "identification was not attempted",
                                                known=False))
                for name, _, _ in _windows(plan)))
    carrier = _RunCarrier(raw, _bits(raw), grid_identity, getattr(plan, "port_boundary", None),
                          tuple(getattr(plan, "wire_port_ids", ())), _windows(plan),
                          layout, error, tuple(capture.calls),
                          status, report.dt, plan.lane, "probes" if plan.probe_mode else "ports",
                          expected, skipped)
    object.__setattr__(report, "_identification_carrier", carrier)
    return values


@dataclass(frozen=True)
class _ForwardRecipe:
    dt: float | None
    shape: tuple
    dtype: np.dtype
    in_dtype: np.dtype
    in_shape: tuple
    windows: tuple
    layout: _Layout | None
    used_columns: tuple
    local: tuple
    identification_cols: tuple
    calls: tuple
    error: str | None = None


def _forward_recipe(ctx, channels, *, dt=None, raw=None, pms=(), used=(), local=(),
                    columns=(), arguments=None, callee=None, failure=None):
    """Capture the static recipe of callbacks reading the result's channel leaf."""
    plan = ctx.plan
    error, layout, windows = None, None, ()
    calls = []
    try:
        windows = _windows(plan)
        if failure is None:
            layout = _layout(plan, _compact(pms))
            interface = signature(callee)
            for name, a, b in windows[:2]:
                bound = interface.bind(SeriesReference(a, b), dt, 0, b - a, **arguments)
                for key in interface.parameters:
                    if key not in bound.arguments:
                        raise ValueError(f"argument {key} was not passed by the forward callback")
                calls.append(_named_call(name, f"{callee.__module__}.{callee.__qualname__}",
                                         bound.arguments))
    except (AttributeError, ValueError, RuntimeError, TypeError, KeyError, IndexError) as exc:
        error = f"metadata or arguments unavailable: {exc}"
    callback_input = channels if raw is None else raw
    ctx.identification_recipe = _ForwardRecipe(
        dt, tuple(channels.shape), np.dtype(channels.dtype), np.dtype(callback_input.dtype),
        tuple(callback_input.shape), windows, layout,
        tuple(used), tuple((tuple(e), tuple(h)) for e, h in local), tuple(columns),
        tuple(calls), error)
    ctx.identification_failure = failure


def _check_call(actual, expected, dt):
    if actual.window_name != expected.window_name:
        _refuse("window name")
    if actual.callee != expected.callee:
        _refuse("callee")
    if not _same(actual.arguments.get("dt"), dt):
        _refuse("call argument dt")
    if actual.arguments.keys() != expected.arguments.keys():
        _refuse("argument names")
    for key, expected_value in expected.arguments.items():
        if not _same(actual.arguments[key], expected_value):
            _refuse(f"argument {key}")


def _dt(value):
    from jax.core import Tracer

    if value is None or isinstance(value, Tracer):
        _refuse("solver dt", "is traced or unavailable")
    dt = float(value)
    if not np.isfinite(dt) or dt <= 0:
        _refuse("solver dt", "must be finite and positive")
    return dt


def _run_record(result, rd_result):
    from rfx import ringdown as rd

    carrier = getattr(rd_result.report, "_identification_carrier", None)
    if not isinstance(carrier, _RunCarrier):
        _refuse("run identification inputs", "are missing from the report")
    if carrier.error:
        _refuse("run input provenance", carrier.error)
    dt = _dt(result.dt)
    if not _same(carrier.dt, dt):
        _refuse("producer dt")
    if _bits(carrier.raw) != carrier.raw_identity:
        _refuse("raw sample shape, dtype or bytes")
    layout = carrier.layout
    if layout is None or result.grid is None:
        _refuse("realized metadata", "is unavailable")
    try:
        grid_identity = _grid_identity(result.grid)
        pms = () if carrier.mode == "probes" else rd._read_port_metas(
            carrier.lane, result, result.grid, carrier.port_boundary, carrier.port_ids)
        realized = _layout_from_keys(layout.keys, layout.columns, pms)
    except (AttributeError, RuntimeError, ValueError, KeyError, TypeError) as exc:
        _refuse("realized metadata", f"is unavailable: {exc}")
    if carrier.grid_identity != grid_identity:
        _refuse("realized grid metadata")
    _check_layout(layout, realized)
    series = _rebuild(carrier.lane, layout.ports, layout.layouts, carrier.raw, layout.columns)
    if len(carrier.calls) != len(carrier.expected):
        _refuse("identification calls")
    for (call, identity), expected in zip(carrier.calls, carrier.expected):
        _check_call(call, expected, dt)
        if _bits(series) != identity:
            _refuse("identification series shape, dtype or bytes")
    skipped = ({"earlier_start": carrier.skipped_early} if carrier.skipped_early else {})
    return _record("run", carrier.lane, carrier.mode, series, dt, layout.channels,
                   carrier.plan_windows, tuple(call for call, _ in carrier.calls),
                   carrier.status, skipped)


def _forward_record(result, rd_result):
    import jax
    from rfx import ringdown as rd
    from rfx.ringdown._forward_context import _ForwardReportContext

    ctx = rd_result._ctx
    recipe = getattr(ctx, "identification_recipe", None) if isinstance(ctx, _ForwardReportContext) else None
    if recipe is None:
        _refuse("forward identification inputs", "are missing")
    if recipe.error:
        _refuse("callback input provenance", recipe.error)
    plan = ctx.plan
    if ctx.solver_step_traced:
        _refuse("solver dt", "was traced")
    dt = _dt(result.dt)
    if not _same(_dt(ctx.step), dt):
        _refuse("realized solver dt")
    raw = np.asarray(rd_result._channels)
    if raw.shape != recipe.shape or raw.dtype != recipe.dtype:
        _refuse("raw sample shape or dtype")
    if recipe.windows != _windows(plan):
        _refuse("window bounds")
    failure = ctx.identification_failure
    if failure is None and not _same(recipe.dt, dt):
        _refuse("callback dt")
    grid = result.grid
    if grid is None or any(isinstance(v, jax.core.Tracer) for v in jax.tree_util.tree_leaves(grid)):
        _refuse("realized grid metadata", "is traced or unavailable")
    widths_match = True
    try:
        if ctx.traced_axes:
            with jax.enable_x64(jax.config.x64_enabled or any(
                    cell.dtype == np.dtype(np.float64) for cell in rd_result._cells)):
                recorded_grid, _ = ctx._realized(rd_result)
            widths_match = _grid_identity(recorded_grid) == _grid_identity(grid)
        pms = () if plan.probe_mode else _compact(rd._read_port_metas(
            plan.lane, result, grid, plan.port_boundary, plan.wire_port_ids))
        realized = _layout(plan, pms)
    except (AttributeError, RuntimeError, ValueError, KeyError, TypeError) as exc:
        _refuse("realized metadata", f"is unavailable: {exc}")
    if not widths_match:
        _refuse("realized cell widths")
    series = _rebuild(plan.lane, pms, realized.layouts, raw, realized.columns)
    skipped = {"short": "forward completion has no short-window callback"}
    if failure is None:
        if recipe.layout is None:
            _refuse("callback metadata", "is unavailable")
        _check_layout(recipe.layout, realized)
        digest = np.asarray(getattr(rd_result, "_channel_digest", None))
        if digest.shape != (2, 8) or digest.dtype != np.dtype(np.uint32):
            _refuse("callback window sample bytes", "lack a valid digest")
        calls, unused = _forward_calls(ctx, recipe, realized, raw, series, dt, digest)
        skipped.update(unused)
    else:
        calls = ()
        skipped.update(main=failure, earlier_start=failure)
    statuses = [_status("completion", failure or "completion status requires the lazy report",
                        known=failure is not None)]
    for index, name in enumerate(("main", "earlier_start")):
        code = int(np.asarray(rd_result._status)[index])
        reason = (rd._status_reason(code, np.asarray(rd_result._consistency),
                                    kept_count=int(np.asarray(rd_result._pole_counts)[index]),
                                    pole_budget=int(np.asarray(rd_result._pole_budgets)[index]))
                  if code else None)
        statuses.append(_status(name, reason, code))
    statuses.append(_status("short", skipped["short"], known=False))
    return _record("forward", plan.lane, "probes" if plan.probe_mode else "ports",
                   series, dt, realized.channels, recipe.windows, calls, tuple(statuses), skipped)


def _forward_calls(ctx, recipe, realized, raw, series, dt, digest):
    from rfx.ringdown._probe_channels import require_field

    plan = ctx.plan
    if len(recipe.calls) != 2:
        _refuse("callback identification calls")
    if plan.probe_mode:
        if recipe.identification_cols != realized.columns:
            _refuse("callback channel layout")
        used = recipe.identification_cols
    else:
        used = tuple(sorted({j for e, h in realized.layouts for j in e}
                            | {j for e, h in realized.layouts for _, _, j in h}
                            | set(realized.columns)))
        pos = {j: i for i, j in enumerate(used)}
        local = tuple((tuple(pos[j] for j in e), tuple((k, p, pos[j]) for k, p, j in h))
                      for e, h in realized.layouts)
        if (used, local, tuple(pos[j] for j in realized.columns)) != (
                recipe.used_columns, recipe.local, recipe.identification_cols):
            _refuse("callback raw channel layout")
        if recipe.in_dtype != raw.dtype:
            _refuse("callback raw dtype")
    if (len(raw), len(used)) != recipe.in_shape:
        _refuse("callback raw shape")
    calls, unused = [], {}
    ref_hz = max(plan.freq_max, float(np.max(ctx.bins)))
    options = _identify_kwargs(plan.spec, ref_hz)
    for index, (call, (name, a, b)) in enumerate(zip(recipe.calls, recipe.windows[:2])):
        window = raw[a:b, used].astype(recipe.in_dtype, copy=False)
        if _bits(window)[2] != digest[index].tobytes():
            _refuse("callback window sample bytes")
        expected = _named_call(name, "rfx.ringdown.identify", dict(
            series=SeriesReference(a, b), dt=dt, n_start=0, n_stop=b - a, **options))
        _check_call(call, expected, dt)
        if plan.probe_mode:
            if window.astype(np.float64).tobytes() != series[a:b].tobytes():
                _refuse("callback probe precision")
            try:
                require_field(plan, window)
            except ValueError as exc:
                unused[name] = str(exc)
                continue
        else:
            callback_series = _rebuild(plan.lane, recipe.layout.ports, recipe.local,
                                       window, recipe.identification_cols)
            if callback_series.tobytes() != series[a:b].tobytes():
                _refuse("callback window series bytes")
        calls.append(call)
    return tuple(calls), unused


def _record(entry, lane, mode, series, dt, channels, bounds, calls, status, skipped):
    n = len(series)
    used = {call.window_name for call in calls}
    windows = []
    for name, a, b in bounds:
        if not 0 <= a < b <= n:
            _refuse(f"{name} window bounds")
        if name in used:
            windows.append(IdentificationWindow(name, a, b, "used", None,
                                                0 if entry == "run" else a))
        else:
            windows.append(IdentificationWindow(name, a, b, "skipped",
                                                skipped.get(name, "identification was not attempted"), None))
    owned = (series if series.flags.owndata and series.flags.c_contiguous else
             np.array(series, dtype=np.float64, order="C", copy=True))
    owned.flags.writeable = False
    return RingdownIdentificationRecord(1, entry, lane, mode, owned, dt, n, channels,
                                        tuple(windows), calls, status)


def identification_record(result) -> RingdownIdentificationRecord:
    """Export the original-rate identification input from one concrete host result.

    Voltage and electric-field channels sample at a 1.0 * dt offset from
    each row's step. Current and magnetic-field channels sample at 0.5 * dt.
    Run fits use the full series with sample origin 0. Forward fits use a
    window-local slice whose origin is the exported window start; they pass
    the recorded options to the callee's pole extraction, with the record
    length as the completion horizon, and skip the callee's host residue fit.

    Only the final completion's calls are recorded. Stop checks under
    until_identified=True are excluded. For forward, only callback windows
    are verified. Other rows are reconstructed from the result as supplied.

    Raises ValueError for traced values, batched pytrees, missing inputs,
    mismatched identification samples or metadata (including realized cell
    widths), or loss of probe precision in a callback window.
    """
    import jax
    from rfx.api._spec import ForwardResult, Result
    from rfx.ringdown import RingdownForwardResult, RingdownResult

    if not isinstance(result, (Result, ForwardResult)):
        _refuse("result", "must be a Result or ForwardResult")
    rd_result = result.ringdown
    if rd_result is None:
        _refuse("ringdown=", "was not requested")
    if isinstance(rd_result, RingdownForwardResult) and any(
            isinstance(cell, jax.core.Tracer) for cell in rd_result._cells):
        _refuse("realized cell widths", "are traced")
    if isinstance(result.dt, jax.core.Tracer):
        _refuse("solver dt", "is traced")
    if any(isinstance(v, jax.core.Tracer) for v in jax.tree_util.tree_leaves(result)):
        _refuse("result leaves", "are traced; export requires a concrete host result")
    if isinstance(result, Result) and isinstance(rd_result, RingdownResult):
        return _run_record(result, rd_result)
    if isinstance(result, ForwardResult) and isinstance(rd_result, RingdownForwardResult):
        if np.ndim(rd_result._channels) > 2:
            _refuse("batched result", "requires selecting one result via "
                    "jax.tree_util.tree_map(lambda a: a[i], result)")
        return _forward_record(result, rd_result)
    _refuse("ringdown identification inputs", "are missing")


def tangent_series(result, tangent):
    """The derivative of ``identification_record(result).series`` along a forward-mode ``tangent`` of ``result``."""
    from rfx import ringdown as rd
    from rfx.api._spec import ForwardResult

    rd_result, moved = getattr(result, "ringdown", None), getattr(tangent, "ringdown", None)
    if not (isinstance(result, ForwardResult) and isinstance(tangent, ForwardResult)) or rd_result is None or moved is None:
        raise ValueError("ringdown.pole_slope: result and tangent must be the pair that jax.jvp returns for "
                         "forward(ringdown=...); run() has no derivative")
    if moved._ctx is not rd_result._ctx:
        raise ValueError("ringdown.pole_slope: tangent belongs to another result; both must come from one jax.jvp call")
    plan = rd_result._ctx.plan
    if rd_result._ctx.traced_axes:
        raise ValueError("ringdown.pole_slope: the cell widths move with the parameter; "
                         "the port voltage then has a second term that this fit does not hold")
    raw = np.asarray(moved._channels)
    if raw.shape != np.shape(rd_result._channels):
        raise ValueError("ringdown.pole_slope: tangent belongs to another result")
    pms = () if plan.probe_mode else _compact(rd._read_port_metas(
        plan.lane, result, result.grid, plan.port_boundary, plan.wire_port_ids))
    realized = _layout(plan, pms)
    return _rebuild(plan.lane, pms, realized.layouts, raw, realized.columns)
