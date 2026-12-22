"""Schema-v1 contracts for synthetic and simulated ring-down records."""
from copy import deepcopy
from dataclasses import asdict, fields, replace
from functools import wraps
from inspect import signature
import json
import pickle
from struct import pack, unpack
from types import MappingProxyType, SimpleNamespace
from typing import NamedTuple, get_type_hints
import tracemalloc

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx import ringdown as rd
from rfx.api._spec import Result
from rfx.measurement.ports import lumped_wire_owner
from rfx.measurement.ringdown_port_s import _PortMeta
from rfx.ringdown import _identification_record as provenance
from tests.unit.autodiff.test_wire_port_on_traced_mesh import DX, _board
from tests.unit.sparams.test_ringdown_early_stop import _stop_run
from tests.unit.sparams.test_ringdown_forward import _kw
from tests.unit.sparams.test_ringdown_probe_channels import PROBES, SHORTEST, box, spec
from tests.unit.sparams.test_ringdown_run import FREQS, N_LONG, N_SHORT, _box


OPTIONS = {"series", "dt", "n_start", "n_stop", "freq_max", "guard", "sv_rel", "unit_tol"}
WINDOWS = ("main", "earlier_start", "short")
TOP = {"schema_version", "entry", "lane", "mode", "series", "dt", "n_record", "channels",
       "windows", "identification_options", "producer_status"}


def capture_identify(monkeypatch, *, fail=False):
    identify = rd.identify
    completion_poles = rd._identify_completion_poles
    captures = []

    def record(args, kwargs, *, run):
        bound = signature(identify).bind(*args, **kwargs)
        if run:
            bound.apply_defaults()
        values = dict(bound.arguments)
        values["series"] = np.array(values["series"], copy=True, order="C")
        captures.append(values)
        if fail:
            raise ValueError("forced fit failure")

    @wraps(identify)
    def capture(*args, **kwargs):
        record(args, kwargs, run=True)
        return identify(*args, **kwargs)

    def capture_completion_poles(*args, n_record, **kwargs):
        record(args, kwargs, run=False)
        return completion_poles(*args, n_record=n_record, **kwargs)

    monkeypatch.setattr(rd, "identify", capture)
    monkeypatch.setattr(rd, "_identify_completion_poles", capture_completion_poles)
    return captures


def check_calls(record, captures, *, callback_dtype=np.float64):
    assert captures
    assert len(captures) == len(record.identification_options)
    windows = {window.name: window for window in record.windows}
    for actual, call in zip(captures, record.identification_options, strict=True):
        window = windows[call.window_name]
        captured = actual["series"]
        reference = call.arguments["series"]
        assert type(reference) is provenance.SeriesReference
        assert call.callee == "rfx.ringdown.identify"
        assert set(actual) == set(call.arguments) == OPTIONS
        assert isinstance(call.arguments, MappingProxyType)
        assert {k: v for k, v in actual.items() if k != "series"} == {
            k: v for k, v in call.arguments.items() if k != "series"}
        assert captured.dtype == callback_dtype
        a, b = actual["n_start"], actual["n_stop"]
        assert captured[a:b].astype(np.float64).tobytes() == record.series[window.start:window.stop].tobytes()
        assert (reference.start + a, reference.start + b) == (window.start, window.stop)
        assert captured.astype(np.float64).tobytes() == record.series[reference.start:reference.stop].tobytes()
        assert window.fit_index_origin_steps == reference.start
        assert window.usage == "used"


@pytest.mark.parametrize("x64", (False, True))
@pytest.mark.parametrize("lane", ("uniform", "graded"))
@pytest.mark.parametrize("mode", ("ports", "probes"))
@pytest.mark.parametrize("entry", ("run", "forward"))
def test_real_identification_boundary(monkeypatch, lane, mode, entry, x64):
    captures = capture_identify(monkeypatch)
    with jax.enable_x64(x64):
        if mode == "probes":
            result = getattr(box(lane), entry)(n_steps=SHORTEST[lane],
                                               skip_preflight=True, ringdown=spec())
        else:
            bins = (_kw(lane) if entry == "forward" else
                    dict(compute_s_params=True, s_param_freqs=FREQS))
            result = getattr(_box(lane), entry)(n_steps=N_SHORT[lane], skip_preflight=True,
                                               ringdown=rd.RingdownSpec(identification_probes=PROBES), **bins)
        record = rd.identification_record(result)
    assert (record.entry, record.lane, record.mode) == (entry, lane, mode)
    dtype = np.float32 if entry == "forward" and mode == "probes" and not x64 else np.float64
    check_calls(record, captures, callback_dtype=dtype)


@pytest.mark.parametrize("x64", (False, True))
@pytest.mark.parametrize("lane", ("uniform", "graded"))
def test_early_stop_retains_only_final_run(monkeypatch, lane, x64):
    captures = capture_identify(monkeypatch)
    original = rd._finish_host
    final_captures = []

    def finish(*args):
        start = len(captures)
        outcome = original(*args)
        final_captures.extend(captures[start:])
        return outcome

    monkeypatch.setattr(rd, "_finish_host", finish)
    with jax.enable_x64(x64):
        result = _stop_run(_box(lane), N_LONG[lane])
        record = rd.identification_record(result)
    assert record.n_record == result.ringdown.stop.n_stop < N_LONG[lane]
    check_calls(record, final_captures)


def test_probe_early_stop_keeps_existing_refusal():
    with pytest.raises(ValueError, match="early stop.*port S witness"):
        box().run(n_steps=600, ringdown=spec(), until_identified=True, skip_preflight=True)


def manufactured(monkeypatch, mode="ports"):
    grid = _box("graded")._build_nonuniform_grid()
    dt, n = float(grid.dt), 32768
    midpoints = ((3, 4, 2), (7, 6, 2))
    owners = []
    keys = []
    for port_id, mid in zip((3, 11), midpoints, strict=True):
        live = tuple((mid[0], mid[1], z) for z in (1, 2, 3))
        owner = lumped_wire_owner(grid, "ez", live, nu=True, pmc_faces=(),
                                  periodic=(False, False, False), port_id=port_id, kind="wire")
        owners.append(_PortMeta(mid, "ez", 50.0, True, live, 1, None, None, None, owner))
        x, y, z = mid
        keys.extend([*(("ez", node) for node in live), ("hx", mid), ("hx", (x, y - 1, z)),
                     ("hy", mid), ("hy", (x - 1, y, z))])
    probes = (keys[0], keys[3], keys[0])
    keys = tuple(dict.fromkeys(keys if mode == "ports" else probes))
    by_key = {key: index for index, key in enumerate(keys)}
    samples = np.arange(1, n * len(keys) + 1, dtype=np.float32).reshape(n, len(keys))
    samples /= np.float32(16)
    raw = np.column_stack((np.zeros(n, dtype=np.float32), samples))
    plan = SimpleNamespace(lane="graded", probe_mode=mode == "probes", probe_keys=keys,
                           identification_keys=probes, _identification_columns=lambda: [
                               by_key[key] for key in probes], port_boundary=None,
                           wire_port_ids=(3, 11), n_start=64, n_long=32, n_split=112, n_steps=n)

    def host_report(*_):
        report = rd.RingdownReport(n, dt, (64, n), (64 * dt, n * dt), (64, 112), 1., (),
                                   failure="manufactured failure before fit")
        return None, report, None

    plan._host_report = host_report
    monkeypatch.setattr(rd, "_read_port_metas", lambda *_: owners)
    result = Result(None, raw, None, None, grid=grid, dt=dt)
    tracemalloc.start()
    try:
        _, report, _ = provenance._finish_host(plan, result, raw, 1)
        carrier = report._identification_carrier
        _, producer_peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    internal = raw[:, 1:]
    assert np.shares_memory(carrier.raw, internal)
    assert producer_peak < internal.nbytes
    result = result._replace(ringdown=rd.RingdownResult(None, None, report))

    def sample(comp, node):
        return samples[:, by_key[comp, node]].astype(np.float64)

    expected = []
    if mode == "ports":
        dx = np.asarray(grid.dx_arr, dtype=np.float64)
        dy = np.asarray(grid.dy_arr, dtype=np.float64)
        dz = np.asarray(grid.dz)
        for x, y, z in midpoints:
            wx = float((dx[x - 1] + dx[x]) * 0.5)
            wy = float((dy[y - 1] + dy[y]) * 0.5)
            voltage = sum(-float(dz[k]) * sample("ez", (x, y, k)) for k in (1, 2, 3))
            current = (sample("hx", (x, y, z)) * -wx + sample("hx", (x, y - 1, z)) * wx
                       + sample("hy", (x, y, z)) * wy + sample("hy", (x - 1, y, z)) * -wy)
            expected.extend((voltage, current))
    expected.extend(sample(*key) for key in probes)
    return result, np.stack(expected, axis=1), internal


@pytest.mark.parametrize("mode", ("ports", "probes"))
def test_manufactured_samples_and_owned_storage(monkeypatch, mode):
    result, expected, raw = manufactured(monkeypatch, mode)
    tracemalloc.start()
    try:
        record = rd.identification_record(result)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    print(f"{mode}: raw={raw.nbytes} B, export={record.series.nbytes} B, Python allocation peak={peak} B")
    assert record.series.tobytes() == expected.tobytes()
    assert tuple(c.column for c in record.channels) == tuple(range(expected.shape[1]))
    assert record == replace(record, series=record.series.copy())
    port_channels = (
        (0, "voltage", "V", 3, None, "ez", (3, 4, 2), 1.0),
        (1, "current", "A", 3, None, "ez", (3, 4, 2), 0.5),
        (2, "voltage", "V", 11, None, "ez", (7, 6, 2), 1.0),
        (3, "current", "A", 11, None, "ez", (7, 6, 2), 0.5),
    ) if mode == "ports" else ()
    first_probe = len(port_channels)
    assert tuple((c.column, c.quantity, c.unit, c.port_id, c.probe_ordinal,
                  c.component, c.snapped_index, c.sample_offset_steps) for c in record.channels) == (
        *port_channels,
        (first_probe, "ez", "V/m", None, 0, "ez", (3, 4, 1), 1.0),
        (first_probe + 1, "hx", "A/m", None, 1, "hx", (3, 4, 2), 0.5),
        (first_probe + 2, "ez", "V/m", None, 2, "ez", (3, 4, 1), 1.0),
    )
    assert record.series.flags.owndata and record.series.flags.c_contiguous
    assert not record.series.flags.writeable
    with pytest.raises(ValueError, match="read-only"):
        record.series[0, 0] = 0
    mutable = record.series.copy()
    mutable[0, 0] = 0
    carrier = result.ringdown.report._identification_carrier
    assert carrier.raw.nbytes == raw.size * raw.dtype.itemsize
    assert not np.shares_memory(carrier.raw, record.series)
    assert rd.identification_record(result).series.tobytes() == expected.tobytes()
    assert result.ringdown.report.failure == record.producer_status[0].reason
    raw[0, 0] *= 2
    with pytest.raises(ValueError, match="raw sample shape, dtype or bytes"):
        rd.identification_record(result)


def traced_board(delta):
    return _board(delta).forward(n_steps=1500, skip_preflight=True,
                                 port_s11_freqs=FREQS, ringdown=rd.RingdownSpec())


def traced_result(delta):
    def evaluate(scale):
        result = traced_board(scale)
        return result.ringdown.s_params[0, 0, 0].real, result

    _, _, result = jax.vjp(evaluate, jnp.float32(delta), has_aux=True)
    assert result.ringdown._cells
    return result


def test_traced_graded_port_weight_mismatch_refuses():
    result = traced_result(0.5 * DX)
    assert float(result.dt) == result.ringdown._ctx.identification_recipe.dt
    with pytest.raises(ValueError, match="port sample_table weights"):
        rd.identification_record(result)


def test_traced_graded_unchanged_weights_export(monkeypatch):
    captures = capture_identify(monkeypatch)
    result = traced_result(0.0)
    check_calls(rd.identification_record(result), captures)


def test_callback_record_dt_mismatch_refuses(monkeypatch):
    capture = capture_identify(monkeypatch)
    original = rd.RingdownForward._finish_forward

    def finish(plan, result, n_user):
        real_dt = result.dt
        grid = result.grid._replace(dt=2 * float(real_dt))
        output = original(plan, result._replace(grid=grid), n_user)
        return output._replace(grid=result.grid, dt=real_dt)

    monkeypatch.setattr(rd.RingdownForward, "_finish_forward", finish)
    monkeypatch.setattr(rd.RingdownForward, "_check_solver_step", lambda *_: None)
    result = box("graded").forward(n_steps=SHORTEST["graded"], skip_preflight=True,
                                   ringdown=spec())
    assert capture and all(c["dt"] == 2 * float(result.dt) for c in capture)
    with pytest.raises(ValueError, match="callback dt"):
        rd.identification_record(result)


@pytest.fixture
def concrete_probe():
    return box().forward(n_steps=SHORTEST["uniform"], skip_preflight=True, ringdown=spec())


@pytest.mark.parametrize("identity", ("metadata", "layout", "windows", "raw shape", "callee", "series",
                                      "n_start", "dt", "guard", "argument names"))
def test_callback_identity_refusals(concrete_probe, identity):
    ctx = concrete_probe.ringdown._ctx
    recipe = ctx.identification_recipe
    first, second = recipe.calls
    arguments = dict(first.arguments)
    pattern = identity
    if identity == "metadata":
        changed = replace(recipe, layout=None)
        pattern = "callback metadata is unavailable"
    elif identity == "layout":
        changed = replace(recipe, identification_cols=tuple(reversed(recipe.identification_cols)))
    elif identity == "windows":
        changed = replace(recipe, windows=tuple(reversed(recipe.windows)))
        pattern = "window bounds"
    elif identity == "raw shape":
        changed = replace(recipe, in_shape=(recipe.in_shape[0] - 1, recipe.in_shape[1]))
    elif identity == "callee":
        changed = replace(recipe, calls=(replace(first, callee="other.identify"), second))
    else:
        modifications = dict(series=provenance.SeriesReference(0, 1), n_start=2,
                             dt=recipe.dt * 2, guard=None)
        if identity == "argument names":
            arguments.pop("unit_tol")
        else:
            arguments[identity] = modifications[identity]
        changed = replace(recipe, calls=(replace(first, arguments=MappingProxyType(arguments)), second))
    ctx.identification_recipe = changed
    with pytest.raises(ValueError, match=pattern):
        rd.identification_record(concrete_probe)


@pytest.mark.parametrize("mode", ("ports", "probes"))
def test_forward_checks_only_callback_window_bytes(mode):
    if mode == "ports":
        result = _box("uniform").forward(n_steps=N_SHORT["uniform"], port_s11_freqs=FREQS,
                                         ringdown=rd.RingdownSpec(), skip_preflight=True)
    else:
        result = box().forward(n_steps=SHORTEST["uniform"], ringdown=spec(), skip_preflight=True)
    record = rd.identification_record(result)
    n_start, n_long = (window.start for window in record.windows[:2])
    assert 0 < n_long < n_start
    children, ctx = result.ringdown.tree_flatten()
    assert children[19].shape == (2, 8)
    for row in (n_start, n_long, 0):
        channels = np.array(children[3], copy=True)
        channels[row] = 1
        assert channels.tobytes() != np.asarray(children[3]).tobytes()
        altered = rd.RingdownForwardResult.tree_unflatten(ctx, (*children[:3], channels, *children[4:]))
        changed = result._replace(ringdown=altered)
        if row == 0:
            exported = rd.identification_record(changed)
            assert exported.series[n_long:].tobytes() == record.series[n_long:].tobytes()
            if mode == "probes":
                assert np.all(exported.series[0] == 1)
        else:
            with pytest.raises(ValueError, match="callback window sample bytes"):
                rd.identification_record(changed)
    for index in (0, 1):
        digest = np.array(children[19], copy=True)
        digest[index, 0] ^= np.uint32(1)
        altered = rd.RingdownForwardResult.tree_unflatten(ctx, (*children[:19], digest))
        with pytest.raises(ValueError, match="callback window sample bytes"):
            rd.identification_record(result._replace(ringdown=altered))


def test_forward_precondition_failure_has_no_window_digests(monkeypatch):
    def fail(*args):
        raise rd._NotCompleted("solver_dt", 2., 1., "forced step mismatch")

    monkeypatch.setattr(rd.RingdownForward, "_check_solver_step", fail)
    result = box().forward(n_steps=SHORTEST["uniform"], ringdown=spec(), skip_preflight=True)
    assert len(result.ringdown.tree_flatten()[0]) == 19
    record = rd.identification_record(result)
    assert record.identification_options == ()
    assert all(w.usage == "skipped" for w in record.windows)
    assert record.producer_status[0].reason == "forced step mismatch"


def test_probe_earlier_window_field_failure_preserves_witness(monkeypatch):
    from rfx.ringdown import _probe_channels

    require_field = _probe_channels.require_field
    captures = capture_identify(monkeypatch)
    reason = "forced earlier-window field failure"

    def check_field(plan, window):
        if len(window) == plan.n_steps - plan.n_long:
            raise ValueError(reason)
        return require_field(plan, window)

    monkeypatch.setattr(_probe_channels, "require_field", check_field)
    result = box().run(n_steps=SHORTEST["uniform"], ringdown=spec(), skip_preflight=True)
    witness = next(w for w in result.ringdown.report.witnesses if w.name == "WE")
    assert witness.judged and not witness.ok and reason in witness.note
    record = rd.identification_record(result)
    assert len(captures) == 2
    earlier = next(w for w in record.windows if w.name == "earlier_start")
    assert (earlier.usage, earlier.reason) == ("skipped", witness.note)
    status = next(s for s in record.producer_status if s.scope == "earlier_start")
    assert (status.availability, status.code, status.reason) == ("known", None, witness.note)


class OpaqueOptions(NamedTuple):
    flag: bool


@pytest.mark.parametrize("opaque_default", (object(), OpaqueOptions(True)))
def test_unrepresentable_bound_argument_refuses(monkeypatch, opaque_default):
    original = rd.identify

    def with_extra(series, dt, n_start, n_stop, *, opaque=opaque_default, **kwargs):
        return original(series, dt, n_start, n_stop, **kwargs)

    monkeypatch.setattr(rd, "identify", with_extra)
    result = box().run(n_steps=SHORTEST["uniform"], skip_preflight=True, ringdown=spec())
    with pytest.raises(ValueError, match="argument opaque.*unrepresentable"):
        rd.identification_record(result)


def test_forward_refuses_unpassed_identify_parameter(monkeypatch):
    def identify(series, dt, n_start, n_stop, *, freq_max, guard, sv_rel, unit_tol, options=True):
        pytest.fail("forward invoked the host residue fit")

    monkeypatch.setattr(rd, "identify", identify)
    result = box().forward(n_steps=SHORTEST["uniform"], skip_preflight=True, ringdown=spec())
    with pytest.raises(ValueError, match="argument options.*not passed"):
        rd.identification_record(result)


def test_forward_records_exactly_the_passed_options(monkeypatch):
    original = rd._identify_completion_poles
    received = []

    def capture(series, dt, n_start, n_stop, *, n_record, **options):
        received.append((len(series), n_record, dict(dt=dt, n_start=n_start, n_stop=n_stop, **options)))
        return original(series, dt, n_start, n_stop, n_record=n_record, **options)

    monkeypatch.setattr(rd, "_identify_completion_poles", capture)
    result = box().forward(n_steps=SHORTEST["uniform"], skip_preflight=True,
                           ringdown=spec(guard=0.85, sv_rel=2e-6, unit_tol=3e-6))
    record = rd.identification_record(result)
    assert len(received) == 2
    by_length = {length: (horizon, passed) for length, horizon, passed in received}
    assert [call.window_name for call in record.identification_options] == ["main", "earlier_start"]
    for call, window in zip(record.identification_options, record.windows[:2], strict=True):
        horizon, passed = by_length[window.stop - window.start]
        assert horizon == record.n_record == SHORTEST["uniform"]
        assert set(passed) == OPTIONS - {"series"}
        assert dict(call.arguments) == dict(series=provenance.SeriesReference(window.start, window.stop), **passed)


def test_probe_precision_refusal(monkeypatch):
    original = rd.RingdownForward._finish_forward

    def finish(plan, result, n_user):
        value = np.array(result.time_series, dtype=np.float64)
        value[plan.n_long, n_user] = 1 + 2.0**-40
        return original(plan, result._replace(time_series=value), n_user)

    monkeypatch.setattr(rd.RingdownForward, "_finish_forward", finish)
    with jax.enable_x64(False):
        result = box().forward(n_steps=SHORTEST["uniform"], skip_preflight=True, ringdown=spec())
        recipe = result.ringdown._ctx.identification_recipe
        assert recipe.dtype == np.dtype(np.float64) and recipe.in_dtype == np.dtype(np.float32)
        with pytest.raises(ValueError, match="probe precision"):
            rd.identification_record(result)


def test_accessor_does_not_evaluate_or_change_results(monkeypatch, concrete_probe):
    from rfx.measurement import ringdown_blocked
    from rfx.ringdown import _ForwardReportContext

    result = concrete_probe
    inner = result.ringdown
    leaves = jax.tree_util.tree_leaves(result)
    before = tuple(np.asarray(leaf).tobytes() for leaf in leaves)
    assert inner._report is None

    def forbid(*args, **kwargs):
        pytest.fail("accessor invoked a producer operation")

    with monkeypatch.context() as patch:
        patch.setattr(rd, "identify", forbid)
        patch.setattr(rd, "_identify_completion_poles", forbid)
        patch.setattr(rd.RingdownRun, "run", forbid)
        patch.setattr(rd.RingdownForward, "_traced", forbid)
        patch.setattr(ringdown_blocked, "fit_window", forbid)
        patch.setattr(_ForwardReportContext, "report", forbid)
        record = rd.identification_record(result)
        assert rd.identification_record(result).series.tobytes() == record.series.tobytes()
    assert inner._report is None
    assert tuple(np.asarray(leaf).tobytes() for leaf in jax.tree_util.tree_leaves(result)) == before
    report = inner.report
    copy = record.series.copy()
    copy[:] = 0
    assert inner.report is report


def test_failed_fit_records_used_window(monkeypatch):
    captures = capture_identify(monkeypatch, fail=True)
    result = box().run(n_steps=SHORTEST["uniform"], skip_preflight=True, ringdown=spec())
    record = rd.identification_record(result)
    check_calls(record, captures)
    assert record.windows[0].usage == "used"
    assert "forced fit failure" in record.producer_status[1].reason
    assert record.producer_status[1].code is None
    assert record.windows[2].usage == "skipped"


def test_run_result_preserves_public_tuple_contract(monkeypatch):
    result, _, _ = manufactured(monkeypatch, "probes")
    ringdown = result.ringdown
    public = ("s_params", "freqs", "report", "stop", "probe_spectra")
    assert tuple(get_type_hints(rd.RingdownResult)) == public
    assert tuple(signature(rd.RingdownResult).parameters) == public
    assert len(ringdown) == 5
    assert ringdown._fields == tuple(ringdown._asdict()) == public
    s_params, freqs, report, stop, probe_spectra = ringdown
    assert (s_params, freqs, report, stop, probe_spectra) == tuple(ringdown)
    assert not hasattr(ringdown, "__dict__")
    assert "_identification_carrier" not in asdict(report)
    replacement = ringdown._replace(stop="updated")
    assert replacement.stop == "updated" and replacement.report is report
    assert rd.identification_record(result._replace(ringdown=replacement)) == rd.identification_record(result)
    with pytest.raises((TypeError, ValueError), match="_identification_carrier"):
        ringdown._replace(_identification_carrier=None)
    manual = rd.RingdownResult._make((None, None, None, None, None))
    for missing in (manual, ringdown._replace(report=replace(report))):
        with pytest.raises(ValueError, match="run identification inputs"):
            rd.identification_record(result._replace(ringdown=missing))


@pytest.mark.parametrize("transform", (jax.device_get, jax.tree_util.tree_map))
def test_run_carrier_survives_pytree_transforms(monkeypatch, transform):
    result, _, _ = manufactured(monkeypatch, "probes")
    transformed = (transform(result) if transform is jax.device_get
                   else transform(lambda x: x, result))
    assert transformed.ringdown.report is result.ringdown.report
    assert rd.identification_record(transformed).series.tobytes() == (
        rd.identification_record(result).series.tobytes())


@pytest.fixture(scope="module")
def uniform_port_results():
    sim = _box("uniform")
    common = dict(n_steps=N_SHORT["uniform"], skip_preflight=True, ringdown=rd.RingdownSpec())
    return (
        sim.run(compute_s_params=True, s_param_freqs=FREQS, **common),
        sim.forward(port_s11_freqs=FREQS, **common),
    )


@pytest.fixture(scope="module")
def graded_port_results():
    sim = _box("graded")
    freqs = _kw("graded")["port_s11_freqs"]
    common = dict(n_steps=N_SHORT["graded"], skip_preflight=True, ringdown=rd.RingdownSpec())
    return (
        sim.run(compute_s_params=True, s_param_freqs=freqs, **common),
        sim.forward(port_s11_freqs=freqs, **common),
    )


def pickle_round_trip(value):
    return pickle.loads(pickle.dumps(value))


@pytest.mark.parametrize("round_trip", (pickle_round_trip, deepcopy))
@pytest.mark.parametrize("fixture", ("uniform_port_results", "graded_port_results"))
def test_run_identification_round_trips(request, fixture, round_trip):
    result, _ = request.getfixturevalue(fixture)
    record = rd.identification_record(result)
    assert record.identification_options
    restored = round_trip(result)
    assert restored.ringdown.report._identification_carrier is not None
    for recovered in (rd.identification_record(restored), round_trip(record)):
        assert recovered == record
        assert recovered.series.tobytes() == record.series.tobytes()
        assert not recovered.series.flags.writeable


def test_run_result_pytree_paths(uniform_port_results):
    first, _ = uniform_port_results
    paths, _ = jax.tree_util.tree_flatten_with_path(
        first.ringdown, is_leaf=lambda value: not isinstance(value, rd.RingdownResult))
    assert tuple(path for path, _ in paths) == tuple(
        (jax.tree_util.GetAttrKey(name),) for name in rd.RingdownResult._fields)
    assert jax.tree_util.tree_leaves(first.ringdown.report) == [first.ringdown.report]


def test_tree_map_over_two_run_results(uniform_port_results, graded_port_results):
    r1, _ = uniform_port_results
    r2, _ = graded_port_results
    assert r1.ringdown.report is not r2.ringdown.report
    assert jax.tree_util.tree_structure(r1.ringdown) == jax.tree_util.tree_structure(r2.ringdown)
    mapped = jax.tree_util.tree_map(lambda a, b: a, r1.ringdown, r2.ringdown)
    assert mapped.report is r1.ringdown.report
    assert rd.identification_record(r1._replace(ringdown=mapped)) == rd.identification_record(r1)


@pytest.mark.parametrize(("target", "message"), (
    ("dt", "producer dt"),
    ("grid_identity", "realized grid metadata"),
    ("layout", "realized metadata is unavailable"),
    ("tables", "port sample_table weights, indices or owners"),
    ("channels", "channel layout"),
    ("calls", "identification calls"),
    ("expected", "argument freq_max"),
    ("series", "identification series shape, dtype or bytes"),
))
def test_run_carrier_refusals(uniform_port_results, target, message):
    result, _ = uniform_port_results
    carrier = result.ringdown.report._identification_carrier
    call, (shape, dtype, digest) = carrier.calls[0]
    expected = carrier.expected[0]
    if target == "dt":
        changes = {"dt": carrier.dt * 2}
    elif target == "grid_identity":
        changes = {"grid_identity": None}
    elif target == "layout":
        changes = {"layout": None}
    elif target in ("tables", "channels"):
        changes = {"layout": replace(carrier.layout, **{target: ()})}
    elif target == "calls":
        changes = {"calls": carrier.calls[1:]}
    elif target == "expected":
        arguments = dict(expected.arguments)
        arguments["freq_max"] *= 2
        changes = {"expected": (replace(expected, arguments=MappingProxyType(arguments)),
                                *carrier.expected[1:])}
    else:
        changed_digest = bytes([digest[0] ^ 1]) + digest[1:]
        changes = {"calls": ((call, (shape, dtype, changed_digest)), *carrier.calls[1:])}
    report = replace(result.ringdown.report)
    object.__setattr__(report, "_identification_carrier", replace(carrier, **changes))
    altered = result.ringdown._replace(report=report)
    with pytest.raises(ValueError, match=message):
        rd.identification_record(result._replace(ringdown=altered))


@pytest.mark.parametrize(("target", "message"), (
    ("used_columns", "callback raw channel layout"),
    ("local", "callback raw channel layout"),
    ("in_dtype", "callback raw dtype"),
    ("window_series", "callback window series bytes"),
))
def test_forward_port_recipe_refusals(monkeypatch, uniform_port_results, target, message):
    _, result = uniform_port_results
    ctx = result.ringdown._ctx
    recipe = ctx.identification_recipe
    if target == "window_series":
        rebuild = provenance._rebuild

        def changed_rebuild(lane, ports, layouts, raw, columns):
            series = rebuild(lane, ports, layouts, raw, columns)
            if len(raw) < recipe.shape[0]:
                series[0, 0] += 1
            return series

        monkeypatch.setattr(provenance, "_rebuild", changed_rebuild)
    else:
        changes = {"used_columns": (), "local": (), "in_dtype": np.dtype(np.int32)}
        monkeypatch.setattr(ctx, "identification_recipe", replace(recipe, **{target: changes[target]}))
    with pytest.raises(ValueError, match=message):
        rd.identification_record(result)


@pytest.mark.parametrize(("lane", "mode"), (("uniform", "ports"), ("uniform", "probes"), ("graded", "ports")))
def test_run_and_forward_identification_records_agree(lane, mode, request):
    if mode == "ports":
        run, forward = request.getfixturevalue(f"{lane}_port_results")
    else:
        sim = box(lane)
        common = dict(n_steps=SHORTEST[lane], skip_preflight=True, ringdown=spec())
        run, forward = sim.run(**common), sim.forward(**common)
    r_run = rd.identification_record(run)
    r_fwd = rd.identification_record(forward)
    assert r_run.channels == r_fwd.channels
    for run_window, fwd_window in zip(r_run.windows[:2], r_fwd.windows[:2], strict=True):
        assert run_window.fit_index_origin_steps == 0
        assert fwd_window.fit_index_origin_steps == fwd_window.start
        assert replace(run_window, fit_index_origin_steps=fwd_window.start) == fwd_window
    assert r_run.dt == r_fwd.dt
    run_calls = {call.window_name: call for call in r_run.identification_options}
    fwd_calls = {call.window_name: call for call in r_fwd.identification_options}
    bounds = {w.name: (w.start, w.stop) for w in r_run.windows}
    special = {"series", "n_start", "n_stop"}
    for name in ("main", "earlier_start"):
        run_call, fwd_call = run_calls[name], fwd_calls[name]
        assert run_call.callee == fwd_call.callee
        assert run_call.arguments.keys() == fwd_call.arguments.keys()
        assert {k: v for k, v in run_call.arguments.items() if k not in special} == {
            k: v for k, v in fwd_call.arguments.items() if k not in special}
        a, b = bounds[name]
        assert {k: run_call.arguments[k] for k in special} == {
            "series": provenance.SeriesReference(0, r_run.n_record), "n_start": a, "n_stop": b}
        assert {k: fwd_call.arguments[k] for k in special} == {
            "series": provenance.SeriesReference(a, b), "n_start": 0, "n_stop": b - a}
    assert r_run.series.tobytes() == r_fwd.series.tobytes()


def test_missing_or_legacy_results_refuse(concrete_probe):
    result = Result(None, np.zeros((2, 1)), None, None)
    with pytest.raises(ValueError, match="Result or ForwardResult"):
        rd.identification_record(object())
    with pytest.raises(ValueError, match="ringdown="):
        rd.identification_record(result)
    for argc in (3, 4, 5):
        legacy = rd.RingdownResult(*((None,) * argc))
        with pytest.raises(ValueError, match="run identification inputs"):
            rd.identification_record(result._replace(ringdown=legacy))
    children, ctx = concrete_probe.ringdown.tree_flatten()
    legacy_children = children[:19]
    forward = rd.RingdownForwardResult.tree_unflatten(ctx, legacy_children)
    assert forward._channel_digest is None
    with pytest.raises(ValueError, match="callback window sample bytes"):
        rd.identification_record(concrete_probe._replace(ringdown=forward))
    for digest in (np.zeros((2, 7), dtype=np.uint32), np.zeros((2, 8), dtype=np.int32),
                   np.zeros((3, 8), dtype=np.uint32)):
        forward = rd.RingdownForwardResult.tree_unflatten(ctx, (*legacy_children, digest))
        with pytest.raises(ValueError, match="callback window sample bytes"):
            rd.identification_record(concrete_probe._replace(ringdown=forward))
    manual = rd.RingdownForwardResult.tree_unflatten(None, children)
    with pytest.raises(ValueError, match="forward identification inputs"):
        rd.identification_record(concrete_probe._replace(ringdown=manual))
    with pytest.raises(ValueError, match="solver dt"):
        rd.identification_record(concrete_probe._replace(dt=None))


def test_traced_refusals(concrete_probe):
    ctx = concrete_probe.ringdown._ctx
    children, _ = concrete_probe.ringdown.tree_flatten()

    @jax.jit
    def check(k):
        changes = ((3, k, "result leaves"), (16, (k,), "realized cell widths"))
        for position, value, message in changes:
            altered = children[:position] + (value,) + children[position + 1:]
            inner = rd.RingdownForwardResult.tree_unflatten(ctx, altered)
            with pytest.raises(ValueError, match=message):
                rd.identification_record(concrete_probe._replace(ringdown=inner))
        with pytest.raises(ValueError, match="solver dt"):
            rd.identification_record(concrete_probe._replace(dt=k))
        return k

    assert check(jnp.float32(1)) == 1


def test_pytree_batch_refusal_and_indexing(concrete_probe):
    children, _ = concrete_probe.ringdown.tree_flatten()
    assert len(children) == 20
    result = jax.jit(jax.vmap(lambda _: concrete_probe))(jnp.arange(2))
    with pytest.raises(ValueError, match=r"tree_map\(lambda a: a\[i\], result\)"):
        rd.identification_record(result)
    assert result.ringdown._channel_digest.shape == (2, 2, 8)
    selected = jax.tree_util.tree_map(lambda a: a[1], result)
    assert rd.identification_record(selected).series.tobytes() == (
        rd.identification_record(concrete_probe).series.tobytes())


def float_json(value):
    return value if np.isfinite(value) else {"float64_bits": pack(">d", value).hex()}


def argument_json(value):
    if isinstance(value, provenance.SeriesReference):
        return {"series_ref": asdict(value)}
    if isinstance(value, MappingProxyType):
        return {key: argument_json(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [argument_json(item) for item in value]
    return float_json(value) if type(value) is float else value


def closed_keys(value, names):
    assert set(value) == set(names.split())


@pytest.mark.parametrize("mode", ("ports", "probes"))
def test_public_schema_json_round_trip(monkeypatch, mode):
    captures = capture_identify(monkeypatch)
    kw = dict(skip_preflight=True)
    if mode == "ports":
        result = _box("uniform").forward(n_steps=N_SHORT["uniform"], port_s11_freqs=FREQS,
                                         ringdown=rd.RingdownSpec(guard=1), **kw)
    else:
        result = box().forward(n_steps=SHORTEST["uniform"], ringdown=spec(guard=1), **kw)
    record = rd.identification_record(result)
    assert captures
    for call in record.identification_options:
        args = call.arguments
        assert set(args) == OPTIONS and type(args["series"]) is provenance.SeriesReference
        assert all(type(args[key]) is int for key in ("n_start", "n_stop"))
        assert all(type(args[key]) is float for key in ("dt", "freq_max", "guard", "sv_rel", "unit_tol"))
        assert args["guard"] == 1.0
    series = record.series.copy()
    extras = [-0.0, float("inf"), float("-inf"), unpack(">d", bytes.fromhex("7ff8000000000001"))[0]]
    series[0:len(extras), 0] = extras
    document = {f.name: getattr(record, f.name) for f in fields(record)}
    assert set(document) == TOP
    document.update(
        series=dict(dtype="float64", shape=list(series.shape), order="C",
                    values=[[float_json(value) for value in row] for row in series.tolist()]),
        channels=[asdict(row) for row in record.channels],
        windows=[asdict(row) for row in record.windows],
        identification_options=[dict(window_name=row.window_name, callee=row.callee,
                                     arguments=argument_json(row.arguments))
                                for row in record.identification_options],
        producer_status=[asdict(row) for row in record.producer_status])
    wire = json.loads(json.dumps(document, allow_nan=False))
    assert set(wire) == TOP
    assert type(wire["schema_version"]) is int and wire["schema_version"] == 1
    assert type(wire["dt"]) is float and type(wire["n_record"]) is int
    assert [w["name"] for w in wire["windows"]] == list(WINDOWS)
    assert [s["scope"] for s in wire["producer_status"]] == ["completion", *WINDOWS]
    for row in wire["channels"]:
        closed_keys(row, "column quantity unit port_id probe_ordinal component snapped_index sample_offset_steps")
        assert type(row["column"]) is int and len(row["snapped_index"]) == 3
    for row in wire["windows"]:
        closed_keys(row, "name start stop usage reason fit_index_origin_steps")
    for row in wire["producer_status"]:
        closed_keys(row, "scope availability code reason")
    closed_keys(wire["series"], "dtype shape order values")
    assert wire["series"]["shape"] == list(series.shape)
    assert (wire["series"]["dtype"], wire["series"]["order"]) == ("float64", "C")
    recovered = np.array([
        [unpack(">d", bytes.fromhex(v["float64_bits"]))[0] if isinstance(v, dict) else v
         for v in row] for row in wire["series"]["values"]], dtype=np.float64)
    assert recovered.tobytes() == series.tobytes()
    main = wire["windows"][0]
    a, b = main["start"], main["stop"]
    assert a > 0 and main["fit_index_origin_steps"] == a
    dt = wire["dt"]
    assert {(a + c["sample_offset_steps"]) * dt for c in wire["channels"]} == {
        (a + 0.5) * dt, (a + 1.0) * dt}
    assert (a - main["fit_index_origin_steps"]) * dt == 0.0
    for call in wire["identification_options"]:
        closed_keys(call, "window_name callee arguments")
        assert set(call["arguments"]) == OPTIONS
        ref = call["arguments"]["series"]
        closed_keys(ref, "series_ref")
        closed_keys(ref["series_ref"], "start stop")
    args = dict(wire["identification_options"][0]["arguments"])
    assert args.pop("series") == {"series_ref": {"start": a, "stop": b}}
    observed = next(item for item in captures if len(item["series"]) == b - a)
    assert recovered[a:b].tobytes() == observed["series"].astype(np.float64).tobytes()
    assert args == {key: value for key, value in observed.items() if key != "series"}
    assert float_json(extras[-1]) == {"float64_bits": "7ff8000000000001"}
    assert [pack(">d", recovered[i, 0]) for i in range(len(extras))] == [pack(">d", x) for x in extras]


def test_argument_defaults_preserve_recursive_types_and_float_bits(monkeypatch):
    original = rd.identify
    nonfinite = unpack(">d", bytes.fromhex("fff8000000000021"))[0]

    def identify(series, dt, n_start, n_stop, *, freq_max, guard=0.9, sv_rel=1e-6,
                 unit_tol=1e-6, options=(True, {"marker": -0.0, "payload": nonfinite})):
        return original(series, dt, n_start, n_stop, freq_max=freq_max, guard=guard,
                        sv_rel=sv_rel, unit_tol=unit_tol)

    monkeypatch.setattr(rd, "identify", identify)
    result = box().run(n_steps=SHORTEST["uniform"], skip_preflight=True, ringdown=spec())
    record = rd.identification_record(result)
    assert record.identification_options
    restored = (*pickle_round_trip(record).identification_options, *deepcopy(record).identification_options)
    for call in (*record.identification_options, *restored):
        assert set(call.arguments) == OPTIONS | {"options"}
        flags, mapping = call.arguments["options"]
        assert flags is True and isinstance(mapping, MappingProxyType)
        with pytest.raises(TypeError):
            mapping["marker"] = 1.0
        saved = json.loads(json.dumps(argument_json(call.arguments), allow_nan=False))
        assert pack(">d", saved["options"][1]["marker"]).hex() == "8000000000000000"
        assert saved["options"][1]["payload"] == {"float64_bits": "fff8000000000021"}
