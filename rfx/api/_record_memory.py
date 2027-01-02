"""The memory a record takes for its time steps, judged before the first array as long as the record exists.

The count that refuses is a lower bound: only what every run of this kind stores once per step. An
estimate that is too high can therefore never refuse a run that fits. On a CPU the process grows by far
more than that (the waveform is copied while the step compiles), so the growth measured there warns.
"""
from __future__ import annotations

import contextlib
import contextvars
from typing import Any, NamedTuple

_PARTS = (("step counter", "step_counter"), ("source waveform", "source_waveform"),
          ("probe samples", "probe_samples"))
_CPU_GROWTH_PER_STEP, _CPU_GROWTH_PER_PROBE = 65, 27
_UNKNOWN_LIMIT_FLOOR = 8e9
_LONG_RECORD = 10**8
_LOW_FREQUENCY_HZ = 1e6
_estimating = contextvars.ContextVar("rfx_record_memory_estimating", default=False)


@contextlib.contextmanager
def estimating():
    """Trace a run whose memory is being estimated: it may be meant for another machine, so only the trace is judged."""
    token = _estimating.set(True)
    try:
        yield
    finally:
        _estimating.reset(token)


class MachineMemory(NamedTuple):
    """Bytes that arrays can take at most (``limit``) and without paging (``resident``); None where unknown."""

    limit: float | None
    resident: float | None
    where: str
    host: bool = False


def _read_number(path):
    try:
        with open(path) as stream:
            text = stream.read().strip()
        return int(text) if text.isdigit() else None
    except OSError:
        return None


def _compressor_limit():
    """Bytes that macOS keeps outside plain memory at most. A waveform that is mostly zeros needs almost no disk there."""
    import ctypes
    import os
    try:
        pages, size = ctypes.c_uint64(0), ctypes.c_size_t(8)
        failed = ctypes.CDLL(None).sysctlbyname(
            b"vm.compressor.pages_compressed_limit", ctypes.byref(pages), ctypes.byref(size), None, 0)
        return None if failed or not pages.value else pages.value * os.sysconf("SC_PAGE_SIZE")
    except (AttributeError, OSError, ValueError):
        return None


def _host_memory() -> MachineMemory:
    import os
    import platform
    import shutil
    try:
        physical = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    except (AttributeError, ValueError, OSError):
        return MachineMemory(None, None, "this machine", True)
    if physical <= 0:
        return MachineMemory(None, None, "this machine", True)
    system = platform.system()
    if system != "Linux":
        try:
            paging = shutil.disk_usage(os.path.expanduser("~")).free
        except OSError:
            return MachineMemory(None, physical, "this machine", True)
        kept = _compressor_limit() if system == "Darwin" else None
        return MachineMemory(physical + (paging if kept is None else kept), physical, "this machine", True)
    swap = None
    try:
        with open("/proc/meminfo") as stream:
            for line in stream:
                if line.startswith("SwapTotal:"):
                    swap = int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    if swap is None:
        return MachineMemory(None, physical, "this machine", True)
    container = [v for v in (_read_number("/sys/fs/cgroup/memory.max"),
                             _read_number("/sys/fs/cgroup/memory/memory.limit_in_bytes")) if v]
    if container and min(container) < physical:
        extra = _read_number("/sys/fs/cgroup/memory.swap.max")
        return MachineMemory(min(container) + (swap if extra is None else min(swap, extra)),
                             min(container), "this container", True)
    return MachineMemory(physical + swap, physical, "this machine", True)


def _device_limit(device):
    """Bytes a device says arrays can take, or None where it says nothing usable."""
    import math
    from numbers import Real
    try:
        limit = (device.memory_stats() or {}).get("bytes_limit")
    except (AttributeError, RuntimeError, NotImplementedError):
        return None
    usable = isinstance(limit, Real) and not isinstance(limit, bool) and math.isfinite(limit) and float(limit) > 0
    return limit if usable else None


def machine_memory(devices=None) -> MachineMemory:
    """The memory of the devices a run uses: what a GPU reports, or the host's for a CPU."""
    import jax
    import numpy as np
    from rfx.backend import backend_class
    devices = [] if devices is None else list(np.ravel(devices))
    if not devices:
        from rfx.api._ad_memory_compiled import _default_device
        try:
            devices = [_default_device()]
        except RuntimeError:
            return MachineMemory(None, None, "the device")
    read = {backend_class(device.platform).device_memory for device in devices}
    if read == {"none"}:
        return _host_memory()
    total = 0
    for device in devices:
        limit = _device_limit(device) if read <= {"memory_stats", "memory_stats_if_available"} else None
        if limit is None:
            return MachineMemory(None, None, "the device")
        total += limit
    return MachineMemory(total, total, "the device" if len(devices) == 1 else f"the {len(devices)} devices")


def bytes_per_step(sim, *, probes=True, counter=True) -> dict[str, int]:
    """Bytes that every run of ``sim`` stores for each time step, by kind."""
    real = 8 if sim._precision == "float64" else 4
    drives = (any(getattr(p, "excite", True) and p.waveform is not None for p in sim._ports)
              or sim._tfsf is not None or any(
                  getattr(sim, name, None) for name in ("_msl_ports", "_waveguide_ports", "_coaxial_ports")))
    return {"step_counter": 4 if counter else 0, "source_waveform": real if drives else 0,
            "probe_samples": (2 if sim._precision == "mixed" else 4) * len(sim._probes) if probes else 0}


def _size(value):
    for unit, scale in (("TB", 1e12), ("GB", 1e9), ("MB", 1e6)):
        if value >= scale:
            return f"{value / scale:.3g} {unit}"
    return f"{value:.0f} bytes"


def _cause(sim, n_steps, from_periods):
    if n_steps < _LONG_RECORD:
        return ""
    freq_max = float(sim._freq_max)
    if freq_max < _LOW_FREQUENCY_HZ:
        return (f" freq_max is {freq_max:g} Hz: frequencies are in Hz, so {freq_max:g} GHz is "
                f"freq_max={freq_max * 1e9:g}.")
    return (" The length follows from num_periods / freq_max and the time step: check that every frequency "
            "is in Hz and every length in metres." if from_periods else "")


def judge_record(sim, n_steps, *, memory=None, probes=True, counter=True, from_periods=False, subject="run", other="",
                 length="n_steps="):
    """A finding where the steps alone do not fit, or None.

    Severity is ``error`` above what the machine can hold at all, and ``warning`` above its memory
    without paging or, for a large record, where the memory cannot be read.
    """
    from rfx.preflight._common import PreflightIssue
    from rfx.preflight.findings import Quantity, measured
    parts = bytes_per_step(sim, probes=probes, counter=counter)
    need = n_steps * sum(parts.values())
    memory = machine_memory() if memory is None else memory
    bound = memory.resident if memory.resident is not None else memory.limit
    grown = need if not memory.host else max(need, n_steps * (
        _CPU_GROWTH_PER_STEP + _CPU_GROWTH_PER_PROBE * (len(sim._probes) if probes else 0)))
    if grown <= (_UNKNOWN_LIMIT_FLOOR if bound is None else bound):
        return None
    refused = memory.limit is not None and need > memory.limit
    stored = ", ".join(f"{name} {parts[key]}" for name, key in _PARTS if parts[key])
    has = ("its memory cannot be read" if bound is None else
           f"{memory.where} has {_size(bound)}" + (
               f" ({_size(memory.limit)} with paging)" if memory.limit is not None and memory.limit > bound else ""))
    usual = f" and about {_size(grown)} in all" if grown > need else ""
    return PreflightIssue(measured(
        "{who}: {n_steps:.4g} time steps need at least {needed_text} for what each step stores "
        "(bytes per step: {stored}){usual}, and {has}. The mesh is not the cause.{cause} "
        "Shorten the record with {length}.{other}",
        who=subject, n_steps=Quantity(int(n_steps), "step"), needed_text=_size(need), stored=stored, usual=usual,
        has=has, cause=_cause(sim, n_steps, from_periods), other=other,
        length="n_steps= or num_periods=" if from_periods else length, freq_max=Quantity(float(sim._freq_max), "Hz"),
        needed=Quantity(int(need), "byte", None if memory.limit is None else int(memory.limit)),
        expected=Quantity(int(grown), "byte", None if bound is None else int(bound)),
        **{f"{key}_per_step": Quantity(parts[key], "byte") for _, key in _PARTS}),
        severity="error" if refused else "warning", code="record_memory", source="record_memory")


def _differentiated(value):
    import jax
    while isinstance(value, jax.core.Tracer):
        if type(value).__name__ in ("JVPTracer", "LinearizeTracer"):
            return True
        value = getattr(value, "val", None)
    return False


def judge_tape(sim, n_steps, options, memory):
    """A warning where the steps a gradient keeps are estimated above the memory, or None."""
    import jax
    import math
    import warnings
    from rfx.api._ad_memory_model import segment_counts
    from rfx.api._ad_memory_types import ADMemoryUnavailable
    from rfx.preflight._common import PreflightIssue
    from rfx.preflight.findings import Quantity, measured
    if (memory.resident is None or _estimating.get() or options.get("gradient", "autodiff") != "autodiff"
            or not any(map(_differentiated, jax.tree.leaves(
                [v for name, v in options.items() if name.endswith("_override")])))):
        return None
    grid = sim._build_nonuniform_grid() if sim._uses_nonuniform_mesh else sim._build_grid()
    warmup = options.get("n_warmup") or 0
    try:
        segments, live = segment_counts(
            n_steps, warmup, options.get("checkpoint_every"), options.get("checkpoint_segments"))
    except (ArithmeticError, TypeError, ValueError):
        return None
    kept = 400 * (n_steps - warmup) if segments is None else 1000 * segments + 400 * live
    if math.prod(grid.shape) * kept <= memory.resident:
        return None
    asked = {name: options[name] for name in (
        "checkpoint", "checkpoint_every", "checkpoint_segments", "n_warmup", "design_box", "distributed")
        if options.get(name) is not None}

    def estimate():
        """Trace a second forward where no open capture of the caller can keep its values."""
        _estimating.set(True)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return sim.estimate_ad_memory(n_steps, available_memory_gb=memory.resident / 1e9, **asked)

    try:
        found = contextvars.Context().run(estimate)
    except (ADMemoryUnavailable, NotImplementedError, ValueError, TypeError):
        return None
    need = 1e9 * (found.ad_segmented_gb if found.ad_segmented_gb is not None else found.ad_full_gb)
    if need <= memory.resident:
        return None
    return PreflightIssue(measured(
        "forward: the gradient over {n_steps:.4g} time steps is estimated to need {needed_text}, {step_text} for "
        "each step it keeps, and {where} has {memory_text}. Use checkpoint_every= (plan_ad_memory() proposes one) "
        "or fewer steps.",
        n_steps=Quantity(int(n_steps), "step"), needed_text=_size(need), step_text=_size(found.tape_step_bytes),
        where=memory.where, memory_text=_size(memory.resident),
        tape_per_step=Quantity(int(found.tape_step_bytes), "byte"),
        expected=Quantity(int(need), "byte", int(memory.resident))),
        severity="warning", code="gradient_memory", source="record_memory")


def admit_record(sim, *, mode, plan, options):
    """Refuse a run whose steps alone exceed the memory; warn where that is likely but not certain."""
    if options.get("until_identified"):
        return
    if _estimating.get():
        return _admit_estimate(options["n_steps"])
    from rfx.stepping.step_count import uniform_steps_for_periods
    from rfx.stepping.rank import _staged_by_enclosing_program
    decay = options.get("until_decay") is not None
    n_steps = options["decay_max_steps"] if decay else plan.n_steps
    if n_steps is None:
        n_steps = uniform_steps_for_periods(sim._build_grid(), sim._stencil_order, options["num_periods"])
    n_steps = int(n_steps)
    memory = machine_memory(options.get("devices"))
    finding = judge_record(
        sim, n_steps, memory=memory, counter=not decay, subject=mode,
        probes=not decay and options.get("emit_time_series", True) and not _staged_by_enclosing_program(),
        from_periods=not decay and options.get("n_steps") is None, length="decay_max_steps=" if decay else "n_steps=")
    if finding is None and mode == "forward":
        finding = judge_tape(sim, n_steps, options, memory)
    _deliver(finding)


def _admit_estimate(n_steps):
    """Refuse an estimate whose own trace cannot fit: it builds the source waveform of every step on this host."""
    from rfx.preflight._common import PreflightIssue
    from rfx.preflight.findings import Quantity, measured
    memory = _host_memory()
    need = int(n_steps or 0) * _CPU_GROWTH_PER_STEP
    if memory.limit is None or memory.resident is None or need <= memory.resident:
        return
    _deliver(PreflightIssue(measured(
        "estimating the memory of {n_steps:.4g} time steps builds their source waveform on this host: about {needed_text}, "
        "and {where} has {memory_text}. Estimate a shorter record: what one step keeps does not depend on the length.",
        n_steps=Quantity(int(n_steps), "step"), needed_text=_size(need), where=memory.where, memory_text=_size(memory.resident),
        needed=Quantity(need, "byte", int(memory.resident))),
        severity="error" if need > memory.limit else "warning", code="record_memory", source="record_memory"))


def admit_steps(sim, n_steps, *, subject, from_periods):
    """The same refusal for an S-matrix entry that steps the model itself: at least a counter and a waveform."""
    _deliver(judge_record(sim, int(n_steps), probes=False, subject=subject, from_periods=from_periods))


def _deliver(finding):
    if finding is None:
        return
    if finding.severity == "error":
        from rfx.errors import RfxRefusal
        error: Any = RfxRefusal(str(finding))
        error.diagnostics = (finding.diagnostic,)
        raise error
    import warnings
    from rfx._warning_origin import user_stacklevel
    from rfx.errors import ConfigurationWarning
    warnings.warn(str(finding), ConfigurationWarning, stacklevel=user_stacklevel())


def preflight_record(sim, n_steps=None):
    """The same judgement for ``preflight()``: of ``n_steps``, or of the default length of ``run()``."""
    import inspect
    from rfx.preflight._common import PreflightIssue
    from rfx.stepping.step_count import steps_for_periods, uniform_steps_for_periods
    given = n_steps is not None
    if not given:
        periods = inspect.signature(type(sim).run).parameters.get("num_periods")
        grid = sim._campaign_ctx().grid
        if periods is None or grid is None:
            return None
        with contextlib.suppress(NotImplementedError, TypeError, ValueError):
            n_steps = (steps_for_periods(grid.dt, sim._freq_max, periods.default) if sim._uses_nonuniform_mesh else
                       uniform_steps_for_periods(grid, sim._stencil_order, periods.default))
        if n_steps is None:
            return None
    finding = judge_record(sim, int(n_steps), from_periods=not given,
                           subject="run" if given else "run() at its default length",
                           other="" if given else " preflight(n_steps_for_memory=) judges the length you will run.")
    if finding is not None and not given and finding.severity == "error":
        finding = PreflightIssue(finding, severity="warning", code=finding.code, source=finding.source)
    return finding
