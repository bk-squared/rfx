"""Prepared uniform loops and interval execution with global input indices."""

from __future__ import annotations

from typing import TYPE_CHECKING, Callable, NamedTuple

from functools import partial

import jax
import jax.numpy as jnp

from rfx._internal import _realized
from rfx._internal._uniform_specs import (
    DesignBoxSpec, DesignOccupancySpec, ProbeSpec, SimResult, SnapshotSpec, SourceSpec,
    _StepContext,
)
from rfx.boundaries.axes import resolve_cpml_axes
from rfx.core.drives import StepDrives
from rfx.core.jax_utils import eager_setup
from rfx.core.yee import MaterialArrays
from rfx.grid import Grid
from rfx.measurement import init_uniform_records, uniform_records
from rfx.measurement.accumulators import plane_result, plane_sums, flux_result, stored
from rfx.stepping.plane_blocks import plane_scan
from rfx.measurement.coax_port import init_coax_records, coax_records
from rfx.measurement.line_records import init_line_records, line_records
from rfx.measurement.plane_records import init_plane_records
from rfx.model.source_coefficients import shared_drive_table
from rfx.model.waveguide_aperture import validate_uniform_waveguide_ports
from rfx.measurement.cut_fields import stored_sources
from rfx.snapshots import admit_uniform_snapshot, plan_snapshot_pieces, snapshot_axes, snapshot_extractor

from .remat import active_levels, checkpoint_lengths, segment_length, segmented_scan
from .scan import recorded_scan, split_steps, step_scan

if TYPE_CHECKING:
    from numpy.typing import DTypeLike
    from rfx.measurement.energy_windows import EnergyPlan
    from rfx.measurement.cut_fields import CutReadout
    from rfx.stepping.vector_pad import PadPlan


class UniformLoop(NamedTuple):
    """Prepared scan operands, execution options and physical result metadata."""

    grid: Grid
    n_steps: int
    dt: float
    carry_init: dict
    xs: tuple
    step_fn: Callable
    step_ctx: _StepContext
    make_recorder: Callable
    pad: PadPlan | None
    trace_probes: tuple
    gradient: str
    checkpoint: bool
    checkpoint_segments: int | None
    report_every: int | None
    report_label: str
    stop_fn: Callable | None
    stop_interval: int
    snapshot: SnapshotSpec | None
    snap_interval: int
    snap_components: tuple
    snap_by_block: bool
    late_snapshot: bool
    use_snapshot: bool
    use_wire_sparams: bool
    use_wire_refplanes: bool
    use_waveguide_ports: bool
    use_dft_planes: bool
    use_flux_monitors: bool
    wire_sparam_meta: tuple
    lumped_sparam_meta: tuple
    wire_refplane_meta: tuple
    waveguide_meta: tuple
    dft_planes: list
    flux_monitors: list
    return_state: bool
    measurement: object
    ntff: object
    current_moments: object
    energy_plan: EnergyPlan | None
    checkpoint_every: int | tuple[int, ...] | None = None
    cut_readout: CutReadout | None = None


def admit_uniform_checkpoint_every(every, *, checkpoint_segments, gradient, snapshot,
                                   report_every=None, stop_fn=None):
    """Validate the uniform segment lengths before planning records or taking a step."""
    if every is None:
        return None
    if checkpoint_segments is not None:
        raise ValueError("checkpoint_every and checkpoint_segments are mutually exclusive")
    try:
        lengths = checkpoint_lengths(every if isinstance(every, tuple) else (every,))
    except ValueError as exc:
        raise ValueError(f"Invalid checkpoint_every: {exc}") from exc
    if gradient == "adjoint":
        raise NotImplementedError("checkpoint_every is incompatible with gradient='adjoint'")
    for name, value in (("snapshot", snapshot), ("report_every", report_every), ("stop_fn", stop_fn)):
        if value is not None:
            raise NotImplementedError(f"Uniform checkpoint_every does not support {name}")
    return lengths


def prepare_uniform(
    _build_step_setup: Callable, make_core_step: Callable, drive_layout: Callable, recorded_scan: Callable,
    grid: Grid,
    materials: MaterialArrays,
    n_steps: int,
    *,
    boundary: str = "pec",
    cpml_axes: str | None = None,
    pec_axes: str | None = None,
    periodic: tuple[bool, bool, bool] | None = None,
    debye: tuple | None = None,
    lorentz: tuple | None = None,
    tfsf: tuple | None = None,
    _feature_tfsf: bool = False,
    sources: list[SourceSpec] | None = None,
    probes: list[ProbeSpec] | None = None,
    dft_planes: list | None = None,
    flux_monitors: list | None = None,
    waveguide_ports: list | None = None,
    ntff: object | None = None,
    current_moments: object | None = None,
    snapshot: SnapshotSpec | None = None,
    checkpoint: bool = False,
    gradient: str = "autodiff",
    checkpoint_segments: int | None = None,
    checkpoint_every: int | tuple[int, ...] | None = None,
    aniso_eps: tuple | None = None,
    aniso_inv_eps: tuple | None = None,
    aniso_inv_eps_smooth: bool = False,
    subpixel_smoothing: object = False,
    pec_mask: object | None = None,
    pec_sheets: object = (),
    pec_wires: object = (),
    pec_edge_masks: object | None = None,
    pec_occupancy: object | None = None,
    conformal_weights: tuple | None = None,
    wire_port_sparams: list | None = None,
    lumped_port_sparams: list | None = None,
    wire_refplane_sparams: list | None = None,
    lumped_rlc: list | None = None,
    kerr_chi3: jnp.ndarray | None = None,
    field_dtype: DTypeLike | None = None,
    return_state: bool = True,
    mag_sources: list | None = None,
    stencil_order: int = 2,
    report_every: int | None = None,
    report_label: str = "",
    sheet_impedance: object | None = None,
    design_box: DesignBoxSpec | None = None,
    design_occupancy: DesignOccupancySpec | None = None,
    stop_fn: Callable | None = None,
    stop_interval: int = 250,
    record_dft: bool | tuple[bool, ...] = False,
    port_record_specs: tuple | None = None,
    energy_plan: EnergyPlan | None = None,
    measurement: object | None = None,
) -> UniformLoop:
    """Build the uniform step, observations and source rows without scanning."""
    lengths = admit_uniform_checkpoint_every(
        checkpoint_every, checkpoint_segments=checkpoint_segments, gradient=gradient,
        snapshot=snapshot, report_every=report_every, stop_fn=stop_fn)
    nested = bool(lengths) and bool(active_levels(n_steps, lengths))
    cpml_axes = resolve_cpml_axes(grid, cpml_axes)
    sources = stored_sources(sources or [], materials, conformal_weights)
    probes = probes or []
    dft_planes = dft_planes or []
    flux_monitors = flux_monitors or []
    waveguide_ports = waveguide_ports or []
    validate_uniform_waveguide_ports(grid, waveguide_ports, pec_axes, periodic)
    wire_port_sparams = wire_port_sparams or []
    lumped_port_sparams = lumped_port_sparams or []
    wire_refplane_sparams = wire_refplane_sparams or []
    lumped_rlc = lumped_rlc or []
    mag_sources = mag_sources or []

    if gradient not in ("autodiff", "adjoint"):
        raise ValueError("gradient must be 'autodiff' or 'adjoint'")

    if isinstance(materials, list):
        materials = materials.pop()
    _setup = _build_step_setup(
        n_steps=n_steps,
        measurement=measurement,
        grid=grid,
        materials=materials,
        boundary=boundary,
        cpml_axes=cpml_axes,
        pec_axes=pec_axes,
        periodic=periodic,
        debye=debye,
        lorentz=lorentz,
        tfsf=tfsf, _feature_tfsf=_feature_tfsf,
        sources=sources,
        probes=probes,
        dft_planes=dft_planes,
        flux_monitors=flux_monitors,
        waveguide_ports=waveguide_ports,
        ntff=ntff,
        current_moments=current_moments,
        aniso_eps=aniso_eps,
        aniso_inv_eps=aniso_inv_eps,
        aniso_inv_eps_smooth=aniso_inv_eps_smooth,
        subpixel_smoothing=subpixel_smoothing,
        pec_mask=pec_mask,
        pec_sheets=pec_sheets,
        pec_wires=pec_wires,
        pec_edge_masks=pec_edge_masks,
        pec_occupancy=pec_occupancy,
        conformal_weights=conformal_weights,
        wire_port_sparams=wire_port_sparams,
        lumped_port_sparams=lumped_port_sparams,
        wire_refplane_sparams=wire_refplane_sparams,
        lumped_rlc=lumped_rlc,
        kerr_chi3=kerr_chi3,
        field_dtype=field_dtype,
        mag_sources=mag_sources,
        stencil_order=stencil_order,
        sheet_impedance=sheet_impedance,
        design_box=design_box,
        design_occupancy=design_occupancy,
        gradient=gradient,
    )
    carry_init = _setup.carry_init
    init_coax_records(carry_init, measurement, n_steps)
    init_line_records(carry_init, measurement, n_steps)
    init_plane_records(carry_init, dft_planes, record_dft, n_steps)
    init_uniform_records(carry_init, n_steps, wire_port_sparams, lumped_port_sparams, wire_refplane_sparams, field_dtype, port_record_specs)
    dt = _setup.dt
    periodic = _setup.periodic
    waveguide_meta = _setup.waveguide_meta
    wire_sparam_meta = _setup.wire_sparam_meta
    lumped_sparam_meta = _setup.lumped_sparam_meta
    wire_refplane_meta = _setup.wire_refplane_meta
    flux_meta = _setup.flux_meta_11
    use_snapshot = snapshot is not None
    use_flux_monitors = len(flux_monitors) > 0
    use_wire_sparams = len(wire_port_sparams) > 0
    use_wire_refplanes = len(wire_refplane_sparams) > 0
    use_dft_planes = len(dft_planes) > 0
    use_waveguide_ports = len(waveguide_ports) > 0

    _ctx = _setup.ctx_kwargs

    from rfx.stepping import vector_pad
    plan = vector_pad.uniform_plan(grid, _setup.periodic, unsupported=vector_pad.uniform_unsupported(
        _ctx, stencil_order=stencil_order, field_dtype=carry_init["fdtd"].ex.dtype))
    _pad = plan if plan.active else None
    if _pad is not None:
        carry_init = vector_pad.pad_carry(carry_init, _pad)

    if use_snapshot:
        snap_interval = admit_uniform_snapshot(snapshot, n_steps,
            checkpoint_segments=checkpoint_segments, stop_fn=stop_fn, gradient=gradient)
        snap_components = tuple(snapshot.components)
        _take_snapshot = vector_pad.physical_reader(snapshot_extractor(snapshot), _pad)
    else:
        snap_interval = 1
        snap_components = ()
        _take_snapshot = None
    snap_in_body = use_snapshot and snap_interval == 1
    snap_by_block = use_snapshot and snap_interval > 1

    if _realized.ACTIVE is not None:
        _realized.sources(grid, materials, sources, "uniform.sources")
    src_waveforms, src_shared = shared_drive_table([s.waveform for s in sources], _setup.src_meta, n_steps,
        occupancy=pec_occupancy, periodic=periodic,
        sheet_edge_masks=_ctx["pec_static_edge_masks"],
        design=design_occupancy, shape=grid.shape,
        keep=_ctx["materials"].edge_keep, dtype=field_dtype or jnp.float32)

    mag_src_waveforms, mag_shared = shared_drive_table(
        [s.waveform for s in mag_sources or ()], _setup.mag_src_meta, n_steps, dtype=field_dtype or jnp.float32)

    _step_ctx = _StepContext(
        port_record_specs=port_record_specs,
        **_setup.ctx_kwargs,
        drives=StepDrives(
            drive_layout(_setup.src_meta, src_waveforms.dtype, carried=_setup.src_carried, shared=src_shared),
            drive_layout(_setup.mag_src_meta, mag_src_waveforms.dtype, shared=mag_shared)),
        use_snapshot=snap_in_body,
        use_monitor=False,
        use_flux_window=True,
        flux_meta=flux_meta if use_flux_monitors else (),
        monitor_component="ez",
        mon_idx=None,
        snapshot_extractor=_take_snapshot if snap_in_body else None,
        pad_plan=_pad,
        recompute_kerr=not (checkpoint and checkpoint_segments is None and not nested),
    )
    options = {} if measurement is None else dict(measurement=measurement, dtype=carry_init["fdtd"].ex.dtype)
    if _step_ctx.use_debye or _step_ctx.use_lorentz:
        options["pole_states"] = carry_init
    from rfx.stepping.loop_constants import default_gpu_gradient, gradient_operands
    if default_gpu_gradient(checkpoint, _step_ctx, _step_ctx.materials, carry_init["fdtd"].ex.dtype):
        from dataclasses import replace

        from rfx.stepping.uniform_setup import core_step_invariants

        invariants = core_step_invariants(_step_ctx, **options)
        kernel = invariants["ctx"]
        kernel, operands = gradient_operands(kernel, kernel.materials, invariants)
        invariants["ctx"] = replace(kernel, materials=operands)
        _core_step = make_core_step(_step_ctx, invariants=invariants)
        checkpoint = False
    else:
        _core_step = make_core_step(_step_ctx, **options)
        checkpoint = bool(checkpoint)
    from rfx.model.materials import kernel_context
    if gradient != "adjoint":
        _step_ctx = kernel_context(_step_ctx)
        _setup.ctx_kwargs["materials"] = _step_ctx.materials
        materials = _step_ctx.materials

    def step_fn(carry, xs):
        _step_idx, src_vals, mag_src_vals = xs
        new_carry, probe_out, extras = _core_step(
            carry, _step_idx, src_vals, mag_src_vals)
        if snap_in_body:
            output = (probe_out, extras["snap_fields"])
        else:
            output = (probe_out,)
        return new_carry, output

    def _make_full_recorder(body):
        """``record(carry, xs_seg, lo)``: scan ``xs_seg`` (global steps
        ``lo, lo+1, ...``) with ``body`` and take a frame after every step
        whose completed-step count is a multiple of ``snap_interval``.

        The steps run as the pieces :func:`rfx.snapshots.plan_snapshot_pieces`
        lays out, in step order:

        * ``plain`` -- a scan of ``body``, with the frame read from the carry
          when the piece ends on a multiple;
        * ``blocks`` -- a scan over blocks of ``snap_interval`` steps whose
          body is an inner scan of ``body`` followed by the frame read from
          the carry;
        * ``rec`` -- a scan of ``body`` over two or three steps that also
          outputs each step's frame, of which the rows ending on a multiple
          are kept.

        A one-step plain piece never runs on its own (XLA inlines a loop that
        runs once, and the inlined step moved the last bit of Ex/Ey on a PEC
        box): the planner joins it with ONE step of a neighbour into a
        ``rec`` piece, so at most three frames exist before the unwanted ones
        are dropped, whatever the interval. Every piece calls the same
        ``body`` on the same ``xs`` rows in the same order, inside a loop of
        at least two steps, so the carry is the one a single scan produces;
        the probe rows are joined back in step order. Returns
        ``(carry, (probe_rows, [frames per component]))``, the output layout
        of the ``interval == 1`` path. A segment of one step is run as the
        one-step scan the unchunked path would also run.

        The block and recording bodies are built once per ``body`` so
        repeated calls (one per ``report_every`` chunk) reuse their traces
        and compiled executables.
        """
        m = snap_interval

        def block_body(c, block_xs):
            c, (p,) = step_scan(body, c, block_xs)
            return c, (p, _take_snapshot(c["fdtd"]))

        def rec_body(c, x):
            c, (p,) = body(c, x)
            return c, (p, _take_snapshot(c["fdtd"]))

        def record(carry, xs_seg, lo):
            n = int(jax.tree_util.tree_leaves(xs_seg)[0].shape[0])
            probe_parts, frame_parts = [], []
            for piece in plan_snapshot_pieces(n, lo, m):
                a, b = piece.start, piece.start + piece.length
                rows = jax.tree_util.tree_map(lambda x: x[a:b], xs_seg)
                if piece.kind == "plain":
                    carry, (p,) = recorded_scan(body, carry, rows)
                    probe_parts.append(p)
                    if piece.frame_rows:
                        frame_parts.append(
                            [f[None] for f in _take_snapshot(carry["fdtd"])])
                elif piece.kind == "blocks":
                    nb = piece.length // m
                    blocks = jax.tree_util.tree_map(
                        lambda x: x.reshape(nb, m, *x.shape[1:]), rows)
                    carry, (p, f) = recorded_scan(block_body, carry, blocks)
                    probe_parts.append(p.reshape(nb * m, *p.shape[2:]))
                    frame_parts.append(list(f))
                else:
                    carry, (p, f) = recorded_scan(rec_body, carry, rows)
                    probe_parts.append(p)
                    if piece.frame_rows:
                        idx = jnp.asarray(piece.frame_rows, dtype=jnp.int32)
                        frame_parts.append([ff[idx] for ff in f])

            if not probe_parts:
                carry, (p,) = recorded_scan(body, carry, xs_seg)
                probe_parts.append(p)
            probes = (probe_parts[0] if len(probe_parts) == 1
                      else jnp.concatenate(probe_parts, axis=0))
            if frame_parts:
                frames = [
                    parts[0] if len(parts) == 1
                    else jnp.concatenate(parts, axis=0)
                    for parts in zip(*frame_parts)]
            else:
                frames = [
                    jnp.zeros((0,) + s.shape, s.dtype)
                    for s in jax.eval_shape(_take_snapshot, carry["fdtd"])]
            return carry, (probes, frames)

        return record

    late_snapshot = snapshot is not None and snapshot.start_step > 0
    if late_snapshot:
        from rfx.stepping.snapshot_window import window_recorder

        def _make_window_recorder(body):
            return window_recorder(body, _take_snapshot, snapshot)

        _make_recorder = _make_window_recorder
    else:
        _make_recorder = _make_full_recorder

    from rfx.measurement.cut_fields import CutReadout
    xs = (eager_setup(lambda xp: xp.arange(n_steps, dtype=jnp.int32)), src_waveforms, mag_src_waveforms)
    if energy_plan is not None:
        step_fn, xs = energy_plan.attach(step_fn, carry_init, xs, materials.components)
    return UniformLoop(
        grid=grid, n_steps=n_steps, dt=dt, carry_init=carry_init, xs=xs,
        step_fn=step_fn, step_ctx=_step_ctx, make_recorder=_make_recorder, pad=_pad,
        trace_probes=(_step_ctx.materials, pec_mask, pec_edge_masks, pec_occupancy,
                      kerr_chi3, debye, lorentz, tfsf),
        gradient=gradient, checkpoint=checkpoint, checkpoint_segments=checkpoint_segments,
        checkpoint_every=checkpoint_every if nested else None,
        report_every=report_every, report_label=report_label,
        stop_fn=stop_fn, stop_interval=stop_interval,
        snapshot=snapshot, snap_interval=snap_interval, snap_components=snap_components,
        snap_by_block=snap_by_block, late_snapshot=late_snapshot, use_snapshot=use_snapshot,
        use_wire_sparams=use_wire_sparams, use_wire_refplanes=use_wire_refplanes,
        use_waveguide_ports=use_waveguide_ports, use_dft_planes=use_dft_planes,
        use_flux_monitors=use_flux_monitors,
        wire_sparam_meta=wire_sparam_meta, lumped_sparam_meta=lumped_sparam_meta,
        wire_refplane_meta=wire_refplane_meta, waveguide_meta=waveguide_meta,
        dft_planes=dft_planes, flux_monitors=flux_monitors, return_state=return_state,
        measurement=measurement, ntff=ntff, current_moments=current_moments,
        energy_plan=energy_plan, cut_readout=CutReadout.of(_step_ctx.materials, probes),
    )


def scan_uniform(
    loop: UniformLoop, xs: tuple, recorded_scan: Callable, scan_with_progress: Callable,
) -> tuple[dict, tuple]:
    """Advance the prepared uniform scan and return its allocated carry."""
    grid, n_steps, dt = loop.grid, loop.n_steps, loop.dt
    step_fn, carry_init = loop.step_fn, loop.carry_init
    _step_ctx, _make_recorder = loop.step_ctx, loop.make_recorder
    gradient = loop.gradient
    checkpoint, checkpoint_segments = loop.checkpoint, loop.checkpoint_segments
    report_every, report_label = loop.report_every, loop.report_label
    stop_fn, stop_interval = loop.stop_fn, loop.stop_interval
    snapshot, use_snapshot = loop.snapshot, loop.use_snapshot
    snap_interval, snap_by_block = loop.snap_interval, loop.snap_by_block
    late_snapshot = loop.late_snapshot
    use_wire_sparams, wire_sparam_meta = loop.use_wire_sparams, loop.wire_sparam_meta

    if stop_fn is not None and (use_snapshot or checkpoint_segments is not None):
        raise NotImplementedError(
            "run(stop_fn=...) ends the record at a step chosen during the run; "
            "a snapshot's frame axes and checkpoint_segments' segment lengths "
            "are fixed from n_steps before it.")

    if (loop.checkpoint_every is not None or gradient == "adjoint" or checkpoint_segments is not None
            or stop_fn is not None or report_every is not None or snap_by_block or late_snapshot):
        carry_init = stored(carry_init)
    if loop.checkpoint_every is not None:
        return segmented_scan(step_fn, carry_init, xs, loop.checkpoint_every, scan=recorded_scan)
    if gradient == "adjoint":
        if snapshot is not None or stop_fn is not None or report_every is not None:
            raise NotImplementedError(
                "gradient='adjoint' does not support snapshots, stopping or progress")
        from rfx.stepping.adjoint_scan import design_adjoint_scan
        final_carry, outputs = design_adjoint_scan(_step_ctx, carry_init, xs)
    elif checkpoint_segments is None:
        body = jax.checkpoint(step_fn) if checkpoint else step_fn
        if stop_fn is not None:
            from types import SimpleNamespace

            from rfx.stepping.progress import concat_chunks

            def _after_chunk(done, carry, chunk_outputs):
                def peek():
                    from rfx.measurement.port_records import recorded_drive
                    (series,) = concat_chunks(chunk_outputs)
                    if loop.cut_readout is not None:
                        series = loop.cut_readout.series(series)
                    wps = (tuple((recorded_drive(m, int(done)), a) for m, a in
                                 zip(wire_sparam_meta, carry["wire_sparam_accs"]))
                           if use_wire_sparams else None)
                    return SimpleNamespace(time_series=series,
                                           wire_port_sparams=wps,
                                           grid=grid, dt=dt)
                return bool(stop_fn(int(done), peek))

            final_carry, outputs = scan_with_progress(
                body, carry_init, xs,
                n_steps=n_steps,
                report_every=report_every,
                label=report_label,
                trace_probes=loop.trace_probes,
                stop_fn=_after_chunk,
                chunk=int(stop_interval),
            )
        elif report_every is None and (snap_by_block or late_snapshot):
            final_carry, outputs = _make_recorder(body)(carry_init, xs, 0)
        elif report_every is None:
            final_carry, outputs = plane_scan(body, carry_init, xs, _step_ctx.dft_meta, _step_ctx.dt, loop.trace_probes)
        else:
            final_carry, outputs = scan_with_progress(
                body, carry_init, xs,
                n_steps=n_steps,
                report_every=report_every,
                label=report_label,
                trace_probes=loop.trace_probes,
                chunk_scan=(_make_recorder(body) if snap_by_block or late_snapshot else None),
            )
    else:
        if report_every is not None:
            raise NotImplementedError(
                "report_every is not supported together with "
                "checkpoint_segments: segmented checkpointing is itself a "
                "scan-of-scans whose segment boundaries pin the AD "
                "rematerialisation points, and host-side progress chunking "
                "would have to cut the same axis. Progress reporting is a "
                "forward-only feature — drop checkpoint_segments for a "
                "monitored forward solve, or drop report_every for the "
                "memory-limited gradient solve."
            )
        if isinstance(checkpoint_segments, tuple):
            raise ValueError("uniform_loop checkpoint_segments must be an int. Use checkpoint_every for levels.")
        s = segment_length(n_steps, checkpoint_segments)
        K = n_steps // s
        if snap_by_block and s % snap_interval != 0:
            raise ValueError(
                f"snapshot interval={snap_interval} does not divide the "
                f"checkpoint segment length n_steps/checkpoint_segments="
                f"{n_steps}/{K}={s}: every segment must record the same "
                f"number of frames. Pick an interval that divides {s}, or a "
                f"checkpoint_segments whose segment length is a multiple of "
                f"{snap_interval}.")
        xs_segmented = jax.tree_util.tree_map(
            lambda a: a.reshape(K, s, *a.shape[1:]), xs)

        _record_segment = _make_recorder(step_fn) if snap_by_block else None

        def segment_body(carry, seg_xs):
            if snap_by_block:
                return _record_segment(carry, seg_xs, 0)
            new_carry, seg_outputs = step_scan(step_fn, carry, seg_xs)
            return new_carry, seg_outputs

        seg_body_ckpt = jax.checkpoint(segment_body, prevent_cse=False)
        final_carry, seg_outputs = recorded_scan(
            seg_body_ckpt, carry_init, xs_segmented)
        outputs = jax.tree_util.tree_map(
            lambda a: a.reshape(a.shape[0] * a.shape[1], *a.shape[2:]),
            seg_outputs)
    return final_carry, outputs


def assemble_uniform(
    loop: UniformLoop, final_carry: dict, outputs: tuple, result_type: Callable,
) -> SimResult:
    """Assemble the uniform result from a carry on the physical grid."""
    grid, n_steps, dt = loop.grid, loop.n_steps, loop.dt
    snapshot, use_snapshot = loop.snapshot, loop.use_snapshot
    snap_interval, snap_components = loop.snap_interval, loop.snap_components
    use_dft_planes, dft_planes = loop.use_dft_planes, loop.dft_planes
    use_flux_monitors, flux_monitors = loop.use_flux_monitors, loop.flux_monitors
    use_waveguide_ports, waveguide_meta = loop.use_waveguide_ports, loop.waveguide_meta
    use_wire_refplanes, wire_refplane_meta = loop.use_wire_refplanes, loop.wire_refplane_meta
    wire_sparam_meta, lumped_sparam_meta = loop.wire_sparam_meta, loop.lumped_sparam_meta
    _step_ctx, stop_fn = loop.step_ctx, loop.stop_fn
    measurement, return_state = loop.measurement, loop.return_state
    ntff, current_moments = loop.ntff, loop.current_moments

    if use_snapshot:
        time_series = outputs[0]
        snapshots = {comp: outputs[1][i]
                     for i, comp in enumerate(snap_components)}
        snap_axes = snapshot_axes(grid, snapshot, n_steps, dt=dt)
        for comp in snap_components:
            n_frames = int(snapshots[comp].shape[0])
            if n_frames != len(snap_axes[comp].steps):
                raise RuntimeError(
                    f"snapshot {comp!r} recorded {n_frames} frames, expected "
                    f"{len(snap_axes[comp].steps)} for n_steps={n_steps}, "
                    f"interval={snap_interval}")
    else:
        time_series = outputs[0]
        snapshots = None
        snap_axes = None

    final_dft_planes = None
    if use_dft_planes:
        final_dft_planes = tuple(
            plane_result(probe, total)
            for probe, total in zip(dft_planes, plane_sums(
                final_carry["dft_planes"], _step_ctx.dft_meta, dt, final_carry["fdtd"].step))
        )

    plane_records = final_carry.get("dft_time_records", ())
    if loop.cut_readout is not None:
        time_series = loop.cut_readout.series(time_series)
        final_dft_planes = loop.cut_readout.planes(final_dft_planes)
        plane_records = loop.cut_readout.plane_records(plane_records, final_dft_planes)
        snapshots = loop.cut_readout.snapshots(snapshots, snapshot)

    final_flux_monitors = None
    if use_flux_monitors:
        final_flux_monitors = tuple(
            flux_result(fm, tuple(a[0] for a in accs))
            for fm, accs in zip(flux_monitors, final_carry["flux_monitors"])
        )

    final_waveguide_ports = None
    if use_waveguide_ports:
        final_waveguide_ports = tuple(
            cfg_meta._replace(
                dt=float(dt),
                v_probe_t=accs[0],
                v_ref_t=accs[1],
                i_probe_t=accs[2],
                i_ref_t=accs[3],
                v_inc_t=accs[4],
                n_steps_recorded=accs[5],
            )
            for cfg_meta, accs in zip(waveguide_meta, final_carry["waveguide_port_accs"])
        )

    from rfx.measurement.port_records import pack_port_records
    final_wire_sparams, final_lumped_sparams = pack_port_records(
        ('wire',) * len(wire_sparam_meta) + ('lumped',) * len(lumped_sparam_meta),
        final_carry.get("wire_sparam_accs", ()) + final_carry.get("lumped_sparam_accs", ()),
        wire_sparam_meta + lumped_sparam_meta,
        n_steps=int(final_carry["fdtd"].step) if stop_fn is not None else None)

    final_wire_refplanes = None
    if use_wire_refplanes:
        final_wire_refplanes = tuple(
            (rp_meta, accs)
            for rp_meta, accs in zip(wire_refplane_meta,
                                     final_carry["wire_refplane_accs"])
        )

    return result_type(
        energy_windows=loop.energy_plan.result(final_carry) if loop.energy_plan is not None else None,
        state=final_carry["fdtd"] if return_state else None,
        time_series=time_series,
        ntff_data=final_carry.get("ntff"),
        dft_planes=final_dft_planes,
        flux_monitors=final_flux_monitors,
        waveguide_ports=final_waveguide_ports,
        wire_port_sparams=final_wire_sparams,
        lumped_port_sparams=final_lumped_sparams,
        coax_sparam_accs=final_carry.get("coax_sparam_accs"),
        sparam_time_records=uniform_records(final_carry, _step_ctx, int(final_carry["fdtd"].step) if stop_fn is not None else None) + coax_records(final_carry, measurement, int(final_carry["fdtd"].step) if stop_fn is not None else None)
        + line_records(final_carry, measurement, int(final_carry["fdtd"].step) if stop_fn is not None else None),
        dft_time_records=tuple(r[:int(final_carry["fdtd"].step)] if stop_fn is not None else r
                                for r in plane_records if r is not None),
        snapshots=snapshots,
        ntff_box=ntff,
        grid=grid,
        wire_refplane_sparams=final_wire_refplanes,
        snapshot_axes=snap_axes,
        dt=dt,
        current_moment_data=final_carry.get("current_moments"),
        current_moment_monitor=current_moments,
        adjoint_settling=final_carry.get("adjoint_settling"),
    )


def _counted_step(template, body, full, inputs):
    """The step of a one-row ``inputs``, with invariant coefficient arithmetic outside the single iteration."""
    empty = jax.tree_util.tree_map(lambda a: jnp.zeros(a.shape[1:], a.dtype), template)
    x = jax.tree_util.tree_map(lambda a: a[0], inputs)

    def once(args):
        remaining, carry, _ = args
        return (remaining - 1, *body(carry, x))

    count = jax.lax.optimization_barrier(jnp.int32(1))
    _, final, outputs = jax.lax.while_loop(lambda args: args[0] > 0, once, (count, full, empty))
    return final, jax.tree_util.tree_map(lambda a: a[None], outputs)


def make_segment_scan(jaxpr, output_tree, template):
    """Specialize on the staged kernel and shapes, independent of the cursor."""
    def scan(consts, full, inputs, *, checkpoint):
        def step(carry, x):
            result = jax.core.eval_jaxpr(jaxpr, consts,
                                         *jax.tree_util.tree_leaves((carry, x)))
            return jax.tree_util.tree_unflatten(output_tree, result)

        body = jax.checkpoint(step) if checkpoint else step
        if jax.tree_util.tree_leaves(inputs)[0].shape[0] == 1:
            return split_steps(partial(_counted_step, template), body, full, inputs)
        return recorded_scan(body, full, inputs)

    return jax.jit(scan, static_argnames=("checkpoint",))


def advance_interval(prepared, params, state, start, end):
    """Advance a half-open interval and return just its measured records."""
    from rfx.resumable.inventory import concatenate, rehydrate, scratch, slice_records, split

    consts, xs = prepared.bind_step(params)
    carry = rehydrate(state, scratch(prepared.record_template))

    def scan(full, lo, hi):
        inputs = jax.tree_util.tree_map(lambda a: a[lo:hi], xs)
        return prepared.segment_scan(consts, full, inputs,
                                     checkpoint=prepared.checkpoint and lo >= prepared.n_warmup)

    warmup = prepared.n_warmup
    if start < warmup < end:
        middle, first = scan(carry, start, warmup)
        middle = jax.tree_util.tree_map(jax.lax.stop_gradient, middle)
        first = jax.tree_util.tree_map(jax.lax.stop_gradient, first)
        final, second = scan(middle, warmup, end)
        outputs = concatenate((first, second))
    else:
        final, outputs = scan(carry, start, end)
        if end <= warmup:
            outputs = jax.tree_util.tree_map(jax.lax.stop_gradient, outputs)
        if end == warmup:
            final = jax.tree_util.tree_map(jax.lax.stop_gradient, final)
    state, records = split(final)
    records = slice_records(records, start, end)
    if end <= warmup:
        records = jax.tree_util.tree_map(jax.lax.stop_gradient, records)
    elif start < warmup < end:
        offset = warmup - start
        records = jax.tree_util.tree_map(lambda a: jnp.concatenate((jax.lax.stop_gradient(a[:offset]), a[offset:]), axis=0), records)
    return state, records, outputs
