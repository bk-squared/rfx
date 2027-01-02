"""Saved carry and formulation-specific AD tape accounting.
``AD_MEMORY_WORKING_CARRIES`` counts working arrays beyond one saved carry.
"""
from __future__ import annotations

import math

import jax

from rfx._internal._precision import resolve_coefficient_dtype
from rfx._runtime_floor import _version_key
from rfx.api._ad_memory_types import ADMemoryUnavailable
from rfx.model.design_box import design_box_bounds, design_box_window


AD_MEMORY_C0_PER_CELL = {"whole-grid": 320, "box": 192, "loads": 144}

AD_MEMORY_WORKING_CARRIES = 6.5

NTFF_FACES = tuple(f"ntff.{axis}_{side}" for axis in "xyz" for side in ("lo", "hi"))

STEP_INDEX_BYTES = 4

PHASE_PER_FACE_JAX = "0.12.1"


def ntff_phase_faces():
    """The far-field faces with their own phase in the compiled program: all six from JAX 0.12.1, else one for all.

    Read on CPU, from the buffer assignments of 0.11.1 and 0.12.1 and the compiled totals of 0.10.2. The versions
    between 0.11.1 and 0.12.1 were not read. From 0.12.2 the time loop forms its constant arrays before the first
    step (:func:`rfx.stepping.scan.step_scan`), so a compiled gradient keeps them once and not once per step.
    """
    own = _version_key(jax.__version__) >= _version_key(PHASE_PER_FACE_JAX)
    return NTFF_FACES if own else NTFF_FACES[:1]


def _block_sums(leaf):
    return leaf["name"].startswith("dft_planes[") and leaf["name"].endswith("[0]") and len(leaf["shape"]) == 4


def box_observation_residual_bytes(excluded):
    """Read streaming observation phase sizes from the realized carry leaves.

    Each DFT-plane and flux accumulator is a (total, compensation) pair.
    print_saved_residuals on a box saves only the total's (nf, 1, 1) phase
    per plane/flux component, not its spatial accumulator. A plane summed in blocks (its pair of sums is one
    (2, nf, n1, n2) leaf) saves one step number in place of a phase. The six NTFF faces share one (nf, 1, 1, 4)
    phase, which the compiler keeps once or once per face (:func:`ntff_phase_faces`). Neither face sums
    nor Kahan compensation are per-step residuals. Frequency count and dtype come from read_carry.
    """
    size, faces = 0, ntff_phase_faces()
    for leaf in excluded:
        if _block_sums(leaf):
            size += STEP_INDEX_BYTES
        elif (leaf["name"].startswith(("dft_planes[", "flux_monitors["))
                and leaf["name"].endswith("[0]")):
            size += leaf["bytes"] // math.prod(leaf["shape"]) * leaf["shape"][-3]
        elif leaf["name"] in faces:
            size += leaf["bytes"] // math.prod(leaf["shape"][1:-1])
    return size


def tape_accounting(sim, accounting, *, design_box, design, checkpoint, segmented,
                    distributed=False, n_steps=1, checkpoint_every=None, checkpoint_segments=None, n_warmup=0):
    """Resolve the shared window, then read the requested forward carry."""
    if design not in ("permittivity", "occupancy", "loads"):
        raise ValueError("design must be 'permittivity', 'occupancy' or 'loads'")
    if design == "loads":
        if design_box is not None:
            raise ValueError("design='loads' takes no design_box: the traced values are the R, L and C of add_lumped_rlc")
        if not sim._lumped_rlc:
            raise ValueError("design='loads' needs at least one add_lumped_rlc element")
        if distributed:
            raise NotImplementedError("design='loads' requires one device, where forward takes rlc_values_override")
    if not isinstance(checkpoint, bool):
        raise ValueError("checkpoint must be a bool")
    if sim._precision != "float32":
        raise ADMemoryUnavailable("AD memory's fixed term and tape are calibrated on float32 only; "
                                  f"precision={sim._precision!r} is not supported")
    grid = accounting.get("grid")
    if distributed:
        raise ADMemoryUnavailable("AD memory carry could not be read: distributed forward is not supported by this trace")
    window = None
    bounds = None
    if design_box is not None:
        if distributed or sim._solver != "yee":
            raise NotImplementedError("design_box requires a single-device Yee forward lane")
        if design == "occupancy" and accounting["grid_kind"] == "nonuniform":
            raise NotImplementedError("design_box occupancy is not supported on a graded mesh")
        if grid is None:
            raise ValueError("design_box requires a successfully built grid")
        bounds, shape = design_box_bounds(sim._design_box_bounds_from_corners(grid, design_box), grid)
        write_bounds, slices, _, _ = design_box_window(bounds, grid.shape)
        if checkpoint and not segmented:
            window = math.prod(s.stop - s.start for s in slices)
        else:
            window = math.prod(write_bounds[2 * d + 1] - write_bounds[2 * d]
                               for d in range(3))
    else:
        shape = tuple(grid.shape) if grid is not None else ()
    from rfx.api._ad_carry import kerr_pullback_bytes, pullback_step_bytes, read_carry
    replay_tables, kerr_branches = [], []
    saved, excluded, carry_warnings = read_carry(sim, grid, n_steps, design_box=design_box, design=design,
        shape=shape, checkpoint=checkpoint, checkpoint_every=checkpoint_every,
        checkpoint_segments=checkpoint_segments, n_warmup=n_warmup, replay_tables=replay_tables,
        kerr_branches=kerr_branches)
    carry = sum(x["bytes"] for x in saved)
    resident = face_record_resident_bytes(sim, grid, n_steps, checkpoint=checkpoint,
        checkpoint_every=checkpoint_every, checkpoint_segments=checkpoint_segments, n_warmup=n_warmup)
    tape = carry if window is None else (6 if design == "permittivity" else 3) * window * 4
    kind = "box" if window is not None else "whole-grid"
    recomputed = checkpoint and not segmented
    kerr = bool(kerr_branches) and not recomputed
    step = (pullback_step_bytes(sim, design=design, design_box=design_box, shape=shape)
            if design == "loads" or kerr else 0)
    if design == "loads":
        if step < accounting["cells"]:
            kind = "loads"
        if not recomputed:
            tape = step
    if window is None and design != "loads" and not resident and not (checkpoint and not segmented):
        tape -= carried_closed_box_line_bytes(sim, grid, n_steps, saved)
    bounded = window is not None and checkpoint and not segmented
    if bounded:
        tape = carry + 6 * window * 4
    elif window is not None:
        tape += box_observation_residual_bytes(excluded)
        if not resident:
            resident += carried_closed_box_line_bytes(sim, grid, n_steps, saved)
    if not bounded:
        resident += STEP_INDEX_BYTES * int(n_steps)
    fixed = AD_MEMORY_C0_PER_CELL[kind] * accounting["cells"]
    if kerr:
        tape = max(tape, step)
        fixed += max(step - carry, 0)
    if kerr_branches:
        fixed += kerr_pullback_bytes(shape, falling=any(kerr_branches))
    return dict(saved=saved, excluded_linear=excluded, carry_warnings=carry_warnings,
                replay_table_bytes=sum(size for _, size in replay_tables),
                replay_table_bytes_by_kind=tuple(replay_tables),
                modelled=True, unmodelled_features=[],
                carry_bytes=carry, working_bytes=int(AD_MEMORY_WORKING_CARRIES * carry),
                resident_bytes=resident,
                tape_step_bytes=tape, tape_window_cells=window,
                design_box_bounds=bounds, tape_is_bound=bounded,
                c0_bytes=fixed)


def carried_closed_box_line_bytes(sim, grid, n_steps, saved):
    """Identify six carried line leaves by the one builder's shapes and dtypes.

    Closed boxes use 3D Yee fields and CPML slabs; their rank-three leaves
    cannot match the rank-one line arrays. Require the exact multiplicity
    rather than silently subtracting ambiguous or missing carry leaves.
    """
    if sim._tfsf is None or not sim._tfsf.closed_box:
        return 0
    from collections import Counter
    from rfx.sources.tfsf import tfsf_from_declaration
    from rfx.sources.tfsf_discrete_plane_wave import COMPONENTS

    state = jax.eval_shape(lambda: tfsf_from_declaration(
        sim._tfsf, grid, sim._freq_max, n_steps=n_steps, dtype=resolve_coefficient_dtype(sim._precision))[1])
    signatures = Counter((tuple(getattr(state, name).shape), str(getattr(state, name).dtype))
                         for name in COMPONENTS)
    matching = [leaf for leaf in saved if (tuple(leaf["shape"]), leaf["dtype"]) in signatures]
    if Counter((tuple(leaf["shape"]), leaf["dtype"]) for leaf in matching) != signatures:
        raise ADMemoryUnavailable("AD memory could not uniquely identify the six carried closed-box line leaves")
    return sum(leaf["bytes"] for leaf in matching)


def segment_counts(n, warmup, every, segments):
    """Return active boundary count and live tape length for either runner."""
    active = n - warmup
    if isinstance(every, tuple):
        from rfx.stepping.remat import checkpoint_lengths, checkpoint_memory
        lengths = checkpoint_lengths(every)
        memory = checkpoint_memory(active, lengths,
                                   boundary_bytes=0, step_bytes=0, static_bytes=0)
        return memory.held_boundaries, memory.live_steps
    if segments is not None:
        length = n // segments
        return segments - warmup // length, min(length, active)
    if every is not None:
        from rfx.stepping.remat import effective_chunk
        length = effective_chunk(active, every) or every
        return math.ceil(active / length), min(length, active)
    return None, None


def face_record_bytes(cfg, n_steps):
    """Float32 storage for the unique H and E table operands at every step."""
    from rfx.stepping.incident_line import _face_reads
    return 4 * n_steps * sum(len(indices) for tables in (cfg.tables_h, cfg.tables_e)
                             for indices in _face_reads(tables)[0])


def face_record_pays(cfg, n_steps, *, checkpoint, checkpoint_segments=None,
                     checkpoint_every=None, n_warmup=0):
    """Choose a record only when it costs less than the saved incident lines.

    record_bytes = 4 x steps x (unique H reads + unique E reads). The reads
    grow with the box's face area for oblique incidence. A checkpointed
    gradient saves the six float32 line arrays once per saved boundary B:
    segment_counts(...)[0] for segments/intervals (every segment is
    rematerialised, whatever ``checkpoint`` says), steps - warmup
    for per-step remat (checkpoint=True alone), and zero otherwise.
    Choose B * line_bytes > record_bytes. The resident record is not
    itself a saved carry.

    The matched termination makes line_bytes independent of steps:
      record steps    record bytes                 one line bytes
      N               4 * N * (H_reads + E_reads)   24 * n_nodes
      4N              16 * N * (H_reads + E_reads)  24 * n_nodes
    Thus increasing the record no longer increases each saved line.

    A trace-time constant is invisible to memory_analysis: the selected
    record must be built with recorded_scan so the compiled program counts it.
    """
    if not getattr(cfg, "closed_box", False):
        return False
    if checkpoint_segments is not None or checkpoint_every is not None:
        boundaries = segment_counts(n_steps, n_warmup, checkpoint_every, checkpoint_segments)[0]
    else:
        boundaries = n_steps - n_warmup if checkpoint else 0
    line_bytes = 6 * cfg.n_nodes * 4
    return boundaries * line_bytes > face_record_bytes(cfg, n_steps)


def face_record_resident_bytes(sim, grid, n_steps, **knobs):
    """Read the selected record's static cost without allocating the line."""
    if sim._tfsf is None or not sim._tfsf.closed_box:
        return 0
    from rfx.sources.tfsf import tfsf_from_declaration
    resident = []

    def abstract_cost():
        cfg, _ = tfsf_from_declaration(sim._tfsf, grid, sim._freq_max, n_steps=n_steps, dtype=resolve_coefficient_dtype(sim._precision))
        resident.append(face_record_bytes(cfg, n_steps) if face_record_pays(cfg, n_steps, **knobs) else 0)
        return ()

    jax.eval_shape(abstract_cost)
    return resident[0]


def tape_warning(model, *, checkpoint, segments, live, active):
    """Explain the checkpoint assumption and the boundary/live-tape balance."""
    messages = list(model["carry_warnings"])
    if not model["modelled"]:
        messages.append("AD carry modelled=False; missing components: " + ", ".join(model["unmodelled_features"]) + ".")
    if model["tape_is_bound"]:
        messages.append("The checkpoint=True box tape is a bound; pass checkpoint=False without segments for the window-only tape.")
    if segments is not None:
        boundary = segments * model["carry_bytes"]
        tape = live * model["tape_step_bytes"]
        direction = "shrink the live tape" if tape > boundary else "shrink boundary storage"
        messages.append(f"Balance K_active*carry_bytes = s*tape_step_bytes to {direction} in the segmented plan.")
    return " ".join(messages) or None


def validate_counts(n_steps_i, n_warmup_i, checkpoint_every_i, checkpoint_segments_i):
    """Validate request counts without tracing or allocating a simulation."""
    if n_steps_i <= 0:
        raise ValueError("n_steps must be positive")
    if n_warmup_i < 0:
        raise ValueError("n_warmup must be >= 0")
    if n_warmup_i >= n_steps_i:
        raise ValueError(f"n_warmup ({n_warmup_i}) must be < n_steps ({n_steps_i})")
    if checkpoint_every_i is not None and checkpoint_segments_i is not None:
        raise ValueError(
            "checkpoint_every and checkpoint_segments are mutually exclusive"
        )
    if isinstance(checkpoint_every_i, tuple):
        from rfx.stepping.remat import checkpoint_lengths
        checkpoint_lengths(checkpoint_every_i)
    elif checkpoint_every_i is not None and checkpoint_every_i <= 0:
        raise ValueError(
            f"checkpoint_every must be positive when provided, got {checkpoint_every_i}"
        )
    if checkpoint_segments_i is not None:
        if isinstance(checkpoint_segments_i, tuple):
            raise ValueError("AD memory checkpoint_segments must be an int; use checkpoint_every for levels")
        if checkpoint_segments_i < 1:
            raise ValueError(
                f"checkpoint_segments must be ≥ 1, got {checkpoint_segments_i}"
            )
        if n_steps_i % checkpoint_segments_i != 0:
            raise ValueError(
                f"checkpoint_segments={checkpoint_segments_i} does not divide "
                f"n_steps={n_steps_i}"
            )
