"""Single-device graded time loops."""

from __future__ import annotations

from collections.abc import Mapping
from rfx.model.waveguide_aperture import validate_graded_waveguide_ports

from typing import TYPE_CHECKING, Callable, NamedTuple
from rfx._host_limits import check_map_count

if TYPE_CHECKING:
    from rfx.stepping.graded_setup import _NUScanSetup
    from numpy.typing import ArrayLike, DTypeLike
    from rfx.current_moments import CurrentMomentMonitor
    from rfx._internal._uniform_specs import DesignBoxSpec, SnapshotSpec
    from rfx.measurement.energy_windows import EnergyPlan
    from rfx.farfield import NTFFBox
    from rfx.farfield import NTFFData
    from collections.abc import Sequence
    from rfx.materials.thin_conductor import SheetImpedanceCtx, PinnedSheet
    from rfx.boundaries.pec import SheetSpec
    from rfx.boundaries.pec import WireSpec
    import numpy as np

from functools import partial

from rfx.measurement.dft import refuse_windows_of_open_length, windows_over_record
from rfx.measurement.plane_records import init_plane_records

import jax
import jax.numpy as jnp

from rfx.measurement.accumulators import stored
from rfx.stepping.plane_blocks import plane_scan
from rfx.stepping.scan import recorded_scan, step_scan
from rfx.core.yee import MaterialArrays
from rfx.measurement.decay import make_field_decay_stop, refuse_radiated_flux_stop
from rfx.measurement import (
    AUTO_END, finish_decay, init_graded_records, make_decay_stop, one_step_xs,
)
from rfx.measurement import assemble_graded_result as _assemble_nu_result
from rfx.model.graded_grid import NonUniformGrid
from rfx.model.host_assembly import commit_scan_rows
from rfx.stepping.remat import segmented_scan
from rfx.stepping.remat import active_levels, checkpoint_lengths
from rfx.stepping.graded_setup import _build_nu_scan


def _refuse_uniform_grid(grid, entry):
    if getattr(grid, "dz", None) is None:
        from rfx.errors import RfxUnsupported
        raise RfxUnsupported(
            f"{entry} steps a NonUniformGrid only; it was given a "
            f"{type(grid).__name__}, which carries no per-cell widths for the graded "
            "update. Step a uniform Grid with rfx.run or rfx.run_until_decay, or "
            "declare it on a Simulation, which dispatches to the uniform update.")


def run_nonuniform(
    grid: NonUniformGrid,
    materials: MaterialArrays,
    n_steps: int,
    *,
    snapshot: SnapshotSpec | None = None,
    cpml_axes: str | None = None,
    pec_mask: jax.Array | np.ndarray | None = None,
    pec_sheets: Sequence[SheetSpec] = (),
    pec_wires: Sequence[WireSpec] = (),
    pec_edge_masks: Sequence[jax.Array | np.ndarray] | None = None,
    pec_occupancy: jax.Array | None = None,
    pinned_sheet_layout: tuple[tuple[int, PinnedSheet, tuple[jax.Array, jax.Array]], ...] | None = None,
    sources: list = None,
    mag_sources: list | None = None,
    probes: list = None,
    wire_ports: list = None,
    s_param_freqs: ArrayLike | None = None,
    debye: tuple | None = None,
    lorentz: tuple | None = None,
    pec_faces: set[str] | None = None,
    pmc_faces: set[str] | None = None,
    dft_planes: list | None = None,
    rlc_metas: tuple = (),
    rlc_states: tuple = (),
    ntff_box: NTFFBox | None = None,
    ntff_data: NTFFData | None = None,
    current_moments: CurrentMomentMonitor | None = None,
    waveguide_ports: list | None = None,
    tfsf: tuple | None = None,
    _feature_tfsf: bool = False,
    flux_monitors: list | None = None,
    checkpoint: bool = False,
    emit_time_series: bool = True,
    checkpoint_every: int | tuple[int, ...] | None = None,
    n_warmup: int = 0,
    aniso_eps: tuple | None = None,
    sheet_impedance: SheetImpedanceCtx | None = None,
    design_box: DesignBoxSpec | None = None,
    record_dft: bool | tuple[bool, ...] = False,
    energy_plan: EnergyPlan | None = None,
    progress: tuple[int, str] | None = None,
    measurement: object | None = None,
    field_dtype: DTypeLike | None = None,
) -> dict:
    """Run non-uniform FDTD via jax.lax.scan.

    ``materials`` accepts a ``MaterialArrays`` or a one-item list whose item
    the stepper takes at entry. Direct material callers retain ownership.

    Parameters
    ----------
    cpml_axes : str or None: axes with absorber pads when omitted; subsets accepted
    sources : list of (i, j, k, component, waveform_array)
    probes : list of (i, j, k, component)
    wire_ports : list of dict with keys:
        mid_i, mid_j, mid_k, component, impedance, waveform_array
    s_param_freqs : (n_freqs,) array for S-param DFT
    debye : (DebyeCoeffs, DebyeState) or None
    lorentz : (LorentzCoeffs, LorentzState) or None
    dft_planes : list of DFTPlaneProbe or None
        Frequency-domain plane accumulators. The accumulation is
        identical to the uniform path (acc += field * exp(-j2pi f t) * dt);
        dt is scalar on both paths so no per-axis weighting is required.

    Notes
    -----
    ``n_warmup`` counts leading steps excluded from reverse-mode differentiation.
    """
    _refuse_uniform_grid(grid, "rfx.run_nonuniform")
    loop = prepare_loop(
        grid, materials, n_steps, snapshot=snapshot, cpml_axes=cpml_axes, pec_mask=pec_mask,
        pec_sheets=pec_sheets, pec_wires=pec_wires, pec_edge_masks=pec_edge_masks,
        pec_occupancy=pec_occupancy, pinned_sheet_layout=pinned_sheet_layout, sources=sources, mag_sources=mag_sources,
        probes=probes, wire_ports=wire_ports, s_param_freqs=s_param_freqs, debye=debye,
        lorentz=lorentz, pec_faces=pec_faces, pmc_faces=pmc_faces, dft_planes=dft_planes,
        rlc_metas=rlc_metas, rlc_states=rlc_states, ntff_box=ntff_box, ntff_data=ntff_data,
        current_moments=current_moments, waveguide_ports=waveguide_ports, tfsf=tfsf,
        _feature_tfsf=_feature_tfsf, flux_monitors=flux_monitors, checkpoint=checkpoint,
        emit_time_series=emit_time_series, checkpoint_every=checkpoint_every,
        n_warmup=n_warmup, aniso_eps=aniso_eps, sheet_impedance=sheet_impedance,
        design_box=design_box, record_dft=record_dft, energy_plan=energy_plan,
        measurement=measurement, field_dtype=field_dtype,
    )
    del materials
    final, time_series, snapshots = scan_loop(loop, progress=progress)
    return assemble_loop(loop, final, time_series, snapshots)


class GradedLoop(NamedTuple):
    """The graded scan operands and result metadata after material setup."""

    grid: NonUniformGrid
    n_steps: int
    setup: _NUScanSetup
    step_fn: Callable
    carry_init: dict
    xs: tuple
    n_warmup: int
    checkpoint: bool
    checkpoint_every: int | tuple[int, ...] | None
    snapshot: SnapshotSpec | None
    energy_plan: EnergyPlan | None
    pad: None = None


def prepare_loop(
    grid: NonUniformGrid,
    materials: MaterialArrays,
    n_steps: int,
    *,
    snapshot: SnapshotSpec | None = None,
    cpml_axes: str | None = None,
    pec_mask: jax.Array | np.ndarray | None = None,
    pec_sheets: Sequence[SheetSpec] = (),
    pec_wires: Sequence[WireSpec] = (),
    pec_edge_masks: Sequence[jax.Array | np.ndarray] | None = None,
    pec_occupancy: jax.Array | None = None,
    pinned_sheet_layout: tuple[tuple[int, PinnedSheet, tuple[jax.Array, jax.Array]], ...] | None = None,
    sources: list | None = None,
    mag_sources: list | None = None,
    probes: list | None = None,
    wire_ports: list | None = None,
    s_param_freqs: ArrayLike | None = None,
    debye: tuple | None = None,
    lorentz: tuple | None = None,
    pec_faces: set[str] | None = None,
    pmc_faces: set[str] | None = None,
    dft_planes: list | None = None,
    rlc_metas: tuple = (),
    rlc_states: tuple = (),
    ntff_box: NTFFBox | None = None,
    ntff_data: NTFFData | None = None,
    current_moments: CurrentMomentMonitor | None = None,
    waveguide_ports: list | None = None,
    tfsf: tuple | None = None,
    _feature_tfsf: bool = False,
    flux_monitors: list | None = None,
    checkpoint: bool = False,
    emit_time_series: bool = True,
    checkpoint_every: int | tuple[int, ...] | None = None,
    n_warmup: int = 0,
    aniso_eps: tuple | None = None,
    sheet_impedance: SheetImpedanceCtx | None = None,
    design_box: DesignBoxSpec | None = None,
    record_dft: bool | tuple[bool, ...] = False,
    energy_plan: EnergyPlan | None = None,
    measurement: object | None = None,
    field_dtype: DTypeLike | None = None,
) -> GradedLoop:
    """Prepare a fixed-length graded scan without advancing the fields."""
    from rfx.snapshots import admit_graded_snapshot
    admit_graded_snapshot(snapshot, n_steps, checkpoint_every=checkpoint_every,
                          n_warmup=n_warmup)
    if isinstance(materials, list):
        materials = materials.pop()
    validate_graded_waveguide_ports(grid, waveguide_ports, pec_faces, pmc_faces)
    dft_planes, flux_monitors = (windows_over_record(m, n_steps) for m in (dft_planes, flux_monitors))
    setup = _build_nu_scan(
        grid, materials, n_steps,
        cpml_axes=cpml_axes,
        pec_mask=pec_mask,
        pec_sheets=pec_sheets,
        pec_wires=pec_wires,
        pec_edge_masks=pec_edge_masks,
        pec_occupancy=pec_occupancy,
        pinned_sheet_layout=pinned_sheet_layout,
        sources=sources, mag_sources=mag_sources,
        probes=probes,
        wire_ports=wire_ports,
        s_param_freqs=s_param_freqs,
        debye=debye,
        lorentz=lorentz,
        pec_faces=pec_faces,
        pmc_faces=pmc_faces,
        dft_planes=dft_planes,
        rlc_metas=rlc_metas,
        rlc_states=rlc_states,
        ntff_box=ntff_box,
        ntff_data=ntff_data,
        current_moments=current_moments,
        waveguide_ports=waveguide_ports,
        tfsf=tfsf, _feature_tfsf=_feature_tfsf,
        flux_monitors=flux_monitors,
        emit_time_series=emit_time_series,
        aniso_eps=aniso_eps,
        sheet_impedance=sheet_impedance,
        design_box=design_box,
        measurement=measurement, field_dtype=field_dtype, checkpoint=checkpoint,
    )
    del materials
    step_fn = setup.step_fn
    carry_init = setup.carry_init
    if debye is not None or lorentz is not None:
        from rfx.stepping.pole_support import scan_factors
        inv = setup.invariants
        from rfx.stepping.absorber import scan_absorber
        ctx = setup.step_fn_inv.context
        factors = scan_factors(inv["debye_coeffs"], inv["lorentz_coeffs"], carry_init, ctx.dt)
        faces = scan_absorber(ctx, inv, carry_init, ctx.cpml_grid)
        step_fn = partial(setup.step_fn_inv, invariants={**inv, **factors, **faces})
    init_plane_records(carry_init, dft_planes, record_dft, n_steps)
    init_graded_records(carry_init, n_steps, setup)
    src_waveforms = setup.src_waveforms

    xs = (jnp.arange(n_steps, dtype=jnp.int32), src_waveforms)
    if energy_plan is not None:
        step_fn, xs = energy_plan.attach(step_fn, carry_init, xs, setup.invariants["materials"].components)
    xs = commit_scan_rows(xs, carry_init)
    return GradedLoop(
        grid=grid, n_steps=n_steps, setup=setup, step_fn=step_fn,
        carry_init=carry_init, xs=xs, n_warmup=n_warmup, checkpoint=setup.checkpoint,
        checkpoint_every=checkpoint_every, snapshot=snapshot,
        energy_plan=energy_plan,
    )


def scan_loop(loop: GradedLoop, *, progress: tuple[int, str] | None = None,
              ) -> tuple[dict, jax.Array, dict | None]:
    """Advance through the warmup and optimization intervals."""
    step_fn, carry_init, xs = loop.step_fn, loop.carry_init, loop.xs
    n_steps, n_warmup = loop.n_steps, loop.n_warmup
    checkpoint, checkpoint_every = loop.checkpoint, loop.checkpoint_every
    snapshot = loop.snapshot
    in_one = not n_warmup and snapshot is None and progress is None and checkpoint_every is None
    if not in_one:
        carry_init = stored(carry_init)

    if n_warmup > 0:
        if n_warmup >= n_steps:
            raise ValueError(
                f"n_warmup ({n_warmup}) must be < n_steps ({n_steps})"
            )
        warmup_xs = jax.tree.map(lambda x: x[:n_warmup], xs)
        warmup_final, warmup_ys = recorded_scan(step_fn, carry_init, warmup_xs)
        carry_init = jax.tree_util.tree_map(
            jax.lax.stop_gradient, warmup_final
        )
        warmup_ys = jax.lax.stop_gradient(warmup_ys)
        xs = jax.tree.map(lambda x: x[n_warmup:], xs)
        n_steps_opt = n_steps - n_warmup
    else:
        warmup_ys = None
        n_steps_opt = n_steps

    chunk = (checkpoint_lengths(checkpoint_every) if isinstance(checkpoint_every, tuple)
             else int(checkpoint_every) if checkpoint_every is not None else None)
    use_segmented = (
        bool(active_levels(n_steps_opt, chunk)) if isinstance(chunk, tuple)
        else chunk is not None and 0 < chunk < n_steps_opt
    )
    snapshots = None
    if snapshot is not None:
        from rfx.stepping.snapshot_window import bounded_snapshot_scan
        body = jax.checkpoint(step_fn) if checkpoint else step_fn
        final, opt_ys, snapshots = bounded_snapshot_scan(body, carry_init, xs, snapshot)
    elif progress is not None:
        from rfx.stepping.progress_scan import scan_with_progress
        final, opt_ys = scan_with_progress(step_fn, carry_init, xs, n_steps=n_steps,
                                           report_every=progress[0], label=progress[1])
    elif use_segmented:
        final, opt_ys = segmented_scan(
            step_fn, carry_init, xs, chunk, scan=recorded_scan
        )
    else:
        body = jax.checkpoint(step_fn) if checkpoint else step_fn
        final, opt_ys = (plane_scan(body, carry_init, xs, loop.setup.dft_meta, loop.setup.dt, loop.setup.invariants)
                         if in_one else recorded_scan(body, carry_init, xs))
    if warmup_ys is not None:
        time_series = jnp.concatenate([warmup_ys, opt_ys], axis=0)
    else:
        time_series = opt_ys
    return final, time_series, snapshots


def assemble_loop(
    loop: GradedLoop,
    final: dict,
    time_series: jax.Array,
    snapshots: dict | None = None,
) -> dict:
    """Package the graded carry and observations on their physical axes."""
    from rfx.snapshots import snapshot_axes
    setup, grid = loop.setup, loop.grid
    snapshot, n_steps = loop.snapshot, loop.n_steps
    result = _assemble_nu_result(setup, final, time_series)
    if loop.energy_plan is not None:
        result["energy_windows"] = loop.energy_plan.result(final)
    if snapshot is not None:
        result.update(snapshots=snapshots, snapshot_axes=snapshot_axes(
            grid, snapshot, n_steps, dt=grid.dt))
    return result


def run_nonuniform_until_decay(
    grid: NonUniformGrid,
    materials: MaterialArrays,
    *,
    cpml_axes: str | None = None,
    decay_by: float = 1e-3,
    n_end: int | None = AUTO_END,
    echo_bound: Mapping[str, float | str | None] | Callable | None = None,
    check_interval: int = 50,
    min_steps: int = 100,
    max_steps: int = 50_000,
    decay_energy_consecutive: int = 2,
    radiated_flux_box: tuple | None = None,
    flux_env_checks: int = 4,
    report_every: int | None = None,
    report_label: str = "",
    pec_mask=None,
    pec_sheets=(),
    pec_wires=(),
    pec_edge_masks=None,
    pec_occupancy=None,
    pinned_sheet_layout=None,
    sources: list = None,
    mag_sources: list | None = None,
    probes: list = None,
    wire_ports: list = None,
    s_param_freqs=None,
    debye: tuple | None = None,
    lorentz: tuple | None = None,
    pec_faces: set[str] | None = None,
    pmc_faces: set[str] | None = None,
    dft_planes: list | None = None,
    rlc_metas: tuple = (),
    rlc_states: tuple = (),
    ntff_box=None,
    ntff_data=None,
    current_moments=None,
    waveguide_ports: list | None = None,
    tfsf: tuple | None = None,
    _feature_tfsf: bool = False,
    flux_monitors: list | None = None,
    emit_time_series: bool = True,
    aniso_eps: tuple | None = None,
    sheet_impedance=None,
    design_box=None,
    stop_fn=None,
    record_dft: bool | tuple[bool, ...] = False,
    advisory: dict | None = None,
    measurement: object | None = None,
    field_dtype: DTypeLike | None = None,
) -> dict:
    """Run non-uniform FDTD until the field energy left after the drive decays.

    ``materials`` accepts a ``MaterialArrays`` or a one-item list whose item
    the stepper takes at entry. Direct material callers retain ownership.

    A Python loop drives constant-length chunks (``chunk =
    check_interval`` steps), each the same ``recorded_scan`` of the SAME
    ``step_fn`` that :func:`run_nonuniform` runs, threading the SAME carry (NTFF Kahan
    compensation arrays included) across chunks. Per-chunk ``xs``
    continue the GLOBAL step indices, exactly like the ``n_warmup``
    split in :func:`run_nonuniform`, so source waveforms / DFT phases
    are identical to a fixed-step run of the same length.

    Stop rule: ``rfx.measurement.decay`` (shared with the uniform loop; the
    interior field, polarization and lumped energy W after the drive end
    ``n_end``, the float32 floor ``KAPPA = 1e-12``); ``result["decay_stop"]`` is the
    ``until_decay.stop`` Diagnostic of what ended the run. ``decay_by = 0`` runs
    exactly ``max_steps``. On a high-Q structure whose mode reaches the absorber,
    the stop can move by about 170 steps with the check phase while the spectra
    stay within 1e-2 of the band peak. In a lossy dielectric the run can last
    longer than the field's ringing: charge moved onto the dielectric's surfaces
    during the drive relaxes with the time constant eps/sigma after it. That
    field is quasi-static (out of band), the record stays correct, and the stop
    record and the cap advisory say what ended the run.

    A lossless closed domain retains its energy and reaches ``max_steps``.

    Forward-only: a host loop, not reachable from ``forward()``/``optimize()``,
    no AD tape contract; ``checkpoint`` / ``checkpoint_every`` / ``n_warmup``
    are absent from the signature (the caller raises before dispatching here).

    ``stop_fn`` (``run(..., until_identified=True)``), when
    given, is called at every chunk boundary after the energy check as
    ``stop_fn(steps_done, peek)``; ``peek()`` returns
    :func:`_assemble_nu_result` of the record so far, and a true return ends
    the loop there. ``None`` (default) leaves the loop unchanged.

    Returns
    -------
    dict
        Same schema as :func:`run_nonuniform` (:func:`_assemble_nu_result`),
        plus ``"decay_checks"``: ``(step, W, reference)`` per energy check from
        ``max(min_steps, n_end)`` on, on this dict only (not on ``Result``),
        for a caller verifying the fire condition (rule R5).
    """
    _refuse_uniform_grid(grid, "rfx.nonuniform.run_nonuniform_until_decay")
    check_map_count()
    if check_interval < 1:
        raise ValueError(
            f"check_interval must be >= 1, got {check_interval}")
    if max_steps < 1:
        raise ValueError(f"max_steps must be >= 1, got {max_steps}")
    from rfx.boundaries.axes import padded_axes, resolve_cpml_axes
    absorbing = grid.cpml_layers > 0 and padded_axes(grid, resolve_cpml_axes(grid, cpml_axes))
    refuse_radiated_flux_stop(radiated_flux_box, decay_by, "cpml" if absorbing else "pec")

    if isinstance(materials, list):
        materials = materials.pop()
    validate_graded_waveguide_ports(grid, waveguide_ports, pec_faces, pmc_faces)
    refuse_windows_of_open_length(flux_monitors, dft_planes)
    setup = _build_nu_scan(
        grid, materials, max_steps,
        cpml_axes=cpml_axes,
        pec_mask=pec_mask,
        pec_sheets=pec_sheets,
        pec_wires=pec_wires,
        pec_edge_masks=pec_edge_masks,
        pec_occupancy=pec_occupancy,
        pinned_sheet_layout=pinned_sheet_layout,
        sources=sources, mag_sources=mag_sources,
        probes=probes,
        wire_ports=wire_ports,
        s_param_freqs=s_param_freqs,
        debye=debye,
        lorentz=lorentz,
        pec_faces=pec_faces,
        pmc_faces=pmc_faces,
        dft_planes=dft_planes,
        rlc_metas=rlc_metas,
        rlc_states=rlc_states,
        ntff_box=ntff_box,
        ntff_data=ntff_data,
        current_moments=current_moments,
        waveguide_ports=waveguide_ports,
        tfsf=tfsf, _feature_tfsf=_feature_tfsf,
        flux_monitors=flux_monitors,
        emit_time_series=emit_time_series,
        aniso_eps=aniso_eps,
        sheet_impedance=sheet_impedance,
        design_box=design_box,
        measurement=measurement, field_dtype=field_dtype,
    )
    waveguide_ports = list(setup.waveguide_meta)
    if callable(echo_bound) and not isinstance(echo_bound, Mapping):
        echo_bound = echo_bound(setup.waveguide_meta)
    carry = stored(setup.carry_init)
    init_plane_records(carry, dft_planes, record_dft, max_steps)
    init_graded_records(carry, max_steps, setup)
    setup = setup._replace(carry_init={})

    src_waveforms = jnp.asarray(setup.src_waveforms)
    n_have = int(src_waveforms.shape[0])
    if n_have < max_steps:
        src_waveforms = jnp.pad(
            src_waveforms, ((0, max_steps - n_have), (0, 0)))
    elif n_have > max_steps:
        src_waveforms = src_waveforms[:max_steps]

    step_fn = setup.step_fn

    def run_chunk(carry_in, xs):
        return recorded_scan(step_fn, carry_in, xs)

    from rfx.core.jax_utils import split_loop_invariants
    box_coeffs = setup.invariants["design_box_coeffs"]
    inv_args, inv_rebuild = split_loop_invariants(
        setup.invariants, (grid.nx, grid.ny, grid.nz),
        array_operands=() if box_coeffs is None else box_coeffs.a)
    step_fn_inv = setup.step_fn_inv

    @jax.jit
    def _stop_side_step(carry_in, xs, inv_args):
        step = partial(step_fn_inv, invariants=inv_rebuild(inv_args))
        return step_scan(step, carry_in, xs)

    use_flux_stop = radiated_flux_box is not None
    if use_flux_stop:
        from rfx.measurement.radiated_flux import make_power_ahead, make_radiated_power
        flux_power = make_radiated_power(grid, radiated_flux_box)

    from rfx.sources._sampling import field_time_step
    measurement_grid = grid._replace(dt=field_time_step(grid.dt, field_dtype))
    side_step = (lambda c, xs, inv: _stop_side_step(c, xs, inv)[0], lambda n: one_step_xs(n, src_waveforms), inv_args)
    energy_stop, energy = make_decay_stop(
        measurement_grid, materials, design_box=design_box, dt=measurement_grid.dt, thr=decay_by, min_steps=min_steps, interval=check_interval,
        rlc_metas=rlc_metas,
        consecutive=decay_energy_consecutive, n_end=n_end, criterion=not use_flux_stop, echo_bound=echo_bound, debye=debye, lorentz=lorentz,
        rows=True, max_steps=max_steps, sources=sources, mag_sources=mag_sources, tfsf=tfsf, absorbing=bool(absorbing),
        waveguide_ports=waveguide_ports, side_step=side_step)
    stop_rule = energy_stop
    if use_flux_stop:
        power_ahead = make_power_ahead(flux_power, side_step, check_interval, max_steps)
        from rfx.model.overrides import with_design_region
        stop_rule = make_field_decay_stop(
            measurement_grid, materials=with_design_region(materials, design_box), dt=measurement_grid.dt,
            thr=decay_by, min_steps=min_steps, interval=check_interval,
            max_steps=max_steps, consecutive=decay_energy_consecutive,
            env_checks=flux_env_checks, n_end=n_end, sources=sources, mag_sources=mag_sources,
            echo_bound=echo_bound, debye=debye, lorentz=lorentz,
            tfsf=tfsf, waveguide_ports=waveguide_ports)
    materials = materials._replace(
        sigma_lumped=None, eps_r_lumped=None, components=None, edge_keep=None, sigma_film=None)
    if advisory is not None and advisory["lossy"] is not None:
        materials = materials._replace(sigma=None)
    decayed_fired = False
    ys_chunks = []
    steps_done = 0
    reporter = None
    if report_every:
        from rfx.stepping.progress import ProgressReporter
        reporter = ProgressReporter(max_steps, label=report_label,
                                    total_is_cap=(decay_by > 0.0
                                                  or stop_fn is not None))

    while steps_done < max_steps:
        this_chunk = min(int(check_interval), max_steps - steps_done)
        if stop_fn is not None and max_steps - steps_done - this_chunk == 1:
            this_chunk += 1
        xs = commit_scan_rows((
            jnp.arange(steps_done, steps_done + this_chunk, dtype=jnp.int32),
            src_waveforms[steps_done:steps_done + this_chunk],
        ), carry)
        carry, ys = run_chunk(carry, xs)
        ys_chunks.append(ys)
        steps_done += this_chunk
        if reporter is not None and (
                steps_done - reporter.last_reported >= int(report_every)
                or steps_done >= max_steps):
            jax.block_until_ready(carry["fdtd"])
            reporter.report(steps_done)

        if use_flux_stop:
            stopped = stop_rule.check(steps_done, lambda: flux_power(carry["fdtd"]),
                                      lambda: power_ahead(carry, steps_done))
        else:
            stopped = stop_rule.check(steps_done, lambda: energy(carry, steps_done))
        if stopped is not None:
            decayed_fired = True
            break

        if stop_fn is not None:
            from rfx.stepping.progress import concat_chunks
            if stop_fn(steps_done, lambda: _assemble_nu_result(
                    setup, carry, concat_chunks(ys_chunks), n_record=steps_done)):
                if reporter is not None and reporter.last_reported != steps_done:
                    reporter.report(steps_done)
                break

    decay_stop = finish_decay(
        stop_rule, steps_done, fired=decayed_fired, reporter=reporter,
        state=carry["fdtd"], materials=materials, grid=grid, advisory=advisory,
        sources=sources)

    time_series = jnp.concatenate(ys_chunks, axis=0)

    result = _assemble_nu_result(setup, carry, time_series, n_record=steps_done)
    result["decay_checks"] = energy_stop.decay_checks
    result["decay_stop"] = decay_stop
    return result
