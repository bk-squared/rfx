"""Graded mesh on several devices: the sharded grid and the entry of the wrapped step.

``run_nonuniform_distributed_pec`` takes a model already cut into x slabs, by
``Simulation.run(devices=...)`` or ``forward(distributed=True)``, and advances it
with the one-device graded step run on every slab (``rfx/stepping/slab_wrap.py``).
The slab that holds an x face of the domain applies its wall image; the other
slabs exchange the seam rows of H and E.

- The decomposition is along x only, with one dt for the whole grid.
- A uniform mesh goes through ``distributed_v2.py``. Helpers both use live in
  ``_distributed_common.py`` with an identity guard in
  ``tests/locks/test_runner_split_bit_identity.py``.
- ``_build_sharded_inv_dx_arrays`` forms the x inverse spacings on the global
  padded profile (E update: mean ``2/(d[k-1]+d[k])``; H update: local
  ``1/d[k]``, CORE-C2), so every slab reads the right value across a cut.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import PartitionSpec as P

from rfx.core.jax_utils import is_tracer
from rfx.core.yee import MaterialArrays
from rfx.model.electric_metrics import _build_sharded_inv_dx_arrays
from rfx.runners._distributed_common import (
    _distributed_boundary_layers,
    exchange_component_shmap,
    exchange_e_yee_shmap,
    exchange_h_yee_shmap,
    init_cpml_slabs,
    shard_stacked,
)
from rfx.stepping.slab import Slab, Fill, cut, cut_poles, cut_pole_coeffs
from rfx.stepping.slab_wrap import validate_scan_controls

from typing import NamedTuple as _NamedTuple  # noqa: E402


class ShardedNUGrid(_NamedTuple):
    """Metadata describing a non-uniform grid that has been sliced into
    x-axis slabs for the shard_map distributed runner.

    **Coordinate mapping convention** (used by Phase 3 probe/source routing):

    Physical positions are always resolved on the *full-domain*
    ``NonUniformGrid`` first via ``position_to_index(grid, pos)`` which
    returns a global triple ``(i_global, j, k)``.  The x-index is then
    mapped to a rank and a local index:

        rank      = i_global // nx_per_rank
        local_i   = (i_global % nx_per_rank) + ghost_width

    where ``nx_per_rank = nx_local_real`` (the per-rank real cell count,
    *not* the padded/ghost count) and ``ghost_width`` is the ghost cell
    offset stored in this object.  No per-rank physical coordinate system
    is introduced — the global cumulative x-positions are the only
    reference frame.

    Fields
    ------
    nx : int
        Original (unpadded) global x cell count.
    ny : int
        Global y cell count (unchanged by sharding).
    nz : int
        Global z cell count (unchanged by sharding).
    n_devices : int
        Number of ranks / devices.
    nx_padded : int
        Global x count after PEC padding so ``nx_padded % n_devices == 0``.
    pad_x : int
        Number of PEC cells appended at the high-x end
        (``nx_padded - nx``).
    nx_per_rank : int
        Real cells per rank (``nx_padded // n_devices``).
    nx_local : int
        Per-rank cell count including ghost cells
        (``nx_per_rank + 2 * ghost_width``).
    ghost_width : int
        Number of ghost cells on each side of a rank's slab (always 1).
    cpml_layers : int
        CPML layer count from the source grid (replicated, same on every rank).
    dt : float
        Global shared timestep (same on every rank; not recomputed).
    inv_dx_global : array  shape (nx_padded,)
        E-node inverse dual spacings for the padded full domain.
    inv_dx_h_global : array  shape (nx_padded,)
        H-node inverse primal spacings, zero at the real high wall.
    dx_padded : array  shape (nx_padded,)
        Padded cell-size profile (float32); useful for diagnostics.
    inv_dy : array  shape (ny,)
        Replicated y inverse dual spacings.
    inv_dy_h : array  shape (ny,)
        Replicated y inverse primal spacings.
    inv_dz : array  shape (nz,)
        Replicated z inverse dual spacings.
    inv_dz_h : array  shape (nz,)
        Replicated z inverse primal spacings.
    rank_has_high_x_pad : int
        Index of the rank that owns the high-x PEC padding cells
        (always ``n_devices - 1``; stored for Phase 3 trim logic).
    nx_trim : int
        Number of padded cells that must be trimmed from the high-x rank's
        slab when assembling the full-domain result (equals ``pad_x``).
    x_starts : tuple[int, ...]
        Global x start index (inclusive) of the real cells for each rank.
    x_stops : tuple[int, ...]
        Global x stop index (exclusive) of the real cells for each rank.
    """

    nx: int
    ny: int
    nz: int
    n_devices: int
    nx_padded: int
    pad_x: int
    nx_per_rank: int
    nx_local: int
    ghost_width: int
    cpml_layers: int
    dt: float
    inv_dx_global: object
    inv_dx_h_global: object
    dx_padded: object
    inv_dy: object
    inv_dy_h: object
    inv_dz: object
    inv_dz_h: object
    rank_has_high_x_pad: int
    nx_trim: int
    x_starts: tuple
    x_stops: tuple
    high_wall: tuple[bool, bool, bool]
    face_layers: dict[str, int] | None = None
    dy_cells: object = None
    dz_cells: object = None
    e_cell_sizes: object = None
    layout: Slab | None = None
    global_grid: object = None


def split_1d_with_ghost(arr: np.ndarray | jax.Array, n_devices: int, nx_per: int,
                        nx_local: int, ghost: int,
                        pad_value: float) -> np.ndarray | jax.Array:
    return cut(arr, Slab(n_devices * nx_per, n_devices, ghost),
               Fill(pad_value, pad_value), mesh=None, host=not is_tracer(arr))


def build_sharded_nu_grid(
    grid,
    n_devices: int,
    exchange_interval: int = 1,
) -> ShardedNUGrid:
    """Build a :class:`ShardedNUGrid` from a full-domain :class:`NonUniformGrid`.

    This is the Phase 2A metadata-only helper.  It does **not** touch
    JAX device placement or shard_map; callers (e.g. the Phase 2B scan
    body) are responsible for calling ``jax.device_put`` on the returned
    arrays.

    Parameters
    ----------
    grid : NonUniformGrid
        Full-domain non-uniform grid produced by ``make_nonuniform_grid``.
    n_devices : int
        Number of ranks / devices for the x-slab decomposition.
    exchange_interval : int
        Ghost exchange interval.  Currently only ``exchange_interval == 1``
        is supported (one exchange per FDTD step).  The parameter is
        accepted for forward-compatibility with Phase 2E batched exchange.
        Ghost width is always ``1 * exchange_interval`` cells, so passing
        a larger value will increase ``ghost_width`` accordingly if support
        is added in a later phase.

    Returns
    -------
    ShardedNUGrid
        Static slab ownership and live one-dimensional metrics. Concrete
        operands stay on the host and traced operands retain their derivatives.

    Notes
    -----
    **Coordinate mapping convention** (important for Phase 3):

    Probe and source physical positions must be converted to
    ``(i_global, j, k)`` using ``position_to_index(grid, pos)`` on the
    *full-domain* grid **before** sharding.  The resulting global ``i``
    is then mapped to a (rank, local_i) pair as::

        rank    = i_global // sharded.nx_per_rank
        local_i = (i_global % sharded.nx_per_rank) + sharded.ghost_width

    No per-rank physical coordinate system should be created.
    """
    if exchange_interval != 1:
        raise NotImplementedError(
            "exchange_interval > 1 is refused (a one-cell ghost layer with skipped exchanges grows exponentially in a lossless box; see tests/fixtures/distributed_exchange_interval); "
            "only exchange_interval=1 is supported in Phase 2A."
        )

    if getattr(grid, "wrapped_axes", ""):
        raise NotImplementedError(
            f"wrapped_axes={grid.wrapped_axes!r} on several devices: the slab step does not close an axis "
            "over its pads. Use one device, or build the grid without wrapped_axes.")
    ghost = exchange_interval

    nx, ny, nz = grid.nx, grid.ny, grid.nz

    layout = Slab(nx, n_devices, ghost)
    pad_x, nx_padded = layout.pad_x, layout.nx_padded
    nx_per, nx_local = layout.nx_per_rank, layout.nx_local

    inv_dx_global, inv_dx_h_global, dx_padded = _build_sharded_inv_dx_arrays(
        grid, n_devices, pad_x=pad_x
    )

    def metric(value, dtype=None):
        return (jnp if is_tracer(value) else np).asarray(value, dtype=dtype)

    x_starts, x_stops = zip(*layout.owned)

    from rfx.model.materials import electric_cell_sizes
    from rfx.geometry.rasterize_grid import unpadded_high_walls
    return ShardedNUGrid(
        nx=nx,
        ny=ny,
        nz=nz,
        n_devices=n_devices,
        nx_padded=nx_padded,
        pad_x=pad_x,
        nx_per_rank=nx_per,
        nx_local=nx_local,
        ghost_width=ghost,
        cpml_layers=grid.cpml_layers,
        dt=float(grid.dt),
        inv_dx_global=inv_dx_global,
        inv_dx_h_global=inv_dx_h_global,
        dx_padded=dx_padded,
        inv_dy=metric(grid.inv_dy, np.float32),
        inv_dy_h=metric(grid.inv_dy_h, np.float32),
        inv_dz=metric(grid.inv_dz, np.float32),
        inv_dz_h=metric(grid.inv_dz_h, np.float32),
        rank_has_high_x_pad=n_devices - 1,
        nx_trim=pad_x,
        x_starts=x_starts,
        x_stops=x_stops,
        high_wall=unpadded_high_walls(grid),
        face_layers=grid.face_layers,
        dy_cells=metric(grid.dy_arr),
        dz_cells=metric(grid.dz),
        e_cell_sizes=electric_cell_sizes(grid),
        layout=layout,
        global_grid=grid,
    )


def shard_pec_mask_x_slab(global_mask, sharded_grid: ShardedNUGrid):
    return None if global_mask is None else cut(global_mask, Slab.from_grid(sharded_grid), "pec_cell", mesh=None).reshape(-1, *global_mask.shape[1:])


_exchange_component_nu_shmap = exchange_component_shmap


_exchange_h_ghosts_nu = exchange_h_yee_shmap
_exchange_e_ghosts_nu = exchange_e_yee_shmap


def init_cpml_for_sharded_nu(sharded_grid: ShardedNUGrid, n_devices: int,
                             *, kappa_max=None, pec_faces=None,
                             pmc_faces=None, mesh=None):
    """Use the global realized grid's profiles and field-order psi buffers."""
    params, state = init_cpml_slabs(
        sharded_grid.global_grid, sharded_grid.nx_local, n_devices, mesh=mesh,
        kappa_max=kappa_max, pec_faces=pec_faces, pmc_faces=pmc_faces)
    return params, state if sharded_grid.cpml_layers > 0 else None


def shard_cpml_state_x_slab(cpml_state_stacked, sharded_grid: ShardedNUGrid,
                            mesh):
    """Merge rank into the field-order x dimension, then shard P("x")."""
    from jax.sharding import NamedSharding
    if cpml_state_stacked is None:
        return None
    shd = NamedSharding(mesh, P("x"))
    return jax.tree.map(lambda value: shard_stacked(value, shd), cpml_state_stacked)


def stage_sharded_forward_override(arr, sharded_grid, mesh, pad_value=0.0):
    return cut(arr, Slab.from_grid(sharded_grid), Fill(pad_value, pad_value), mesh=mesh)


def stage_concrete_forward_array(arr, sharded_grid, mesh, pad_value=0.0,
                                 ghost_value=None):
    return cut(arr, Slab.from_grid(sharded_grid), Fill(pad_value, pad_value if ghost_value is None else ghost_value), mesh=mesh)


def stage_forward_array_x_slab(arr, sharded_grid, mesh, pad_value=0.0):
    return cut(arr, Slab.from_grid(sharded_grid), Fill(pad_value, pad_value), mesh=mesh)


def shard_debye_coeffs_x_slab(debye_coeffs, sharded_grid: ShardedNUGrid, mesh):
    return cut_pole_coeffs(debye_coeffs, Slab.from_grid(sharded_grid), "debye",
                           dt=sharded_grid.dt, mesh=mesh)


def shard_debye_state_x_slab(debye_state, sharded_grid: ShardedNUGrid, mesh):
    return cut_poles(debye_state, Slab.from_grid(sharded_grid), "debye_state", mesh=mesh)


def shard_lorentz_coeffs_x_slab(lorentz_coeffs, sharded_grid: ShardedNUGrid, mesh):
    return cut_pole_coeffs(lorentz_coeffs, Slab.from_grid(sharded_grid), "lorentz",
                           dt=sharded_grid.dt, mesh=mesh)


def shard_lorentz_state_x_slab(lorentz_state, sharded_grid: ShardedNUGrid, mesh):
    return cut_poles(lorentz_state, Slab.from_grid(sharded_grid), "lorentz_state", mesh=mesh)


from rfx.model.electric_metrics import stage_forward_dispersion_x_slab


def run_nonuniform_distributed_pec(
    sharded_grid: ShardedNUGrid,
    sharded_materials: MaterialArrays,
    sharded_pec_mask,
    n_steps: int,
    sources: list = None,
    probes: list = None,
    *,
    n_devices: int,
    exchange_interval: int = 1,
    debye=None,
    lorentz=None,
    devices=None,
    cpml_params=None,
    cpml_state=None,
    sharded_pec_occupancy=None,
    checkpoint_every: int | None = None,
    n_warmup: int = 0,
    emit_time_series: bool = True,
    pmc_faces: frozenset | None = None,
    gather_final_state: bool = True,
    material_drive=None,
    port_plan=None, rlc_metas=(),
    prepare_only=False, slab_records=None, measurement=None,
    sheet_impedance=None,
) -> dict:
    """Run a graded grid on x slabs with the time step one device runs.

    The step is :func:`rfx.stepping.graded.make_graded_step`, wrapped per slab by
    :func:`rfx.stepping.slab_wrap.wrap`. Its stages, in order::

        1. H update, then the magnetic absorber
        2. Exchange of Hy/Hz: each slab receives its left neighbour's last row
        3. E update with the poles, then the electric absorber
        4. Conductor edges and occupancy, sheets, domain faces
        5. Sources, then lumped elements
        6. Exchange of Ey/Ez: each slab receives its right neighbour's first row
        7. Probes and port samples, summed over the devices

    E is exchanged after every stage that writes it, because the next H update at
    a slab's last row reads the neighbour's finished seam plane. The other ghost
    rows are scratch values that no owned cell reads; leave them out of energies.
    A PMC face is the odd image of the tangential H in the E curl, on the slab
    that holds the face (:func:`rfx.core.yee.h_neighbor`).

    Parameters
    ----------
    sharded_grid : ShardedNUGrid
        Output of :func:`build_sharded_nu_grid`.
    sharded_materials : MaterialArrays
        x-slab sharded ``(eps_r, sigma, mu_r)``; each component already
        placed on the mesh with ``P("x")`` sharding.  Layout:
        ``(n_devices * nx_local, ny, nz)``.
    sharded_pec_mask : jnp.ndarray bool or None
        x-slab sharded PEC mask, same layout as a material array, or
        ``None`` to skip mask zeroing.  Use :func:`shard_pec_mask_x_slab`.
    n_steps : int
        Total FDTD steps.
    sources : list of SourceSpec, optional
        Each ``SourceSpec.i`` is a global x-index (full-domain).  Routing
        to per-rank handlers uses
        ``rank = i // nx_per_rank,
         local_i = (i % nx_per_rank) + ghost_width``.
    probes : list of ProbeSpec, optional
        Same routing as sources.
    n_devices : int
        Required.  Must match ``sharded_grid.n_devices``.
    exchange_interval : int, optional
        Reserved for Phase 2E batched exchange; only ``1`` is supported.
    debye : (DebyeCoeffs, DebyeState) tuple or None, optional
        Phase 2D Debye dispersion, already x-slab-sharded. Forward stages
        fixed pole terms and zero carry with :func:`stage_forward_dispersion_x_slab`;
        prebuilt bundles from :func:`shard_debye_coeffs_x_slab` /
        :func:`shard_debye_state_x_slab` are also accepted. The E coefficients
        are formed from the shared component means inside the scan.
        ``None`` selects the non-dispersive path.
    lorentz : (LorentzCoeffs, LorentzState) tuple or None, optional
        Phase 2D Lorentz/Drude dispersion, already x-slab-sharded, with
        fixed pole terms or a prebuilt bundle as for ``debye``. ``None`` selects the
        non-dispersive path.  When BOTH ``debye`` and ``lorentz`` are
        non-None, the runner takes the mixed Debye+Lorentz branch
        (V3 mandatory; DP4 makes mixed dispersive scope required).
    devices : list of jax.Device, optional
        If ``None``, uses ``jax.devices()[:n_devices]``.
    cpml_params : CPMLAxisParams or None, optional
        Per-axis CPML profiles for the x-, y-, and z-faces.  Pass the
        first return value of :func:`init_cpml_for_sharded_nu`.  When
        ``None``, the runner takes the Phase 2B PEC-only path.
    cpml_state : CPMLState or None, optional
        Sharded CPML auxiliary state (output of
        :func:`shard_cpml_state_x_slab` applied to the second return
        value of :func:`init_cpml_for_sharded_nu`).  Required when
        ``cpml_params`` is not None.
    sharded_pec_occupancy : jnp.ndarray float or None, optional
        x-slab sharded soft-PEC occupancy field (Phase 2E).  Same layout
        as ``sharded_pec_mask`` but float-valued in ``[0, 1]``.  Use
        :func:`rfx.stepping.slab.cut` with kind ``pec_occupancy`` to build it.  Its published
        edge factor multiplies E after the E update and CPML, before source
        injection; each source series carries its own edge's factor, as in
        :func:`rfx.nonuniform.run_nonuniform`.
    checkpoint_every : int or None, optional
        Phase 2F segmented remat.  When set to a positive integer ``K``
        with ``0 < K < n_optimize``, the optimize-phase scan is
        refactored as scan-of-scan: an outer scan over
        ``ceil(n_optimize / K)`` segments wraps an inner scan over
        ``K`` per-segment timesteps, with the segment body wrapped in
        :func:`jax.checkpoint`.  This forces XLA to remat the inner
        scan during backward, so the AD tape only stores carry at
        segment boundaries (``~ sqrt(n_steps) * carry_size`` when
        ``K ~ sqrt(n_steps)``).  Forward results are bit-identical;
        gradients are exact (segmented remat preserves AD).  ``None``
        (default) takes the single-scan Phase 2A-2E path.
    n_warmup : int, optional
        Warmup splitting, as on the single-device lane.
        When ``> 0``, run the first ``n_warmup`` steps with the carry
        ``stop_gradient``'d so AD builds no tape for that transient.
        Only the trailing ``n_steps - n_warmup`` steps participate in
        reverse-mode autodiff.  Must satisfy ``n_warmup < n_steps``.
        Truncation error DEPENDS ON DISTANCE FROM THE SOURCE TO THE
        DESIGN REGION, not merely on ``n_warmup``'s value: it is
        (near-)exact while ``n_warmup`` stays below the wavefront's
        arrival time at the design region (``K_safe ~= floor(
        min_distance(source, design_region) / (C0 * dt))``) and grows
        increasingly biased (magnitude-underestimated) beyond it -- for a
        NEAR-SOURCE placement specifically, measured ~6-7% at half the
        pre-loss-window length, 58% at the loss-window boundary itself,
        exactly zero once far enough beyond it; a far-from-source
        placement stays within this repo's ~1.5% AD-vs-FD noise floor for
        every ``n_warmup <= K_safe`` (growing smoothly, not a sharp
        cliff, from <0.01% well below ``K_safe`` to ~1.2% AT ``K_safe``
        itself). See the ``n_warmup split`` comment in
        :func:`rfx.nonuniform.run_nonuniform` for both measured curves,
        the ``K_safe`` formula, and the source scripts.
    emit_time_series : bool, optional
        Phase 2F.  When ``True`` (default), the runner accumulates per-
        step probe samples and returns ``time_series`` as a
        ``(n_steps, n_probes)`` array (gradient-available when
        differentiating through it).  When ``False``, no probe
        accumulation is performed and ``time_series`` in the result
        dict is ``None``; callers must drive their objective from a
        non-time-series quantity (e.g. final state, sharded DFT
        accumulator).

    Returns
    -------
    dict
        ``{"time_series": (n_steps, n_probes) ndarray or None
                          (None when ``emit_time_series=False``),
           "final_state":  FDTDState (gathered to full-domain),
           "final_state_sharded": FDTDState (sharded, in-mesh layout),
           "cpml_state_sharded": CPMLState or None (final psi arrays,
                                  sharded on x),
           "debye_state_sharded": DebyeState or None,
           "lorentz_state_sharded": LorentzState or None}``
    ``gather_final_state=False`` skips the full-domain field gather and
    returns ``None`` for ``final_state``. Forward uses this mode; the
    ``final_state_sharded`` entry is always available in the slab layout.

    material_drive : sequence of (float or None), optional
        One entry per source; ``None`` (the default) is all-None.
        ``None``: the source's ``waveform`` is its complete per-step E
        increment, already normalised (``make_current_source``). A float
        ``dV``: the ``waveform`` is the current ``I(t)`` in amperes, and
        the runner multiplies it by ``Cb/dV`` inside its jitted program,
        ``Cb`` the coefficient of the source edge built from
        ``sharded_materials`` -- the arrays its E update receives, an
        override when there is one, traced when it is;
        ``(dV, 2*sum(beta)/dt)`` on a Debye edge.

    Notes
    -----
    Face permeability uses neighbouring cell lengths across x-slab seams.
    """
    from rfx.stepping.vector_pad import refuse_if_forced
    refuse_if_forced("distributed non-uniform")
    if n_devices != sharded_grid.n_devices:
        raise ValueError(
            f"n_devices={n_devices} != sharded_grid.n_devices="
            f"{sharded_grid.n_devices}"
        )
    if exchange_interval != 1:
        raise NotImplementedError(
            "exchange_interval > 1 is refused (see tests/fixtures/distributed_exchange_interval); only 1 supported."
        )
    pmc_faces = frozenset(getattr(sharded_grid.global_grid, "pmc_faces", ()) or ()) if pmc_faces is None else frozenset(pmc_faces)
    use_cpml = cpml_params is not None
    if not use_cpml:
        _distributed_boundary_layers(
            sharded_grid, n_devices, cpml_layers=0,
            pec_faces={f"{axis}_{side}" for axis in "xyz" for side in ("lo", "hi")},
            pmc_faces=pmc_faces,
        )
    elif pmc_faces:
        _distributed_boundary_layers(sharded_grid, n_devices, pmc_faces=pmc_faces)
    if use_cpml and cpml_state is None:
        raise ValueError(
            "cpml_params was provided but cpml_state is None; pass the "
            "second return value of init_cpml_for_sharded_nu through "
            "shard_cpml_state_x_slab."
        )
    if use_cpml and sharded_grid.cpml_layers <= 0:
        raise ValueError(
            "cpml_params provided but sharded_grid.cpml_layers <= 0; "
            "rebuild the grid with a non-zero CPML layer count."
        )

    validate_scan_controls(n_steps, n_warmup, checkpoint_every, path="graded multi-device distributed_nu")

    sources = list(sources) if sources is not None else []
    for source in sources:
        if source.component not in ("ex", "ey", "ez"):
            raise ValueError(f"distributed_nu: unsupported source component {source.component}")
    probes = list(probes) if probes is not None else []

    from rfx.runners._distributed_nu_wrapped import run_wrapped
    return run_wrapped(sharded_grid, sharded_materials, sharded_pec_mask,
        n_steps, sources, probes, devices=devices, occupancy=sharded_pec_occupancy,
        checkpoint_every=checkpoint_every, n_warmup=n_warmup,
        emit_time_series=emit_time_series, gather_final_state=gather_final_state,
        material_drive=material_drive, debye=debye, lorentz=lorentz, cpml=use_cpml, cpml_state=cpml_state,
        port_plan=port_plan, prepare_only=prepare_only, slab_records=slab_records, rlc_metas=rlc_metas,
        sheet_impedance=sheet_impedance, measurement=measurement, pmc_faces=pmc_faces)
