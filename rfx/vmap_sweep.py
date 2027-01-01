"""Batched material-parameter sweep using ``jax.vmap``.

For material-only sweeps (``eps_r``, ``sigma``, ``mu_r``) with fixed conductor
geometry, ``jax.vmap`` can batch the full FDTD time loop. Changes in PEC
classification require fresh assembly for each member.

This is dramatically faster than sequential sweeps for moderate batch sizes
(typically 5--50 values) because:

1. Cases with the same mesh share a scan.
2. Source waveforms and probe specs are shared.
3. The ``jax.lax.scan`` body is vmapped over a leading batch axis in the
   material arrays, so all simulations run in parallel.

Limitations
-----------
- Only material parameters (``eps_r``, ``sigma``, ``mu_r``) can be swept.
  For geometry sweeps (different shapes/sizes) use ``parametric_sweep()``.
- ``until_decay`` is not supported (requires Python-level control flow).
- CPML and DFT plane probes (``add_dft_plane_probe``) ARE supported on
  the fast path because they use the same grid topology as PEC/periodic
  walls. This bullet used to claim the WHOLE feature list below it was
  "fully supported" — that was a drifted inversion of the true limitation
  (the function docstring below and the code guards always disagreed with
  it). Lumped/MSL/coaxial/floquet ports, TFSF, dispersion, waveguide ports,
  flux monitors, NTFF, and RLC elements are NOT wired into the
  fast-path scan bodies and trigger the sequential fallback instead (still
  correct, just slower — and that fallback also carries DFT
  plane accumulators, so no feature silently vanishes on either path).
"""

from __future__ import annotations

from rfx._internal._precision import resolve_coefficient_dtype

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from numpy.typing import ArrayLike
    from rfx.api import Simulation

from rfx._traced_inputs import host_loop
from rfx._warning_origin import user_stacklevel
from rfx.errors import ConfigurationWarning
from rfx._internal._precision import resolve_field_dtype
from rfx.stepping.vmap_scan import _build_vmap_scan_fn

from rfx._internal._grid_metric import field_index
from dataclasses import dataclass, replace

import jax
import jax.numpy as jnp

from rfx.core.drives import drive_layout, StepDrives, inject_drives
import numpy as np

from rfx.core.yee import MaterialArrays, init_state
from rfx.geometry.rasterize_grid import extend_cpml_pad_materials
from rfx.materials.thin_conductor import apply_thin_conductor
from rfx.measurement.setup import build_planes
from rfx.simulation import (
    SourceSpec,
    ProbeSpec,
    make_source,
    make_probe,
)



@dataclass
class VmapSweepResult:
    """Result from a vmapped material sweep.

    Attributes
    ----------
    time_series : ndarray, shape (n_batch, n_steps, n_probes)
        Probe recordings for every sweep value.
    dt : ndarray of shape (n_batch,) or None
        Time step in seconds for each row of ``time_series``. An automatic
        mesh can give different rows different time steps. The training
        archive stores this array as ``dt`` when available.
    param_name : str
        Name of the swept parameter.
    param_values : ndarray, shape (n_batch,)
        The parameter values that were swept.
    final_fields : dict or None
        Never populated (``return_fields=True`` raises ``ValueError``
        instead of silently returning ``None`` here — see
        ``vmap_material_sweep``). Reserved for a future final-field-state
        implementation; use ``sim.run()``/``sim.forward()`` or
        ``parametric_sweep()`` for final fields today.
    dft_planes : dict[str, ndarray] or None
        DFT plane accumulators, keyed by the ``add_dft_plane_probe`` name,
        each shaped ``(n_batch, n_freqs, n1, n2)`` complex — a leading
        batch axis over the same accumulator ``Result.dft_planes[name]``
        exposes for a single run. The two spatial dimensions follow the
        named half-open region, or the full plane when no region is set.
        The sequential fallback stacks each case's accumulator in the
        same layout as the batched scan.
        ``None`` if no ``add_dft_plane_probe`` was registered. Appended
        AFTER ``final_fields`` (not inserted before it) to preserve the
        positional-construction meaning of this publicly exported
        dataclass for any existing caller using positional args.
    """
    time_series: np.ndarray
    param_name: str
    param_values: np.ndarray
    final_fields: dict | None = None
    dft_planes: dict | None = None
    settling_db: np.ndarray | None = None
    settling_witness: tuple | None = None
    dt: np.ndarray | None = None

    def peak_field(self) -> np.ndarray:
        """Return peak |probe value| per batch element."""
        from rfx.sweep import peak_abs_field

        return peak_abs_field(self.time_series, axis=(1, 2))



_VALID_PARAMS = {"eps_r", "sigma", "mu_r"}


def _parse_param_name(param_name: str) -> tuple[str | None, str]:
    """Parse ``"eps_r"`` or ``"substrate.eps_r"`` into (material_name, field).

    Returns
    -------
    (material_name_or_None, field_name)
    """
    if "." in param_name:
        mat_name, field = param_name.rsplit(".", 1)
    else:
        mat_name, field = None, param_name

    if field not in _VALID_PARAMS:
        raise ValueError(
            f"param_name field must be one of {_VALID_PARAMS}, "
            f"got {field!r} (from {param_name!r})"
        )
    return mat_name, field


def _sweep_targets(sim, param_name: str, *, sigma_values=None) -> tuple[frozenset[str], str, bool]:
    """Resolve original targets and detect a change to their PEC classification."""
    mat_name, field = _parse_param_name(param_name)
    names = ((mat_name,) if mat_name is not None else
             dict.fromkeys(entry.material_name for entry in sim._geometry))
    threshold = sim._PEC_SIGMA_THRESHOLD
    targets = set()
    changes_pec = False
    for name in names:
        mat = sim._resolve_material(name)
        sigma = mat.sigma
        pec = sigma >= threshold
        if mat_name is None:
            vacuum = (mat.eps_r == 1.0 and sigma == 0.0 and mat.mu_r == 1.0
                      and not mat.debye_poles and not mat.lorentz_poles and mat.chi3 == 0.0)
            if pec or vacuum:
                continue
        if field == "sigma" and sigma_values is not None and np.any((sigma_values >= threshold) != pec):
            changes_pec = True
        targets.add(name)
    return frozenset(targets), field, changes_pec


def _extend_batched_cpml_pad(
    eps_r: jnp.ndarray, sigma: jnp.ndarray, mu_r: jnp.ndarray, grid,
    dispersion_pole_mask: jnp.ndarray | None = None,
):
    """Extend BATCHED material arrays, each shape ``(n_batch, Nx, Ny, Nz)``,
    into the CPML padding, by running the package's single pad-extension
    rule — ``rfx.geometry.rasterize_grid.extend_cpml_pad_materials`` — once
    per batch element under ``jax.vmap``.

    ``jnp.where(mask, param_values, base_field)`` (the caller) only ever
    touches the physical-domain-interior cells that ``mask`` covers
    (``Shape.mask`` returns False everywhere in the padding, since padding
    cells map to physical coordinates outside the declared domain). The
    padding faces of ``base_materials`` were replicated from the BASE
    simulation's edge slice, so every batch element would otherwise
    inherit the base material's absorber there regardless of its own
    swept value. Re-running the shared rule on the
    already-batch-correct interior makes each batch element's padding
    byte-identical to what ``Simulation.run()`` builds for that same
    swept value.

    **Why ``jax.vmap`` and not a hand-written batched copy.** ``_assemble_materials`` applies a per-transverse-cell
    hi-face fallback: if the naive interior-edge column is vacuum but the column one further in is not, it replicates
    from that inner column, recovering the node a ``Box`` flush with the domain's hi face loses to half-open ``[lo,
    hi)`` rasterization. A separate per-face edge-slice copy disagreed for that geometry: ``run()``'s x-hi pad read
    material while the batched path read vacuum. Sharing the assembly rule prevents that divergence.

    ``vmap`` is what makes reuse possible at all. The shared helper slices
    axes 0/1/2 and evaluates its vacuum predicate on whole transverse
    planes; the batched arrays carry a leading sweep axis, and the
    predicate's answer differs per element (one swept value can leave a
    column vacuum where another does not). Mapping over that leading axis
    hides it from the helper entirely, so the helper sees exactly the
    ``(Nx, Ny, Nz)`` arrays it was written for and its fallback test is
    evaluated against each element's OWN materials — no axis-aware
    rewrite, no third implementation.

    All three arrays are extended together in ONE call, not one at a time:
    the shared helper takes a single ``use_inner`` decision from the joint
    vacuum predicate (``eps_r == 1 & sigma == 0 & mu_r == 1``) and applies
    it to all three, so a swept value that turns a column vacuum for one
    element changes that element's ``sigma``/``mu_r`` pad too. A per-field
    call cannot express that coupling.

    **The caller must hand this UN-extended arrays.** The shared rule
    repairs the dropped hi-face boundary node as well as the pad. That
    node is an interior cell not covered by ``Shape.mask``; an already
    extended input carries the base material there instead of the swept
    value. Assemble with ``include_cpml_pad_extension=False`` so the
    shared rule writes every swept material to that node. Verified by
    ``tests/unit/runners/test_vmap_sweep_dft_planes.py::TestVmapBatchedPadByteIdentity``.

    Returns
    -------
    (eps_r, sigma, mu_r) — the three extended cell arrays.
    """
    plx, phx = grid.pad_x_lo, grid.pad_x_hi
    ply, phy = grid.pad_y_lo, grid.pad_y_hi
    plz, phz = grid.pad_z_lo, grid.pad_z_hi
    if max(plx, phx, ply, phy, plz, phz) <= 0:
        return eps_r, sigma, mu_r

    def _one(e, s, m):
        return extend_cpml_pad_materials(
            e, s, m, plx, phx, ply, phy, plz, phz,
            dispersion_pole_mask=dispersion_pole_mask)

    return jax.vmap(_one)(eps_r, sigma, mu_r)


def _apply_batched_thin_conductors(
    sim, grid, eps_r: jnp.ndarray, sigma: jnp.ndarray, mu_r: jnp.ndarray,
):
    """Apply ``sim``'s thin conductors to BATCHED material arrays, each
    shape ``(n_batch, Nx, Ny, Nz)``, by running the package's single
    conductor rule — ``rfx.materials.thin_conductor.apply_thin_conductor``
    — once per batch element under ``jax.vmap``, in the same order
    ``Simulation._assemble_materials`` runs it.

    ``_assemble_materials``
    extends the material arrays and only THEN applies thin conductors from
    their continued geometry. The batched path re-extends the pad per
    swept value; to reproduce ``run()`` it must therefore re-extend the
    *pre-conductor* arrays and re-apply the conductors afterwards, which
    is exactly this call plus the ``include_thin_conductors=False``
    assembly in ``_build_batched_materials``. Doing it the other way
    round — extending the finished arrays —
    replicates the conductor's own ``eps_r``/``sigma`` outward into a pad
    that ``run()`` fills with the background material instead.

    PEC thin conductors are a no-op here by construction: they route to
    ``pec_mask``, which the caller takes from the full (conductor-
    inclusive) assembly and which does not vary across the sweep. The
    returned mask is therefore discarded, not ignored by oversight.

    A no-op when the simulation declares no thin conductors — the caller
    guards on that, so this never materialises a batched copy for the
    overwhelmingly common case.

    Returns
    -------
    (eps_r, sigma, mu_r) — same shapes as the inputs.
    """
    from dataclasses import replace
    from rfx.geometry.smoothing import continued_conductor_shape
    conductors = tuple(replace(tc, shape=continued_conductor_shape(sim, grid, tc.shape, entry=tc))
                       for tc in sim._thin_conductors)
    if not conductors:
        return eps_r, sigma, mu_r, None
    from rfx.model.film_geometry import prepare_film_footprints
    films = prepare_film_footprints(conductors, grid)

    def _one(e, s, m):
        mats = MaterialArrays(eps_r=e, sigma=s, mu_r=m, sigma_film=None)
        for i, tc in enumerate(conductors):
            mats, _ = apply_thin_conductor(grid, tc, mats, pec_mask=None,
                                           sheets=[], snap=sim._snap, film_geometry=films.get(i))
        return mats.eps_r, mats.sigma, mats.mu_r, mats.sigma_film

    return jax.vmap(_one)(eps_r, sigma, mu_r)


def _build_batched_materials(
    sim,
    grid,
    base_materials: MaterialArrays,
    param_name: str,
    param_values: jnp.ndarray,
) -> MaterialArrays:
    """Sweep the last volume writer in each cell, then extend pads and fold films."""
    from rfx.model.materials import assemble_cells

    targets, field, _ = _sweep_targets(sim, param_name)
    n_batch = len(param_values)
    if not targets:
        return jax.tree.map(lambda a: jnp.broadcast_to(a, (n_batch,) + a.shape), base_materials)

    selected = jnp.zeros(grid.shape, dtype=jnp.bool_)

    def stamp(name, mask):
        nonlocal selected
        selected = jnp.where(mask, name in targets, selected)

    pre_materials, debye, lorentz, *_ = assemble_cells(
        sim, grid, include_thin_conductors=False, include_cpml_pad_extension=False,
        pec_sheets=[], pec_wires=[], on_volume_stamp=stamp,
    )
    pole_mask = None
    for spec in (debye, lorentz):
        if spec is not None:
            for mask in spec[1]:
                pole_mask = mask if pole_mask is None else pole_mask | mask

    def batch(name, cells):
        if name == field:
            return jnp.where(selected[None], param_values[:, None, None, None], cells[None])
        return jnp.broadcast_to(cells, (n_batch,) + cells.shape)

    eps_r, sigma, mu_r = _extend_batched_cpml_pad(
        batch("eps_r", pre_materials.eps_r),
        batch("sigma", pre_materials.sigma),
        batch("mu_r", pre_materials.mu_r),
        grid, dispersion_pole_mask=pole_mask,
    )
    eps_r, sigma, mu_r, film = _apply_batched_thin_conductors(sim, grid, eps_r, sigma, mu_r)
    return MaterialArrays(eps_r=eps_r, sigma=sigma, mu_r=mu_r, sigma_film=film)


def _build_full_scan_fn(
    sim,
    grid,
    base_materials: MaterialArrays,
    n_steps: int,
    *,
    debye_spec=None,
    lorentz_spec=None,
    pec_mask=None,
    pec_sheets=(),
    pec_wires=(),
):
    """Build ``(f, dft_names)`` where ``f(materials, drives) -> (time_series,
    dft_accs)`` uses the full simulation runner (including CPML,
    dispersion, etc.), or ``(None, None)`` if this simulation must take the
    sequential fallback instead.

    This wraps ``simulation.run()`` into a vmappable form by making
    ``materials`` an explicit argument rather than a closure capture.
    """
    boundary = sim._boundary

    from rfx._declarations import drive_groups
    groups = dict(drive_groups(sim, include_passive=True))
    has_ports = any(pe.is_port for pe in groups["_ports"])
    has_tfsf = bool(groups["_tfsf"])
    has_waveguide = bool(groups["_waveguide_ports"])
    has_dispersion = debye_spec is not None or lorentz_spec is not None
    has_msl_ports = bool(groups["_msl_ports"])
    has_floquet_ports = bool(groups["_floquet_ports"])
    has_coaxial_ports = bool(groups["_coaxial_ports"])

    from rfx.model.wall_loss import refuse_wall_loss
    refuse_wall_loss(sim, "vmap_sweep batched kernel")
    from rfx.materials.thin_conductor import has_f0_sheets
    if has_f0_sheets(getattr(sim, "_thin_conductors", None)):
        return None, None
    if getattr(sim, "_lumped_rlc", None):
        return None, None
    if getattr(sim, "_flux_monitors", None):
        return None, None
    if getattr(sim, "_ntff", None) is not None:
        return None, None
    if (
        getattr(sim, "_dx_profile", None) is not None
        or getattr(sim, "_dy_profile", None) is not None
        or getattr(sim, "_dz_profile", None) is not None
    ):
        return None, None

    from rfx.model.point_placement import admit_simulation_points
    admit_simulation_points(sim, grid)
    sources = []
    j_source_meta: list[tuple[int, int, int, str]] = []
    probes = []

    for pe in sim._ports:
        if pe.is_soft_source:
            if pe.amplitude_kind == "field":
                sources.append(make_source(grid, pe.position, pe.component,
                                           pe.waveform, n_steps))
            elif pe.amplitude_kind == "current":
                idx = field_index(grid, pe.position, pe.component)
                j_source_meta.append((idx[0], idx[1], idx[2], pe.component))
            else:
                sources.append(make_source(grid, pe.position, pe.component,
                                           pe.waveform, n_steps))

    for pe in sim._probes:
        probes.append(make_probe(grid, pe.position, pe.component))

    dft_probes = build_planes(sim, grid, n_steps)
    dft_names = [entry.name for entry in sim._dft_planes]

    if dft_probes:
        _expected_dtype = (
            jnp.complex128 if jax.config.x64_enabled else jnp.complex64)
        for _probe in dft_probes:
            assert _probe.accumulator.dtype == _expected_dtype, (
                f"vmap DFT accumulator dtype {_probe.accumulator.dtype} != "
                f"run()'s {_expected_dtype} "
                f"(x64_enabled={jax.config.x64_enabled}) — "
                "x64-contract pin violated"
            )

    if (
        not has_ports and not has_tfsf and not has_waveguide
        and not has_dispersion and not has_msl_ports
        and not has_floquet_ports and not has_coaxial_ports
    ):
        periodic = (False, False, False)
        if sim._periodic_axes:
            periodic = ("x" in sim._periodic_axes, "y" in sim._periodic_axes,
                        "z" in sim._periodic_axes)
        if grid.is_2d:
            periodic = (periodic[0], periodic[1], True)

        cpml_axes = "xyz"
        axis_names = ("x", "y", "z")
        for axis_name, is_periodic in zip(axis_names, periodic):
            if is_periodic:
                cpml_axes = cpml_axes.replace(axis_name, "")
        from rfx.boundaries.pec import resolve_wall_faces as _resolve_walls
        pec_faces_vm, pmc_faces_vm = _resolve_walls(grid, periodic, None)
        if pmc_faces_vm:
            raise NotImplementedError(
                "vmap_sweep: a magnetic (pmc) boundary face is not supported on "
                f"the vmapped lane (faces {sorted(pmc_faces_vm)}); use run() or "
                "forward() per design, or declare the face pec/cpml.")
        pec_axes = "".join(
            a for a in "xyz"
            if f"{a}_lo" in pec_faces_vm and f"{a}_hi" in pec_faces_vm)

        from rfx.model.conductors import kernel_conductors
        conductors = kernel_conductors(sim, grid, base_materials, pec_mask,
            pec_sheets, pec_wires, periodic=periodic)

        if boundary == "cpml":
            run_one_fn = _build_vmap_scan_fn(
                grid, n_steps,
                use_cpml=True,
                conductors=conductors,
                sources=sources,
                j_source_meta=j_source_meta,
                probes=probes,
                periodic=periodic,
                cpml_axes=cpml_axes,
                pec_axes=pec_axes,
                pec_mask=pec_mask,
                pec_sheets=pec_sheets,
                pec_wires=pec_wires,
                dft_probes=dft_probes,
            )
        else:
            run_one_fn = _build_vmap_scan_fn(
                grid, n_steps,
                use_cpml=False,
                conductors=conductors,
                sources=sources,
                j_source_meta=j_source_meta,
                probes=probes,
                periodic=periodic,
                pec_axes=pec_axes,
                pec_mask=pec_mask,
                pec_sheets=pec_sheets,
                pec_wires=pec_wires,
                dft_probes=dft_probes,
            )
        run_one_fn.dft_probes = tuple(dft_probes)
        return run_one_fn, dft_names

    return None, None



@host_loop
def vmap_material_sweep(
    sim: Simulation,
    param_name: str,
    param_values: ArrayLike,
    *,
    n_steps: int | None = None,
    num_periods: float = 20.0,
    return_fields: bool = False,
) -> VmapSweepResult:
    """Batch-evaluate multiple material parameter values using ``jax.vmap``.

    Only works for material parameters (``eps_r``, ``sigma``, ``mu_r``).
    Different meshes run sequentially. For geometry sweeps, use
    ``parametric_sweep()``.

    Parameters
    ----------
    sim : Simulation
        Base simulation (all geometry already added).
    param_name : str
        Material parameter to sweep: ``"eps_r"``, ``"sigma"``, ``"mu_r"``,
        or a material-specific name like ``"substrate.eps_r"``.
        A bare property varies every non-PEC volume material placed in the
        original model except exact vacuum (unit permittivity and permeability,
        zero conductivity, no poles or Kerr response). This includes library
        materials and lossless dielectrics even when sweeping conductivity.
        Use a qualified name to vary just one material. Where volumes overlap,
        the last dielectric placed owns the cell.
    param_values : array-like, shape (n_batch,)
        Values to evaluate. The sweep copies them before selecting a path
        so the caller can reuse the input array after the sweep.
        The float32 batch requires fixed PEC geometry.
        If any conductivity would change a target's PEC classification,
        including through rounding, the whole sweep runs sequentially.
        Sequential runs use the requested values before float32 conversion.
    n_steps : int or None
        Timesteps.  If None, auto-computed from *num_periods*.
    num_periods : float
        Periods at freq_max for auto timestep count (default 20). Refused when a
        value needs another count than the declared model, as it can without
        ``dx=``: each value then gets its own mesh and time step.
    return_fields : bool
        Must be False (the default). Passing ``True`` raises
        ``ValueError``; ``VmapSweepResult.final_fields`` is never populated. Use
        ``sim.run()``/``sim.forward()`` for a final-field snapshot of one
        configuration, or ``parametric_sweep()`` for full per-value
        ``Result`` objects across a swept parameter.

    Returns
    -------
    VmapSweepResult
        Result with ``.time_series`` of shape
        ``(n_batch, n_steps, n_probes)``, ``.dft_planes`` (dict of
        ``(n_batch, n_freqs, n1, n2)`` complex arrays keyed by
        ``add_dft_plane_probe`` name, or ``None`` if no plane was
        registered), and ``.param_values``.

    Notes
    -----
    The entire FDTD time loop is vmapped so all simulations execute in a
    single fused GPU kernel. Memory scales as
    ``n_batch * grid_size + n_batch * sum(n_freqs_p * n1_p * n2_p for each
    registered DFT plane p)`` (complex accumulators; no remat on this
    path). For large grids/plane counts, reduce batch size or plane
    frequency count to avoid OOM.

    Features supported in vmap path: PEC boundaries, CPML absorbing
    boundaries, soft sources (incl. ``amplitude_kind='current'``),
    point probes, and DFT plane probes (``add_dft_plane_probe``).
    Lumped ports, MSL/coaxial/floquet ports, TFSF, dispersion, waveguide
    ports, flux monitors, and NTFF are **not** supported in the vmap fast
    path and trigger a sequential fallback. That fallback also populates ``.dft_planes`` (by
    stacking each swept value's
    ``Result.dft_planes`` accumulators), so registering a DFT plane never
    silently loses data on either path — it is only the FAST path that is
    conditional on eligibility, not the DFT-plane *output*.

    TFSF angle batches on the uniform Bloch line use
    ``jax.vmap`` over ``forward(tfsf_angle_override=)``. This function batches
    materials only; Method B's angle-dependent auxiliary-grid shape cannot
    be batched by vmap. Route general illumination sweeps to ``parametric_sweep()``
    instead: it already returns full ``Result`` objects including
    ``dft_planes`` for each swept value. Caveat there too: oblique-Bloch
    TFSF (``angle_deg != 0``, ``method='bloch'``, the default) gives DFT
    planes and flux monitors the physical field only on a uniform mesh
    with one device; with an NTFF box, or on another path, it raises.
    A MATERIAL sweep on a sim carrying a FIXED (non-swept) TFSF
    source takes this function's sequential
    fallback (TFSF is not fast-path-eligible), and that fallback
    carries ``dft_planes`` through, so per-material DFT tensors at fixed
    incidence ARE obtainable via ``vmap_material_sweep`` today.

    Point-frequency-domain probes are not a separate case here: rfx has no
    public builder for a point DFT probe (only plane DFT probes and flux
    monitors), and point *time series* — the actual point-probe primitive
    — are already fully batched via ``add_probe`` + ``.time_series`` on
    both paths.

    An explicit step count on a subgridded run counts fine-grid steps.
    """
    resolve_field_dtype(sim._precision)
    from rfx.current_moments import refuse_current_moment_monitor
    refuse_current_moment_monitor(sim, "vmap material sweep")
    if return_fields:
        raise ValueError(
            "return_fields=True is not implemented on vmap_material_sweep "
            "— it was accepted since this function's introduction but "
            "silently ignored (VmapSweepResult.final_fields was never "
            "populated on either the fast path or the sequential "
            "fallback). Use sim.run()/sim.forward() for a final-field "
            "snapshot, or parametric_sweep() for full per-value Result "
            "objects."
        )
    param_values = np.array(param_values, dtype=np.float64, copy=True, order="C").ravel()
    if len(param_values) == 0:
        raise ValueError("param_values must not be empty")

    targets, field, changes_pec = _sweep_targets(sim, param_name, sigma_values=param_values)

    grid = None if sim._uses_nonuniform_mesh else sim._build_grid()
    by_period = n_steps is None
    n_steps, shared = _sweep_meshes(sim, grid, param_name, param_values, num_periods, n_steps)
    if grid is None:
        import warnings
        warnings.warn("Resolved non-uniform mesh: Falling back to sequential execution.",
                      ConfigurationWarning, stacklevel=user_stacklevel())
        return _sequential_fallback(sim, param_name, param_values, n_steps=n_steps)

    fallback_n_steps = n_steps * int(sim._refinement["ratio"]) if by_period and sim._refinement else n_steps

    def rebuild_conductors():
        import warnings
        from rfx.model.wall_loss import refuse_wall_loss
        refuse_wall_loss(sim, "vmap_sweep batched kernel")
        warnings.warn(
            "The conductivity sweep cannot share the base PEC classification "
            "in float32. Falling back to sequential execution with per-case assembly.",
            ConfigurationWarning, stacklevel=user_stacklevel())
        return _sequential_fallback(sim, param_name, param_values, n_steps=fallback_n_steps)

    if changes_pec:
        return rebuild_conductors()
    if not shared:
        from rfx.model.wall_loss import refuse_wall_loss
        refuse_wall_loss(sim, "vmap_sweep batched kernel")
        return _sequential_fallback(sim, param_name, param_values, n_steps=fallback_n_steps)

    _sweep_pec_sheets: list = []
    _sweep_pec_wires: list = []
    base_materials, debye_spec, lorentz_spec, pec_mask, *_ = sim._assemble_materials(
        grid, pec_sheets=_sweep_pec_sheets, pec_wires=_sweep_pec_wires)
    run_one_fn, dft_names = _build_full_scan_fn(
        sim, grid, base_materials, n_steps,
        debye_spec=debye_spec,
        lorentz_spec=lorentz_spec,
        pec_mask=pec_mask,
        pec_sheets=tuple(_sweep_pec_sheets),
        pec_wires=tuple(_sweep_pec_wires),
    )

    if run_one_fn is not None:
        from rfx.runners._admission import admit
        admit(sim, "vmap_sweep_batched")
        sim._require_no_refinement_without_a_subgrid("vmap_material_sweep()")
        batch_values = param_values.astype(np.float32)
        if field == "sigma" and targets:
            threshold = sim._PEC_SIGMA_THRESHOLD
            if np.any((batch_values >= threshold) != (param_values >= threshold)):
                return rebuild_conductors()
        batched_materials = _build_batched_materials(
            sim, grid, base_materials, param_name, jnp.asarray(batch_values),
        )

        from rfx.model.source_coefficients import uniform_source_table
        from rfx.simulation import resolve_periodic
        source_periodic = resolve_periodic(
            grid, tuple(a in sim._periodic_axes for a in "xyz"))
        dynamic_sources = [
            pe for pe in sim._ports
            if pe.is_soft_source and pe.amplitude_kind == "current"
        ]
        prepared_drives = []
        from rfx.model.pole_stability import refuse_subluminal_cells
        native = "cb" if sim._boundary == "cpml" else "raw"
        def member(eps_r, sigma, mu_r, film):
            return MaterialArrays(eps_r=eps_r, sigma=sigma, mu_r=mu_r, sigma_film=film,
                                  wire_factors=base_materials.wire_factors)

        batch = (batched_materials.eps_r, batched_materials.sigma, batched_materials.mu_r,
                 batched_materials.sigma_film)
        for batch_idx in range(len(param_values)):
            mats = member(*jax.tree.map(lambda a: a[batch_idx], batch))
            refuse_subluminal_cells(mats, grid, periodic=source_periodic)
            waveforms = [uniform_source_table(
                grid, field_index(grid, pe.position, pe.component), pe.component,
                pe.waveform, n_steps, mats, pe.amplitude_kind,
                native=native, periodic=source_periodic,
                dtype=resolve_coefficient_dtype(sim._precision)) for pe in dynamic_sources]
            prepared_drives.append(
                jnp.stack(waveforms, axis=-1) if waveforms else
                jnp.zeros((n_steps, 0), dtype=jnp.float32))

        def run_one_from_materials(eps_r, sigma, mu_r, film, drives):
            return run_one_fn(member(eps_r, sigma, mu_r, film), drives)

        batched_run = jax.vmap(run_one_from_materials)
        time_series, dft_accs = batched_run(*batch, jnp.stack(prepared_drives))
        time_series_np = np.asarray(time_series)

        dft_planes_out = None
        if dft_names:
            dft_planes_out = {
                name: np.asarray(acc)
                for name, acc in zip(dft_names, dft_accs)
            }

        from rfx.measurement.echo_bound import sweep_echo_bounds
        echo_bounds = sweep_echo_bounds(grid, batched_materials)
        from rfx.measurement.sweep_settling import sweep_member_witnesses
        dbs, witnesses = sweep_member_witnesses(
            sim, grid, time_series_np, dft_names, run_one_fn.dft_probes, dft_planes_out,
            echo_bounds=echo_bounds)
        return VmapSweepResult(
            time_series=time_series_np,
            param_name=param_name,
            param_values=batch_values,
            dft_planes=dft_planes_out, settling_db=dbs,
            settling_witness=witnesses, dt=np.full(len(param_values), grid.dt),
        )
    else:
        import warnings
        warnings.warn(
            "Simulation uses features not supported by vmap fast path "
            "(ports incl. MSL/coaxial/floquet, TFSF, dispersion, "
            "waveguide, flux monitors, NTFF). Falling back to sequential "
            "execution. Use parametric_sweep() for better sequential "
            "support.", ConfigurationWarning,
            stacklevel=user_stacklevel(),
        )
        return _sequential_fallback(
            sim, param_name, param_values, n_steps=fallback_n_steps,
        )


def _sweep_meshes(sim, grid, param_name, param_values, num_periods, n_steps):
    """Resolve record length and whether every member can use the base grid."""
    from rfx.errors import RfxUnsupported
    from rfx.stepping.step_count import uniform_steps_for_periods

    def count(model, mesh):
        if mesh is None:
            return model._nu_n_steps(num_periods)
        return uniform_steps_for_periods(mesh, model._stencil_order, num_periods)

    by_period = n_steps is None
    if by_period:
        n_steps = count(sim, grid)
    if sim._declared_mesh["_dx"] is not None:
        return n_steps, grid is not None

    def lines(model, mesh):
        from rfx.geometry.rasterize_grid import coords_from_nonuniform_grid, coords_from_uniform_grid
        coords = (coords_from_nonuniform_grid(model._build_nonuniform_grid()) if mesh is None
                  else coords_from_uniform_grid(mesh))
        return [np.asarray(line) for line in (coords.x, coords.y, coords.z)]

    shared = grid is not None
    needed, nodes = [], []
    for value in param_values:
        member = _with_value(sim, param_name, value)
        mesh = None if member._uses_nonuniform_mesh else member._build_grid()
        if by_period:
            needed.append(count(member, mesh))
        if sim._dft_planes:
            nodes.append(lines(member, mesh))
        if mesh is None or grid is None or (mesh.shape, mesh.dx, mesh.dt) != (grid.shape, grid.dx, grid.dt):
            shared = False
            if not (by_period or sim._dft_planes):
                break
    if any(steps != n_steps for steps in needed):
        each = ", ".join(f"{float(value):g}: {steps}" for value, steps in zip(param_values, needed))
        raise RfxUnsupported(
            f"vmap_material_sweep(num_periods={num_periods:g}): without dx= each value of {param_name} gets its "
            f"own mesh and time step. At least one required step count ({each}) differs from the declared model's "
            f"{n_steps} steps. Pass Simulation(dx=...) to give every "
            "value the same mesh, or n_steps= to run that many steps of each value's own time step "
            "(VmapSweepResult.dt).")
    if any(not np.array_equal(a, b) for member in nodes for a, b in zip(member, nodes[0])):
        raise RfxUnsupported(
            f"vmap_material_sweep: without dx= the values of {param_name} get meshes with different nodes, so a "
            "DFT plane probe samples other points for each value and the planes cannot be stacked. Pass "
            "Simulation(dx=...) to give every value the same mesh, or run each value and read Result.dft_planes.")
    return n_steps, shared


def _with_value(sim, param_name: str, value):
    """A copy of *sim* with one swept value in place."""
    import copy
    from rfx.geometry.composite import rebuild_pieces

    targets, field, _ = _sweep_targets(sim, param_name)
    member = copy.deepcopy(sim)
    member._energy_windows = []
    for name in targets:
        member._materials[name] = replace(member._resolve_material(name), **{field: float(value)})
    rebuild_pieces(member)
    return member


def _sequential_fallback(
    sim,
    param_name: str,
    param_values: np.ndarray,
    *,
    n_steps: int,
) -> VmapSweepResult:
    """Sequential fallback when vmap is not possible.

    also populates ``VmapSweepResult.dft_planes`` by stacking each
    swept value's ``Result.dft_planes[name].accumulator`` — the SAME
    carrier the fast path populates (dict[str, ndarray] with a leading
    batch axis), so a DFT plane registered on a simulation that must take
    this fallback (TFSF, lumped/MSL/coaxial/floquet ports, dispersion,
    waveguide ports, ...) still comes back through
    ``vmap_material_sweep()`` instead of only being reachable via
    ``parametric_sweep()``.
    """
    _, _, changes_pec = _sweep_targets(sim, param_name, sigma_values=param_values)

    all_ts, all_db, all_witness, all_dt = [], [], [], []
    dft_acc_lists: dict[str, list] = {}
    for _i, val in enumerate(param_values):
        result = _with_value(sim, param_name, val).run(n_steps=n_steps, skip_preflight=_i > 0 and not changes_pec)
        all_ts.append(np.asarray(result.time_series))
        all_db.append(result.settling_db)
        all_witness.append(result.settling_witness)
        all_dt.append(result.dt)

        if result.dft_planes:
            for name, probe in result.dft_planes.items():
                dft_acc_lists.setdefault(name, []).append(
                    np.asarray(probe.accumulator))

    time_series = np.stack(all_ts, axis=0)

    dft_planes_out = None
    if dft_acc_lists:
        dft_planes_out = {
            name: np.stack(accs, axis=0)
            for name, accs in dft_acc_lists.items()
        }

    return VmapSweepResult(
        time_series=time_series,
        param_name=param_name,
        param_values=param_values,
        dft_planes=dft_planes_out, settling_db=np.asarray(all_db, dtype=float),
        settling_witness=tuple(all_witness), dt=np.asarray(all_dt),
    )
