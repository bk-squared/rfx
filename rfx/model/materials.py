"""Cell and per-component material assembly for uniform and profiled grids.

The legacy entry points adapt only the return tuple. Grid-type branches keep
existing lane-specific sampling, sheet folds and refusals; no new physics rule.
Conductors own their realized products in rfx.model.conductors.
`rasterize_geometry` (rfx/geometry/rasterize_grid.py) still holds the subgridded fine lane's and the NU dual-average path's copy of the geometry loop; a later S1 step retires it.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, NamedTuple, cast

import jax

import jax.numpy as jnp

from rfx._internal._precision import resolve_field_dtype
from rfx.model.tensor_operands import TensorOperands
from rfx.core.jax_utils import is_tracer
from rfx.core.yee import (
    MaterialArrays, add_film, add_lumped_eps, cell_owned_component_materials,
    component_h_materials, edge_averaged_materials, edge_mean_components,
    lumped_components, lumped_total, permittivity_without_lumped,
)
from rfx.geometry.csg import Box, _grid_coords
from rfx.geometry.cross_section import realize_sections
from rfx.geometry._pole_keying import _accumulate_pole_mask, _clear_pole_masks, _spec_from_pole_masks
from rfx.geometry.rasterize_grid import (
    GridCoords, _material_cell_mask, assert_declared_span_is_filled,
    cell_sizes_from_nonuniform_grid, cell_sizes_from_uniform_grid,
    centres_from_nonuniform_grid, centres_from_uniform_grid,
    classify_pec_entry, coords_from_nonuniform_grid, extend_cpml_pad_materials,
    fine_high_walls, unpadded_high_walls,
    refuse_vaporized_sheets, sheet_end_rows, sheet_footprint_traced, sheet_spec_from_shape,
)
from rfx.geometry.smoothing import continued_conductor_shape
from rfx.materials.debye import DebyePole
from rfx.materials.lorentz import LorentzPole
from rfx.materials.thin_conductor import (
    check_sheet_occupancy, sheet_bounds,
)
from rfx.model.graded_grid import NonUniformGrid, e_node_dual_spacings


def assembled_as_pec(sim, entry) -> bool:
    """Does the assembly below route this geometry entry to the PEC branch?

    The one realized PEC predicate: the RESOLVED material's concrete
    ``sigma >= sim._PEC_SIGMA_THRESHOLD``, as ``assemble_cells`` keys it, not
    the literal name "pec" -- a named copper at 5.8e7 S/m is PEC there too.
    An unresolvable name falls back to the literal "pec"; a traced sigma is
    not PEC (it never reaches the PEC branch as a concrete number).
    """
    try:
        mat = sim._resolve_material(entry.material_name)
    except KeyError:
        return entry.material_name == "pec"
    sigma = getattr(mat, "sigma", 0.0)
    if is_tracer(sigma):
        return False
    return float(sigma or 0.0) >= float(getattr(sim, "_PEC_SIGMA_THRESHOLD", 1e6))


def assemble_cells(
    sim, grid, *, include_thin_conductors=True, include_cpml_pad_extension=True,
    sheet_specs=None, pec_sheets=None, pec_wires=None, pad_fill_findings=None,
    check_declared_span=True,
    geometry_masks=None, assembly_entries=None, n_devices=1,
):
    """Build material arrays plus per-pole dispersion masks.

    Lattice ownership contract: PEC geometry entries are
    classified as VOLUME (centre-sampled cells, into ``pec_mask``),
    SHEET (a zero-thickness Box, into ``pec_sheets``) or WIRE (a
    sub-cell ``PolylineWire``, into ``pec_wires``); PEC thin
    conductors are sheets.  Sheets and wires own no cell and are NOT
    in ``pec_mask``; realize them with
    ``rfx.boundaries.pec.realized_pec_edge_masks``.

    Parameters
    ----------
    n_devices : int, default 1
        Device count of the caller's run mesh. Multiple devices judge concrete
        values before staging; outer-traced material values are not judged.
    sheet_specs : list or None
        Out-parameter for surface-impedance sheets. These carry a separate
        node-thin operator rather than folding into the volume sigma.
    geometry_masks, assembly_entries : list or None
        Out-parameters for the geometry masks and conductor classification
        records consumed by the realized-conductor object. Entries retain
        the original declaration's identity through conductor continuation.
    pec_sheets, pec_wires : list or None
        Out-parameters (same pattern as ``sheet_specs``) so the
        positional return tuple stays unchanged.  Sheets and wires are
        always classified, but they own no cell, so a caller that
        passes no collector gets a ``pec_mask`` with the sheet MISSING
        — not a mask that contains it.  Omitting the collectors on a
        model that HAS a sheet or a wire is therefore a ``ValueError``
        naming the caller (:func:`rfx.api._compile._refuse_uncollected_pec`), not a
        mask the caller cannot tell from a conductor-free model.  A
        caller that steps fields realizes what it collected; a caller
        that only reads cells still passes ``pec_sheets=[],
        pec_wires=[]`` and drops the result, which makes "I read cells
        only" an explicit decision at the call site.
    pad_fill_findings : list or None
        Uniform-grid out-parameter. When a list is given, a declared-but-unfilled
        span at a padded hi face is APPENDED to it instead of
        raising ``PadFillShortfall``. ``fidelity_report`` passes one:
        an audit whose job is to show where the realized model differs
        from the declared one has to show this difference too, and a
        report that refuses to run instead of naming the defect is the
        opposite of useful. A solve passes
        nothing and gets the raise, because there the pad would be
        filled with vacuum and the answer would be wrong.
    include_thin_conductors : bool, default True
        When False, stop one step short of the finished arrays and
        return the state as it is *before* the ``_thin_conductors``
        stage below — i.e. geometry rasterized and the CPML pad
        extended, but no thin conductor applied yet. Everything else
        (pole masks, conformal-face PEC injection, the ``has_pec``
        decision) is unchanged, so the only difference is that a
        lossy conductor's cells still carry their background material
        and PEC thin sheets are absent from ``pec_sheets`` (they own no cells).

        Only ``rfx.vmap_sweep`` passes False, and it needs this
        because the ORDER here is load-bearing: the pad is extended
        BEFORE thin conductors are applied. Their geometry now continues
        through reached absorbing faces before application. The batched sweep path has to re-extend
        the pad for each swept value, and extending the *finished*
        arrays would copy the conductor's array values instead of realizing
        its continued geometry. Handing that path the
        pre-conductor arrays and letting it re-apply the same shared
        ``apply_thin_conductor`` afterwards reproduces this order
        instead of approximating it.

        The default is True and no other caller passes it, so
        ``run()`` and every existing path are unaffected by
        construction.
    include_cpml_pad_extension : bool, default True
        When False, skip the CPML pad extension entirely and return the
        arrays exactly as the geometry rasterized them — vacuum in the
        padding, and vacuum at any boundary node the rasterizer dropped.
        Unpadded high walls are handled by the component consumers.

        The shared pad-extension rule also repairs the dropped hi-face boundary node, an interior cell not covered by
        ``Shape.mask``. Re-extending already-extended arrays lets a batched sweep inherit the base material there
        instead of its swept value. Supply unextended arrays so each swept element receives the complete shared rule.

    Returns
    -------
    materials, debye_spec, lorentz_spec, pec_mask, pec_shapes, boundary_pec_shapes, kerr_chi3
        pec_mask is a boolean array (True at PEC cells) or None.
        pec_shapes is a list of Shape objects that are PEC.
        boundary_pec_shapes is a list of PEC shapes from boundary conditions.
        kerr_chi3 has the run coefficient dtype, or is None.

    Materials/poles retain declaration order and the run coefficient dtype.
    Overrides and design boxes enter the cell stage in ``model.overrides``.
    """
    # Coefficients keep the float32 floor for float16 field storage.
    dtype = jnp.promote_types(resolve_field_dtype(sim._precision) or jnp.float32, jnp.float32)
    # Start with vacuum
    eps_r = jnp.ones(grid.shape, dtype=dtype)
    sigma = jnp.zeros(grid.shape, dtype=dtype)
    mu_r = jnp.ones(grid.shape, dtype=dtype)
    chi3_arr = jnp.zeros(grid.shape, dtype=dtype)
    pec_mask = jnp.zeros(grid.shape, dtype=jnp.bool_)
    pec_shapes = []
    has_kerr = False
    # Track whether any PEC cells were added as a Python-side (static)
    # predicate. This replaces a later ``bool(jnp.any(pec_mask))``, which
    # is a host-side boolean conversion on a device array — fine eagerly,
    # but it raises TracerBoolConversionError when the whole forward()
    # is wrapped in an outer ``jax.jit`` (the geometry-derived pec_mask
    # becomes a tracer). PEC cells enter pec_mask only from a PEC geometry
    # entry, keyed on static config; PEC thin conductors own sheets, not cells.
    # A Python flag set when volume cells are added is equivalent (it can only
    # differ when a PEC shape's mask is empty — e.g. entirely outside the
    # grid — where returning the all-False mask is a downstream no-op).
    has_pec_cells = False

    # Collect per-pole masks so distinct materials do not inherit
    # each other's dispersion poles. Keyed per
    # ``rfx.geometry._pole_keying._pole_key``: pole value when
    # hashable (equal poles dedupe/merge as before), ``id(pole)``
    # only for unhashable traced poles. Values are (pole, mask).
    debye_masks_by_pole: dict[DebyePole | int, tuple[DebyePole, jnp.ndarray]] = {}
    lorentz_masks_by_pole: dict[LorentzPole | int, tuple[LorentzPole, jnp.ndarray]] = {}

    # Grid type, not constant widths: constant-profile NU retains its sampler
    # and carrier restrictions. Uniform custom shapes may only implement mask(grid).
    nonuniform = isinstance(grid, NonUniformGrid)
    lane = "non-uniform" if nonuniform else "uniform"
    from rfx.geometry.rasterize_grid import volume_domain_faces
    domain_faces = volume_domain_faces(grid)
    sampling_grid = None if nonuniform and not grid.periodic_axes else grid
    if nonuniform:
        _coords = coords_from_nonuniform_grid(grid)
        _cell_sizes = cell_sizes_from_nonuniform_grid(grid)
        _centres = centres_from_nonuniform_grid(grid, _coords)
    else:
        _cx, _cy, _cz = _grid_coords(grid)
        _coords = GridCoords(x=_cx, y=_cy, z=_cz, shape=grid.shape)
        _centres = centres_from_uniform_grid(grid)
        _cell_sizes = cell_sizes_from_uniform_grid(grid)
    _pec_sheets = pec_sheets if pec_sheets is not None else []
    _pec_wires = pec_wires if pec_wires is not None else []

    # a structure declared out to a padded face must rasterize to
    # within the one node the half-open Box rule costs it. Checked only
    # when a pad will actually be filled from that edge, and only on a
    # concrete mask -- under an outer jit the mask is a tracer and the
    # question cannot be asked on the host.
    # The declared-span audit is a uniform-only contract.
    # The shared solve builder runs the same check on every grid itself
    # (rfx.model.pad_fill) and passes check_declared_span=False.
    _check_pad_fill = (check_declared_span and not nonuniform and include_cpml_pad_extension
                       and sim._boundary in ("cpml", "upml")
                       and sim._cpml_layers > 0)
    from rfx.geometry.smoothing import UnextendableShape, continued_conductor_shape, warn_unextendable_shapes
    conductor_findings: list[UnextendableShape] = []

    # NU historically continues all PEC declarations before sampling any entry.
    sections = realize_sections(sim._geometry, grid)
    geometry = [replace(entry, shape=continued_conductor_shape(
                    sim, grid, entry.shape, entry=entry, unextendable=conductor_findings))
                if sim._resolve_material(entry.material_name).sigma >= sim._PEC_SIGMA_THRESHOLD
                else entry for entry in sections] if nonuniform else sections
    for declared_entry, section, entry in zip(sim._geometry, sections, geometry, strict=True):
        mat = sim._resolve_material(entry.material_name)
        mask = _material_cell_mask(entry.shape, _coords, _centres,
                                   grid=sampling_grid, cell_sizes=_cell_sizes, domain_faces=domain_faces,
                                   name=entry.material_name, refuse_empty=mat.sigma < sim._PEC_SIGMA_THRESHOLD)

        if mat.sigma >= sim._PEC_SIGMA_THRESHOLD:
            solved_shape = entry.shape if nonuniform else continued_conductor_shape(
                sim, grid, entry.shape, entry=entry, unextendable=conductor_findings)
            # True PEC: volume cells into pec_mask (centre
            # sampled, §1.1); a zero-thickness Box is a sheet; a
            # sub-cell PolylineWire is a filament. eps/sigma stay at
            # vacuum values either way.
            cells, sheet, wire = classify_pec_entry(
                solved_shape, _coords, _centres, _cell_sizes,
                name=entry.material_name, grid=sampling_grid, domain_faces=domain_faces,
                nominal_grid=grid)
            if assembly_entries is not None:
                assembly_entries.append((id(declared_entry), cells, sheet, wire, solved_shape))
            if cells is not None:
                pec_mask = pec_mask | cells
                has_pec_cells = True
                mask = cells
            elif sheet is not None:
                _pec_sheets.append(sheet)
                # Uniform chi3 uses the sheet footprint; NU retains its sampler.
                if not nonuniform:
                    mask = sheet.footprint
            else:
                _pec_wires.append(wire)
            pec_shapes.append(solved_shape)
        else:
            # The pad
            # extension replicates eps/sigma/mu, never ``pec_mask``, so
            # the vacuum-in-the-pad failure this checks for cannot happen
            # to a PEC entry. Asking about one would report a condition
            # that does not exist, in a message about dielectric pads.
            # It has to sit AFTER classify_pec_entry, because that is
            # what decides which an entry is.
            # Read the DECLARED domain, not ``sim._domain``: that
            # attribute is a mesh descriptor and reading it RESOLVES the
            # mesh. differentiable_material_fit builds its grid once and
            # then assembles a brand-new Simulation carrying traced
            # materials on every step; that object has never resolved
            # its mesh, so the read would run the auto-mesh planner on a
            # tracer, which refuses. Assembly is handed a built ``grid``
            # and must not plan a mesh. ``domain`` is a required
            # constructor argument, so the declaration is always there.
            if _check_pad_fill and not is_tracer(mask):
                assert_declared_span_is_filled(
                    entry.material_name, entry.shape, mask, grid,
                    sim._unresolved_domain,
                    record=pad_fill_findings)
            eps_r = jnp.where(mask, mat.eps_r, eps_r)
            sigma = jnp.where(mask, mat.sigma, sigma)
            mu_r = jnp.where(mask, mat.mu_r, mu_r)
            # The entry replaces the cells it writes, the earlier entries' poles included.
            # A PEC entry writes no cell material, so it leaves the poles as well.
            # The Kerr coefficient follows the same rule: the entry's own value is written
            # below when it has one; otherwise the earlier value is removed here.
            if has_kerr:
                chi3_arr = jnp.where(mask, 0.0, chi3_arr)
            _clear_pole_masks(debye_masks_by_pole, mask)
            _clear_pole_masks(lorentz_masks_by_pole, mask)

        if geometry_masks is not None and mat.sigma < sim._PEC_SIGMA_THRESHOLD:
            geometry_masks.append((id(declared_entry), mask))

        if mat.chi3 != 0.0:
            from rfx.boundaries.pec import SheetFootprint
            if isinstance(mask, SheetFootprint):
                index = mask.plane_index
                chi3_arr = chi3_arr.at[index].set(
                    jnp.where(mask.plane_view, mat.chi3, chi3_arr[index]))
            else:
                chi3_arr = jnp.where(mask, mat.chi3, chi3_arr)
            has_kerr = True

        pole_mask = mask
        if mat.debye_poles or mat.lorentz_poles:
            # Poles retain their declared occupancy, before continuation.
            pole_mask = _material_cell_mask(section.shape, _coords, _centres,
                                            grid=sampling_grid, cell_sizes=_cell_sizes, domain_faces=domain_faces,
                                            name=entry.material_name, refuse_empty=mat.sigma < sim._PEC_SIGMA_THRESHOLD)
            if mat.sigma >= sim._PEC_SIGMA_THRESHOLD and cells is not None:
                from rfx.geometry.rasterize_grid import pec_volume_cell_mask
                pole_mask = pec_volume_cell_mask(section.shape, _centres, _cell_sizes, grid=sampling_grid, domain_faces=domain_faces)

        if mat.debye_poles:
            for pole in mat.debye_poles:
                _accumulate_pole_mask(debye_masks_by_pole, pole, pole_mask)

        if mat.lorentz_poles:
            for pole in mat.lorentz_poles:
                _accumulate_pole_mask(lorentz_masks_by_pole, pole, pole_mask)

    # The NU stepper uses the grid's periodic axes in its 3-D curl and
    # conductor convention. The guard must ask with the SAME flags
    # or it judges a different seam from the one the solve uses.
    # Geometry-sheet admission still precedes pads and thin sheets;
    # preserve that ordering while carrying the realized grid flags
    # through the guard on both periodic and non-periodic meshes.
    if nonuniform:
        pec_mask = _optional_pec_mask(pec_mask, has_pec_cells)
        refuse_vaporized_sheets(_pec_sheets, lane=lane, periodic=tuple(a in grid.periodic_axes for a in "xyz"))

    # Extend material properties into CPML padding so that guided
    # modes in dielectric waveguides see an impedance-matched absorber
    # (equivalent to UPML).  Each CPML face copies the interior-edge
    # slice outward, as if the geometry continued beyond the domain.
    # extend_cpml_pad_materials supplies the shared pad-extension rule.
    #
    # Dispersion-pole masks are deliberately NOT extended here: extending a high-Q (Q~60) Lorentz pole into
    # the pad turns a stable edge-touching simulation into a divergent
    # one (last/mid energy ratio 649 vs 0.12-0.16 decaying on every
    # other tested variant, including the static extension below with
    # the same pole left un-extended in the interior) — with no NaN
    # and no exception, so nothing downstream catches it. See
    # extend_cpml_pad_materials's docstring.
    #
    # And the hi-face fallback never promotes a pole-carrying column's
    # STATICS either: promoting them puts the material's eps_inf
    # without its poles into the pad and the repaired boundary node — a
    # material no declared model has — which moved a committed Debye
    # recovery from its pinned 11% error to 32%, past its 20% gate.
    # The combined pole mask below gates exactly that fallback; static materials receive both
    # hi-face fallback promotion and boundary-node repair.
    # Omitting pad extension on the NU lane gives an edge-touching structure a different
    # absorber medium per path: measured 736 pad
    # cells eps 4.0-vs-1.0 at the slab's k=9 layer. The uniform-mesh reduction
    # anchor diverged wherever that mismatch interacted with subpixel smoothing.
    # Extend statics only, before thin folds. Never extend poles or Kerr;
    # pole occupancy gates hi-face static promotion.
    if include_cpml_pad_extension:
        # Per-face allocation: (pad_{axis}_lo / _hi). Periodic
        # faces and unpadded high walls stay untouched. Absorbing faces
        # continue the material into the pad. The depth matches the actual
        # allocation on that face (``pad_*_lo`` or ``pad_*_hi``).
        plx, phx = grid.pad_x_lo, grid.pad_x_hi
        ply, phy = grid.pad_y_lo, grid.pad_y_hi
        plz, phz = grid.pad_z_lo, grid.pad_z_hi
        _pole_mask_any = None
        for _, _pmask in (list(debye_masks_by_pole.values())
                          + list(lorentz_masks_by_pole.values())):
            _pole_mask_any = (_pmask if _pole_mask_any is None
                              else (_pole_mask_any | _pmask))
        from rfx.model.realization_continuation import retain_continuation
        retain_continuation(sim, grid, geometry_masks, eps_r, sigma, mu_r, _pole_mask_any)
        eps_r, sigma, mu_r = extend_cpml_pad_materials(
            eps_r, sigma, mu_r, plx, phx, ply, phy, plz, phz,
            dispersion_pole_mask=_pole_mask_any,
        )

    materials = MaterialArrays(eps_r=eps_r, sigma=sigma, mu_r=mu_r)

    # Apply thin conductors (PEC thin sheets go to ``pec_sheets``,
    # never to pec_mask; f0 sheets to ``sheet_specs``; DC folds to sigma).
    # This runs AFTER material-array extension, with continued geometry.
    # rfx.vmap_sweep depends
    # on being able to observe the state just before this stage — see
    # ``include_thin_conductors`` in this function's docstring.
    if include_thin_conductors:
        materials, pec_mask = _fold_thin_conductors(
            sim, grid, materials, pec_mask, pec_shapes, _pec_sheets,
            sheet_specs, geometry_masks, assembly_entries, conductor_findings)

    # Node-pinned PEC sheets (add_pinned_sheet): built from node indices,
    # so the same call gives the same footprint here and on the NU lane.
    # Gated with the metric thin conductors so vmap_sweep's
    # ``include_thin_conductors=False`` observation point still sees the
    # state before EVERY sheet.
    # Node-pinned PEC sheets (add_pinned_sheet): built from node indices, so
    # they need no node POSITION and are the one sheet declaration a traced
    # mesh can carry. Same helper as the uniform lane, so the two cannot
    # disagree on what a pinned range realizes.
    if include_thin_conductors:
        from rfx.materials.thin_conductor import pinned_sheet_spec
        for _ps in getattr(sim, "_pinned_sheets", ()) or ():
            _pec_sheets.append(pinned_sheet_spec(grid, _ps))

    # Stage 1 conformal PEC face-shift (issue: WR-90 mesh-conv xfail).
    # When an axis is declared ``Boundary(conformal=True)`` we promote
    # its boundary-face PEC into a half-space ``Box`` injected into
    # ``pec_shapes`` so the existing Dey-Mittra path
    # (``run_uniform(conformal_pec=True, pec_shapes=…)``) sees a real
    # PEC volume at the physical wall coordinate. Default off keeps
    # the current binary ``apply_pec_faces`` semantics bit-identical.
    # Boundary-face half-space boxes (conformal=True faces only).
    # Tracked separately from geometry pec_shapes so the normalize=True
    # reference run sees only boundary walls — not interior PEC obstacles.
    boundary_pec_shapes: list = []
    # Only the uniform Dey-Mittra consumer carries boundary half-space shapes.
    conformal_faces = () if nonuniform else sim._boundary_spec.conformal_faces()
    if conformal_faces:
        # Declared, not resolved: see the pad-fill check above.
        _conformal_domain = sim._unresolved_domain
        big = max(_conformal_domain) * 100.0
        for face in conformal_faces:
            axis_name, side = face.split("_")
            axis_idx = "xyz".index(axis_name)
            # Auto-derive wall coordinate from waveguide ports whose
            # propagation direction is *transverse* to this axis.
            # Take the most restrictive aperture: max(lo) for the
            # lo-face wall, min(hi) for the hi-face wall — that is
            # the largest waveguide-interior region all ports agree
            # to leave free of PEC.
            wall_lo = 0.0
            wall_hi = float(_conformal_domain[axis_idx])
            for entry in sim._waveguide_ports:
                if entry.direction[1] == axis_name:
                    # Port-normal axis — no transverse wall on this
                    # face from this port.
                    continue
                rng = (entry.x_range, entry.y_range,
                       entry.z_range)[axis_idx]
                if rng is None:
                    # Port covers full domain along this axis —
                    # contributes no fractional cell.
                    continue
                wall_lo = max(wall_lo, float(rng[0]))
                wall_hi = min(wall_hi, float(rng[1]))

            corner_lo = [-big, -big, -big]
            corner_hi = [big, big, big]
            if side == "lo":
                # Skip when the wall coincides with the grid origin
                # (y=0 PEC face): the binary apply_pec_faces handles
                # this exactly and a Dey-Mittra Box at corner_hi=0
                # would impose a spurious 0.5 weight on the cell at
                # j=0. Only inject when an actual interior region
                # past the lo face needs to be PEC-fied.
                if wall_lo <= 0.0:
                    continue
                corner_hi[axis_idx] = wall_lo
            else:  # hi
                # Always inject on the hi side. The grid often
                # extends past the declared domain due to dx-snap or
                # CPML padding on other axes, so a fractional cell
                # exists at the wall even when ``wall_hi`` equals
                # the user-declared domain extent. When no
                # fractional cell is present (grid edge ≤
                # wall_hi), the SDF naturally produces weight=1
                # everywhere and the Box is a harmless no-op.
                corner_lo[axis_idx] = wall_hi
            _bpec_box = Box(tuple(corner_lo), tuple(corner_hi))
            pec_shapes.append(_bpec_box)
            boundary_pec_shapes.append(_bpec_box)

    debye_spec = _spec_from_pole_masks(debye_masks_by_pole)
    lorentz_spec = _spec_from_pole_masks(lorentz_masks_by_pole)
    from rfx.materials.pole_map import sample_spec, refuse_maps
    if n_devices > 1 and lorentz_spec is not None:
        refuse_maps(lorentz_spec[0], "distributed_v2 / distributed_nu")
    lorentz_spec = sample_spec(lorentz_spec, grid, grid.shape)

    if not nonuniform:
        pec_mask = _optional_pec_mask(pec_mask, has_pec_cells)
    kerr_chi3 = chi3_arr if has_kerr else None
    from rfx.materials.thin_conductor import (
        warn_sheet_planes_inside_dielectric,
    )
    # a sheet plane buried strictly inside a dielectric body is
    # the geometry the declaration did NOT describe. Warn (preflight
    # names it too); nothing is re-sampled.
    warn_sheet_planes_inside_dielectric(_pec_sheets, materials.eps_r)
    from rfx.api._compile import _refuse_uncollected_pec
    _refuse_uncollected_pec(_pec_sheets if pec_sheets is None else (),
                            _pec_wires if pec_wires is None else (),
                            lane=lane)
    if not nonuniform:
        refuse_vaporized_sheets(_pec_sheets, lane=lane, periodic=sim._periodic_flags())
    warn_unextendable_shapes(conductor_findings)
    from rfx.model.pole_stability import courant_budget, refuse_unstable_cells
    refuse_unstable_cells(materials, lorentz_spec, grid.dt, courant_budget(grid),
                          grid_kind=type(grid).__name__, debye_spec=debye_spec,
                          in_program=n_devices < 2)
    return materials, debye_spec, lorentz_spec, pec_mask, pec_shapes, boundary_pec_shapes, kerr_chi3


def _optional_pec_mask(mask, has_pec_cells):
    """Keep eager empty masks absent and the outer-jit decision static."""
    # Eager path keeps the exact ``jnp.any`` test (a PEC shape whose mask is
    # empty -- e.g. entirely outside the grid -- still returns None, so the
    # eager result is bit-identical). Only under an outer ``jax.jit`` trace,
    # where pec_mask is a tracer and cannot be host-converted to bool, do we
    # fall back to the static Python predicate (which can over-approximate
    # only in that empty-mask corner). This makes forward()/optimize()
    # wrappable in an outer jax.jit without changing any eager behaviour.
    has_pec = has_pec_cells if is_tracer(mask) else bool(jnp.any(mask))
    return mask if has_pec else None


def _fold_thin_conductors(sim, grid, materials, pec_mask, pec_shapes, pec_sheets,
                          sheet_specs, geometry_masks, assembly_entries, findings):
    """Continue declarations and apply the one model fold in declared order."""
    from rfx.model.film_geometry import prepare_film_footprints
    conductors = [replace(tc, shape=continued_conductor_shape(
        sim, grid, tc.shape, entry=tc, unextendable=findings)) for tc in sim._thin_conductors]
    films = prepare_film_footprints(conductors, grid)
    for i, (declared, tc) in enumerate(zip(sim._thin_conductors, conductors)):
        from rfx.model.thin_conductors import admit_dc_plane, fold_thin_conductor
        admit_dc_plane(declared, grid, pmc_faces=sim._boundary_spec.pmc_faces(), mode=sim._mode)
        key = id(declared)
        materials, pec_mask = fold_thin_conductor(
            grid, tc, materials, pec_mask=pec_mask, sheet_specs=sheet_specs,
            sheets=pec_sheets, geometry_masks=geometry_masks, geometry_key=key, snap=sim._snap,
            film_geometry=films.get(i), name=getattr(declared, 'name', None) or f'thin_conductor[{i}]')
        if assembly_entries is not None:
            assembly_entries.append((key, None, pec_sheets[-1] if tc.is_pec else None,
                                     None, tc.shape))
        if tc.is_pec:
            pec_shapes.append(tc.shape)
    return materials, pec_mask


class ComponentCells(NamedTuple):
    """Finished cell arrays and the occupancy specs returned by assemble_cells."""

    materials: MaterialArrays
    debye_spec: object = None
    lorentz_spec: object = None


class ComponentDispersion(NamedTuple):
    """ADE pole coefficients; weights exist only for dt-less direct callers."""

    poles: tuple
    coefficients: object
    weights: object
    dt: object


class KernelComponents(NamedTuple):
    """Only component operands read by a time step (no assembly arrays)."""

    eps_update: tuple
    sigma_update: tuple
    mu_update: tuple
    tensor: TensorOperands | None = None


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class ComponentMaterials:
    """Realized volume operands, separate stamps, and finished kernel arrays.

    ``eps``/``sigma``/``mu`` hold volume values. ``*_update`` include only
    the corresponding component's lumped/wire stamp, already added once.
    UPML retains its historical cell-owned E convention explicitly. Tensor
    operands are carried in ``tensor``; design windows remain separate.
    """

    eps: tuple
    sigma: tuple
    mu: tuple
    eps_lumped: tuple
    sigma_lumped: tuple
    mu_wire: tuple
    eps_update: tuple
    sigma_update: tuple
    mu_update: tuple
    upml_eps: tuple
    upml_sigma: tuple
    debye: ComponentDispersion | None
    lorentz: ComponentDispersion | None
    cells_view: MaterialArrays
    periodic: tuple = field(metadata={"static": True})
    grid_key: tuple = field(metadata={"static": True})
    source_upml: bool = field(default=False, metadata={"static": True})
    tensor: TensorOperands | None = None
    pole_sets_judged: bool = field(default=False, metadata={"static": True})


from types import SimpleNamespace  # noqa: E402


@dataclass(frozen=True)
class EdgePoles:
    """Pole specs for a lane that keeps no whole-domain realization (the
    distributed runners): carried in the ``components`` slot of the materials
    handed to the drive builders only. An edge's ADE terms are built from the
    cells around that edge, by the functions the kernels' coefficients use."""

    debye_spec: tuple[Any, Any] | None
    lorentz_spec: tuple[Any, Any] | None
    grid: Any = None
    field_dtype: object = field(kw_only=True)

    def at(self, cell, dt):
        from rfx.stepping.slab import place
        lo = tuple(max(int(i) - 1, 0) for i in cell)
        window = tuple(slice(a, int(i) + 1) for a, i in zip(lo, cell))
        local = (slice(None),) + tuple(int(i) - a for a, i in zip(lo, cell))
        shape = tuple(int(i) + 1 - a for a, i in zip(lo, cell))
        out: list[Any] = []
        for spec, kind in ((self.debye_spec, "Debye"), (self.lorentz_spec, "Lorentz")):
            if spec is None:
                out.append(None)
                continue
            from rfx.materials.pole_map import SampledPoleMap, sample_spec
            if kind == "Lorentz":
                spec = sample_spec(spec, self.grid, self.grid.shape)
            poles, masks = spec
            masks = masks if isinstance(masks, (tuple, list)) else [masks] * len(poles)
            poles = [replace(p, delta=p.delta[window], kappa=p.kappa[window],
                             centres=tuple(a[w] for a, w in zip(p.centres, window)))
                     if isinstance(p, SampledPoleMap) else p for p in poles]
            from rfx.model.host_assembly import assembly_device, coefficient_device
            local_masks = [m if m is None else m[window] for m in masks]
            if assembly_device() is not None:
                target = coefficient_device()
                local_masks = jax.tree.map(lambda a: place(a, target), local_masks)
            cut = (poles, local_masks)
            widths = electric_cell_sizes(self.grid)
            widths = None if widths is None else tuple(
                None if d is None else d[w] for d, w in zip(widths, window))
            terms = _realize_poles(cut, (False,) * 3, kind, SimpleNamespace(dt=dt), shape,
                                   high_wall=tuple(wall and w.stop == n for wall, w, n in
                                       zip(unpadded_high_walls(self.grid), window, self.grid.shape)),
                                   cell_sizes=widths, field_dtype=self.field_dtype).coefficients
            out.append(jax.tree.map(lambda value: value[local], terms))
        return out


def _ade_cb(eps, sigma, dt, axis, debye_terms, lorentz_terms):
    """The dispersive E update's curl coefficient on one edge."""
    from rfx.materials.debye import debye_e_coeffs
    from rfx.materials.lorentz import lorentz_e_coeffs, mixed_e_component_coeffs
    operands = ((eps,) * 3, (sigma,) * 3)
    dc = lc = None
    if debye_terms is not None:
        dc = debye_e_coeffs(operands, dt, *debye_terms)
    if lorentz_terms is not None:
        lc = lorentz_e_coeffs(operands, dt, *lorentz_terms)
    if dc is not None and lc is not None:
        return mixed_e_component_coeffs(dc, lc, axis, dt)[1]
    return cast(Any, dc if dc is not None else lc).cb[axis]


def tensor_operand_at(materials, cell, component):
    """The attached tensor operand the step's E update reads at one edge.

    Returns ``(kind, value)`` or None. None means no attached operand
    replaces the plain edge (no tensor, or a dispersive update, which reads
    no tensor), so the caller keeps the plain path. ``kind`` names the
    update that steps the edge:

    - ``"upml"``: the UPML E update, which reads the float32 tensor diagonal
      (``init_upml(aniso_eps=...)``) with the cell-owned conductivity;
    - ``"inv"``: the Stage-2 inverse ``tensor.inv_eps`` (``update_e_aniso_inv``);
    - ``"eps"``: the diagonal ``tensor.eps`` (smoothed, full tensor or
      conformal ``eps/w``; ``update_e_aniso``, ``update_e_nu_aniso``).
    """
    c = getattr(materials, "components", None)
    tensor = getattr(c, "tensor", None)
    if (tensor is None or getattr(c, "debye", None) is not None
            or getattr(c, "lorentz", None) is not None):
        return None
    axis = {"ex": 0, "ey": 1, "ez": 2}[str(component).lower()]
    cell = tuple(cell)
    if getattr(c, "source_upml", False):
        if tensor.eps is None:
            return None
        return "upml", jnp.asarray(tensor.eps[axis][cell]).astype(jnp.float32)
    if tensor.inv_eps is not None:
        return "inv", tensor.inv_eps[axis][cell]
    if tensor.eps is not None:
        return "eps", tensor.eps[axis][cell]
    return None


def upml_operands_at(materials, cell, component):
    """The UPML E update's operands ``(eps, sigma)`` at one edge.

    ``init_upml`` forms every E coefficient from cell-owned operands, not
    from the four-cell edge mean: the attached tensor's float32 diagonal
    when there is one, else ``components.upml_eps``, with
    ``components.upml_sigma``. Under ``source_upml`` a drive's coefficient
    (:func:`e_update_coefficient_at`) and a lumped element's denominator
    (:func:`rfx.lumped.edge_update_denominator`) both read them here.
    """
    c = materials.components
    axis = {"ex": 0, "ey": 1, "ez": 2}[str(component).lower()]
    cell = tuple(cell)
    operand = tensor_operand_at(materials, cell, component)
    eps = operand[1] if operand is not None else c.upml_eps[axis][cell]
    return eps, c.upml_sigma[axis][cell]


def upml_update_cb(eps, sigma, dt):
    """UPML's interior E coefficient ``Cb`` (``sigma_perp = 0``) from one
    edge's operands, in the float32 arithmetic ``init_upml`` uses."""
    from rfx.boundaries.upml import _upml_e_coeffs_si, _upml_e_coeffs_eps_r
    from rfx.core.yee import si_value_eps_r_grad
    return si_value_eps_r_grad(
        _upml_e_coeffs_si, _upml_e_coeffs_eps_r, jnp.float32(0), eps,
        jnp.asarray(sigma).astype(jnp.float32), jnp.float32(dt))[1]


def e_update_material_at(materials, cell, component, periodic=(False, False, False), *, grid=None, cell_sizes=None, high_wall=None):
    """Relative epsilon and conductivity of the realized E update at one edge.

    Stamps are already included in the stored operands. Legacy callers without
    a realization retain the single-edge averaging rule until they migrate.
    With an attached tensor the permittivity is the operand the step reads
    (:func:`tensor_operand_at`); an edge stepped by the inverse permittivity
    has no permittivity to return, and its readers use the inverse form.
    """
    c = getattr(materials, "components", None)
    from rfx.model._drive_window import WindowedDrive
    if isinstance(c, WindowedDrive):
        local_materials, local_cell = c.at(materials, cell)
        return e_update_material_at(local_materials, local_cell, component, periodic)
    if c is None or isinstance(c, EdgePoles):
        from rfx.core.yee import cell_component_e_materials
        grid = c.grid if isinstance(c, EdgePoles) else grid
        if high_wall is None:
            if grid is None:
                raise TypeError("raw edge material lookup requires grid or high_wall")
            high_wall = unpadded_high_walls(grid)
        return cell_component_e_materials(materials, cell, component, periodic,
                                         high_wall=high_wall,
                                         cell_sizes=(cell_sizes if cell_sizes is not None else
                                             electric_cell_sizes(grid)))
    axis = {"ex": 0, "ey": 1, "ez": 2}[str(component).lower()]
    cell = tuple(cell)
    operand = tensor_operand_at(materials, cell, component)
    if operand is not None:
        kind, value = operand
        if kind == "inv":
            raise ValueError(
                f"the E update at edge {cell} ({component}) reads the inverse "
                "permittivity; read its coefficient with e_update_coefficient_at "
                "or its denominator with edge_update_denominator, which use the "
                "inverse form, never a re-inverted permittivity")
        if kind == "upml":
            return value, c.upml_sigma[axis][cell]
        return value, c.sigma_update[axis][cell]
    return c.eps_update[axis][cell], c.sigma_update[axis][cell]


def e_update_coefficient_at(materials, cell, component, dt,
                            periodic=(False, False, False), *, host=False, grid=None):
    """Read the run's electric-current coefficient on one realized edge.

    Pole coefficients are sampled before constructing the scalar ADE operator;
    this avoids rebuilding grid-sized coefficient arrays for every source.
    ``host`` selects the graded current source's eps_r-units formula
    on plain edges. All dispersive coefficients use the kernel's algebra.
    With an attached tensor the coefficient is formed from the operand the
    step reads at the edge (:func:`tensor_operand_at`): the diagonal, the
    UPML form, or the inverse form through the wrapper ``update_e_aniso_inv``
    uses.
    """
    c = getattr(materials, "components", None)
    from rfx.model._drive_window import WindowedDrive
    if isinstance(c, WindowedDrive):
        local_materials, local_cell = c.at(materials, cell)
        return e_update_coefficient_at(local_materials, local_cell, component, dt,
                                       periodic, host=host)
    axis = {"ex": 0, "ey": 1, "ez": 2}[str(component).lower()]
    from rfx.model.host_assembly import assembly_device, coefficient_device
    from rfx.stepping.slab import place
    gathered = None
    if assembly_device() is not None and (c is None or isinstance(c, EdgePoles)):
        from rfx.core.yee import cell_component_e_materials
        model_grid = c.grid if isinstance(c, EdgePoles) else grid
        gathered = cell_component_e_materials(
            materials, cell, component, periodic,
            high_wall=unpadded_high_walls(model_grid),
            cell_sizes=electric_cell_sizes(model_grid),
            device=coefficient_device())
    if isinstance(c, EdgePoles):
        eps, sigma = gathered if gathered is not None else e_update_material_at(materials, cell, component, periodic, grid=grid)
        terms = c.at(cell, dt)
        from rfx.model.host_assembly import assembly_device
        if assembly_device() is not None:
            terms = jax.tree.map(lambda a: place(a, eps.sharding), terms)
        if terms[0] is not None or terms[1] is not None:
            return _ade_cb(eps, sigma, dt, axis, *terms)
        return _plain_drive_cb(eps, sigma, dt, host)
    operand = None if c is None else tensor_operand_at(materials, cell, component)
    if c is not None and c.source_upml:
        upml_eps, upml_sigma = upml_operands_at(materials, cell, component)
        return upml_update_cb(upml_eps, upml_sigma, dt)
    if c is not None and operand is not None and operand[0] == "inv":
        from rfx.core.yee import (si_value_eps_r_grad, _e_update_coeffs_inv_si,
                                  _ca_cb_inv_eps_r_units)
        return si_value_eps_r_grad(
            _e_update_coeffs_inv_si, _ca_cb_inv_eps_r_units,
            operand[1], c.sigma_update[axis][tuple(cell)], dt)[1]
    eps, sigma = gathered if gathered is not None else e_update_material_at(materials, cell, component, periodic, grid=grid)
    if c is not None and (c.debye is not None or c.lorentz is not None):
        pole_cell = (slice(None),) + tuple(cell)
        dt_terms = lt_terms = None
        if c.debye is not None:
            alpha, beta = c.debye.coefficients
            dt_terms = (alpha[pole_cell], tuple(b[pole_cell] for b in beta))
        if c.lorentz is not None:
            lt_terms = jax.tree.map(lambda value: value[pole_cell], c.lorentz.coefficients)
        from rfx.model.host_assembly import assembly_device
        if assembly_device() is not None:
            dt_terms, lt_terms = jax.tree.map(
                lambda a: place(a, eps.sharding), (dt_terms, lt_terms))
        return _ade_cb(eps, sigma, dt, axis, dt_terms, lt_terms)
    return _plain_drive_cb(eps, sigma, dt, host and operand is None)


def _plain_drive_cb(eps, sigma, dt, host):
    """A plain edge's drive coefficient: the graded current-source formula
    (eps_r units) when ``host``, else the uniform E update's own cb."""
    if host:
        from rfx.model.source_coefficients import current_source_cb
        return current_source_cb(eps, sigma, dt)
    from rfx.core.yee import e_update_coeffs
    return e_update_coeffs(eps, sigma, dt)[1]


def edge_coverage_weights(grid, covered, periodic):
    """Share of each E edge's four cells that ``covered`` marks, by the edge mean."""
    from rfx.core.yee import edge_averaged_materials
    return edge_averaged_materials(jnp.ones_like(covered), covered, periodic,
                                   high_wall=unpadded_high_walls(grid),
                                   cell_sizes=electric_cell_sizes(grid))[1]


def electric_cell_sizes(grid):
    """One-dimensional primal metrics; None axes retain the equal-cell path."""
    if grid is None:
        return None
    if hasattr(grid, "cells"):
        return tuple(None if grid.is_constant(a) else grid.cells(a) for a in range(3))
    # Legacy direct realization accepts metric records as well as grid classes.
    # A shape/dt-only record declares equal cells. Width records use the same
    # terminal-node duplicate convention as component_h_materials.
    if not hasattr(grid, "dx_arr"):
        return None
    import numpy as np
    out = []
    for d, n in zip((grid.dx_arr, grid.dy_arr, grid.dz), grid.shape):
        xp = jnp if is_tracer(d) else np
        d = xp.asarray(d)
        if d.shape[0] == n - 1:
            d = xp.concatenate((d, d[-1:]))
        out.append(None if not is_tracer(d) and np.all(d == d[0]) else d)
    return tuple(out)


def electric_grid_kwargs(grid):
    """Carry boundary ownership as well as metrics to source readers."""
    return dict(grid=grid)


def pole_component_weights(mask, periodic=(False, False, False), *, high_wall: tuple[bool, bool, bool], cell_sizes=None, field_dtype):
    """Dual-volume pole occupancy, using the electric material rule."""
    if mask is None:
        return None
    return edge_mean_components(jnp.asarray(mask, dtype=bool).astype(jnp.promote_types(field_dtype, jnp.float32)), periodic,
                                high_wall=high_wall, cell_sizes=cell_sizes)


def _realize_poles(spec, periodic, kind, grid, shape, *, high_wall, cell_sizes=None, view=None, field_dtype):
    if spec is None:
        return None
    from rfx.materials.pole_map import sample_spec, is_map, build_map_coeffs
    if kind == "Lorentz":
        spec = sample_spec(spec, grid, shape)
    poles, masks = spec
    if isinstance(masks, (tuple, list)):
        if len(masks) != len(poles):
            raise ValueError(f"Expected {len(poles)} {kind} masks, got {len(masks)}")
    else:
        masks = [masks] * len(poles)
    weights = tuple(pole_component_weights(_view_wall_cells(m, grid, view, high_wall), periodic,
                    high_wall=high_wall, cell_sizes=cell_sizes, field_dtype=field_dtype) for m in masks)
    if grid is None:
        return ComponentDispersion(tuple(poles), None, weights, None)
    if any(is_map(p) for p in poles):
        terms = build_map_coeffs(poles, masks, grid.dt, shape, weights, periodic=periodic,
                                 high_wall=high_wall, cell_sizes=cell_sizes)
        return ComponentDispersion(tuple(poles), terms, None, grid.dt)
    if kind == "Debye":
        from rfx.materials.debye import debye_pole_coeffs as build
    else:
        from rfx.materials.lorentz import lorentz_pole_coeffs as build
    return ComponentDispersion(tuple(poles), build(poles, grid.dt, shape, weights), None, grid.dt)


def _view_wall_cells(array, grid, view, high_wall):
    """Uniform slab ghosts can extend past the global wall's local row."""
    if array is None or view is None or not hasattr(view, "indices") or jnp.ndim(array) == 0:
        return array
    rows = jnp.arange(array.shape[0])
    inside = jnp.clip(grid.nx - 2 - view.indices[0], 0, array.shape[0] - 1)
    rows = jnp.where(high_wall[0] & (view.indices >= grid.nx - 1), inside, rows)
    return jnp.take(array, rows, axis=0)


def realize_components(cells, grid, *, periodic, view=None, dt=None, budget=None, grid_kind="Grid", high_wall=None,
                       field_dtype=jnp.float32):
    """Realize final cells once, using the existing E/pole and H rules.

    ``cells`` is a MaterialArrays or ComponentCells with dispersion specs.
    ``grid=None`` is the uniform-metric compatibility path for direct ADE
    callers. E materials and pole fractions use the same primal dual-volume
    weights; constant transverse axes retain the original arithmetic.
    Pole weights take the run's field dtype, with a float32 coefficient floor.
    Raw callers without a run retain the float32 default.
    """
    if high_wall is None:
        if grid is None:
            raise TypeError("raw material realization requires grid or high_wall")
        high_wall = unpadded_high_walls(grid)
    if view is not None:
        last = (jnp.any(view.indices[view.halo_lo:-view.halo_hi] == grid.nx - 1)
                if hasattr(view, "indices") else view.last)
        high_wall = (high_wall[0] & last, *high_wall[1:])
    pole_sets_judged = view is not None and isinstance(cells, ComponentCells) and cells.lorentz_spec is not None
    if isinstance(cells, ComponentCells):
        materials, debye_spec, lorentz_spec = cells
    else:
        materials, debye_spec, lorentz_spec = cells, None, None
    from rfx.materials.pole_map import sample_spec
    lorentz_spec = sample_spec(lorentz_spec, grid, materials.eps_r.shape)
    from rfx.model.pole_stability import courant_budget, refuse_unstable_cells
    if view is not None and periodic[0]:
        raise ValueError("slab realization of an x-periodic grid: the first slab's "
                         "edge mean would wrap onto its own last row, not global row nx-1")
    if view is not None and lorentz_spec is not None:
        if view.globals.get("pole_sets_judged") is not True:
            raise ValueError("slab Lorentz materials require pole_set_extremes / "
                             "combine_pole_extremes / judge_pole_sets before realization")
    if view is None and lorentz_spec is not None and (grid is not None or budget is not None):
        admission_budget = courant_budget(grid) if grid is not None else budget
        refuse_unstable_cells(materials, lorentz_spec, grid.dt if grid is not None else dt,
                              admission_budget,
                              grid_kind=type(grid).__name__ if grid is not None else grid_kind,
                              debye_spec=debye_spec)
        pole_sets_judged = admission_budget is not None
    for part in lumped_components(materials.sigma_film):
        if part is not None and part.shape != materials.eps_r.shape:
            raise ValueError("sigma_film arrays must have the cells' shape")
    # A cells view never contains another realization.
    materials = materials._replace(components=None)
    eps_lumped = lumped_components(materials.eps_r_lumped)
    sigma_lumped = lumped_components(materials.sigma_lumped)
    sigma_volume = materials.sigma
    sigma_stamp = lumped_total(sigma_lumped)
    if sigma_stamp is not None:
        sigma_volume = sigma_volume - sigma_stamp
    electric_widths = electric_cell_sizes(grid)
    from rfx.model._drive_window import DriveWindow
    if isinstance(view, DriveWindow) and electric_widths is not None:
        electric_widths = view.widths(electric_widths)
    elif view is not None and electric_widths is not None:
        electric_widths = (None if electric_widths[0] is None else
                           view.rows(electric_widths[0]),) + tuple(electric_widths[1:])
        electric_widths = (_view_wall_cells(electric_widths[0], grid, view, high_wall), *electric_widths[1:])
    eps, sigma = edge_averaged_materials(
        _view_wall_cells(permittivity_without_lumped(materials), grid, view, high_wall),
        _view_wall_cells(sigma_volume, grid, view, high_wall), periodic,
        high_wall=high_wall, cell_sizes=electric_widths)
    widths = ((grid.dx_arr, grid.dy_arr, grid.dz)
              if hasattr(grid, "dx_arr") else None)
    if isinstance(view, DriveWindow) and widths is not None:
        widths = tuple(jnp.concatenate((d, d[-1:])) if d.shape[0] == n - 1 else d
                       for d, n in zip(widths, grid.shape))
        widths = view.widths(widths)
    elif view is not None and widths is not None:
        x = jnp.asarray(widths[0])
        if x.shape[0] == grid.shape[0] - 1:
            x = jnp.concatenate((x, x[-1:]))
        widths = (view.rows(x),) + tuple(widths[1:])
        widths = (_view_wall_cells(widths[0], grid, view, high_wall), *widths[1:])
    mu = component_h_materials(materials._replace(mu_r_wire=None,
                               mu_r=_view_wall_cells(materials.mu_r, grid, view, high_wall)),
                               periodic, high_wall=high_wall, cell_sizes=widths)
    mu_wire = lumped_components(materials.mu_r_wire)
    eps_update = add_lumped_eps(eps, materials.eps_r_lumped)
    sigma_update = tuple(s if p is None else s + p for s, p in zip(sigma, sigma_lumped))
    sigma_update = add_film(sigma_update, materials)
    mu_update = tuple(m if p is None else m + p for m, p in zip(mu, mu_wire))
    upml_eps, upml_sigma = cell_owned_component_materials(materials)
    return ComponentMaterials(
        eps, sigma, mu, eps_lumped, sigma_lumped, mu_wire,
        eps_update, sigma_update, mu_update, upml_eps, upml_sigma,
        _realize_poles(debye_spec, periodic, "Debye", grid, materials.eps_r.shape,
                       high_wall=high_wall, cell_sizes=electric_widths, view=view,
                       field_dtype=field_dtype),
        _realize_poles(lorentz_spec, periodic, "Lorentz", grid, materials.eps_r.shape,
                       high_wall=high_wall, cell_sizes=electric_widths, view=view,
                       field_dtype=field_dtype),
        materials, tuple(periodic), _component_grid_key(grid, view),
        pole_sets_judged=pole_sets_judged)


def with_components(materials, grid, *, periodic, debye_spec=None, lorentz_spec=None,
                    view=None, dt=None, budget=None, grid_kind="Grid", tensor=None, high_wall=None,
                    field_dtype=jnp.float32):
    """Attach one realization after the last cell/stamp write, or reuse it.

    Callers must not modify the cells after this boundary. Raw low-level
    runner inputs enter here too; no global or identity cache is involved.
    ``tensor`` (a :class:`rfx.model.tensor_operands.TensorOperands` or None)
    is attached to the realization by
    :func:`rfx.model.tensor_operands.attach_tensor`.
    """
    if materials.components is not None:
        validate_components(materials, periodic=periodic, grid=grid, view=view)
    else:
        components = realize_components(
            ComponentCells(materials, debye_spec, lorentz_spec), grid, periodic=periodic,
            high_wall=high_wall, field_dtype=field_dtype,
            **({} if view is None else dict(view=view)),
            **({} if budget is None else dict(dt=dt, budget=budget, grid_kind=grid_kind)))
        materials = materials._replace(components=components)
    if tensor is None:
        return materials
    from rfx.model.tensor_operands import attach_tensor
    return attach_tensor(materials, tensor)


def _grid_key(grid):
    if grid is None:
        return ()
    return (tuple(grid.shape), tuple(id(getattr(grid, name, None))
                                    for name in ("dx_arr", "dy_arr", "dz")))


def _component_grid_key(grid, view):
    from rfx.model._drive_window import DriveWindow
    if isinstance(view, DriveWindow):
        return (_grid_key(grid), tuple((w.start, w.stop) for w in view.window))
    if view is None:
        return _grid_key(grid)
    return (_grid_key(grid), view.x0, view.x1, view.halo_lo, view.halo_hi)


def validate_components(materials, *, periodic, grid=None, view=None):
    """Reject stale assembly views before entering any compiled time loop."""
    components = materials.components
    if components.periodic != tuple(periodic):
        raise ValueError("realized material periodic flags differ from the kernel")
    # The lumped/wire records are inputs of the realization too (review of
    # M2a, round 3): replacing one alone must not reuse the old components.
    for name in ("eps_r", "sigma", "mu_r", "sigma_lumped", "eps_r_lumped", "mu_r_wire", "sigma_film"):
        if getattr(components.cells_view, name, None) is not getattr(materials, name, None):
            raise ValueError(f"stale realized material: {name} cell array changed")
    if grid is not None and components.grid_key and components.grid_key != _component_grid_key(grid, view):
        raise ValueError("realized material grid differs from the kernel")


def kernel_materials(materials, *, keep_eps=False, electric=True, magnetic=True, epsilon=True):
    """Drop assembly-only leaves before a scan/jitted step sees materials.

    Diagnostic captures explicitly observe cell arrays too. Kerr reads cell
    epsilon; all other step operands come from the realized components.
    """
    from rfx._internal import _realized
    if _realized.ACTIVE is not None:
        return materials
    c = materials.components
    return MaterialArrays(
        materials.eps_r if keep_eps else jnp.zeros((), materials.eps_r.dtype), None, None,
        mu_r_wire=True if materials.mu_r_wire is not None else None,
        edge_keep=materials.edge_keep,
        components=KernelComponents(c.eps_update if electric and epsilon else (),
                                    c.sigma_update if electric else (),
                                    c.mu_update if magnetic else (), c.tensor))


def kernel_context(ctx):
    """Select only the operands of the enabled uniform update branches."""
    tensor = ctx.materials.components.tensor
    return replace(ctx, materials=kernel_materials(
        ctx.materials, keep_eps=ctx.use_kerr,
        electric=not (ctx.use_debye or ctx.use_lorentz or ctx.use_upml or ctx.use_fast_he),
        magnetic=not (ctx.use_upml or ctx.use_fast_he),
        epsilon=tensor is None or (tensor.eps is None and tensor.inv_eps is None)))


def h_components(materials, grid, *, periodic):
    """H-only compatibility entry for raw CPML callers; no E/pole allocation."""
    components = getattr(materials, "components", None)  # legacy views lack it
    if components is not None:
        return components.mu_update
    widths = (grid.dx_arr, grid.dy_arr, grid.dz) if hasattr(grid, "dx_arr") else None
    return component_h_materials(materials, periodic, high_wall=unpadded_high_walls(grid), cell_sizes=widths)


def sat_face_mu(materials, sl):
    """Tangential (x, y) mu components a subgrid SAT face reads, from the wall-aware precomputed components."""
    if materials.components is None:
        raise ValueError("material SAT requires precomputed wall-aware components")
    return tuple(component[sl] for component in h_components(materials, None, periodic=(False,) * 3)[:2])


def subgrid_components(mats_c, mats_f, grid_c, config):
    """Coarse and fine materials with components; the fine grid flags only the global walls it reaches."""
    periodic = tuple(a in getattr(grid_c, "periodic_axes", "") for a in "xyz")
    from rfx.model.pole_stability import refuse_subgrid_cells
    mats_c = with_components(mats_c, grid_c, periodic=periodic, high_wall=unpadded_high_walls(grid_c))
    mats_f = with_components(mats_f, None, periodic=(False,) * 3, high_wall=fine_high_walls(grid_c, config))
    refuse_subgrid_cells(mats_c, mats_f, grid_c, config, config.dt)
    return mats_c, mats_f


def validate_dispersion(realized, poles, dt):
    """Cached ADE coefficients belong to the realization's poles and timestep."""
    if realized.coefficients is None:
        return
    def same(a, b):
        from rfx.materials.relative_strength import RelativeStrength
        if isinstance(a, RelativeStrength) or isinstance(b, RelativeStrength):
            return a == b
        return a is b or (not is_tracer(a) and not is_tracer(b)
                          and jnp.ndim(a) == jnp.ndim(b) == 0 and bool(a == b))
    if not same(realized.dt, dt):
        raise ValueError("realized ADE coefficients have a different timestep")
    from rfx.materials.pole_map import is_map
    def same_pole(p, q):
        if is_map(p) or is_map(q):
            return getattr(p, "source", p) is getattr(q, "source", q)
        return all(same(a, b) for a, b in zip(p, q))
    if len(realized.poles) != len(poles) or not all(same_pole(p, q) for p, q in zip(realized.poles, poles)):
        raise ValueError("realized ADE coefficients have different pole parameters")


def _design_box_constant_ca(bounds, sigma_box, materials, shape, held_edges=(), *, grid=None):
    """Prove constant Ca for each complete write-window component.

    A cell conductivity override keeps all three derivatives. An edge tuple
    may release a component only when its entry and the background are both
    concrete and exactly zero. Checking the entire background write window
    also covers every coefficient restored on a held edge, even when the
    edge tuple overwrites its load before that restoration.

    Realize only concrete conductivity here, using the same edge-material
    rule as the coefficient builder. Compile-time evaluation keeps a closed
    background concrete under jit(grad); epsilon is irrelevant to this proof.
    Traced inputs are never coerced to host values or assumed lossless.
    """
    import numpy as np
    from rfx.core.yee import component_e_materials, map_lumped
    from rfx.model.design_box import design_box_window

    per_edge = isinstance(sigma_box, (tuple, list))
    if sigma_box is not None and not per_edge:
        return (False,) * 3
    eligible = ((True,) * 3 if not per_edge else tuple(
        not is_tracer(s) and bool(np.all(np.asarray(s) == 0))
        for s in sigma_box))
    sigma = materials.sigma
    stamps = materials.sigma_lumped
    films = lumped_components(materials.sigma_film)
    if not any(eligible) or any(is_tracer(a) for a in
                               jax.tree.leaves((sigma, stamps))):
        return (False,) * 3
    eligible = tuple(ok and not is_tracer(f)
                     for ok, f in zip(eligible, films))
    if not any(eligible):
        return (False,) * 3
    _, win, inner, _ = design_box_window(bounds, shape)
    with jax.ensure_compile_time_eval():
        widths = electric_cell_sizes(grid)
        if any(is_tracer(d) for d in jax.tree.leaves(widths)):
            return (False,) * 3
        widths = None if widths is None else tuple(
            None if d is None else d[w] for d, w in zip(widths, win))
        walls = tuple(wall and w.stop == n for wall, w, n in
                      zip(unpadded_high_walls(grid), win, shape))
        sigma = jnp.asarray(sigma)[win]
        background = MaterialArrays(
            eps_r=jnp.ones_like(sigma), sigma=sigma, mu_r=None,
            sigma_lumped=map_lumped(
                stamps, lambda a: jnp.asarray(a)[win].astype(sigma.dtype)),
            sigma_film=tuple(None if f is None or is_tracer(f) else
                             jnp.asarray(f)[win] for f in films))
        _, edge_sigma = component_e_materials(
            background, (False,) * 3, high_wall=walls, cell_sizes=widths)
        candidates = [edge_sigma]
        if held_edges:
            # Held coefficients restore the original stamp precision, while
            # the override stage casts stamps to the cell sigma precision.
            held_background = background._replace(sigma_lumped=map_lumped(
                stamps, lambda a: jnp.asarray(a)[win]))
            _, held_sigma = component_e_materials(
                held_background, (False,) * 3, high_wall=walls, cell_sizes=widths)
            candidates.append(held_sigma)
        return tuple(ok and all(not is_tracer(row[c]) and
                                bool(np.all(np.asarray(row[c][inner]) == 0))
                                for row in candidates)
                     for c, ok in enumerate(eligible))


def _design_box_edge_coeffs(bounds, eps_r_box, sigma_box, materials, dt, shape,
                            held_edges=(), *, grid=None):
    """Per-component ``(Ca, Cb)`` over the design box's write window.

    The box works in EDGE (per-E-component) values, and what it is handed
    decides how each value is made:

    * a CELL quantity -- the design permittivity always, and a single design
      conductivity array -- is written into a COPY of the background over the
      computation window and turned into edge values by the same four-cell
      average as the rest of the grid (``component_e_materials``). The
      window's minus-side context supplies the neighbour cells outside the box
      on its faces, and its plus-side layer is written because a cell's value
      reaches the edges on its plus faces. The box lane then equals what
      ``update_e`` would do with the design values in ``materials``.
    * a 3-tuple ``(sigma_x, sigma_y, sigma_z)`` is ALREADY per edge (the sheet lane: one conductivity per Yee edge,
    component ``c`` at the
      same box index). It is taken as-is and NOT averaged again: it replaces
      the edge conductivity at the box indices, and every other edge in the
      window -- the plus-side layer included -- keeps the background edge
      value. A box-shaped edge array cannot address the plus-face edge layer
      a cell array reaches, which is why a single array ``s`` and the tuple of
      its own averages agree on the box's edges and not on that layer.

    ``sigma_box=None`` keeps the window's own conductivity.

    ``held_edges`` (``(axis, i, j, k)`` tuples, all inside the write window)
    are a port's edges held out of the design (:class:`DesignBoxSpec`). Each
    one gets the coefficient ``materials`` itself gives it — the same
    arithmetic over the same window with no design value in it, which is the
    grid-wide ``update_e`` coefficient bit for bit, the port's own load
    included — so the drive built from ``materials`` before the time loop
    meets the update it was built for, and the design values' derivative
    through that edge is exactly zero.

    At a box cell carrying a lumped load -- a held port's, or a passive
    termination's (an MSL port with ``excite=False``) -- a CELL design value
    is that cell's volume material: the load is added back on top of it, so
    the average that removes every stamp before it spreads the cell over its
    edges finds the design value there and not the design value less the
    load (which was a negative conductance, and NaN, before). That is what a
    whole-grid ``eps_override`` / ``sigma_override`` does, since the ports
    stamp their loads on top of the override. A per-edge conductivity has no
    such reading and is refused over an unheld load
    (:func:`resolve_design_box`).
    """
    from rfx.model.design_box import design_box_window, held_edge_masks
    from rfx.core.yee import component_e_materials, e_update_coeffs, map_lumped
    from rfx.model.overrides import apply_material_overrides
    held = tuple(held_edges or ())
    write_bounds, win, inner, box_local = design_box_window(bounds, shape)

    per_edge = isinstance(sigma_box, (tuple, list))
    # A lumped stamp in the window's context layer is edge-owned, not a cell
    # volume, so it is removed before the average and added back at its cell,
    # on its own component — the same rule ``component_e_materials`` applies
    # grid-wide. The design box itself is fenced off port and
    # source cells, except a port's own edges on explicit opt-in (held).
    win_mats = apply_material_overrides(
        materials, eps_override=eps_r_box, sigma_override=sigma_box,
        window=win, box_local=box_local)
    # A cropped window reaches a wall only at the global terminal sample.
    walls = tuple(wall and w.stop == n for wall, w, n in
                  zip(unpadded_high_walls(grid), win, shape))
    widths = electric_cell_sizes(grid)
    widths = None if widths is None else tuple(
        None if d is None else d[w] for d, w in zip(widths, win))
    eps_c, sig_c = component_e_materials(win_mats, (False, False, False), high_wall=walls, cell_sizes=widths)

    if per_edge:
        def _put(edge_bg, edge_box):
            edge_box = jnp.asarray(edge_box)
            edge_bg = edge_bg.astype(
                jnp.promote_types(edge_bg.dtype, edge_box.dtype))
            return edge_bg.at[box_local].set(edge_box)
        sig_c = tuple(_put(bg, v) for bg, v in zip(sig_c, sigma_box))

    pairs = [e_update_coeffs(e, s_, dt) for e, s_ in zip(eps_c, sig_c)]
    ca = tuple(p[0][inner] for p in pairs)
    cb = tuple(p[1][inner] for p in pairs)
    if held:
        bg_mats = MaterialArrays(
            eps_r=jnp.asarray(materials.eps_r)[win],
            sigma=jnp.asarray(materials.sigma)[win], mu_r=None,
            sigma_film=map_lumped(materials.sigma_film, lambda a: jnp.asarray(a)[win]),
            eps_r_lumped=map_lumped(
                getattr(materials, "eps_r_lumped", None),
                lambda a: jnp.asarray(a)[win]),
            sigma_lumped=map_lumped(
                getattr(materials, "sigma_lumped", None),
                lambda a: jnp.asarray(a)[win]))
        bg = [e_update_coeffs(e, s_, dt) for e, s_ in
              zip(*component_e_materials(bg_mats, (False, False, False), high_wall=walls, cell_sizes=widths))]
        masks = held_edge_masks(held, write_bounds)
        ca = tuple(a if m is None else jnp.where(m, b[0][inner], a)
                   for a, b, m in zip(ca, bg, masks))
        cb = tuple(c if m is None else jnp.where(m, b[1][inner], c)
                   for c, b, m in zip(cb, bg, masks))
    constant_ca = _design_box_constant_ca(
        bounds, sigma_box, materials, shape, held, grid=grid)
    ca = tuple(jax.lax.stop_gradient(a) if constant else a
               for a, constant in zip(ca, constant_ca))
    return write_bounds, ca, cb


def slab_pole_fractions(mask, nx_per, nx, rank=None, *, high_wall: tuple[bool, bool, bool], cell_sizes=None):
    """Pole-mask means with slab_e_component_materials' halo/face convention."""
    from rfx.model.electric_metrics import slab_wall_view, _slab_model_rows
    if mask is None:
        return None
    if rank is None:
        raise ValueError("slab rank must be supplied as data")
    cell = jnp.asarray(mask, dtype=bool).astype(jnp.float32)
    def read(a):
        return slab_wall_view(a, nx_per, nx, rank, high_wall=high_wall)
    if cell_sizes is not None:
        cell_sizes = (read(cell_sizes[0]), *cell_sizes[1:])
    edge = edge_mean_components(read(cell), high_wall=(False, *high_wall[1:]), cell_sizes=cell_sizes)
    real = _slab_model_rows(cell.shape[0], nx_per, nx, rank)
    return tuple(jnp.where(real, e, cell) for e in edge)


def geometric_interface_components(eps, live, fallback, widths, *, high_wall: tuple[bool, bool, bool]):
    """Geometric cell-centre epsilon with PEC cells excluded by its opt-in rule.

    Both its numerator and live volume take the same dual-volume edge rule.
    NumPy retains this concrete geometric stage's float64 arithmetic; the
    caller casts its final tensor to the existing material dtype.
    """
    import numpy as np
    numerator = edge_mean_components(eps * live, high_wall=high_wall, cell_sizes=widths, array_module=np)
    denominator = edge_mean_components(live, high_wall=high_wall, cell_sizes=widths, array_module=np)
    out = []
    for num, den in zip(numerator, denominator):
        value = fallback.copy()
        np.divide(num, den, out=value, where=den > 0)
        out.append(value)
    return tuple(out)


def electric_materials_traced(materials):
    """Whether a source coefficient depends on a traced volume, film or attached tensor."""
    tensor = getattr(getattr(materials, "components", None), "tensor", None)
    return any(is_tracer(part) for part in jax.tree_util.tree_leaves(
        (materials.eps_r, materials.sigma, materials.sigma_film, tensor)))


def volume_eps_mu(materials):
    """Cell eps_r * mu_r of the volume medium (a lumped capacitor stamp is not a medium)."""
    return permittivity_without_lumped(materials) * materials.mu_r
