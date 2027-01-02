"""Thin conductor subcell model.

Models conductors thinner than the grid cell size by modifying the
effective conductivity of the cells they occupy, without requiring
subcell grid refinement.

For a conductor of thickness t and bulk conductivity σ_bulk occupying
a cell of size Δx:
    σ_eff = σ_bulk · (t / Δx)

This preserves the correct sheet resistance R_s = 1/(σ_bulk · t)
while keeping the standard Yee cell size.

For PEC thin sheets (σ_bulk → ∞) the conductor is a SHEET under the
lattice ownership contract: a closed footprint on ONE node plane,
zero thickness, no cell — emitted as a :class:`rfx.boundaries.pec.SheetSpec`
and realized by ``rfx.boundaries.pec.realized_pec_edge_masks`` (E tangential
to the plane is zeroed where both end nodes are in the footprint; the
sheet-normal E stays live).  This is the Thin Sheet Technique (TST) of CST's
Perfect Boundary Approximation without volumetric resolution of the sheet.

References:
    Taflove & Hagness, Ch. 10 — Subcell modeling techniques
    Weiland, AEÜ 31(3), 1977 — Thin sheet technique

MODEL CONTRACT
------------------------------------------
The lossy path is a PENETRABLE resistive film: one cell of folded volumetric
conductivity transmits, reflects and absorbs per the exact conductive-slab
solution (pinned by tests/oracle/test_sheet_film_rta_analytic.py: at Rs = eta0/2,
measured band-mean R/T land within 0.01 of the analytic 0.25/0.25). It is NOT
an opaque Leontovich boundary. The ``surface_impedance_f0`` path feeds this
same penetrable update a thick-conductor Leontovich Rs — a valid loss model
only while thickness >> skin depth, where the film's residual transmission
(~(2 Rs/eta0)^2, -70 dB class for copper foils) is negligible. The PEC branch
(sigma_bulk >= 1e6) is exact and opaque (pinned: T < 1e-3 in the same test).

CPML composition: the sheet update REPLACES the CPML-corrected tangential
update on edges it owns (runner order: bulk E -> CPML -> PEC -> sheet), so a
sheet inside the absorber would silently drop the stretching correction —
placement there is refused/flagged by preflight P1.9 (geometry-in-CPML).

``_PEC_SIGMA_THRESHOLD`` applies to declared bulk conductivity in S/m rather than assembled effective conductivity.
"""

from __future__ import annotations
from rfx._warning_origin import user_stacklevel

from rfx.errors import AccuracyWarning, RfxRefusal

from dataclasses import dataclass

import numpy as np
import jax
import jax.numpy as jnp

from rfx._internal._grid_metric import NODE_TIE_REL
from rfx.grid import Grid
from rfx.core.yee import EPS_0, MU_0, MaterialArrays, si_value_eps_r_grad
from rfx.geometry.csg import Shape

_PEC_SIGMA_THRESHOLD = 1e6

_TRACED_SHEET_PLACEHOLDER_PLANE = 0


def leontovich_rs(f0, sigma_bulk):
    """Band-centre Leontovich surface resistance (ohms per square).

    Rs(f0) = sqrt(pi * f0 * mu0 / sigma_bulk) — the surface resistance of a
    good conductor much thicker than its skin depth, evaluated at the single
    frequency ``f0`` and held frequency-flat within a run (relative band
    error |sqrt(f/f0) - 1|). jnp-based so gradients flow through both
    ``f0`` and ``sigma_bulk``.
    """
    return jnp.sqrt(jnp.pi * jnp.asarray(f0) * MU_0 / sigma_bulk)


def sheet_bounds(shape):
    """Axis-aligned bounds of a thin-conductor shape, or ``(None, None)``.

    The ``Box`` fields are read FIRST so a Box takes bit-identically the same
    arithmetic it took before non-Box sheets were allowed;
    everything else falls back to the ``Shape`` protocol's
    :meth:`~rfx.geometry.csg.Shape.bounding_box`. ``Box.bounding_box()``
    returns exactly ``(corner_lo, corner_hi)``, so the two routes agree there
    by construction — the ordering is about provable identity, not about
    disagreeing values.

    A shape that offers neither returns ``(None, None)``; the caller decides
    whether that is a skip (legacy DC fold) or a hard error (f0 mode).
    """
    lo = getattr(shape, "corner_lo", None)
    hi = getattr(shape, "corner_hi", None)
    if lo is not None and hi is not None:
        return lo, hi
    bbox = getattr(shape, "bounding_box", None)
    if bbox is None:
        return None, None
    try:
        lo, hi = bbox()
    except NotImplementedError:
        return None, None
    return lo, hi


def sheet_normal_axis(lo, hi) -> int:
    """Index (0/1/2) of the thinnest bounding-box axis — the sheet normal."""
    extents = [float(hi[i]) - float(lo[i]) for i in range(3)]
    return min(range(3), key=lambda i: extents[i])


def check_sheet_occupancy(mask, n_axis: int, *, lane: str) -> None:
    """Guard a surface-impedance sheet's RASTERIZED occupancy.

    ``sigma_eff = 1/(Rs0*d_norm)`` is a per-occupied-cell fold and is
    shape-agnostic, which is what lets an arbitrary ``mask_on_coords`` shape
    replace the Box the contract scoped it to. What is NOT shape-agnostic
    is the assumption behind the normalization: the sheet is realized on ONE E
    node along its normal. Two ways a non-Box shape breaks that, both silent
    without this check:

    - **zero cells** — a mesh slab thinner than a cell registers only where a
      grid node falls inside it, so a 35 um sheet that misses every node plane
      vaporizes (the silently-vaporized-metal class, which is the failure
      the Box guard was standing in for);
    - **more than one layer** — a 3-D body with height (an imported solid, an
      L-bracket, a slab thicker than a cell) would fold the sheet conductance
      once PER layer, multiplying the loss by the layer count while reporting
      the requested ``Rs0``.

    Concrete masks only: a traced mask (differentiable-mesh path) skips the
    check rather than raising a ``ConcretizationTypeError``. The reduction runs
    on-device first so a large grid pays one small host transfer, not a copy of
    the whole boolean field.
    """
    from rfx.core.jax_utils import is_tracer

    if is_tracer(mask) or getattr(mask, "ndim", 0) != 3:
        return
    other = tuple(a for a in range(3) if a != n_axis)
    occupied = np.asarray(jnp.any(mask, axis=other))
    layers = np.flatnonzero(occupied)
    axis_name = "xyz"[n_axis]
    if layers.size == 0:
        raise ValueError(
            f"add_thin_conductor(surface_impedance_f0=...): the sheet shape "
            f"rasterizes to ZERO cells on this grid ({lane} lane), so it would "
            f"silently vanish instead of loading the field. "
            f"A slab thinner than one cell only registers where a grid node "
            f"falls inside it: centre it on a node plane, thicken it to at "
            f"least one cell, or draw it as a Box with equal lo/hi on its "
            f"normal axis (that snaps to the nearest node by construction).")
    if layers.size > 1:
        flat_axes = [
            "xyz"[a] for a in range(3) if a != n_axis
            and int(np.count_nonzero(np.asarray(jnp.any(
                mask, axis=tuple(b for b in range(3) if b != a))))) == 1]
        hint = (
            f" (The sheet normal is taken from the THINNEST bounding-box axis, "
            f"which is {axis_name}; the rasterized body does span exactly one "
            f"layer along {'/'.join(flat_axes)}, so if that is the intended "
            f"normal, redraw the sheet so its thickness is its smallest "
            f"bounding-box extent.)" if flat_axes else "")
        raise ValueError(
            f"add_thin_conductor(surface_impedance_f0=...): the sheet shape "
            f"rasterizes to {layers.size} cell layers along its normal "
            f"(axis {axis_name}, indices {int(layers[0])}..{int(layers[-1])}) "
            f"on the {lane} lane.{hint} A Leontovich surface-impedance sheet is "
            f"realized on ONE E node along its normal — sigma_eff = "
            f"1/(Rs0*d_norm) is the sheet conductance of a single node — so a "
            f"body with HEIGHT (an imported 3-D solid, a bent/L-shaped sheet, "
            f"a slab thicker than a cell) is not a sheet: folding it per cell "
            f"would multiply the sheet conductance by the layer count while "
            f"still reporting Rs0. Flat, sub-cell-thick sheets of any FOOTPRINT "
            f"(patterned planes, clearance holes, imported mesh outlines) are "
            f"supported; conformal and volumetric conductors are not.")


@dataclass(frozen=True)
class ThinConductor:
    """Thin conductor specification.

    Parameters
    ----------
    shape : Shape
        Geometric region of the thin conductor.
    sigma_bulk : float
        Bulk conductivity (S/m).  e.g. copper = 5.8e7.
        When >= 1e6, treated as PEC thin sheet (added to PEC mask).
    thickness : float
        Physical thickness in metres.
    eps_r : float
        Must stay at 1 (default 1.0): a PEC, surface-impedance or lossy sheet
        uses the permittivity of the cells it lies in, and any other value is
        refused. Declare the dielectric around it with ``add(..., material=...)``.
    surface_impedance_f0 : float | Array | None
        Band-centre frequency (Hz) for the opt-in Leontovich surface-
        impedance loss model. ``None`` (default) keeps the
        exact legacy semantics: metal -> lossless PEC sheet, sub-threshold
        -> DC lossy fold ``sigma_bulk*t/d``. When set, the sheet is a
        resistive sheet of sheet resistance ``Rs0 = leontovich_rs(f0,
        sigma_bulk)`` for ANY ``sigma_bulk > 0``, realized as
        ``sigma_eff = 1/(Rs0*d_norm)``.
    """
    shape: Shape
    sigma_bulk: float
    thickness: float
    eps_r: float = 1.0
    surface_impedance_f0: float | jnp.ndarray | None = None

    def __post_init__(self):
        from rfx.core.jax_utils import is_tracer
        from rfx.geometry.csg import OrientedBox
        if isinstance(self.shape, OrientedBox):
            raise NotImplementedError(
                "OrientedBox is a volume; axis-aligned thin-conductor sheets are not implemented")
        if (self.surface_impedance_f0 is not None or
                (not is_tracer(self.sigma_bulk) and self.is_pec)):
            if is_tracer(self.eps_r) or self.eps_r != 1:
                raise RfxRefusal(
                    f"add_thin_conductor sheet in PEC / surface-impedance mode: eps_r={self.eps_r!r} "
                    "is not modelled; the sheet's update uses the permittivity of the cells it lies in. "
                    "Declare the dielectric around it with add(..., material=...); leave eps_r at 1.")

    @property
    def is_pec(self) -> bool:
        """Whether this thin conductor should be treated as PEC.

        ORDER IS LOAD-BEARING: the ``None``-check short-circuits BEFORE the
        float compare, so a traced (JAX tracer) ``sigma_bulk`` never reaches
        ``>=`` when ``surface_impedance_f0`` is set — that is what makes
        ``sigma_bulk`` a legal differentiable DoF in f0 mode. Pinned by
        tests/unit/materials/test_thin_conductor.py (is_pec-order pin).
        """
        from rfx._traced_inputs import declared_as_pec
        if self.surface_impedance_f0 is not None:
            return False
        return declared_as_pec(self.sigma_bulk, _PEC_SIGMA_THRESHOLD, None, sheet=True)

    @property
    def r_s_leontovich(self):
        """Band-centre surface resistance Rs0 (ohms/sq); f0 mode only."""
        if self.surface_impedance_f0 is None:
            raise ValueError(
                "r_s_leontovich requires surface_impedance_f0 to be set")
        return leontovich_rs(self.surface_impedance_f0, self.sigma_bulk)

    @property
    def sheet_resistance(self) -> float:
        """Sheet resistance R_s = 1/(σ·t) in Ω/sq."""
        return 1.0 / (self.sigma_bulk * self.thickness)


@dataclass(frozen=True)
class PinnedSheet:
    """A thin conductor named by NODE INDICES, not by metres.

    A metric declaration ("the patch runs from x = 4.0 mm to x = 7.0 mm")
    has to be re-read on whatever node line the grid actually has, so the
    same corner names different node lines once the mesh moves, and on a
    mesh that is a JAX tracer it cannot be read at all. This declaration
    names the node lines directly: the conductor is FIXED on the lattice
    and its physical length is whatever the cells between those nodes add
    up to. Stretch those cells and the metal gets longer, on the same node
    indices, with no metal inside a cell and nothing to snap — which is how
    ``jax.grad`` reaches a patch edge through ``dx_profile``.

    Indices are INTERIOR (unpadded) node indices, the same coordinates the
    rest of the public API resolves a position to: interior node ``i`` on a
    uniform mesh sits at ``i * dx`` from the domain origin, and absorber
    padding is added when the spec is built.  ``i_range`` / ``j_range`` are
    INCLUSIVE ``(lo, hi)`` pairs on the two axes other than ``normal_axis``,
    in increasing axis order.

    Only the PEC sheet is supported here (``sigma_bulk >= 1e6``, no
    ``surface_impedance_f0``): the lossy and Leontovich sheets fold a
    conductivity that is read per cell from the mesh, which is a separate
    piece of work — declare those with ``add_thin_conductor``.
    """
    normal_axis: int
    plane_index: int
    i_range: tuple[int, int]
    j_range: tuple[int, int]
    sigma_bulk: float = 5.8e7
    thickness: float = 35e-6
    eps_r: float = 1.0
    surface_impedance_f0: float | jnp.ndarray | None = None
    name: str | None = None

    def __post_init__(self):
        from rfx._traced_refusal import TracedStructureRefusal
        from rfx.core.jax_utils import is_tracer

        indices = (self.normal_axis, self.plane_index, self.i_range, self.j_range)
        if any(is_tracer(v) for v in jax.tree_util.tree_leaves(indices)):
            raise TracedStructureRefusal(
                "add_pinned_sheet: normal_axis, plane_index, i_range and j_range are node "
                "indices; a traced value (under jax.grad, jax.jvp, jax.vmap or jax.jit) "
                "cannot place the sheet, and a derivative with respect to a node index "
                "is not defined: the sheet moves by whole nodes. Pass Python ints. "
                "To move the sheet continuously, keep its node index fixed and trace "
                "the cell widths around it (a graded mesh with nominal_profiles=).")
        a = int(self.normal_axis)
        if a not in (0, 1, 2):
            raise ValueError(
                f"PinnedSheet.normal_axis must be 0/1/2, got "
                f"{self.normal_axis!r}")
        object.__setattr__(self, "normal_axis", a)
        object.__setattr__(self, "plane_index", int(self.plane_index))
        for field in ("i_range", "j_range"):
            lo, hi = (int(v) for v in getattr(self, field))
            object.__setattr__(self, field, (min(lo, hi), max(lo, hi)))
        if self.surface_impedance_f0 is not None:
            raise RfxRefusal(
                "PinnedSheet: surface_impedance_f0 (Leontovich loss) is not "
                "supported on the node-pinned declaration — its sheet "
                "conductivity is folded per cell from the local mesh "
                "spacing. Declare that sheet with add_thin_conductor(shape, "
                "surface_impedance_f0=...) on a pinned mesh.")
        if not (self.sigma_bulk >= _PEC_SIGMA_THRESHOLD):
            raise ValueError(
                f"PinnedSheet: sigma_bulk={self.sigma_bulk:.3g} S/m is below "
                f"the {_PEC_SIGMA_THRESHOLD:.0e} S/m PEC threshold. A lossy "
                "sheet folds sigma_bulk*thickness onto the mesh node it sits on, "
                "which the node-pinned declaration does not carry; declare it "
                "with add_thin_conductor(shape, sigma_bulk=...).")
        if is_tracer(self.eps_r) or self.eps_r != 1:
            raise RfxRefusal(
                f"add_pinned_sheet: eps_r={self.eps_r!r} is not modelled; "
                "the sheet's update uses the permittivity of the cells it lies in. "
                "Declare the dielectric around it with add(..., material=...); leave eps_r at 1.")

    @property
    def is_pec(self) -> bool:
        return True


def _axis_pads(grid) -> tuple[int, int, int]:
    pads = getattr(grid, "axis_pads", None)
    if pads is None:
        raise ValueError(
            "a node-pinned sheet needs the grid's per-axis leading pad "
            "(grid.axis_pads) to turn interior node indices into array "
            "indices; this grid has none.")
    return tuple(int(p) for p in pads)


def pinned_sheet_spec(grid, sheet: PinnedSheet):
    """The :class:`~rfx.boundaries.pec.SheetSpec` of a node-pinned sheet.

    Interior node index ``i`` is array index ``i + pad_lo`` on that axis —
    one mapping, here, for every lane. Nothing is read off the grid's node
    POSITIONS, so this is the same spec whether the mesh is concrete or a
    tracer, and the same spec on the uniform and non-uniform lanes.
    """
    from rfx.boundaries.pec import SheetSpec, _fold_sheet_nodes
    pads = _axis_pads(grid)
    a = int(sheet.normal_axis)
    others = tuple(b for b in range(3) if b != a)
    plane = int(sheet.plane_index) + pads[a]
    if 'xyz'[a] in getattr(grid, 'periodic_axes', ''):
        from rfx.model.graded_grid import unwrapped_node
        plane = grid.index_of(a, unwrapped_node(grid, a, sheet.plane_index))
    ranges = []
    shape = list(grid.shape)
    for t, rng in zip(others, (sheet.i_range, sheet.j_range)):
        lo, hi = int(rng[0]) + pads[t], int(rng[1]) + pads[t]
        if 'xyz'[t] in getattr(grid, 'periodic_axes', ''):
            from rfx._internal._periodic import interval_coordinates
            from rfx.model.graded_grid import unwrapped_node
            interval_coordinates(grid, t, *(unwrapped_node(grid, t, i) for i in rng))
            shape[t] += 1
        ranges.append((lo, hi))
    spec = SheetSpec.from_node_ranges(
        tuple(shape), normal_axis=a, plane=plane,
        in_plane_ranges=tuple(ranges),
        name=sheet.name or "pinned_sheet")
    if tuple(shape) != tuple(grid.shape):
        from dataclasses import replace
        spec = replace(spec, footprint=_fold_sheet_nodes(spec.footprint, grid.shape),
                       unwrapped_footprint=spec.footprint)
    return spec


def pinned_sheet_realized(grid, sheet: PinnedSheet) -> dict:
    """What the grid actually built for a node-pinned sheet, in metres.

    The plane's position and the two in-plane edge positions are read from
    the grid's OWN node line — the realized profile, not the declaration —
    so a caller can state what it solved rather than what it asked for.
    Returns ``None`` for any position on an axis whose node line is a
    tracer: there is no host position to report there, and the physical
    length is then a traced quantity the caller differentiates, not a
    number to print.
    """
    from rfx.core.jax_utils import is_tracer
    from rfx.geometry.rasterize_grid import (
        coords_from_nonuniform_grid, coords_from_uniform_grid)
    coords = (coords_from_nonuniform_grid(grid) if hasattr(grid, "dx_arr")
              else coords_from_uniform_grid(grid))
    lines = (coords.x, coords.y, coords.z)
    spec = pinned_sheet_spec(grid, sheet)
    pads = _axis_pads(grid)
    a = int(sheet.normal_axis)
    others = tuple(b for b in range(3) if b != a)

    def _at(axis, idx):
        line = lines[axis]
        if 'xyz'[axis] in getattr(grid, 'periodic_axes', '') and idx == grid.shape[axis]:
            return float(grid.domain[axis])
        return None if is_tracer(line) else float(np.asarray(line)[idx])

    out = {
        "normal_axis": a,
        "plane_index": int(spec.plane),
        "plane_m": _at(a, int(spec.plane)),
        "n_nodes": int(np.asarray(spec.footprint, dtype=bool).sum()),
    }
    for t, rng in zip(others, (sheet.i_range, sheet.j_range)):
        lo = int(rng[0]) + pads[t]
        hi = int(rng[1]) + pads[t]
        a_lo, a_hi = _at(t, lo), _at(t, hi)
        out[f"{'xyz'[t]}_node_indices"] = (lo, hi)
        out[f"{'xyz'[t]}_edges_m"] = (a_lo, a_hi)
        out[f"{'xyz'[t]}_span_m"] = (None if a_lo is None or a_hi is None
                                     else a_hi - a_lo)
    return out


def _thin_conductor_cell_mask(shape, grid):
    """Compatibility entry for geometry continuation's DC sampler."""
    from rfx.model.thin_conductors import dc_cell_mask
    return dc_cell_mask(shape, grid)


def apply_thin_conductor(
    grid: Grid,
    conductor: ThinConductor,
    materials: MaterialArrays,
    pec_mask: jnp.ndarray | None = None,
    sheet_specs: list | None = None,
    sheets: list | None = None,
    geometry_masks: list | None = None,
    geometry_key: int | None = None,
    snap: str = 'strict',
    film_geometry=None,
) -> tuple[MaterialArrays, jnp.ndarray | None]:
    """Apply thin conductor subcell correction to material arrays.

    For lossy conductors (σ < 1e6, no f0): modifies σ_eff in the material
    arrays (DC fold).  For PEC thin sheets (σ >= 1e6): emits a
    :class:`~rfx.boundaries.pec.SheetSpec` into ``sheets`` — the
    PEC mask is returned UNCHANGED; a sheet owns no cell.

    Parameters
    ----------
    grid : Grid
    conductor : ThinConductor
    materials : MaterialArrays
    pec_mask : bool array or None
        Existing PEC (volume) mask, passed through untouched.
    sheets : list or None
        Collector for PEC sheets.  A PEC thin conductor with no collector
        raises: the lane would otherwise simulate no sheet at all (the
        vaporized-metal class).
    sheet_specs : list or None
        Collector for surface-impedance (``surface_impedance_f0``) sheets. An f0-mode conductor does not touch the
        material arrays;
        when a list is passed, a :class:`SheetImpedanceSpec` is appended to
        it for the caller to assemble into a runtime
        :class:`SheetImpedanceCtx`. When ``None`` (legacy callers), the f0
        branch still validates the sheet but emits nothing — the assembled
        arrays are sheet-free either way, and lanes that cannot apply the
        ctx must refuse f0 sheets at their entry point.

    Returns
    -------
    (materials, pec_mask) — updated material arrays and PEC mask.
    """
    from rfx.model.thin_conductors import fold_thin_conductor
    return fold_thin_conductor(
        grid, conductor, materials, pec_mask, sheet_specs=sheet_specs,
        sheets=sheets, geometry_masks=geometry_masks, geometry_key=geometry_key, snap=snap,
        film_geometry=film_geometry)



@dataclass(frozen=True)
class SheetImpedanceSpec:
    """One rasterized surface-impedance (f0) sheet.

    Emitted by :func:`apply_thin_conductor` (uniform lane) and
    ``rfx.runners.nonuniform.assemble_materials_nu`` (NU lane) instead of a
    ``materials.sigma`` fold. ``sigma_sheet`` is the per-node sheet
    conductivity ``G/d_dual`` (S/m) on the sheet cells and 0 elsewhere, with
    ``d_dual`` the E-node DUAL spacing along the sheet normal (== grid.dx on
    the uniform cubic lane; ``e_node_dual_spacings`` per node on NU — the
    invariant, so ``sigma_sheet * Rs0 * d_dual == 1`` per node).
    ``g_sheet = 1/Rs0`` stays AD-live in ``f0`` and ``sigma_bulk``
    (d(1/Rs0)/df0 = -(1/Rs0)/(2 f0); d(1/Rs0)/dsigma_bulk =
    +(1/Rs0)/(2 sigma_bulk) — the closed forms with flipped signs,
    since G = 1/Rs0).

    ``row_weights[t]`` scales edges running across axis t's dual strips.
    ``rim_rows[t]`` identifies their low and high rectangular rims, even
    where the resulting weight happens to be one.

    ``density`` is ``G/d_dual`` without the footprint. ``edge_shares[c]`` is the
    part of each edge along c that the drawn sheet covers, and ``half_cells[t]``
    the weight of its drawn width in the halves of each cell: see :func:`sheet_contributions`.
    """
    mask: object
    normal_axis: int
    g_sheet: object
    sigma_sheet: object
    plane: int | None = None
    unwrapped_footprint: object | None = None
    row_weights: tuple = (None, None, None)
    rim_rows: tuple = (None, None, None)
    drawn: tuple | None = None
    edge_u: np.ndarray | None = None
    edge_v: np.ndarray | None = None
    join_by_bounds: bool = True
    density: object = None
    edge_shares: tuple = (None, None, None)
    half_cells: tuple = (None, None, None)


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class SheetImpedanceCtx:
    """Assembled runtime context for all f0 sheets of one run.

    ``mask_ex/ey/ez`` are the sheet EDGE masks of the lattice ownership
    contract: each spec's node footprint goes through
    ``rfx.boundaries.pec.realized_pec_edge_masks`` as a sheet — E_t
    (t != normal) on the sheet plane where both end nodes are in the
    footprint — so a PEC sheet and an f0 sheet on the same shape share
    one edge set by construction (the G4 identity), and the
    sheet-normal component is never loaded (two films on adjacent
    planes keep the gap edge between them live). Edges the run's realized
    PEC edge masks already own are excluded. Domain PEC faces are zeroed
    after the sheet update (PEC wins on overlap, including domain faces).

    ``sigma_sheet`` holds the summed S/m on each component, with None for
    an unloaded normal. The reference-plane scan uses the node footprint.
    """
    mask_ex: object
    mask_ey: object
    mask_ez: object
    sigma_sheet: object
    footprint: object = None


def build_sheet_impedance_ctx(sheet_specs, pec_edge_masks=None,
                             periodic=(False, False, False)):
    """Union a run's :class:`SheetImpedanceSpec` list into a runtime ctx.

    Refuses crossing/overlapping sheets with DIFFERENT normals (their
    edge-set union is not a sheet operator's contract — two planes crossing
    share edges whose loss would double-count with no defined normal).
    Same-normal OVERLAP (two sheets on the very same cells) ADDS
    conductance — parallel sheet admittances on one node, physical.
    Same-normal ADJACENCY (two one-layer sheets on neighbouring planes) is
    two independent films with a vacuum gap; the sheet rule loads only
    in-plane components, so the gap edge is never touched.

    ``pec_edge_masks`` is the run's realized PEC ``(Mx, My, Mz)`` from
    ``rfx.boundaries.pec.realized_pec_edge_masks``; edges it owns are
    removed from the ctx (``apply_pec_edges`` runs first and wins).
    ``periodic`` is the run's flags — the caller must pass the same
    flags its PEC realization used.

    Returns ``None`` for an empty spec list.
    """
    from rfx.boundaries.pec import realized_pec_edge_masks
    from rfx.core.jax_utils import is_tracer

    specs = list(sheet_specs or ())
    if not specs:
        return None
    for i in range(len(specs)):
        for j in range(i + 1, len(specs)):
            a, b = specs[i], specs[j]
            if a.normal_axis == b.normal_axis:
                continue
            inter = a.mask & b.mask
            if not (is_tracer(inter) or getattr(inter, "ndim", 0) != 3):
                if bool(jnp.any(inter)):
                    raise ValueError(
                        "surface-impedance sheets with DIFFERENT normal axes "
                        f"('{'xyz'[a.normal_axis]}' and "
                        f"'{'xyz'[b.normal_axis]}') overlap on the grid. "
                        "Crossing f0 sheets share edges whose sheet normal "
                        "is undefined, so the operator refuses rather than "
                        "double-counting their loss. Split the geometry so "
                        "f0 sheets of different orientation do not share "
                        "cells (PEC sheets may still cross freely).")
    sheets = [_edge_spec(sp) for sp in specs]
    masks = realized_pec_edge_masks(_host_cells(specs[0]), sheets=sheets, periodic=periodic)
    if pec_edge_masks is not None:
        masks = tuple(m & ~p for m, p in zip(masks, pec_edge_masks, strict=True))
    sigma = [None, None, None]
    footprint = None
    for spec, parts in zip(specs, sheet_contributions(specs, masks, periodic, sheets), strict=True):
        footprint = spec.mask if footprint is None else footprint | spec.mask
        for c, part in enumerate(parts):
            if part is not None:
                sigma[c] = part if sigma[c] is None else sigma[c] + part
    return SheetImpedanceCtx(*masks, tuple(sigma), footprint)


def _host_cells(sp):
    """No solid metal, held where the films are while the grid is assembled on the host."""
    from rfx.model.host_assembly import assembly_device
    return jnp.zeros_like(sp.sigma_sheet, dtype=bool) if assembly_device() is not None else None


def _edge_spec(sp):
    from rfx.boundaries.pec import SheetSpec
    from rfx.core.jax_utils import is_tracer

    a = int(sp.normal_axis)
    plane = getattr(sp, "plane", None)
    if plane is None:
        if is_tracer(sp.mask):
            plane = _TRACED_SHEET_PLACEHOLDER_PLANE
        else:
            other = tuple(b for b in range(3) if b != a)
            layers = np.flatnonzero(np.asarray(jnp.any(sp.mask, axis=other)))
            plane = int(layers[0]) if layers.size else 0
    return SheetSpec(normal_axis=a, plane=int(plane), footprint=sp.mask,
                     unwrapped_footprint=sp.unwrapped_footprint,
                     edge_u=sp.edge_u, edge_v=sp.edge_v,
                     join_by_bounds=sp.join_by_bounds, drawn=sp.drawn)


def sheet_contributions(specs, masks, periodic, sheets=None):
    """Yield each film's S/m on exactly the edges the operator steps.

    Edges wholly owned by a sheet use only that sheet's contribution.
    Abutting and overlapping owners add independently. An edge that exists
    only where two drawn sheets touch takes from each the part of its length
    that the sheet covers. Beside another sheet every half cell of drawn
    width counts in the row at its own node, or in the row at the other node
    of the cell where the first does not conduct. A sheet without drawn
    bounds loads a joint edge from its origin node.
    """
    from rfx.boundaries.pec import realized_pec_edge_masks

    if len(specs) == 1:
        spec, parts = specs[0], [None, None, None]
        for c, mask in enumerate(masks):
            if c != int(spec.normal_axis) or mask.shape[c] == 1:
                parts[c] = jnp.where(mask, _weighted(spec, c, mask.shape, spec.sigma_sheet), 0.)
        yield tuple(parts)
        return
    if sheets is None:
        sheets = [_edge_spec(sp) for sp in specs]
    owners = [realized_pec_edge_masks(_host_cells(sp), sheets=[s], periodic=periodic)
              for sp, s in zip(specs, sheets, strict=True)]
    shares = _drawn_shares(specs, owners, masks)
    for n, spec in enumerate(specs):
        parts = [None, None, None]
        for c, mask in enumerate(masks):
            if c == int(spec.normal_axis) and mask.shape[c] > 1:
                continue
            density = spec.sigma_sheet if spec.density is None else jnp.asarray(spec.density, spec.sigma_sheet.dtype)
            part = _weighted(spec, c, mask.shape, density) * shares[n][c]
            if c != int(spec.normal_axis):
                part = _in_rows_that_conduct(part, density, n, c, specs, shares, periodic)
            parts[c] = jnp.where(mask, part, 0.)
        yield tuple(parts)


def _along(vector, axis, dtype):
    """A per-node vector of one axis, broadcast over the lattice."""
    view = [1, 1, 1]
    view[axis] = -1
    return jnp.asarray(vector, dtype=dtype).reshape(view)


def _weighted(spec, c, shape, density):
    """The density of a film on the edges along ``c``, scaled by the width of its rows."""
    if c == int(spec.normal_axis):
        return density
    t = 3 - int(spec.normal_axis) - c
    weight = spec.row_weights[t]
    return density if weight is None else density * _along(weight, t, spec.sigma_sheet.dtype)


def _coplanar(a, b):
    return a.normal_axis == b.normal_axis and a.plane == b.plane


def _drawn_shares(specs, owners, masks):
    """Per film and component, the part of each edge its metal covers.

    An edge the film owns counts whole. On every other edge that conducts, whichever films close it, the film
    adds the part of the length it is drawn over, so films drawn over each other add however they are cut.
    """
    result = []
    for own, spec in zip(owners, specs, strict=True):
        dtype, normal = spec.sigma_sheet.dtype, int(spec.normal_axis)
        others = [mask & ~edges for mask, edges in zip(masks, own, strict=True)]
        if spec.density is None or any(spec.edge_shares[c] is None for c in range(3)
                                       if c != normal and masks[c].shape[c] > 1):
            joins = list(masks)
            for edges in owners:
                joins = [join & ~edge for join, edge in zip(joins, edges, strict=True)]
            result.append([(edges | (join & spec.mask)).astype(dtype) for edges, join in zip(own, joins)])
            continue
        shares = [edges.astype(dtype) for edges in own]
        for c, part in enumerate(spec.edge_shares):
            if c != normal and part is not None:
                part = _along(part, c, dtype)
                rows = jnp.any(spec.mask, axis=c, keepdims=True)
                shares[c] = jnp.where(others[c] & rows & (part > NODE_TIE_REL), part, shares[c])
        result.append(shares)
    return result


def _in_rows_that_conduct(part, density, n, c, specs, shares, periodic):
    """Put the drawn width of film ``n`` into the rows along ``c`` that conduct, whichever film carries them.

    ``part`` holds it as the film alone would, and stays where no other film adds a row or leaves one out.
    """
    spec = specs[n]
    t = 3 - int(spec.normal_axis) - c
    if spec.density is None or spec.half_cells[t] is None or spec.edge_shares[c] is None:
        return part
    dtype = part.dtype

    def beside(values, step):
        """The value at the next (``step`` 1) or the previous (-1) node of the transverse axis."""
        moved = jnp.roll(values, -step, axis=t)
        if periodic[t]:
            return moved
        end: list = [slice(None)] * values.ndim
        end[t] = -1 if step > 0 else 0
        return moved.at[tuple(end)].set(False)

    rows = jnp.any(spec.mask, axis=c, keepdims=True)
    length = _along(spec.edge_shares[c], c, dtype)
    alone = rows & jnp.any(shares[n][c] > 0, axis=t, keepdims=True)
    conducts = shares[n][c] > 0
    for m, other in enumerate(specs):
        if m != n and int(other.normal_axis) == int(spec.normal_axis):
            conducts = conducts | (~rows & (shares[m][c] > 0))
    changed = conducts != alone
    changed = changed | beside(changed, 1) | beside(changed, -1)
    (lower, lower_up), (upper_down, upper) = ((_along(v, t, dtype) for v in half) for half in spec.half_cells[t])
    held = lower + jnp.where(beside(conducts, 1), 0., upper_down)
    held = held + jnp.roll(upper + jnp.where(conducts, 0., lower_up), 1, axis=t)
    own = jnp.any(spec.mask & (shares[n][c] == 1), axis=t, keepdims=True)
    length = jnp.where(own, 1., jnp.where(length > NODE_TIE_REL, length, 0.))
    plane = jnp.any(spec.mask, axis=(c, t), keepdims=True)
    return jnp.where(changed & plane, density * length * held * conducts, part)


def sheet_update_coeffs(sigma_sheet, eps_r, sigma, dt):
    """Holland exponential-stepping E-update coefficients (A, B).

    Exact per-step integration of the Ampere ODE at a sheet edge,
    ``eps dE/dt + sigma_tot E = curlH`` with ``sigma_tot = sigma_bg +
    sigma_sheet`` held constant over the step::

        x2 = sigma_tot * dt / (eps0 * eps_r)
        A  = exp(-x2)
        B  = -expm1(-x2) / sigma_tot      (== (1 - exp(-x2)) / sigma_tot)

    Sign note (the contract's documented flips): ``-expm1(-x2)`` is
    the POSITIVE quantity ``1 - exp(-x2)``; ``expm1`` is used so B keeps
    full precision at small x2 (B -> dt/eps as sigma_tot -> 0, matching
    the lossless update), while at large x2 the update reduces to
    ``E = curlH/sigma_tot`` — the resistive-sheet limit ``E_tan = Rs*Js``.
    Exact per-step decay at ANY sigma: no flip-mode (A > 0 always),
    unconditionally stable, unlike the semi-implicit (1-x)/(1+x) form
    whose ca goes negative past x = 1.

    Ambient precision (PROMOTE, never PIN): coefficients are computed in
    the dtype jnp promotes from the inputs; callers cast at apply time.
    ``eps_r`` and ``sigma`` are the background values of the EDGE, the ones
    the E update divides its curl by (:func:`sheet_edge_coeffs`).
    """
    return si_value_eps_r_grad(_sheet_coeffs_si, _sheet_coeffs_eps_r,
                               eps_r, sigma, sigma_sheet, dt)


def sheet_has_edges(mask):
    """False only for a component that is known to carry no sheet edge."""
    from rfx.core.jax_utils import is_tracer
    if mask is None:
        return False
    if is_tracer(mask) or not getattr(mask, "is_fully_addressable", True):
        return True
    return bool(np.asarray(mask).any())


def _sheet_sigma_of(context, axis):
    """The sheet conductivity of one E component; a context may carry one array for all three."""
    sigma = context.sigma_sheet
    return sigma[axis] if isinstance(sigma, tuple) or sigma.ndim == 4 else sigma


def sheet_edge_coeffs(context, components, dt, *, added=False, electric=(0, 1, 2)):
    """``(A, B)`` of :func:`sheet_update_coeffs` for each E component.

    ``components`` is the realized component record of the run's materials.
    Its ``eps_update`` and ``sigma_update`` are what the E update reads on the
    same edges, so on a board's surface the sheet sees the mean of board and
    air, not one of the two cells. The sheet conductivity of each edge already
    holds the share of its row that the drawn sheet covers. The entry of a
    component without a sheet edge (a flat sheet's normal) or outside
    ``electric`` (the E components the grid steps) is ``None``.

    ``added`` appends ``B / Cb``, ``Cb`` the coefficient of the ordinary E
    update: it turns what the absorber, an incident wave or a waveguide port
    added to E with ``Cb`` into the same current under the sheet's law.
    """
    coefficients: list[tuple[object, ...] | None] = []
    for c, mask in enumerate((context.mask_ex, context.mask_ey, context.mask_ez)):
        sigma_sheet = _sheet_sigma_of(context, c)
        if c not in electric or sigma_sheet is None or not sheet_has_edges(mask):
            coefficients.append(None)
            continue
        eps, sigma = components.eps_update[c], components.sigma_update[c]
        a, b = sheet_update_coeffs(sigma_sheet, eps, sigma, dt)
        if added:
            from rfx.core.yee import e_update_coeffs
            coefficients.append((a, b, b / e_update_coeffs(eps, sigma, dt)[1]))
        else:
            coefficients.append((a, b))
    return tuple(coefficients)


def sheet_law_at(context, axis, cell, operands, dt):
    """``(on, B)`` at one E edge: whether the sheet steps it, and the coefficient its law gives a current there.

    ``operands`` returns the edge's realized ``(eps_r, sigma)`` and is read on a sheet edge only.
    ``B`` is ``None`` when the edge is known to carry no sheet.
    """
    from rfx.core.jax_utils import is_tracer
    mask = (context.mask_ex, context.mask_ey, context.mask_ez)[axis]
    sigma_sheet = _sheet_sigma_of(context, axis)
    on = False if mask is None or sigma_sheet is None else mask[cell]
    if not is_tracer(on):
        on = bool(on)
        if not on:
            return False, None
    eps_r, sigma = operands()
    return on, sheet_update_coeffs(sigma_sheet[cell], eps_r, sigma, dt)[1]


def sheet_meets_absorber(context, grid, axes):
    """Whether the absorber adds to E on a sheet edge; a mask that cannot be read here counts as yes.

    The absorber of an axis adds to the components perpendicular to it.
    """
    from rfx.core.jax_utils import is_tracer
    for c, mask in enumerate((context.mask_ex, context.mask_ey, context.mask_ez)):
        if not sheet_has_edges(mask):
            continue
        if is_tracer(mask) or not getattr(mask, "is_fully_addressable", True):
            return True
        for a, name in enumerate("xyz"):
            if a == c or name not in axes:
                continue
            rows = np.asarray(mask).any(axis=tuple(b for b in range(3) if b != a))
            lo, hi = getattr(grid, f"pad_{name}_lo"), getattr(grid, f"pad_{name}_hi")
            if (lo and rows[:lo + 1].any()) or (hi and rows[-hi - 1:].any()):
                return True
    return False


def _sheet_coeffs_si(eps_r, sigma, sigma_sheet, dt):
    eps = eps_r * EPS_0
    sigma_tot = sigma + sigma_sheet
    x2 = sigma_tot * dt / eps
    a = jnp.exp(-x2)
    safe = jnp.where(sigma_tot > 0, sigma_tot, 1.0)
    b = jnp.where(sigma_tot > 0, -jnp.expm1(-x2) / safe, dt / eps)
    return a, b


def _sheet_coeffs_eps_r(eps_r, sigma, sigma_sheet, dt):
    """:func:`sheet_update_coeffs` in eps_r units: ``dt/EPS_0`` grouped."""
    dt_eps0 = dt / EPS_0
    sigma_tot = sigma + sigma_sheet
    x2 = sigma_tot * dt_eps0 / eps_r
    safe = jnp.where(sigma_tot > 0, sigma_tot, 1.0)
    return jnp.exp(-x2), jnp.where(sigma_tot > 0, -jnp.expm1(-x2) / safe,
                                   dt_eps0 / eps_r)


def has_f0_sheets(thin_conductors) -> bool:
    """True when any registered thin conductor is in surface-impedance mode.

    The single predicate run lanes use to REFUSE f0 sheets they cannot
    apply (distributed, subgridded, ...). Since the sheet
    does not ride ``materials.sigma``, a lane that ignores the ctx would
    silently simulate NO sheet at all, so
    unsupported lanes must call this and raise loudly.
    """
    return any(
        getattr(tc, "surface_impedance_f0", None) is not None
        for tc in (thin_conductors or ()))


def refuse_f0_sheets(thin_conductors, lane: str, *, context=None) -> None:
    """Raise for an f0 declaration or a realized sheet ``context``.
    Low-level runners supply the realized operator rather than declarations.

    ``lane`` must be UNIQUE per call site: it is what
    ``tests/unit/materials/test_sheet_impedance.py`` matches on to tell which of the
    fences fired, alongside a check on the raising frame. A new call site
    also needs a row in that file's ``FENCE_REGISTRY`` and a test entering
    its lane — the inventory guard there fails otherwise.
    """
    if context is not None or has_f0_sheets(thin_conductors):
        raise RfxRefusal(
            f"surface-impedance (surface_impedance_f0) thin conductors are "
            f"not supported on the {lane} lane: the sheet is realized by a "
            f"per-step node-thin operator, which this lane does not "
            f"apply — running would silently simulate NO sheet at all. Use "
            f"the uniform or non-uniform run()/S-parameter lanes, or drop "
            f"surface_impedance_f0 (PEC or DC-fold sheets are fine here).")


def refuse_sheet_dispersion(has_sheet, debye_spec, lorentz_spec) -> None:
    """Raise when an f0 sheet and Debye/Lorentz media share one run.

    The one fence for every runner, one-device and multi-device: the sheet
    operator would silently override the ADE dispersion update at its
    edges. Callers pass the realized sheet presence and the realized
    dispersion specs, before any step is staged.
    """
    if has_sheet and (debye_spec is not None or lorentz_spec is not None):
        raise RfxRefusal(
            "surface-impedance (surface_impedance_f0) sheets combined "
            "with dispersive (Debye/Lorentz) materials in one run are "
            "not supported: the sheet operator would "
            "silently override the ADE dispersion update at its edges. "
            "Remove the dispersive material or the f0 sheet.")


CONDUCTOR_SIGMA_THRESHOLD = 1e3


def conductor_footprint(
    pec_mask=None,
    sigma=None,
    sheet_masks=(),
    *,
    sigma_film=None,
    sigma_threshold: float = CONDUCTOR_SIGMA_THRESHOLD,
    shape=None,
):
    """Union the three places a conductor can live into ONE cell mask.

    a surface-impedance (``surface_impedance_f0``) thin conductor
    is a node-thin per-step operator: it is absent from ``pec_mask`` AND
    contributes nothing to ``materials.sigma``.  The obvious hand-written
    conductor test ``pec_mask | (sigma > 1e3)`` therefore finds NOTHING on a
    board whose traces are all f0 sheets, and any check built on it reports
    a healthy model as having no metal.  This is the one spelling::

        pec_mask | (sigma > sigma_threshold) | union(sheet_masks)

    Every argument is optional so callers can pass only what they hold:
    ``pec_mask`` (bool array or None), ``sigma`` (float array or None), and
    ``sheet_masks`` (iterable of bool node-footprint masks —
    ``SheetImpedanceSpec.mask`` / ``SheetSpec.footprint`` values, or
    ``ctx.footprint`` when only the assembled ctx is in hand).  ``shape`` seeds an all-False result when every input is None.

    Raises ``ValueError`` when nothing at all was supplied and no ``shape``
    is given — returning a scalar False there would be the same silent
    "found no metal" the function exists to prevent.
    """
    out = None
    if sigma is not None:
        out = jnp.asarray(sigma) > float(sigma_threshold)
    from rfx.core.yee import lumped_components
    for part in lumped_components(sigma_film):
        if part is not None:
            film = jnp.asarray(part) > float(sigma_threshold)
            out = film if out is None else out | film
    if pec_mask is not None:
        pm = jnp.asarray(pec_mask).astype(bool)
        out = pm if out is None else (out | pm)
    for m in (sheet_masks or ()):
        if m is None:
            continue
        from rfx.boundaries.pec import SheetFootprint
        if isinstance(m, SheetFootprint):
            if out is None:
                out = jnp.zeros(m.shape, dtype=bool)
            index = m.plane_index
            out = out.at[index].set(out[index] | m.plane_view)
            continue
        sm = jnp.asarray(m).astype(bool)
        out = sm if out is None else (out | sm)
    if out is None:
        if shape is None:
            raise ValueError(
                "conductor_footprint: nothing to union (pec_mask, sigma and "
                "sheet_masks are all None/empty) and no `shape` was given to "
                "seed an all-False mask. Refusing to invent a conductor-free "
                "answer the caller cannot distinguish from 'I was handed "
                "nothing'.")
        return jnp.zeros(tuple(shape), dtype=bool)
    return out


def warn_sheet_planes_inside_dielectric(sheets, eps_r) -> None:
    """Report equal dielectric samples across a realized sheet.

    A foil between matching laminates and a misplaced exterior sheet can
    produce the same samples. The two values alone cannot establish a
    displacement. Warn once per affected sheet without changing the grid.

    A no-op when there are no sheets or when ``eps_r`` is traced (the
    comparison would concretize a tracer).
    """
    import warnings as _warnings

    from rfx.core.jax_utils import is_tracer

    if not sheets or eps_r is None or is_tracer(eps_r):
        return
    eps = np.asarray(eps_r, dtype=float)
    for sp in sheets:
        a = int(sp.normal_axis)
        k = int(sp.plane)
        if k <= 0 or k >= eps.shape[a]:
            continue
        from rfx.boundaries.pec import SheetFootprint
        foot = sp.footprint
        if not np.any(foot):
            continue
        below = np.take(eps, k - 1, axis=a)
        above = np.take(eps, k, axis=a)
        sel = foot.mask if isinstance(foot, SheetFootprint) else np.any(foot, axis=a)
        if not sel.any():
            continue
        same = np.isclose(below, above, rtol=0.0, atol=1e-12)
        buried = sel & same & (below > 1.0 + 1e-12)
        n_buried = int(buried.sum())
        if n_buried == 0:
            continue
        eps_val = float(below[buried][0])
        _warnings.warn(
            f"PEC sheet {getattr(sp, 'name', None) or '<unnamed>'!s} realizes "
            f"on node plane {k} of axis {'xyz'[a]}, and the cells on BOTH "
            f"sides of that plane have the same dielectric permittivity (eps_r = "
            f"{eps_val:.4g}) over {n_buried} of its footprint nodes. "
            "This is expected for an inner plane between matching laminates. "
            "If you intended an exposed sheet, check whether it is buried "
            "inside a dielectric. A displaced interface changes the series "
            "capacitance. Align the sheet and the intended dielectric face "
            "on the same mesh line. Nothing is re-sampled.",
            AccuracyWarning,
            stacklevel=user_stacklevel(),
        )
