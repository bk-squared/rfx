"""Host-side records of the geometry built for a simulation.

Lengths are metres. Index ranges are inclusive for nodes and half-open for
cells. Sheet bounds include the solved free-edge offset, not just node span.
Arrays are read-only host arrays; sheet entities use cropped plane storage.
This API is not an autodiff interface.
"""
from __future__ import annotations

from rfx._internal._grid_metric import field_index
from dataclasses import Field, InitVar, dataclass, fields
from functools import cache
from typing import Any, ClassVar, Protocol, cast
from rfx.model.realization_transport import GeometryMetadata

import numpy as np

from rfx.boundaries._cell_mask import CellMask, kept_mask
from rfx.boundaries.pec import SheetFootprint, SparsePlaneMask, joined_footprint


@dataclass(frozen=True)
class AxisGeometry:
    """One entity axis, including signed (solved minus declared) residuals.

    Sheet in-plane axes also expose ``comparison_bounds_m`` (the drawing
    with non-free ends replaced by their solved coordinates) and ``free_ends`` for size verdicts.
    ``edge_offsets`` holds the :class:`rfx.mesh_edges.EdgeOffset` of the lower and upper end,
    None at an end that is not free: how far past its last node that edge is solved, and whether
    the edge rule, an estimate by it or the fixed 0.35 cell was used.
    ``declared_bounds_m`` and ``face_residual_m`` retain the original drawing.
    On a periodic axis ``bounds_m`` lies in the period of the drawing, and ``node_range`` and ``cell_range`` run on past
    the last stored index where the entity crosses the seam: take an index modulo the number of stored nodes.
    """

    axis: str
    node_range: tuple[int, int]
    cell_range: tuple[int, int] | None
    declared_bounds_m: tuple[float, float] | None
    bounds_m: tuple[float, float]
    extent_m: float
    face_residual_m: tuple[float, float] | None
    cell_size_m: float
    comparison_bounds_m: tuple[float, float] | None = None
    free_ends: tuple[bool, bool] | None = None
    occupied_intervals_m: tuple = ()
    edge_offsets: tuple | None = None

    @property
    def edge_offsets_text(self) -> str:
        """Which offset each free sheet edge used, "" when the axis has none."""
        from rfx.mesh_edges import edge_offsets_text
        return edge_offsets_text(*(self.edge_offsets or (None, None)))


@dataclass(frozen=True)
class EntityGeometry:
    """A declared material or conductor, identified by declaration route/index. Refused occupancy is diagnostic and represents no assembled conductor edges."""

    label: str
    name: str
    kind: str
    axes: tuple[AxisGeometry, ...]
    n_cells: int
    plane: tuple[int, int, float] | None
    wall_planes: tuple[tuple[int, ...], ...]
    mask: np.ndarray | None
    edge_masks: tuple[np.ndarray, ...]
    error: str | None = None
    sheet: object = None
    declared_bounds_m: tuple | None = None
    continued_faces: tuple[str, ...] = ()
    mask_error: str | None = None
    occupancy_role: str = "solved"
    node_count: int = 0
    edge_counts: tuple[int, ...] = ()
    edge_ranges: tuple = ()
    radii_m: tuple[float, float] | None = None
    declared_radii_m: tuple[float, float] | None = None
    axis_m: tuple[float, float] | None = None
    declared_axis_m: tuple[float, float] | None = None
    provenance: str | None = None
    port_id: str | None = None
    sampling: str | None = None
    realized_footprint_area_m2: float | None = None
    declared_footprint_area_m2: float | None = None
    edge_note: str | None = None
    edge_offsets: tuple = ()
    stepped_cell: float | None = None
    """Largest cell across a round or slanted sheet, in metres; such a sheet has no realized area."""
    n_edges_in_absorber: int = 0
    """PEC edges of a conductor that lies wholly in the absorber, 0 for one with a part inside the domain."""

    def __eq__(self, other):
        return _entity_eq(self, other)


class _EntityMask:
    """Store concrete masks inside their occupied plane or index box; return a read-only ndarray."""

    def __init__(self, name, *, multiple=False):
        self.name = name
        self.multiple = multiple

    def __get__(self, entity, owner=None):
        if entity is None:
            return self
        value = entity.__dict__[self.name]
        def dense(mask):
            if isinstance(mask, CellMask):
                return mask.whole()
            if not isinstance(mask, SparsePlaneMask):
                return mask
            array = np.asarray(mask, dtype=bool)
            array.flags.writeable = False
            return array
        return tuple(dense(mask) for mask in value) if self.multiple else dense(value)

    def __set__(self, entity, value):
        def stored(mask):
            if mask is None or isinstance(mask, (SparsePlaneMask, CellMask)):
                return mask
            if entity.kind != 'sheet' or entity.plane is None:
                return kept_mask(mask) if getattr(mask, 'dtype', None) == np.dtype(bool) else mask
            axis, plane, _ = entity.plane
            array = np.asarray(mask)
            if array.ndim != 3 or array.dtype != bool or not 0 <= plane < array.shape[axis]:
                return mask
            section = np.take(array, plane, axis=axis)
            if np.count_nonzero(array) != np.count_nonzero(section):
                return mask
            return SparsePlaneMask.from_plane(array.shape, axis, plane, section)
        value = tuple(stored(mask) for mask in value) if self.multiple else stored(value)
        entity.__dict__[self.name] = value


def _occupied(mask):
    if isinstance(mask, SparsePlaneMask):
        if mask.normal_axis is None:
            return mask.shape, b""
        u, v = np.nonzero(mask.crop)
        uv = iter((u + mask.origin[0], v + mask.origin[1]))
        index = tuple(np.full(u.shape, mask.plane) if t == mask.normal_axis else next(uv) for t in range(3))
        flat = np.sort(np.ravel_multi_index(index, mask.shape))
        return mask.shape, flat.astype(np.int64).tobytes()
    if isinstance(mask, CellMask):
        return mask.shape, np.ravel_multi_index(mask.nonzero(), mask.shape).astype(np.int64).tobytes()
    array = np.asarray(mask, dtype=bool)
    return array.shape, np.flatnonzero(array).astype(np.int64).tobytes()


def _same_mask(a, b):
    if a is b:
        return True
    if isinstance(a, (SparsePlaneMask, CellMask)) or isinstance(b, (SparsePlaneMask, CellMask)):
        return a is not None and b is not None and _occupied(a) == _occupied(b)
    return bool(a == b)


def _entity_eq(self, other):
    """Compare as the generated dataclass equality, with plane crops compared by occupied cells."""
    if other.__class__ is not self.__class__:
        return NotImplemented
    mine, theirs = vars(self), vars(other)
    for f in fields(self):
        a, b = mine[f.name], theirs[f.name]
        if f.name == 'mask':
            same = _same_mask(a, b)
        elif f.name == 'edge_masks':
            same = len(a) == len(b) and all(_same_mask(x, y) for x, y in zip(a, b))
        else:
            same = a is b or bool(a == b)
        if not same:
            return False
    return True


setattr(EntityGeometry, 'mask', _EntityMask('mask'))
setattr(EntityGeometry, 'edge_masks', _EntityMask('edge_masks', multiple=True))


@dataclass(frozen=True)
class DomainAxisGeometry:
    """Interior cell count, mesh length and absorber padding on one axis."""

    axis: str
    n_cells: int
    length_m: float
    padding: tuple[int, int]
    declared_length_m: float
    conformal_end_m: float | None = None

    @property
    def solved_length_m(self):
        """Domain span to the physical boundary before any port aperture restriction."""
        return self.length_m if self.conformal_end_m is None else self.conformal_end_m


@dataclass(frozen=True)
class PortGeometry:
    """Driven E edges (component and indices), or a waveguide aperture.

    Only ``add_port`` entries are ports; an ``add_source`` soft point source
    is a :class:`SourceGeometry` row (``_PortEntry.is_port``).
    """

    label: str
    kind: str
    component: str | None
    edges: tuple[tuple[int, int, int], ...]
    aperture: tuple[tuple[int, int], ...] | None = None
    error: str | None = None
    cleared_bore_cells: tuple = ()
    cleared_bore_edges: tuple = ()
    z_tem_ohm: float | None = None
    pin_cells: tuple = ()


@dataclass(frozen=True)
class SourceGeometry:
    """A non-port source: E edges it injects at, or the region it injects on.

    ``label`` names the declaration (a soft source is ``port[i]`` because it
    is stored in the port list). ``index_box`` is inclusive per axis; None
    on an axis means unbounded there (a TFSF slab).
    """

    label: str
    kind: str
    component: str | None
    edges: tuple[tuple[int, int, int], ...] = ()
    index_box: tuple | None = None
    error: str | None = None


@dataclass(frozen=True)
class ProbeGeometry:
    """A probe: the Yee index it samples, or the inclusive index box it reads."""

    label: str
    kind: str
    components: tuple[str, ...]
    index: tuple[int, int, int] | None = None
    index_box: tuple | None = None
    error: str | None = None


@dataclass(frozen=True)
class CellsPerWavelength:
    """Interior cells per wavelength at ``freq_hz`` (the declared freq_max)."""

    vacuum: float
    medium: float | None
    max_cell_m: float
    freq_hz: float
    max_eps_mu: float | None
    error: str | None = None


@dataclass(frozen=True)
class RealizedGeometry(GeometryMetadata):
    """Immutable geometry metadata with optional build-time diagnostic arrays.

    ``entities`` are in geometry then thin-conductor declaration order.
    ``nodes`` include the far face of the last stored cell. ``edge_masks``
    preview the Yee PEC edges after driven port edge clearing. Yee Result
    records are bound at the kernel, including subgrid lanes.
    ``realization_table`` also reports fine-region intervals and quantities.
    ``ports`` identifies the driven edges separately. Result records omit
    dense masks, materials and sheet/wire specs; entity edge counts/ranges
    summarize the interior solver geometry. Request diagnostic arrays through
    ``Simulation.realized_geometry()``. ``lane`` names the execution lane.
    ``snap`` records the strict or declared sheet-size acceptance policy.
    ``sources``/``probes`` carry the indices the run places them at, ``dt``
    the run's time step, ``cells_per_wavelength`` the mesh scale.
    """

    entities: tuple[EntityGeometry, ...]
    ports: tuple[PortGeometry, ...]
    domain: tuple[DomainAxisGeometry, ...]
    nodes: tuple[np.ndarray, ...]
    cell_sizes: tuple[np.ndarray, ...]
    edge_masks: tuple[np.ndarray, ...]
    pec_mask: np.ndarray | None
    sheets: tuple
    wires: tuple
    materials: object
    periodic: tuple[bool, bool, bool]
    refused: tuple[tuple[int, str], ...] = ()
    refused_thin_conductors: tuple[tuple[int, str], ...] = ()
    pad_fill_findings: tuple = ()
    lane: str = "uniform"
    limitations: tuple[str, ...] = ()
    snap: str = "strict"
    sources: tuple[SourceGeometry, ...] = ()
    probes: tuple[ProbeGeometry, ...] = ()
    dt: float | None = None
    cells_per_wavelength: CellsPerWavelength | None = None
    realization_table: InitVar[object] = None

    def __post_init__(self, realization_table):
        object.__setattr__(self, 'realization_table', realization_table)

    @property
    def conductors(self):
        """The source object; compact records borrow it only while it is live."""
        from weakref import ReferenceType
        source = getattr(self, '_conductors', None)
        return source() if isinstance(source, ReferenceType) else source

    def wall_planes(self, axis: int, **kwargs):
        """Read tangential PEC wall planes from the assembled edge masks."""
        from rfx.boundaries.pec import realized_wall_planes
        if not self.edge_masks:
            raise ValueError("Dense wall query requires Simulation.realized_geometry()")
        kwargs.setdefault("periodic", self.periodic)
        return realized_wall_planes(self.edge_masks, axis, **kwargs)


delattr(RealizedGeometry, "realization_table")

from rfx.model.realization_transport import register_metadata
register_metadata(RealizedGeometry)


def _readonly(value):
    if isinstance(value, (SparsePlaneMask, CellMask)):
        return value
    if isinstance(value, SheetFootprint):
        return SparsePlaneMask.from_footprint(value)
    a = np.asarray(value)
    base = a
    while isinstance(base, np.ndarray):
        base = base.base
    if isinstance(base, bytes):
        return a
    return np.frombuffer(a.tobytes(), dtype=a.dtype).reshape(a.shape)


class _DataclassRecord(Protocol):
    __dataclass_fields__: ClassVar[dict[str, Field[Any]]]


def _freeze(value):
    from dataclasses import fields, is_dataclass, replace
    if isinstance(value, (SheetFootprint, SparsePlaneMask, CellMask)):
        return value
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, np.ndarray) or hasattr(value, "__array__"):
        return _readonly(value)
    if is_dataclass(value):
        return replace(cast(_DataclassRecord, value),
                       **{f.name: _freeze(getattr(value, f.name)) for f in fields(value)})
    if isinstance(value, tuple) and hasattr(value, "_fields"):
        return type(value)(*(_freeze(v) for v in value))
    if isinstance(value, (tuple, list)):
        return tuple(_freeze(v) for v in value)
    return value


def _assembly(sim, ctx):
    """Suppress the assembly duplicate; diagnostic entry classification warns."""
    import warnings
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Conducting geometry reaches an absorbing face")
        return _assembly_impl(sim, ctx)


def _assembly_impl(sim, ctx):
    """Reuse production assembly; retain refused-model audit evidence too."""
    assembled = ctx.realized()
    if assembled is not None:
        return assembled, {}, {}, list(getattr(assembled, "pad_fill_findings", ()))
    if ctx.grid is None:
        raise ValueError(ctx.error)
    from rfx.api._cell_memory import admit_cells
    admit_cells(sim, ctx.grid, subject="realized geometry", warn=False)
    import copy
    from rfx.fidelity import _contract_refusals
    from rfx.model.thin_conductors import dc_film_refusals
    from rfx.model.conductors import realized_conductors
    nonuniform = ctx.lane == "nonuniform"
    refused = _contract_refusals(sim, ctx.grid, nonuniform)
    refused_tc = dc_film_refusals(sim, ctx.grid)
    audit = copy.copy(sim)
    audit._geometry = [e for i, e in enumerate(sim._geometry) if i not in refused]
    audit._thin_conductors = [tc for i, tc in enumerate(sim._thin_conductors) if i not in refused_tc]
    assembled = realized_conductors(audit, ctx.grid, nonuniform=nonuniform,
                                    periodic=ctx.periodic, mode="audit")
    return assembled, refused, refused_tc, list(assembled.pad_fill_findings)


def _build_record(sim, ctx, *, compact=False):
    from typing import cast
    from rfx.preflight.realization import _EntryRealization
    from rfx.preflight.realization import _shape_bounds

    assembled, refused, refused_tc, pad_findings = _assembly(sim, ctx)
    sizes, nodes = _node_arrays(sim, ctx.grid, ctx.lane == "nonuniform")
    conductors = {e.label: e for e in ctx.entry_realizations()}
    interior = {e.label: e for e in ctx.interior_pec_entries()}
    sheet_neighbors = [*interior.values(), *ctx.impedance_sheet_entries()]
    from rfx.geometry.composite import entry_labels
    declarations = [(label, e.material_name, e.shape)
                    for label, e in zip(entry_labels(sim), sim._geometry)]
    declarations.extend((f"thin_conductor[{i}]", f"thin_conductor[{i}]", e.shape)
                        for i, e in enumerate(sim._thin_conductors))
    entities = []
    f0_specs = _f0_specs_by_conductor(sim, assembled, refused_tc)
    from rfx.model.film_edges import film_sheets
    from rfx.model.sheet_surroundings import SheetSurroundings
    films = {film.entry: film.sheet for film in film_sheets(ctx)}

    @cache
    def film_footprints():
        from rfx.model.film_geometry import diagnostic_film_footprints
        return diagnostic_film_footprints(sim, ctx.grid)[1]

    around = SheetSurroundings.of(assembled, nodes, sim._domain)
    for index, (label, name, shape) in enumerate(declarations):
        mask_error = None
        node_based = traced_f0 = False
        f0_spec = None
        e = interior.get(label, conductors.get(label))
        bounds = _shape_bounds(shape)
        sheet = None if e is None else e.sheet
        kind = "material" if e is None else e.kind
        raw_edges = () if e is None else e.edges(ctx.periodic, ctx.grid.shape)
        if e is None:
            mask = kept_mask(assembled.geometry_masks[id(sim._geometry[index])])
        elif sheet is not None:
            joined = joined_footprint(sheet, ctx.periodic)
            mask = SparsePlaneMask.from_footprint(joined) if isinstance(joined, SheetFootprint) else np.asarray(joined, dtype=bool)
        elif kind == "compound":
            mask = np.logical_or.reduce(raw_edges)
            for a, edges_a in enumerate(raw_edges):
                endpoints = np.roll(edges_a, 1, axis=a)
                if not ctx.periodic[a]:
                    first: list = [slice(None)] * 3
                    first[a] = 0
                    endpoints[tuple(first)] = False
                mask |= endpoints
            node_based = True
        elif e.cells is not None:
            mask = e.cells
        elif e.kind == "wire":
            mask = np.logical_or.reduce(raw_edges)
            if e.wire.radius:
                points = np.asarray(shape.points)
                bounds = (points.min(axis=0), points.max(axis=0), False)
        elif e.kind == "lossy" and id(sim._thin_conductors[index - len(sim._geometry)]) in assembled.geometry_masks:
            from rfx.geometry.rasterize_grid import interior_lattice_mask
            mask = interior_lattice_mask(
                assembled.geometry_masks[id(sim._thin_conductors[index - len(sim._geometry)])], ctx.grid)
            node_based = sim._thin_conductors[index - len(sim._geometry)].surface_impedance_f0 is not None
            f0_spec = f0_specs.get(index - len(sim._geometry)) if node_based else None
            from rfx.model.realization_reference import f0_traced_fields
            if node_based and f0_traced_fields(sim._thin_conductors[index - len(sim._geometry)], f0_spec):
                f0_spec, traced_f0 = None, True
        else:
            try:
                tc_index = index - len(sim._geometry)
                if tc_index in refused_tc:
                    from rfx.model.thin_conductors import admit_dc_film, DCFilmAdmissionError
                    try:
                        mask = np.asarray(admit_dc_film(
                            shape, ctx.grid, snap='declared', emit=False).mask)
                    except DCFilmAdmissionError:
                        mask = ctx.rasterize(shape)
                else:
                    mask = ctx.rasterize(shape)
            except (TimeoutError,): raise
            except Exception as exc:  # noqa: BLE001
                mask = None
                mask_error = f"{type(exc).__name__}: {exc}"
        if f0_spec is not None and f0_spec.plane is not None:
            from rfx.boundaries.pec import SheetSpec
            from rfx.preflight.realization import _realized_edges_np

            impedance_sheet = SheetSpec(
                normal_axis=f0_spec.normal_axis, plane=f0_spec.plane, footprint=f0_spec.mask,
                edge_u=f0_spec.edge_u, edge_v=f0_spec.edge_v,
                unwrapped_footprint=f0_spec.unwrapped_footprint, drawn=f0_spec.drawn)
            raw_edges = _realized_edges_np(None, (impedance_sheet,), (), ctx.periodic, ctx.grid.shape)
        axes = []
        if mask is not None and mask.any() and not traced_f0:
            widths = assembled.width_axes(sim, mask, kind=kind,
                sheet=films.get(index - len(sim._geometry), sheet) if index >= len(sim._geometry) else sheet,
                node_based=node_based, f0_spec=f0_spec, bounds=bounds,
                sizes=sizes, nodes=nodes, interior=sheet_neighbors, wire_edges=raw_edges)
            for a, width in enumerate(widths):
                i0, i1, cell_range = width.first, width.last, width.cell_range
                rlo, rhi = width.lo, width.hi
                comparison, free_ends = width.comparison, width.free_ends
                declared = None if bounds is None else (float(bounds[0][a]), float(bounds[1][a]))
                residual = None if declared is None else (rlo - declared[0], rhi - declared[1])
                intervals: tuple[tuple[float, float], ...] = ()
                interval_mask = (cast(_EntryRealization, e).edges(ctx.periodic, ctx.grid.shape)[a]
                                 if ctx.periodic[a] and kind in ("wire", "compound") else mask)
                if ctx.periodic[a] and (cell_range is not None or
                                        (kind in ("wire", "compound") and np.any(interval_mask))):
                    projection = np.any(interval_mask, axis=tuple(b for b in range(3) if b != a))
                    starts = np.flatnonzero(np.diff(np.r_[False, projection, False].astype(int)) == 1)
                    stops = np.flatnonzero(np.diff(np.r_[False, projection, False].astype(int)) == -1)
                    intervals = tuple((float(nodes[a][lo]), float(nodes[a][hi]))
                                      for lo, hi in zip(starts, stops))
                axes.append(AxisGeometry(
                    'xyz'[a], (i0, i1 if cell_range is None else i1 + 1), cell_range,
                    declared, (rlo, rhi), rhi - rlo, residual,
                    float(np.mean(sizes[a][i0:i1 + 1])), comparison, free_ends, intervals,
                    width.edge_offsets))
        edge_counts = tuple(int(m.sum()) for m in raw_edges)
        edge_ranges = tuple(_mask_ranges(m) for m in raw_edges)
        edges = () if compact else tuple(_readonly(m) for m in raw_edges)
        walls = (() if e is None else tuple(tuple(e.wall_planes(a, ctx.periodic, ctx.grid.shape))
                                           for a in range(3)))
        plane = (None if sheet is None else
                 (int(sheet.normal_axis), int(sheet.plane),
                  float(nodes[int(sheet.normal_axis)][int(sheet.plane)])))
        if f0_spec is not None and f0_spec.plane is not None:
            a, k = int(f0_spec.normal_axis), int(f0_spec.plane)
            plane = (a, k, float(nodes[a][k]))
        if e is not None and e.kind == "lossy":
            tc = sim._thin_conductors[index - len(sim._geometry)]
            if tc.surface_impedance_f0 is None and index - len(sim._geometry) not in refused_tc:
                from rfx.model.thin_conductors import dc_film_plane
                normal, node = dc_film_plane(tc.shape, ctx.grid)
                plane = (normal, int(node), float(nodes[normal][node]))
        continued: tuple[str, ...] = ()
        if e is not None:
            section_bounds = _shape_bounds(e.shape)
            solved_bounds = _shape_bounds(e.solved_shape)
            if section_bounds is not None and solved_bounds is not None:
                continued = tuple(f"{'xyz'[a]}-{'hi' if side else 'lo'}"
                                  for a in range(3) for side in (0, 1)
                                  if section_bounds[side][a] != solved_bounds[side][a])
        areas: tuple = (None, None)
        area_offsets: tuple = ()
        stepped_cell = None
        tc_index = index - len(sim._geometry)
        if tc_index >= 0:
            tc = sim._thin_conductors[tc_index]
            if not tc.is_pec and tc.surface_impedance_f0 is None and mask is not None:
                from rfx.materials.thin_conductor import sheet_bounds, sheet_normal_axis
                from rfx.model.thin_conductors import dc_footprint_areas
                lo, hi = sheet_bounds(shape)
                if lo is not None and hi is not None:
                    share = getattr(film_footprints().get(tc_index), "share", None)
                    areas = dc_footprint_areas(shape, ctx.grid, mask, sheet_normal_axis(lo, hi), share)
            if tc_index in refused_tc:
                kind = 'refused'
        from rfx.geometry.coverage import realized_sheet_size_metrics
        from rfx.geometry.csg import Box

        area_spec = sheet if sheet is not None else f0_spec
        if area_spec is not None and not isinstance(shape, Box):
            metrics = realized_sheet_size_metrics(
                shape, area_spec, ctx.grid, normal_axis=area_spec.normal_axis, surroundings=around)
            areas, area_offsets = (metrics.realized_area, metrics.declared_area), metrics.edge_offsets
            stepped_cell = metrics.stepped_cell
        if kind == "compound":
            from rfx.boundaries.pec import metal_faces
            areas = (sum(float(np.einsum("ijk,i,j,k->", faces.astype(float), *(
                np.ones(ctx.grid.shape[b]) if b == a else np.asarray(sizes[b], dtype=float)[:ctx.grid.shape[b]]
                for b in range(3)))) for a, faces in enumerate(metal_faces(raw_edges, ctx.periodic))), shape._drawn_area())
        beyond = 0
        if label in interior and not any(m.any() for m in raw_edges):
            whole = conductors[label]
            beyond = sum(int(np.count_nonzero(m)) for m in whole.edges(ctx.periodic, ctx.grid.shape))
            if compact:
                whole._edges = None
        from rfx.model.conductors import f0_edge_note
        entities.append(EntityGeometry(
            label, name, kind, tuple(axes),
            int(mask.sum()) if mask is not None and kind not in ("sheet", "wire", "compound") else 0,
            plane, walls, None if compact or mask is None else _readonly(mask), edges,
            refused_tc.get(tc_index, None if e is None else e.error), None if compact else _freeze(sheet),
            None if bounds is None else tuple(tuple(float(v) for v in b) for b in bounds[:2]),
            continued, mask_error, "diagnostic" if kind == "refused" else "solved",
            int(mask.sum()) if mask is not None and kind in ("sheet", "wire", "compound") else 0,
            edge_counts, edge_ranges, realized_footprint_area_m2=areas[0],
            declared_footprint_area_m2=areas[1],
            edge_note=None if f0_spec is None else f0_edge_note(f0_spec),
            edge_offsets=area_offsets, stepped_cell=stepped_cell, n_edges_in_absorber=beyond))
        if compact and e is not None:
            e._edges = None
    domain = []
    for a, axis in enumerate('xyz'):
        plo = int(getattr(ctx.grid, f'pad_{axis}_lo'))
        phi = int(getattr(ctx.grid, f'pad_{axis}_hi'))
        end = max(len(sizes[a]) - phi - 1, plo)
        if axis in getattr(ctx.grid, 'periodic_axes', ''):
            end += 1
        domain.append(DomainAxisGeometry(axis, end - plo,
                                        float(nodes[a][end] - nodes[a][plo]),
                                        (plo, phi), float(sim._domain[a]),
                                        getattr(ctx.grid, "conformal_wall_ends", {}).get(axis)))
    entities.extend(_pinned_entities(sim, ctx, assembled, nodes, sizes, compact=compact))
    if assembled.stamped_entities:
        from rfx.model.coax import stamped_geometry_entities
        entities.extend(stamped_geometry_entities(assembled, nodes, sizes, compact=compact))
    from rfx.realized_placement import cells_per_wavelength, placement_rows
    from rfx.stepping.step_count import uniform_step_dt
    sources, probes = placement_rows(sim, ctx)
    scale = cells_per_wavelength(sim, sizes, domain, assembled.materials, assembled.pec_mask)
    record = RealizedGeometry(tuple(entities), _ports(sim, ctx, assembled), tuple(domain),
                            tuple(_readonly(n) for n in nodes), tuple(_readonly(s) for s in sizes),
                            () if compact else tuple(_readonly(m) for m in assembled.edges),
                            None if compact or assembled.pec_mask is None else _readonly(assembled.pec_mask),
                            () if compact else _freeze(assembled.sheets), () if compact else _freeze(assembled.wires),
                            None if compact else _freeze(assembled.materials), tuple(ctx.periodic),
                            tuple(refused.items()), tuple(refused_tc.items()),
                            tuple(tuple(row.items()) for row in pad_findings), ctx.lane,
                            snap=sim._snap, sources=sources, probes=probes,
                            dt=float(uniform_step_dt(ctx.grid, sim._stencil_order)), cells_per_wavelength=scale)
    return record if compact else _conductor_view(record, assembled)


def _f0_specs_by_conductor(sim, assembled, refused_tc):
    """``thin_conductor`` index -> its ``SheetImpedanceSpec`` (assembly order)."""
    f0 = [i for i, tc in enumerate(sim._thin_conductors)
          if i not in refused_tc and getattr(tc, "surface_impedance_f0", None) is not None]
    specs = tuple(getattr(assembled, "sheet_impedance", ()) or ())
    return dict(zip(f0, specs)) if len(f0) == len(specs) else {}



def _pinned_entities(sim, ctx, assembled, nodes, sizes, *, compact=False):
    """Read the pinned specs appended by both production assemblers."""
    from rfx.boundaries.pec import sheet_sparse_edge_masks
    from rfx.preflight.realization import _realized_edges_np
    from rfx.boundaries.pec import realized_wall_planes
    declarations = getattr(sim, "_pinned_sheets", ())
    specs = assembled.sheets[len(assembled.sheets) - len(declarations):] if declarations else ()
    rows = []
    for i, (declaration, sheet) in enumerate(zip(declarations, specs, strict=True)):
        fp = (SparsePlaneMask.from_footprint(sheet.footprint)
              if isinstance(sheet.footprint, SheetFootprint) else np.asarray(sheet.footprint, bool))
        unwrapped = getattr(sheet, "unwrapped_footprint", None)
        source = fp if unwrapped is None else unwrapped
        ranges = (SparsePlaneMask.from_footprint(source).occupied_ranges()
                  if isinstance(source, SheetFootprint) else _mask_ranges(source))
        axes = []
        for a in range(3):
            lo, hi = ranges[a]
            bounds = (float(nodes[a][lo]), float(nodes[a][hi]))
            span = getattr(sheet, "solved_spans", (None, None, None))[a]
            axes.append(AxisGeometry('xyz'[a], (lo, hi), None, None, bounds,
                                     bounds[1] - bounds[0], None, float(sizes[a][lo]),
                                     edge_offsets=None if span is None else (span.offset_lo, span.offset_hi)))
        a, k = int(sheet.normal_axis), int(sheet.plane)
        edges = (sheet_sparse_edge_masks(sheet, ctx.grid.shape, ctx.periodic)
                 if (isinstance(sheet.footprint, SheetFootprint)
                     and (sheet.unwrapped_footprint is None
                          or isinstance(sheet.unwrapped_footprint, SheetFootprint))
                     and isinstance(sheet.plane, (int, np.integer))) else
                 _realized_edges_np(None, [sheet], [], ctx.periodic, ctx.grid.shape))
        walls = tuple(tuple(realized_wall_planes(edges, axis, periodic=ctx.periodic)) for axis in range(3))
        rows.append(EntityGeometry(
            f"pinned_sheet[{i}]", declaration.name or "pinned_sheet", "sheet", tuple(axes),
            0, (a, k, float(nodes[a][k])), walls, None if compact else _readonly(fp),
            () if compact else tuple(_readonly(m) for m in edges),
            sheet=None if compact else _freeze(sheet), node_count=int(fp.sum()),
            edge_counts=tuple(int(m.sum()) for m in edges),
            edge_ranges=tuple(_mask_ranges(m) for m in edges)))
    return rows


def _ports(sim, ctx, assembled):
    from rfx.sources.sources import WirePort, _wire_port_cells, wire_port_edge_span
    from rfx.nonuniform import position_to_index

    grid = ctx.grid
    locate = (lambda pos: position_to_index(grid, pos)) if ctx.lane == "nonuniform" else grid.position_to_index
    rows = []
    for i, pe in enumerate(sim._ports):
        if not pe.is_port:
            continue
        cells: tuple[tuple[int, int, int], ...]
        if pe.extent is None:
            idx = field_index(grid, pe.position, pe.component)
            cells = ((int(idx[0]), int(idx[1]), int(idx[2])),)
        else:
            a = 'xyz'.index(pe.component[1])
            end = list(pe.position)
            end[a] += pe.extent
            if ctx.lane == "uniform":
                cells = tuple((int(cell[0]), int(cell[1]), int(cell[2])) for cell in _wire_port_cells(
                    grid, WirePort(start=pe.position, end=tuple(end), component=pe.component,
                                   impedance=pe.impedance, allow_in_absorber=pe.allow_in_absorber)))
            else:
                from rfx._internal._periodic import interval_indices
                start_idx, end_idx = interval_indices(grid, pe.position, tuple(end))
                lo, hi = sorted((start_idx[a], end_idx[a]))
                first, last = wire_port_edge_span(grid, a, lo, hi, pe.position[a], end[a])
                cells = tuple((k if a == 0 else int(start_idx[0]),
                               k if a == 1 else int(start_idx[1]),
                               k if a == 2 else int(start_idx[2]))
                              for k in range(first, last + 1))
        if pe.extent is not None:
            from rfx.boundaries.pec import edges_are_pec
            cells = tuple(cell for cell, dead in zip(
                cells, edges_are_pec(assembled.edges, pe.component, cells), strict=True) if not dead)
        rows.append(PortGeometry(f"port[{i}]", "lumped" if pe.extent is None else "wire",
                                 pe.component, cells))
    for i, pe in enumerate(sim._waveguide_ports):
        a = 'xyz'.index(pe.direction[1])
        pos = [0.0] * 3
        pos[a] = pe.x_position
        k = int(locate(tuple(pos))[a])
        aperture = []
        for b, axis in enumerate('xyz'):
            if b == a:
                aperture.append((k, k))
            else:
                if ctx.lane == "nonuniform":
                    from rfx.runners.nonuniform import _range_to_slice_nu
                    sl, _ = _range_to_slice_nu(grid, axis, getattr(pe, f'{axis}_range'))
                else:
                    sl, _ = sim._waveguide_axis_slice(pe, grid, axis)
                aperture.append((int(sl[0]), int(sl[1] - 1)))
        rows.append(PortGeometry(f"waveguide_port[{i}]", "waveguide", None, (), tuple(aperture)))
    for attr, kind in (("_msl_ports", "msl"), ("_coaxial_ports", "coaxial"),
                       ("_floquet_ports", "floquet")):
        for i, port in enumerate(getattr(sim, attr, ())):
            if kind == 'coaxial' and assembled.coax_bore_release is not None:
                cells = np.logical_or.reduce([e.cells for e in assembled.stamped_entities])
                indices = np.nonzero(cells)
                coax_aperture = tuple((int(k.min()), int(k.max()) + 1) for k in indices)
                release = assembled.coax_bore_release
                from rfx.model.coax_port import stamp_coax_pin
                rows.append(PortGeometry(f'coaxial_port[{i}]', kind, None, (), coax_aperture,
                    cleared_bore_cells=tuple(map(tuple, release.cells)),
                    cleared_bore_edges=tuple(tuple(map(tuple, e)) for e in release.edges),
                    z_tem_ohm=release.z_tem_ohm,
                    pin_cells=tuple(map(tuple, np.argwhere(stamp_coax_pin(grid, port, release.layout))))))
                continue
            rows.append(PortGeometry(f"{kind}_port[{i}]", kind, None, (),
                                     error="not represented: family-specific aperture/drive assembly"))
    return tuple(rows)


def realized_geometry(sim):
    """Build once per preflight context and declaration snapshot, without stepping."""
    from rfx._declarations import declaration_key
    from rfx.model.realization_reference import kernel_view
    record = kernel_view(sim)
    if record is not None:
        return record
    ctx = sim._campaign_ctx()
    key = (ctx, declaration_key(sim))
    cached = getattr(sim, '_realized_geometry_record', None)
    if cached is not None and cached[0] == key:
        return cached[1]
    from rfx.model.conductors import RealizedConductors, preview_port_stages, PreparedSolve, _traced_product
    from rfx.model.realization_reference import traced_inputs
    from rfx.model.realization_table import bind_table, realization_table, PreparedRealization

    def refuse_unavailable(conductors, lane):
        from rfx.errors import RfxRefusal
        from rfx.model.realization_reference import declaration_traced_inputs
        inputs = declaration_traced_inputs(sim)
        advice = "Call realized_geometry() outside the transform on concrete values."
        if inputs:
            reason = "traced inputs: " + ", ".join(inputs)
            if all(name.startswith("material[") or name in (
                    "eps_override", "sigma_override", "mu_r_override")
                   for name in inputs):
                advice = advice[:-1] + "; the geometry does not depend on a material value."
        elif _traced_product(conductors):
            reason = "the assembled conductors are traced"
        else:
            reason = f"the {lane} lane arrays carry no per-entity collectors"
            advice = "This lane cannot build a geometry record."
        raise RfxRefusal(f"realized_geometry() is unavailable: {reason}. {advice}")

    stamped = getattr(sim, '_coax_geometry', None)
    if stamped is not None and stamped[0] is ctx:
        if _traced_product(stamped[1]) and not traced_inputs(sim, stamped[1].grid, stamped[1]):
            refuse_unavailable(stamped[1], 'coax')
        record = bind_table(sim, stamped[1], lane='coax', compact=False)
        if record is None:
            refuse_unavailable(stamped[1], 'coax')
        sim._realized_geometry_record = key, record
        return record
    assembled = PreparedSolve(sim).realized(report_context=ctx)
    if isinstance(assembled, RealizedConductors):
        assembled = preview_port_stages(sim, assembled)
        from rfx.model.realization_report import preview_coax_port
        from rfx.errors import RfxUnsupported
        lane = "run_uniform" if ctx.lane == "uniform" else ctx.lane
        coax_error = None
        try:
            assembled = preview_coax_port(sim, assembled, lane)
        except RfxUnsupported as error:
            coax_error = str(error)
        if _traced_product(assembled) and not traced_inputs(sim, assembled.grid, assembled):
            refuse_unavailable(assembled, ctx.lane)
        record = bind_table(
            sim, assembled, lane=ctx.lane, compact=False)
        if record is None:
            refuse_unavailable(assembled, ctx.lane)
        if coax_error is not None:
            from dataclasses import replace
            record = _conductor_view(replace(record, ports=tuple(
                PortGeometry(row.label, 'coaxial', None, (), error=coax_error)
                if row.kind == 'coaxial' else row for row in record.ports)), assembled)
    else:
        record = _build_record(sim, ctx)
        from dataclasses import replace
        table = realization_table(PreparedRealization(sim, record.conductors, ctx.lane, record))
        record = _conductor_view(replace(record, realization_table=table), record.conductors)
    sim._realized_geometry_record = key, record
    return record


def _node_arrays(sim, grid, nonuniform):
    """Per-axis ``(cell sizes, node positions)`` on the padded grid.

    Both come from the SAME exact host-float64 producers the rasterizer
    reads — ``coords_from_nonuniform_grid`` (float64 spine) on the
    non-uniform lane and ``_uniform_axis_nodes`` (closed form) on the
    uniform lane — so the report and the realized mask cannot disagree on
    where a node is. Before this the report re-derived its own node line by
    cumsumming the solver's float32 cell-size stores (NU) or a float64
    ``np.full`` (uniform); on a graded 0.3048 mm profile that line sat
    3.9e-10 m off the rasterizer's, a uniform-valued NU axis reported a
    declared 500.0 um cell as 500.00002374872565 um, and exactly-on-node
    faces carried ~1e-12 um residuals.

    ``sizes[a]`` has one entry per node-provider cell (``grid.shape[a]``
    entries); ``nodes[a]`` has one more — the grid's own nodes plus the far
    edge of the last cell — so ``nodes[a][i + 1]`` is the far face of cell
    ``i`` for every ``i``. Node index ``pad_lo`` sits at domain 0 on every
    axis, by the producers' construction.
    """
    from rfx.geometry.rasterize_grid import (
        _uniform_axis_nodes, coords_from_nonuniform_grid)
    if nonuniform:
        c = coords_from_nonuniform_grid(grid)
        lines = tuple(np.asarray(v, dtype=np.float64) for v in (c.x, c.y, c.z))
        stores = (grid.dx_arr, grid.dy_arr, grid.dz)
        spines = (getattr(grid, "dx_arr_f64", None),
                  getattr(grid, "dy_arr_f64", None),
                  getattr(grid, "dz_f64", None))
        sizes = tuple(np.asarray(store if spine is None else spine,
                                 dtype=np.float64)
                      for store, spine in zip(stores, spines))
    else:
        n = grid.shape
        pads = grid.axis_pads
        sizes = tuple(grid.cells(a) for a in range(3))
        lines = tuple(_uniform_axis_nodes(n[a], pads[a], float(sizes[a][0]))
                      for a in range(3))
    origin = getattr(grid, "_realization_origin", (0., 0., 0.))
    lines = tuple(line + offset for line, offset in zip(lines, origin))
    nodes = tuple(np.concatenate([line, [line[-1] + d[-1]]])
                  for line, d in zip(lines, sizes))
    return sizes, nodes


def _mask_ranges(mask):
    if isinstance(mask, (SparsePlaneMask, CellMask)):
        return mask.occupied_ranges()
    indices = np.where(mask)
    return tuple((int(i.min()), int(i.max())) for i in indices) if indices[0].size else ()


def _record_from_conductors_impl(sim, conductors, *, lane, compact=True):
    """Summarize the run's classifier outputs; never consult preflight caches."""
    from dataclasses import replace
    from rfx.model.realization_context import context_from_conductors
    from rfx.core.jax_utils import is_tracer
    from rfx.model.realization_reference import table_traced_inputs
    grid = conductors.grid
    if table_traced_inputs(sim, grid):
        return None
    if any(is_tracer(edge) for edge in conductors.pec_edges or ()):
        return None
    assembly_entries = conductors.assembly_entries
    observed = set(conductors.geometry_masks) | {entry[0] for entry in assembly_entries}
    if any(id(entry) not in observed
           for entry in (*sim._geometry, *sim._thin_conductors)):
        return None
    ctx = context_from_conductors(sim, conductors)
    record = _build_record(sim, ctx, compact=compact)
    record = replace(record, lane=lane, limitations=("refined region not represented",)
                     if lane == "run_subgridded" else ())
    if lane == "run_subgridded":
        from rfx.realized_placement import unrepresented
        why = "the subgridded lane places sources and probes on its fine grid"
        record = replace(record, sources=unrepresented(record.sources, why),
                         probes=unrepresented(record.probes, why))
    return record if compact else _conductor_view(record, conductors)


def _record_from_assembly(sim, grid, materials, pec_mask, sheets, wires,
                          geometry_masks, assembly_entries, *, lane,
                          conductors=None, compact=True):
    """Compatibility hook; production callers supply their kernel object."""
    from rfx.model.conductors import realized_conductors
    if conductors is None:
        conductors = realized_conductors(sim, grid,
            nonuniform=hasattr(grid, 'dx_arr'), assembly=(materials, None, None, pec_mask),
            pec_sheets=sheets, pec_wires=wires, geometry_masks=geometry_masks,
            assembly_entries=assembly_entries)
    return _record_from_conductors_impl(sim, conductors, lane=lane, compact=compact)


def record_from_assembly(sim, grid, *args, **kwargs):
    """Skip only traced coordinates; concrete record failures propagate."""
    from rfx.core.jax_utils import is_tracer
    if any(is_tracer(getattr(grid, name, None)) for name in ("dx_arr", "dy_arr", "dz")):
        return None
    return _record_from_assembly(sim, grid, *args, **kwargs)


def record_from_conductors(sim, conductors, *, lane, compact=True):
    return record_from_assembly(sim, conductors.grid, conductors.materials,
        conductors.pec_cells, conductors.sheets, conductors.wires,
        conductors.geometry_masks.items(), conductors.assembly_entries,
        lane=lane, conductors=conductors, compact=compact)


def attach_record(result, record):
    """Attach metadata to the public Result, preserving custom runner results."""
    from rfx.api._spec import Result
    if isinstance(result, Result) and result.realized_geometry is None:
        from rfx.model.realization_table import PreparedRealization, finish_table
        if isinstance(record, PreparedRealization):
            record = finish_table(record.sim, record.conductors, lane=record.lane)
        return result._replace(realized_geometry=record)
    return result


def _conductor_view(record, conductors):
    object.__setattr__(record, '_conductors', conductors)
    return record


def early_run_record(sim, root, lane):
    """Hand the assembly to legacy runners; defer the record until after ports."""
    if lane == "run_uniform":
        return None
    from rfx.model.realization_table import PreparedRealization
    root.grid._prepared_conductors = root
    return PreparedRealization(sim, root, lane, None)
