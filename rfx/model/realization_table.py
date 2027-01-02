"""One immutable comparison table for the products handed to a time step.

Family sampling and solved-edge rules belong to the existing geometry record.
This module compares its quantities; it does not rasterize or issue verdicts.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
import weakref

import numpy as np


@dataclass(frozen=True)
class RealizationAxis:
    axis: str
    declared_bounds_m: tuple[float, float] | None
    bounds_m: tuple[float, float]
    declared_span_m: float | None
    realized_span_m: float
    cell_size_m: float
    miss_cells: float | None
    miss_percent: float | None
    centroid_shift_cells: float | None
    declared_intervals_m: tuple = ()
    realized_intervals_m: tuple = ()


@dataclass(frozen=True)
class RealizationRow:
    label: str
    family: str
    axes: tuple[RealizationAxis, ...] = ()
    continued_faces: tuple[str, ...] = ()
    clipped_faces: tuple = ()
    status: str = "evaluated"
    model: str = "mask"
    declared_area_m2: float | None = None
    realized_area_m2: float | None = None
    area_equivalent_length_m: float | None = None
    area_miss_percent: float | None = None
    filled_volume_m3: float | None = None
    open_area_m2: tuple[float, ...] | None = None
    traced_inputs: tuple[str, ...] = ()
    regions: tuple = ()
    record_axes: tuple = ()
    declared_area_equivalent_length_m: float | None = None
    area_miss_cells: float | None = None
    declared_volume_m3: float | None = None
    volume_equivalent_length_m: float | None = None
    volume_miss_percent: float | None = None
    max_owner_deviation: float | None = None
    integral_comparison: tuple | None = None
    name: str | None = None
    shape_name: str | None = None
    declared_bounds_m: tuple | None = None
    occupancy_count: int = 0
    plane: tuple | None = None
    wall_planes: tuple = ()
    wall_positions_m: tuple = ()
    domain_geometry: tuple = ()
    domain_face_cells_m: tuple = ()
    edge_note: str | None = None
    node_check_inputs: tuple = ()
    filled_extents_m: tuple | None = None
    edge_offsets: tuple = ()
    stepped_cell: float | None = None

    @property
    def edge_offsets_text(self) -> str:
        """Per axis, how far past its last node each free sheet edge is solved."""
        texts = [(a.axis, getattr(a, "edge_offsets_text", "")) for a in self.record_axes]
        return "; ".join(f"{axis}: {text}" for axis, text in texts if text)


@dataclass(frozen=True)
class RealizationTable:
    rows: tuple[RealizationRow, ...]
    lane: str
    prepared: object = field(repr=False, compare=False)

    findings: list = field(default_factory=list, repr=False, compare=False)
    legacy_rows: list = field(default_factory=list, repr=False, compare=False)
    judged: set = field(default_factory=set, repr=False, compare=False)
    deferred: set = field(default_factory=set, repr=False, compare=False)
    delivered: set = field(default_factory=set, repr=False, compare=False)
    early_domain_axes: set = field(default_factory=set, repr=False, compare=False)
    domain_axis_kinds: dict = field(default_factory=dict, repr=False, compare=False)
    profiled_domain_axes: set = field(default_factory=set, repr=False, compare=False)
    report_only: bool = field(default=False, repr=False, compare=False)
    not_evaluated_reason: str | None = field(default=None, repr=False, compare=False)
    active_axes: tuple = field(default=("x", "y", "z"), repr=False, compare=False)
    periods: dict = field(default_factory=dict, repr=False, compare=False)
    automatic_dx: float | None = None
    auto_z_merges: tuple = ()

    def row(self, label):
        return next(row for row in self.rows if row.label == label)

    def __reduce__(self):
        return _restore_table, (self.rows, self.lane)


def _restore_table(rows, lane):
    """Restored metadata has no process-local assembly identity."""
    owner = PreparedRealization(None, None, lane, None)
    return RealizationTable(rows, lane, weakref.ref(owner))


@dataclass(frozen=True)
class PreparedRealization:
    sim: object
    conductors: object
    lane: str
    record: object


def _axis(axis, declared, realized, cell, compared=None):
    compared = declared if compared is None else compared
    span = float(realized[1] - realized[0])
    drawn = None if declared is None else float(declared[1] - declared[0])
    miss = None if drawn is None else span - drawn
    return RealizationAxis(
        axis, declared, realized, drawn, span, cell,
        None if miss is None else miss / cell,
        None if not drawn or miss is None else 100 * miss / drawn,
        None if compared is None else (sum(realized) - sum(compared)) / (2 * cell))


def realization_table(prepared) -> RealizationTable:
    """Read the prepared record once, retaining its exact assembly identity."""
    record, sim = prepared.record, prepared.sim
    if record is None:
        return _traced_table(prepared)
    from rfx.preflight.realization import realization_node_inputs
    node_inputs = realization_node_inputs(
        sim, record, getattr(record, "_quantity_grid", prepared.conductors.grid),
        active_axes=tuple("xyz"[a] for a, n in enumerate(prepared.conductors.grid.shape) if n > 1))
    rows = []
    from rfx.geometry.composite import entry_labels
    labels = entry_labels(sim)
    for entity in record.entities:
        axes = tuple(_axis(a.axis, a.declared_bounds_m, a.bounds_m, a.cell_size_m, a.comparison_bounds_m)
                     for a in entity.axes)
        declared, realized = entity.declared_footprint_area_m2, entity.realized_footprint_area_m2
        model = "mask"
        shape = None
        declared_bounds = entity.declared_bounds_m
        for prefix, entries in (("geometry[", sim._geometry), ("thin_conductor[", sim._thin_conductors)):
            if entity.label.startswith(prefix):
                index = (labels.index(entity.label) if prefix == "geometry["
                         else int(entity.label[len(prefix):-1]))
                declaration = entries[index].shape
                shape = type(declaration).__name__
                if prefix == "geometry[" and getattr(prepared.conductors.grid, "is_2d", False):
                    from rfx.geometry.cross_section import section_entries
                    from rfx.preflight.realization import _shape_bounds
                    section = section_entries(sim, prepared.conductors.grid)[index].shape
                    section_bounds = _shape_bounds(section)
                    if section_bounds is not None:
                        axes = tuple(_axis(a.axis, (section_bounds[0][i], section_bounds[1][i]),
                                           a.bounds_m, a.cell_size_m, entity.axes[i].comparison_bounds_m)
                                     if i < 2 else a
                                     for i, a in enumerate(axes))
                try:
                    declared_bounds = tuple(tuple(float(v) for v in side)
                                            for side in declaration.bounding_box())
                except (AttributeError, TypeError, ValueError, NotImplementedError):
                    declared_bounds = None
        if entity.kind == "wire":
            declared_bounds = entity.declared_bounds_m
        if entity.kind == "material":
            from rfx.model.realization_integrals import quantities
            quantity_grid = getattr(record, "_quantity_grid", prepared.conductors.grid)
            sampler = quantities(quantity_grid)
            model = "material sampler"
            if entity.label.startswith("geometry["):
                from rfx.geometry.cross_section import section_entries
                sampled = section_entries(sim, quantity_grid)[labels.index(entity.label)].shape
                model = sampler.get("material_sampling", {}).get(id(sampled), model)
        elif entity.kind in ("wire", "compound"):
            model = "lattice edge envelope"
        elif entity.kind == "lossy" and realized is None:
            model = "solved sheet edges"
        if realized is not None and entity.plane is not None:
            normal, _, position = entity.plane
            axes = tuple(_axis(a.axis, a.declared_bounds_m, (position, position), a.cell_size_m)
                         if i == normal else a for i, a in enumerate(axes))
            model = "solved sheet edges" if entity.edge_note is not None else "cell-centre footprint; node plane"
        if entity.kind == "sheet":
            model = "solved sheet edges"
        if entity.edge_note is not None:
            model = "solved sheet edges" if shape != "Box" or entity.edge_note != "edge not measured" else "node span"
        tangent = [a for i, a in enumerate(axes) if entity.plane is not None and i != entity.plane[0]]
        area_cell = float(np.sqrt(np.prod([a.cell_size_m for a in tangent]))) if len(tangent) == 2 else None
        if (entity.kind in ("sheet", "lossy") and shape == "Box" and realized is None and len(tangent) == 2
                and all(a.declared_span_m is not None for a in tangent)):
            comparison = [getattr(a, "comparison_bounds_m", None) or a.declared_bounds_m
                          for i, a in enumerate(entity.axes) if i != entity.plane[0]]
            declared = float(np.prod([hi-lo for lo, hi in comparison]))
            realized = float(np.prod([a.realized_span_m for a in tangent]))
        rows.append(RealizationRow(
            entity.label, entity.kind, axes, entity.continued_faces,
            status=entity.error or entity.mask_error or (
                "not judged: edge not measured" if entity.edge_note == "edge not measured"
                else "evaluated"), model=model,
            edge_note=entity.edge_note, node_check_inputs=node_inputs.get(entity.label, ()),
            declared_area_m2=declared, realized_area_m2=realized,
            area_equivalent_length_m=None if realized is None else float(np.sqrt(realized)),
            area_miss_percent=None if not declared or realized is None or entity.kind == "compound" else
            100 * (float(np.sqrt(realized / declared)) - 1),
            record_axes=entity.axes, edge_offsets=entity.edge_offsets, stepped_cell=entity.stepped_cell,
            declared_area_equivalent_length_m=None if declared is None else float(np.sqrt(declared)),
            area_miss_cells=None if declared is None or realized is None or not area_cell or entity.kind == "compound" else
            (float(np.sqrt(realized)) - float(np.sqrt(declared))) / area_cell,
            name=entity.name, shape_name=shape, declared_bounds_m=declared_bounds,
            occupancy_count=entity.n_cells or entity.node_count, plane=entity.plane,
            wall_planes=entity.wall_planes,
            wall_positions_m=tuple(tuple(float(record.nodes[a][k]) for k in planes)
                                   for a, planes in enumerate(entity.wall_planes))))
    original_domain = getattr(sim._unresolved_domain, "declared", sim._unresolved_domain)
    rows.append(RealizationRow("domain", "domain", tuple(
        _axis(d.axis, (0., original_domain[a] if a < len(original_domain) and
                      original_domain[a] > 0 else d.declared_length_m), (0., d.solved_length_m),
              float(np.mean(record.cell_sizes[a][d.padding[0]:d.padding[0] + max(d.n_cells, 1)])))
        for a, d in enumerate(record.domain)),
        model=("grid nodes and conformal domain planes"
               if any(d.conformal_end_m is not None for d in record.domain) else "grid nodes"),
        domain_geometry=record.domain,
        domain_face_cells_m=tuple((float(record.cell_sizes[a][d.padding[0]]),
            float(record.cell_sizes[a][max(d.padding[0] + d.n_cells - 1, d.padding[0])]))
            for a, d in enumerate(record.domain))))
    for probe in record.probes:
        if not probe.label.startswith("probe["):
            continue
        entry = sim._probes[int(probe.label[6:-1])]
        if probe.index is None:
            rows.append(RealizationRow(probe.label, "probe", status=probe.error or "not evaluated"))
            continue
        rows.append(RealizationRow(probe.label, "probe", tuple(
            _axis("xyz"[a], (entry.position[a],) * 2,
                  (float(record.nodes[a][index]),) * 2, float(record.cell_sizes[a][index]))
            for a, index in enumerate(probe.index)), model="field node"))
    from rfx.model.realization_placements import placement_rows
    rows.extend(placement_rows(sim, record, (r.label for r in rows)))
    from rfx.model.realization_integrals import read_rows
    quantity_grid = getattr(record, "_quantity_grid", prepared.conductors.grid)
    from rfx.model.realization_faces import interior_rows
    rows = _traced_sheet_rows(interior_rows(read_rows(rows, quantity_grid, sim), record), sim, prepared.conductors)
    return RealizationTable(rows, prepared.lane,
                            weakref.ref(prepared.conductors),
                            automatic_dx=(float(quantity_grid.dx)
                                if sim._declared_mesh["_dx"] is None
                                and (sim._geometry or sim._thin_conductors) else None),
                            auto_z_merges=tuple(getattr(sim, "_auto_z_merges", ())),
                            active_axes=tuple("xyz"[a] for a, n in enumerate(prepared.conductors.grid.shape) if n > 1),
                            periods={d.axis: d.length_m for d in record.domain
                                     if d.axis in getattr(prepared.conductors.grid, "periodic_axes", "")})


def _traced_sheet_rows(rows, sim, conductors):
    """Mark only the f0 sheets whose material input is traced; keep every other row."""
    from rfx.model.realization_reference import sheet_traced_inputs
    sheets = {f"thin_conductor[{i}]": names for i, names in sheet_traced_inputs(sim, conductors).items()}
    return tuple(replace(row, status="not evaluated: traced", traced_inputs=sheets[row.label], axes=(),
                         record_axes=(), edge_note=None) if row.label in sheets else row for row in rows)


def _traced_table(prepared):
    """Keep unavailable geometry explicit without forcing a tracer to the host."""
    sim = prepared.sim
    from rfx.model.realization_reference import traced_inputs
    inputs = traced_inputs(sim, prepared.conductors.grid, prepared.conductors)
    status = "not evaluated: traced" if inputs else "not represented: no readable per-object kernel record"
    from rfx.geometry.composite import entry_labels
    rows = [RealizationRow(label, type(e.shape).__name__,
                          status=status, traced_inputs=inputs)
            for label, e in zip(entry_labels(sim), sim._geometry)]
    rows.extend(RealizationRow(f"thin_conductor[{i}]", "thin conductor",
                              status=status, traced_inputs=inputs)
                for i, _ in enumerate(sim._thin_conductors))
    rows.append(RealizationRow("domain", "domain", status=status, traced_inputs=inputs))
    rows.extend(RealizationRow(f"probe[{i}]", "probe", status=status,
                              traced_inputs=inputs) for i, _ in enumerate(sim._probes))
    return RealizationTable(tuple(rows), prepared.lane, weakref.ref(prepared.conductors))


def bind_table(sim, conductors, *, lane, compact=True):
    """Bind metadata to the kernel product, including forward and traced lanes."""
    from rfx.model.conductors import _traced_product
    from rfx.realized_geometry import record_from_conductors, RealizedGeometry
    from rfx.model.realization_reference import nominal_record, traced_inputs, table_traced_inputs
    if conductors.realization_table is not None:
        if not compact:
            record = record_from_conductors(sim, conductors, lane=lane, compact=False)
            if record is not None:
                from rfx.realized_geometry import _conductor_view
                return _conductor_view(replace(record, realization_table=conductors.realization_table), conductors)
        return conductors._realization_record
    inputs = traced_inputs(sim, conductors.grid, conductors)
    reader = sim
    if conductors.kernel_context is not None:
        import copy
        reader = copy.copy(sim)
        reader._geometry, reader._thin_conductors = [], []
    record = (None if table_traced_inputs(sim, conductors.grid) or (not compact and _traced_product(conductors))
              else record_from_conductors(reader, conductors, lane=lane, compact=compact))
    inputs = inputs if record is None else ()
    nominal = False
    if record is None and inputs:
        record = nominal_record(sim, conductors, lane, compact=compact)
        nominal = record is not None
    table = realization_table(PreparedRealization(sim, conductors, lane, record))
    if conductors.refinements:
        table = _refined_rows(table, conductors.refinements, sim)
    if conductors.kernel_context is not None:
        from rfx.model.realization_disjoint import disjoint_rows
        table = replace(table, rows=disjoint_rows(sim, table.rows, conductors.kernel_context[1]))
        record = replace(record, limitations=("disjoint vacuum stepper does not carry material declarations",))
    if inputs:
        table = replace(table, rows=tuple(replace(row, traced_inputs=() if row.status == "not represented" else inputs,
                        status="evaluated: nominal_profiles" if nominal and row.status != "not represented" else row.status)
                                          for row in table.rows))
    object.__setattr__(conductors, "realization_table", table)
    conductors._realization_tables.append(table)
    if record is None and not inputs:
        return None
    if record is None:
        record = RealizedGeometry((), (), (), (), (), (), None, (), (), None,
                                  conductors.periodic, lane=lane)
    record = replace(record, realization_table=table)
    if compact:
        record = replace(record, nodes=tuple(tuple(float(x) for x in axis) for axis in record.nodes),
                         cell_sizes=tuple(tuple(float(x) for x in axis) for axis in record.cell_sizes))
    object.__setattr__(conductors, "_realization_record", record)
    if not compact:
        from rfx.realized_geometry import _conductor_view
        record = _conductor_view(record, conductors)
    return record


def _refined_rows(table, refinements, sim):
    """Read each fine record's existing interval rule, retaining both lattices."""
    rows = []
    for row in table.rows:
        regions = []
        for name, record in refinements:
            probe = next((p for p in record.probes if p.label == row.label), None)
            if probe is not None and probe.index is not None:
                entry = sim._probes[int(probe.label[6:-1])]
                axes = tuple(_axis("xyz"[a], (entry.position[a],) * 2,
                                   (float(record.nodes[a][index]),) * 2,
                                   float(record.cell_sizes[a][index]))
                             for a, index in enumerate(probe.index))
                row = replace(row, axes=axes, status="evaluated", model="fine field node")
            entity = next((e for e in record.entities if e.label == row.label), None)
            if entity is not None:
                regions.append((name, tuple(_axis(a.axis, a.declared_bounds_m, a.bounds_m,
                                                 a.cell_size_m) for a in entity.axes)))
        rows.append(replace(row, regions=tuple(regions)))
    return replace(table, rows=tuple(rows))


def finish_table(sim, conductors, *, lane, realization_options=None):
    """Complete the existing prepared table with stage-owned rows.

    Reference metrics remain nominal or absent during finalization.
    """
    record = bind_table(sim, conductors, lane=lane)
    if record is None:
        return None
    table = conductors.realization_table
    object.__setattr__(table, "lane", lane)
    from rfx.model.realization_reference import table_wide
    if table_wide(table.rows):
        record = replace(record, lane=lane)
        object.__setattr__(conductors, "_realization_record", record)
        return record
    from rfx.model.realization_integrals import read_rows
    if table.not_evaluated_reason is None:
        object.__setattr__(table, "rows", read_rows(table.rows, conductors.grid, sim))
    if conductors.refinements:
        object.__setattr__(table, "rows", _refined_rows(table, conductors.refinements, sim).rows)
    from rfx.core.jax_utils import is_tracer
    from rfx.stepping.step_count import uniform_step_dt
    dt = uniform_step_dt(conductors.grid, sim._stencil_order)
    record = replace(record, lane=lane, dt=record.dt if is_tracer(dt) else float(dt))
    if lane == "run_subgridded" and not conductors.refinements and conductors.kernel_context is None:
        record = replace(record, limitations=("refined region not represented",))
    if lane != "coax" and not table_wide(table.rows):
        from rfx.model.realization_context import context_from_conductors
        from rfx.realized_geometry import _ports
        from rfx.model.realization_placements import placement_rows
        ctx = context_from_conductors(sim, conductors)
        record = replace(record, ports=_ports(sim, ctx, conductors))
        rows = tuple(row for row in table.rows if not row.label.startswith(("port[", "waveguide_port[")))
        object.__setattr__(table, "rows", rows + tuple(placement_rows(sim, record, (r.label for r in rows))))
    if conductors.kernel_context is not None:
        from rfx.model.realization_disjoint import disjoint_rows
        rows = tuple(row for row in table.rows if not row.label.startswith(("geometry[", "thin_conductor[")))
        object.__setattr__(table, "rows", disjoint_rows(sim, rows, conductors.kernel_context[1]))
        record = replace(record, limitations=("disjoint vacuum stepper does not carry material declarations",))
    object.__setattr__(conductors, "_realization_record", record)
    from rfx.model.realization_verdict import admit_table
    admit_table(sim, conductors, options=realization_options, finished=True)
    return record
