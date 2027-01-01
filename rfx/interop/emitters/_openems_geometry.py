"""Project the grid and absorber continuations assembled by rfx."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Sequence

from rfx.interop._errors import _refuse
from rfx.interop.emitters._openems_mesh import mm


@dataclass(frozen=True)
class _MaterialPlan:
    name: str
    ident: str
    is_metal: bool
    epsilon: float
    kappa: float


@dataclass(frozen=True)
class _GeometryPlan:
    index: int
    kind: str
    material_ident: str
    is_metal: bool
    priority: int
    start_mm: tuple[float, float, float]
    stop_mm: tuple[float, float, float]
    radius_mm: float | None = None
    points_mm: tuple = ()


def mm3(values_m: Sequence[float]) -> tuple[float, float, float]:
    return (mm(values_m[0]), mm(values_m[1]), mm(values_m[2]))


def projection_grid(document):
    """Rebuild the design and the grid on which rfx solves it."""
    from rfx.geometry.csg import Box
    from rfx.interop._design import simulation_from_design

    thin = document["thin_conductors"]
    try:
        sim = simulation_from_design(document)
        grid = sim._build_realized_grid()
    except (ValueError, NotImplementedError) as exc:
        profiles = [key for key in ("dx_profile", "dy_profile", "dz_profile") if document["mesh"][key] is not None]
        subject = ("non-uniform mesh profile " + ", ".join(profiles) if profiles
                   else "add_thin_conductor" if thin else "the design on the rfx mesh")
        raise _refuse(subject, str(exc)) from exc
    for i, tc in enumerate(sim._thin_conductors):
        if not tc.is_pec or not isinstance(tc.shape, Box):
            raise _refuse(f"add_thin_conductor[{i}]",
                          "only PEC Box sheets can be emitted. A metal box cannot "
                          "represent sheet loss or a curved footprint")
    return sim, grid


def mesh_lines(grid):
    return {axis: tuple(mm(grid.node_of(a, i)) for i in range(grid.shape[a])) for a, axis in enumerate("xyz")}


def driven_edges(grid, payload):
    """Use rfx's driven edges, including the local width of a single edge."""
    from rfx._internal._grid_metric import field_index
    from rfx.model.lumped_stamp import _wire_port_cells
    from rfx.sources.sources import WirePort

    position = tuple(payload["position"])
    component = payload["component"]
    axis = "xyz".index(component[1])
    extent = payload["extent"]
    if extent is None:
        first = last = field_index(grid, position, component)
    else:
        end = list(position)
        end[axis] += extent
        port = WirePort(start=position, end=tuple(end), component=component,
                        impedance=payload["impedance"],
                        allow_in_absorber=payload.get("allow_in_absorber", False))
        cells = _wire_port_cells(grid, port)
        first, last = cells[0], cells[-1]
    start = [float(grid.node_of(a, i)) for a, i in enumerate(first)]
    stop = start.copy()
    stop[axis] = float(grid.node_of(axis, last[axis] + 1))
    return start, stop


def _sheet_plans(sim, materials, base):
    for i, tc in enumerate(sim._thin_conductors):
        index = len(sim._geometry) + i
        ident = f"sheet_{i}"
        material = _MaterialPlan(f"thin_conductor[{i}]", ident, True, 1., tc.sigma_bulk)
        name = material.name
        while name in materials:
            name += "_"
        materials[name] = material
        yield _GeometryPlan(index, "box", ident, True, base + index,
                            mm3(tc.shape.corner_lo), mm3(tc.shape.corner_hi))


def _conductor_faces(grid, solved, lines):
    """Clip rfx's extended conductor to the outermost openEMS mesh lines."""
    lo, hi = solved.bounding_box()
    faces = []
    for a, axis in enumerate("xyz"):
        if getattr(grid, f"pad_{axis}_lo") and mm(lo[a]) <= lines[axis][0]:
            faces.append(2 * a)
        if getattr(grid, f"pad_{axis}_hi") and mm(hi[a]) >= lines[axis][-1]:
            faces.append(2 * a + 1)
    return faces


def continued_geometry(sim, grid, geometry, materials, metal_base, lines):
    """Use the pad owner for dielectrics, and the solved shape and sheet plane for each conductor."""
    if not (geometry or sim._thin_conductors or sim._msl_ports):
        return geometry, []
    from rfx.model.graded_grid import NonUniformGrid
    from rfx.model.materials import assemble_cells
    from rfx.model.realization_integrals import quantities
    from rfx.sources.msl_port import msl_port_from_entry, validate_msl_port_geometry

    subject = "geometry on the rfx mesh"
    try:
        if sim._msl_ports:
            realized = sim._assemble_realized(grid, nonuniform=isinstance(grid, NonUniformGrid))
            records = realized.assembly_entries
            metals = [plan.index for plan in geometry if plan.is_metal]
            for index, entry in enumerate(sim._msl_ports):
                subject = f"excitations.msl_ports[{index}] conductor planes"
                if len(metals) == 1 and not sim._thin_conductors:
                    subject += f" (check the metal extent in geometry[{metals[0]}].shape)"
                if entry.position[2] == 0 and "z_lo" not in sim._boundary_spec.pec_faces():
                    subject += " (if the lower wall supplies the ground, check boundary.spec.z.lo)"
                validate_msl_port_geometry(
                    grid, msl_port_from_entry(entry), pec_edge_masks=realized.edges,
                    conductors=realized, periodic=realized.periodic,
                    pec_faces=sim._boundary_spec.pec_faces(), name=entry.name)
        else:
            records = []
            assemble_cells(sim, grid, geometry_masks=[], assembly_entries=records,
                           pec_sheets=[], pec_wires=[])
    except (ValueError, NotImplementedError) as exc:
        raise _refuse(subject, str(exc)) from exc
    owners = quantities(grid).get("continued", {})
    conductors = {key: (sheet, solved) for key, _, sheet, _, solved in records}
    plans = (*geometry, *_sheet_plans(sim, materials, metal_base))
    entries = (*sim._geometry, *sim._thin_conductors)
    result, notes = [], []
    for plan, entry in zip(plans, entries, strict=True):
        corners = [list(plan.start_mm), list(plan.stop_mm)]
        faces = owners.get(plan.index, ())
        if plan.is_metal:
            sheet, solved = conductors[id(entry)]
            faces = _conductor_faces(grid, solved, lines)
            if plan.kind == "polyline_wire":
                if faces:
                    raise _refuse("polyline_wire radius", "openEMS cannot continue a wire into a pad")
                result.append(plan)
                continue
            if plan.kind == "cylinder" and any(
                axis != entry.shape.axis and getattr(grid, f"pad_{axis}_{side}")
                for axis in "xyz" for side in ("lo", "hi")
            ):
                notes.append(f"geometry[{plan.index}] is a metal cylinder. "
                             "Both rfx and the script leave its curved side unchanged.")
            if sheet is not None:
                a = sheet.normal_axis
                corners[0][a] = corners[1][a] = lines["xyz"[a]][sheet.plane]
                faces = [face for face in faces if face // 2 != a]
        for face in faces:
            a, side = divmod(face, 2)
            axis = "xyz"[a]
            if plan.kind == "cylinder" and axis != entry.shape.axis:
                name = axis + ("-hi" if side else "-lo")
                notes.append(f"geometry[{plan.index}] cylinder is not continued at {name}. "
                             "AddCylinder cannot copy the side of a cylinder into the absorber.")
                continue
            corners[side][a] = lines[axis][-1 if side else 0]
        result.append(replace(plan, start_mm=tuple(corners[0]), stop_mm=tuple(corners[1])))
    return tuple(result), notes
