"""Declared port terminations and exact contact diagnostics."""
from rfx._internal._grid_metric import field_index
from rfx.geometry.composite import add_numbers, drawn_entries, drawn_entry, is_shape_of, labels_by_id
from dataclasses import dataclass
from numbers import Integral
from types import SimpleNamespace

import numpy as np


@dataclass(frozen=True, eq=False)
class ConductorReference:
    """A registered conductor, independent of its current list position."""
    collection: str
    entry: object


def conductor_entries(sim):
    from rfx.model.materials import assembled_as_pec
    for entry in sim._geometry:
        if assembled_as_pec(sim, entry):
            yield ConductorReference("_geometry", entry), entry
    for entry in sim._thin_conductors:
        yield ConductorReference("_thin_conductors", entry), entry


def resolve_terminates(sim, value, *, port):
    """Resolve explicit names at registration, identity before equality.

    An integer is the number of an ``add()`` call, counted from 0. A shape that
    is solved as its pieces names all of them; fewer than all are refused.
    A reference keeps its body, also after its material stopped being a metal.
    """
    if value is None:
        return ()
    candidates = list(conductor_entries(sim))
    resolved = []
    for item in value if isinstance(value, (list, tuple)) else [value]:
        reference = None
        if isinstance(item, ConductorReference):
            if not any(entry is item.entry for entry in getattr(sim, item.collection)):
                raise ValueError(f"{port}: unknown conductor in terminates={item!r}")
            if not any(ref.entry is item.entry for ref in resolved):
                resolved.append(item)
            continue
        if isinstance(item, Integral) and not isinstance(item, bool):
            drawn = drawn_entries(sim)
            reference = next((ref for ref, entry in candidates
                              if 0 <= item < len(drawn) and drawn_entry(entry) is drawn[item]), None)
        else:
            reference = next((ref for ref, entry in candidates if is_shape_of(entry, item)), None)
            if reference is None:
                for ref, entry in sorted(candidates, key=lambda pair: drawn_entry(pair[1]) is not pair[1]):
                    try:
                        equal = bool(entry.shape == item)
                    except (TypeError, ValueError):
                        equal = False
                    if equal:
                        reference = ref
                        break
        if reference is None:
            raise ValueError(f"{port}: unknown conductor in terminates={item!r}")
        whole = isinstance(item, Integral) or is_shape_of(reference.entry, item)
        for named, entry in candidates:
            if ((entry is reference.entry or whole and drawn_entry(entry) is drawn_entry(reference.entry))
                    and not any(ref.entry is entry for ref in resolved)):
                resolved.append(named)
    held = {id(ref.entry) for ref in resolved}
    for ref in resolved:
        if any(drawn_entry(entry) is drawn_entry(ref.entry) and id(entry) not in held for _, entry in candidates):
            number = next(n for n, entry in zip(add_numbers(sim), sim._geometry) if entry is ref.entry)
            raise ValueError(
                f"{port}: terminates names {labels_by_id(sim)[id(ref.entry)]}, one piece of a Via, and the "
                f"pieces are one conductor. Name the whole Via, by its shape or by {number}, the number of "
                "its add() call.")
    return tuple(resolved)


def registered_ports(sim):
    for collection in ("_ports", "_msl_ports", "_coaxial_ports"):
        for index, port in enumerate(getattr(sim, collection, ())):
            if collection == "_ports" and port.impedance <= 0:
                continue
            yield collection, index, port


def _realization_key(sim, grid):
    """What an MSL default depends on: this grid and this conductor list."""
    pads = tuple(int(getattr(grid, f"pad_{a}_{s}", 0)) for a in "xyz" for s in ("lo", "hi"))
    return (id(grid), tuple(int(n) for n in grid.shape), pads,
            tuple(id(entry) for _, entry in conductor_entries(sim)))


def admit_mode_termination(terminates):
    if terminates is not None and not (isinstance(terminates, (tuple, list)) and not terminates):
        raise ValueError("mode='eigenmode' holds no conductor. Omit terminates or pass terminates=[] "
                         "and extend the strip and substrate to the domain edge.")


def port_termination_references(sim, collection, port, grid):
    """Resolve an MSL default on this realization; retain explicit names."""
    if collection == "_msl_ports" and getattr(port, "mode", None) == "eigenmode":
        admit_mode_termination(port.terminates)
        return ()
    if collection == "_msl_ports" and port.terminates is None:
        realization = _realization_key(sim, grid)
        memo = sim.__dict__.get("_msl_default_memo")
        if memo is None or memo["realization"] != realization:
            memo = sim.__dict__["_msl_default_memo"] = {
                "realization": realization, "ports": {}}
        if id(port) not in memo["ports"]:
            memo["ports"][id(port)] = default_msl_terminates(
                sim, grid, position=port.position, width=port.width,
                height=port.height, direction=port.direction)
        return memo["ports"][id(port)]
    return tuple(ref for ref in port.terminates
                 if any(entry is ref.entry for entry in getattr(sim, ref.collection)))


def held_conductor_entries(sim, grid):
    entries = []
    for collection, _, port in registered_ports(sim):
        for ref in port_termination_references(sim, collection, port, grid):
            if not any(entry is ref.entry for entry in entries):
                entries.append(ref.entry)
    return entries


def lattice_support_end(line, cell_axis):
    """Upper support at each node. A singleton has no forward cell extent."""
    if not cell_axis or line.size == 1:
        return line
    return np.r_[line[1:], line[-1] + line[-1] - line[-2]]


def lattice_intersects_aperture(lattice, nodes, lower, upper):
    """Occupied lattice support intersects the closed aperture, without cell slack."""
    support = list(lattice)
    footprints = [(mask, axes) for mask, axes in lattice if not any(axes)]
    for axis in range(3):
        for mask, cell_axes in list(footprints):
            if cell_axes[axis]:
                continue
            adjacent = np.zeros_like(mask)
            lo, hi = [slice(None)]*3, [slice(None)]*3
            lo[axis], hi[axis] = slice(None, -1), slice(1, None)
            adjacent[tuple(lo)] = mask[tuple(lo)] & mask[tuple(hi)]
            if adjacent.any():
                axes = tuple(True if a == axis else cell_axes[a] for a in range(3))
                support.append((adjacent, axes))
                footprints.append((adjacent, axes))
    for mask, cell_axes in support:
        indices = []
        for axis, values in enumerate(nodes):
            line = np.asarray(values)
            high = lattice_support_end(line, cell_axes[axis])
            scale = np.max(np.abs(line))
            if line.size > 1:
                scale = max(scale, np.min(np.diff(line)))
            eps = 8 * np.finfo(line.dtype).eps * scale
            indices.append(np.flatnonzero((high >= lower[axis]-eps)
                                          & (line <= upper[axis]+eps)))
        if all(len(i) for i in indices) and mask[np.ix_(*indices)].any():
            return True
    return False


def default_msl_terminates(sim, grid, *, position, width, height, direction):
    """Name conductors exactly incident to the realized MSL signal aperture."""
    candidates = list(conductor_entries(sim))
    if not candidates:
        return ()
    from rfx.geometry.rasterize_grid import (
        coords_from_nonuniform_grid, coords_from_uniform_grid)
    from rfx.geometry.smoothing import _declared_conductor_lattice
    from rfx.sources.msl_port import msl_cross_section_span, msl_port_from_entry

    coords = (coords_from_nonuniform_grid(grid) if hasattr(grid, "dx_arr")
              else coords_from_uniform_grid(grid))
    nodes = (coords.x, coords.y, coords.z)
    port = msl_port_from_entry(SimpleNamespace(
        position=position, width=width, height=height, direction=direction,
        impedance=50.0, waveform=None))
    span = msl_cross_section_span(grid, port)
    indices = [0, 0, 0]
    indices[span["prop_idx"]] = span["i_feed"]
    indices[span["width_idx"]] = span["width_nodes"][0]
    indices[span["normal_idx"]] = span["n_hi"]
    lower = [float(nodes[axis][index % len(nodes[axis])])
             for axis, index in enumerate(indices)]
    upper = lower.copy()
    transverse = span["width_idx"]
    upper[transverse] = float(nodes[transverse][span["width_nodes"][-1]])
    apertures = [(lower, upper)]
    if span["width_axis"] in getattr(grid, "periodic_axes", ""):
        apertures = []
        for w in span["width_nodes"]:
            point = lower.copy()
            point[transverse] = float(nodes[transverse][w])
            apertures.append((point, point))
    references = []
    for ref, entry in candidates:
        try:
            lattice = _declared_conductor_lattice(sim, grid, entry.shape, coords)
        except (ValueError, TypeError, IndexError, NotImplementedError):
            continue
        if any(lattice_intersects_aperture(lattice, nodes, lo, hi)
               for lo, hi in apertures):
            references.append(ref)
    return tuple(references)


def port_terminal_points(collection, port, grid, nodes):
    """The two physical terminal points, for diagnostics only.

    Each point takes the node coordinate on every axis with a single node.
    Coordinates on other axes retain their values and types.
    """
    return tuple(tuple(nodes[a][0] if len(nodes[a]) == 1 else value
                       for a, value in enumerate(point))
                 for point in _port_terminal_points(collection, port, grid, nodes))


def _port_terminal_points(collection, port, grid, nodes):
    if collection == "_msl_ports":
        return tuple(port.position), (*port.position[:2], port.position[2] + port.height)
    if hasattr(grid, "dx_arr"):
        from rfx.nonuniform import position_to_index
        def index_of(point):
            return position_to_index(grid, point)
    else:
        index_of = grid.position_to_index
    if collection == "_coaxial_ports":
        from types import SimpleNamespace
        from rfx.sources.coaxial_port import _coaxial_port_geometry
        tip = _coaxial_port_geometry(SimpleNamespace(position_to_index=index_of), port)[4]
        return tuple(port.position), tuple(tip)
    axis = "xyz".index(port.component[-1])
    if port.extent is None:
        index = field_index(grid, port.position, port.component)
        start = tuple(float(nodes[a][index[a]]) for a in range(3))
        end = list(start)
        end[axis] = float(nodes[axis][min(index[axis]+1, len(nodes[axis])-1)])
        if 'xyz'[axis] in getattr(grid, 'periodic_axes', '') and index[axis] == grid.shape[axis]-1:
            end[axis] = float(grid.domain[axis])
    else:
        start = tuple(port.position)
        end = list(start)
        end[axis] += port.extent
    return start, tuple(end)
