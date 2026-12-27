"""Self fields of PEC filaments, indexed by the realized Yee edges and faces."""

from collections import defaultdict
from dataclasses import dataclass
from itertools import product

import jax
import jax.numpy as jnp
import numpy as np

from rfx.core.jax_utils import as_plain

from rfx.model.wire_end import end_factor, radial_factor


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class WireFactors:
    """Electric divisors and magnetic multipliers. Zero denotes an unclaimed H face."""

    electric: tuple
    magnetic: tuple


def wire_widths(grid):
    from rfx.model.graded_admission import host_cells

    return tuple(exact if exact is not None else host_cells(grid, axis)
                 for axis, exact in enumerate((grid.dx_arr_f64, grid.dy_arr_f64, grid.dz_f64)))


def transverse_widths(node, axis, sizes, periodic, shape):
    def width(a, i):
        last = shape[a] - 1
        return float(sizes[a][i % shape[a] if periodic[a] else min(max(i, 0), last - 1)])

    return {a: (width(a, i-1), width(a, i)) for a, i in enumerate(node) if a != axis}


def _step(node, axis, offset, shape, periodic):
    shifted = list(node)
    shifted[axis] += offset
    if periodic[axis]:
        shifted[axis] %= shape[axis]
    elif not 0 <= shifted[axis] < shape[axis]:
        return None
    return tuple(shifted)


def _feeds(sim, grid, metal_edges):
    """The edges of ports and lumped elements, which keep the storage declared for them."""
    from rfx._internal._grid_metric import field_index
    from rfx.model.lumped_stamp import wire_port_realized_cells

    for port in sim._ports:
        if not port.is_port or port.component not in ("ex", "ey", "ez"):
            continue
        axis = "xyz".index(port.component[1])
        cells = (wire_port_realized_cells(grid, port) if port.extent is not None else
                 [field_index(grid, port.position, port.component)])
        cells = tuple(tuple(c) for c in cells if not metal_edges[axis][tuple(c)])
        yield axis, cells, port.radius
    for load in sim._lumped_rlc:
        cell = tuple(field_index(grid, load.position, load.component))
        yield "xyz".index(load.component[1]), (cell,), None


def incident_edges(wires, metal_edges, shape, periodic):
    """The edges of every wire node with the largest radius drawn on each, and the wires drawn there.

    An edge in or on other metal is part of that metal: the wire adds nothing to the field around it.
    """
    incident: dict = defaultdict(dict)
    owners = defaultdict(set)
    for index, wire in enumerate(wires):
        for axis, mask in enumerate(wire.edges):
            for cell in map(tuple, np.argwhere(np.asarray(mask) & ~metal_edges[axis])):
                for node in (cell, _step(cell, axis, 1, shape, periodic)):
                    edge = axis, cell
                    incident[node][edge] = max(incident[node].get(edge, 0), wire.radius)
                    owners[node].add(index)
    return incident, owners


def live_feed(axis, cells, incident):
    """The cells of a port whose edge no wire lies on."""
    return [cell for cell in cells if (axis, cell) not in incident.get(cell, {})]


def _network(wires, ports, metal_edges, shape, periodic):
    """The incident edges of every wire node, the nodes of the ports and the edges that keep their storage."""
    incident, owners = incident_edges(wires, metal_edges, shape, periodic)
    groups = list(range(len(wires)))

    def group(index):
        while groups[index] != index:
            index = groups[index]
        return index

    def join(indices):
        first, *rest = map(group, indices) if indices else (None,)
        for index in rest:
            groups[group(index)] = group(first)

    port_nodes, protected = set(), set()
    for axis, cells, radius in ports:
        nodes: set = set()
        for cell in live_feed(axis, cells, incident):
            nodes.update((cell, _step(cell, axis, 1, shape, periodic)))
            protected.add((axis, cell))
            if radius is not None:
                for t in range(3):
                    if t != axis:
                        for side in (-1, 1):
                            protected.add((axis, _step(cell, t, side, shape, periodic)))
        port_nodes.update(nodes)
        join(sorted(set().union(*(owners.get(node, ()) for node in nodes))))
    for touching in owners.values():
        join(sorted(touching))
    if len(wires) > 1:
        for node, here in owners.items():
            if not any(wires[i].radius for i in here):
                continue
            for delta in product((-1, 0, 1), repeat=3):
                near = tuple((i+d) % n if wrap else i+d for i, d, n, wrap in
                             zip(node, delta, shape, periodic))
                if len({group(index) for index in here | owners.get(near, set())}) > 1:
                    raise ValueError("PEC PolylineWire radius requires two cells between disjoint wires")
    return incident, port_nodes, protected


def _metal(grid, cells, sheets, periodic):
    """The nodes and the edges of the electric walls, the solids and the sheets."""
    from rfx.boundaries.pec import realized_pec_edge_masks, resolve_wall_faces, wall_edge_masks

    walls, _ = resolve_wall_faces(grid, periodic)
    edges = [np.array(edge) for edge in wall_edge_masks(grid.shape, walls)]
    if cells is not None or sheets:
        with jax.ensure_compile_time_eval():
            drawn = realized_pec_edge_masks(cells, sheets=sheets, periodic=periodic)
        if any(isinstance(part, jax.core.Tracer) for part in drawn):
            raise NotImplementedError("PEC PolylineWire radius needs static sheet and volume contacts")
        edges = [edge | np.asarray(part) for edge, part in zip(edges, drawn)]
    nodes = np.zeros(grid.shape, bool)
    for axis, edge in enumerate(edges):
        upper = np.roll(edge, 1, axis=axis)
        if not periodic[axis]:
            plane: list = [slice(None)] * 3
            plane[axis] = 0
            upper[tuple(plane)] = False
        nodes |= edge | upper
    return nodes, edges


def _arrays(values, shape, neutral, dtype):
    result: list = []
    for component in range(3):
        entries = [(cell, value) for (axis, cell), value in values.items() if axis == component]
        if not entries:
            result.append(None)
            continue
        cells, data = zip(*entries)
        array = np.full(shape, neutral, dtype=dtype)
        array[tuple(np.asarray(cells).T)] = data
        result.append(jnp.asarray(array))
    return tuple(result)


def _bounded_faces(electric, contours, shape, periodic):
    """Give every H face at least the divisor of each E edge around it.

    Split the energy among the corners of the cells. A corner holds three half
    edges with divisors p >= q >= r and the faces across them, so its curl is
    the vector product with v = (1/dx, 1/dy, 1/dz), scaled by the roots of the
    divisors and of the inverse multipliers. With the multipliers (q, p, p) its
    norm is convex in the root of r/q, at most |v| at one and lower at zero. The
    sum over the corners then bounds the whole step by the ordinary time step,
    at a free end, a junction, a feed or metal alike.
    """
    faces = dict(contours)
    for (axis, cell), factor in electric.items():
        for a in range(3):
            for offset in (-1, 0) if a != axis else ():
                face = 3 - axis - a, _step(cell, a, offset, shape, periodic)
                if face[1] is not None:
                    faces[face] = max(faces.get(face, 1.), factor)
    return faces


def build_wire_factors(sim, grid, sizes, wires, cells, sheets, dtype):
    """The self field of each wire edge and node, also beside a wall or another conductor.

    Where wires of different radii or directions meet, a node stores the charge
    of its half edges, so their divisors combine as capacitances in parallel.
    """
    if sim._solver != "yee" or sim._stencil_order != 2 or sim._mode != "3d":
        raise NotImplementedError("PEC PolylineWire radius requires 3-D Yee without ADI or fourth-order stencil")
    if sim._refinement is not None:
        raise NotImplementedError("PEC PolylineWire radius does not support subgridding")
    if any(isinstance(d, jax.core.Tracer) for d in sizes):
        sizes = wire_widths(grid)
    shape = grid.shape
    periodic = tuple(a in grid.periodic_axes for a in "xyz")
    metal, metal_edges = _metal(grid, cells, sheets, periodic)
    incident, port_nodes, protected = _network(
        wires, _feeds(sim, grid, metal_edges), metal_edges, shape, periodic)
    electric: dict = {}
    magnetic: dict = {}
    ends: set = set()

    def step(node, axis, offset):
        return _step(node, axis, offset, shape, periodic)

    for node, edges in incident.items():
        shares = defaultdict(list)
        for (axis, start), radius in edges.items():
            if not radius:
                continue
            widths = transverse_widths(node, axis, sizes, periodic, shape)
            if any(max(w) > 2 * min(w) for w in widths.values()):
                raise ValueError("PEC PolylineWire radius: neighbouring transverse cells differ by more than 2 to 1")
            means = {a: sum(w)/2 for a, w in widths.items()}
            u, v = means.values()
            half = float(sizes[axis][start[axis]])
            outward = -1 if start == node else 1
            beyond = step(node, axis, outward)
            if len(edges) == 1 and not metal[node] and node not in port_nodes and beyond is not None:
                tip = node if outward > 0 else beyond
                outside = float(sizes[axis][tip[axis]])
                if min(half, outside) < .5 * max(map(max, widths.values())):
                    raise ValueError("PEC PolylineWire radius: axial cell at a free end is shorter than half the longest transverse cell")
                ends.add(node)
                end = end_factor(radius, u, v, (half + outside)/2)
                shares[axis, tip].append((half, end))
            for a, pair in widths.items():
                normal = 3 - axis - a
                for offset, length in zip((-1, 0), pair):
                    cell = step(node, a, offset)
                    if cell is None:
                        continue
                    factor = radial_factor(radius, u, v, length, means[normal])
                    if start == node:
                        magnetic[normal, cell] = max(magnetic.get((normal, cell), 0.), factor)
                    shares[a, cell].append((half, end if node in ends else factor))
        for (axis, cell), parts in shares.items():
            if (axis, cell) in edges or metal_edges[axis][cell]:
                continue
            if (axis, cell) in protected:
                electric[axis, cell] = 1.
                continue
            offset = 0 if cell == node else -1
            far = step(node, axis, 1 if offset == 0 else -1)
            if far is None:
                continue
            if incident.get(far):
                raise ValueError("PEC PolylineWire radius requires two cells between wire runs that face each other")
            factor = parts[0][1]
            if any(other != factor for _, other in parts):
                factor = sum(w for w, _ in parts) / sum(w / f for w, f in parts)
            electric[axis, cell] = factor

    faces = _bounded_faces(electric, magnetic, shape, periodic)
    return WireFactors(_arrays(electric, shape, 1., dtype), _arrays(faces, shape, 0., dtype))


def wire_storage(value, divisor):
    """Use the same rounded reciprocal for scalar, array and batched edge storage."""
    return as_plain(value * as_plain(jnp.reciprocal(divisor)))


def scale_electric(values, factors, *, inverse=False):
    if factors is None or values is None:
        return values
    return tuple(value if f is None else value * f if inverse else wire_storage(value, f)
                 for value, f in zip(values, factors.electric))


def magnetic_increments(mu, pin, factors):
    """Merge a pin's existing increment with the wire at the face permeability."""
    if factors is None:
        return pin
    out = []
    for volume, delta, factor in zip(mu, pin, factors.magnetic):
        if factor is None:
            out.append(delta)
            continue
        wire = volume * (factor - 1)
        if delta is not None:
            wire = jnp.where(delta != 0, jnp.maximum(delta, wire), wire)
        out.append(jnp.where(factor != 0, wire, 0 if delta is None else delta))
    return tuple(out)


def check_couplings(factors, nodes, periodic):
    from rfx.sources.wire_radius import _coupled_edge

    for axis, factor in enumerate(factors.electric):
        if factor is None:
            continue
        if any(isinstance(v, jax.core.Tracer) for v in jax.tree.leaves((nodes, factor))):
            raise NotImplementedError("PEC PolylineWire radius needs static full_tensor coupling at the wire")
        for cell in np.argwhere(np.asarray(factor) != 1):
            if _coupled_edge(nodes, axis, tuple(cell), periodic):
                raise NotImplementedError("PEC PolylineWire radius cannot scale a coupled full_tensor edge")
