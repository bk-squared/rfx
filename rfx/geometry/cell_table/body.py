"""Body-only signed distances, edge lengths, and marching-square face areas."""

from typing import Any

import numpy as np

from rfx._internal._periodic import drawn_tol, joined_rods, periodic_sdf, seamless
from rfx.boundaries.pec import resolve_wall_faces
from rfx.core.jax_utils import is_tracer
from rfx.errors import RfxUnsupported
from rfx.geometry.cell_table.nodes import _axis_node_positions
from rfx.geometry.cell_table.table import CellGeometryTable
from rfx.geometry.csg import Cylinder


def edge_fraction(a, b):
    """Free length from the linear zero between two node distances."""
    crossing = ((a < 0) & (b > 0)) | ((b < 0) & (a > 0))
    root = np.divide(np.maximum(a, b), np.abs(b - a),
                     out=np.zeros_like(a), where=crossing)
    return np.where((a >= 0) & (b >= 0), 1., root)


def face_fraction(corners, widths):
    """Marching squares, with the bilinear centre deciding saddle connectivity."""
    distances = np.stack(corners, axis=-1)
    code = np.sum((distances >= 0) * (1 << np.arange(4)), axis=-1)
    area = np.zeros(code.shape, dtype=np.float64)
    area[code == 15] = 1.
    u, v = widths
    vertices = np.array(((0., 0.), (u, 0.), (u, v), (0., v)))

    def polygon(points):
        points = np.stack(points, axis=-2)
        following = np.roll(points, -1, axis=-2)
        return np.abs(np.sum(points[..., 0] * following[..., 1]
                             - points[..., 1] * following[..., 0], axis=-1)) / (2 * u * v)

    for case in range(1, 15):
        selected = code == case
        d = distances[selected]
        if not d.size:
            continue
        roots = {}
        for i in range(4):
            j = (i + 1) % 4
            if bool(case & (1 << i)) != bool(case & (1 << j)):
                t = d[:, i] / (d[:, i] - d[:, j])
                roots[i] = vertices[i] + t[:, None] * (vertices[j] - vertices[i])
        points = []
        for i in range(4):
            if case & (1 << i):
                points.append(np.broadcast_to(vertices[i], (len(d), 2)))
            if i in roots:
                points.append(roots[i])
        fraction = polygon(points)
        if case in (5, 10):
            separate = sum(polygon((roots[(i - 1) % 4],
                                   np.broadcast_to(vertices[i], (len(d), 2)), roots[i]))
                           for i in range(4) if case & (1 << i))
            fraction = np.where(np.mean(d, axis=-1) > 0, fraction, separate)
        area[selected] = fraction
    return np.clip(area, 0., 1.)


def _refuse_off_lattice_box(box, lattice, widths, domain, what):
    """A Box with no node inside gives the cut cells nothing; only its staircase faces exist.

    A face on or beyond a domain face is that wall's, placed by the boundary itself.
    """
    for axis, ((line, period, uniform), width) in enumerate(zip(lattice, widths)):
        if line is None:
            continue
        for value in (box.corner_lo[axis], box.corner_hi[axis]):
            value = value % period if period else value
            if not (period or 1e-6 * width < value < float(domain[axis]) - 1e-6 * width) \
                    or not line[0] < value < line[-1]:
                continue
            index = np.searchsorted(line, value) - 1
            local_width = width if uniform else line[index + 1] - line[index]
            offset = np.min(np.abs(line - value)) / local_width
            if offset > 1e-6:
                raise RfxUnsupported(
                    f'conformal PEC places PEC volumes that hold a grid node; {what} has a {"xyz"[axis]} '
                    f'face {offset:.3g} cell off the node lattice and would stay at its staircase position; '
                    'move it onto node planes, refine the mesh, or use conformal_pec=False '
                    '(https://github.com/bk-squared/rfx/issues/1373)')


def _continue_wall_cylinder(grid, shape, axis_nodes, lines, axis_cells, domain, walls):
    """Continue concrete, positive-radius, positive-height Cylinder bodies.

    Along non-periodic axes outside the collapsed 2-D axis, eligible faces
    are unpadded (pad == 0) PEC and PMC electric and magnetic mirror planes.
    A flush or partly protruding cap qualifies when
    cap_lo <= face_lo + tol or cap_hi >= face_hi - tol, tol the band of a
    drawn end (drawn_tol), on its respective face. Continue it to at least
    radius + 2.0 * cell beyond the outer halo so h_ax < -radius <= r across
    the cell-table lattice. Caps recessed by more than tol stay in place.

    The low face uses nodes[0]. The high face uses the minimum of the
    realized node and the declared domain, so a cap at domain[ax] stays
    flush when a non-conformal wall rounds up.

    The caller retains the declared shapes in pec_shapes and keeps owner
    indices tied to those shapes for capture and realization reporting.
    """
    if not isinstance(shape, Cylinder):
        return shape
    name = shape.axis
    ax = {'x': 0, 'y': 1, 'z': 2}[name]
    if name in getattr(grid, 'periodic_axes', '') or (ax == 2 and getattr(grid, 'is_2d', False)):
        return shape
    if any(is_tracer(value) for value in (shape.center[ax], shape.radius, shape.height)):
        return shape
    centre_a = float(shape.center[ax])
    radius = float(shape.radius)
    half = float(shape.height) / 2.0
    if half <= 0.0 or radius <= 0.0:
        return shape
    cap_lo, cap_hi = centre_a - half, centre_a + half
    nodes = axis_nodes[ax]
    line = lines[ax]
    cells = np.asarray(axis_cells[ax], dtype=np.float64)
    cell_lo = float(cells[0])
    cell_hi = float(cells[-1 if len(cells) == 1 else -2])
    new_lo, new_hi = cap_lo, cap_hi
    dom_hi = float(domain[ax]) if domain is not None else float(nodes[-1])
    tol = drawn_tol(dom_hi)
    if int(getattr(grid, f'pad_{name}_lo', 0)) == 0 and f'{name}_lo' in walls:
        face_lo = float(nodes[0])
        if cap_lo <= face_lo + tol:
            new_lo = min(new_lo, float(line[0]) - radius - 2.0 * cell_lo)
    if int(getattr(grid, f'pad_{name}_hi', 0)) == 0 and f'{name}_hi' in walls:
        face_hi = min(float(nodes[-1]), dom_hi)
        if cap_hi >= face_hi - tol:
            new_hi = max(new_hi, float(line[-1]) + radius + 2.0 * cell_hi)
    if new_lo == cap_lo and new_hi == cap_hi:
        return shape
    cx, cy, cz = shape.center
    mid = 0.5 * (new_lo + new_hi)
    center = (mid, cy, cz) if ax == 0 else (cx, mid, cz) if ax == 1 else (cx, cy, mid)
    return Cylinder(center, shape.radius, new_hi - new_lo, shape.axis)


def _continue_wall_box(grid, shape, faces, walls):
    """A volume Box drawn to a declared high face ends on the PEC or PMC wall solved for it."""
    from rfx.geometry.coverage import end_at_the_wall
    from rfx.geometry.csg import Box

    lo, hi = shape.corner_lo, list(shape.corner_hi)
    if faces is None or any(is_tracer(v) for v in (*lo, *hi)) or min(h - b for b, h in zip(lo, hi)) <= 0:
        return shape
    for axis, name in enumerate('xyz'):
        if faces[axis] is not None and f'{name}_hi' in walls and not getattr(grid, f'pad_{name}_hi', 0):
            declared, wall = faces[axis]
            hi[axis] = float(end_at_the_wall(lo[axis], hi[axis], faces[axis], abs(wall - declared)))
    return shape if hi == list(shape.corner_hi) else Box(lo, tuple(hi))


def build_cell_table(grid, pec_shapes, *, include_trailing_node=False):
    """Form raw body fractions with both halos and the reader's node-holding band.

    ``include_trailing_node`` preserves the floor reader's existing refusal
    lattice; SC and unclamped readers judge without that final node.
    """
    for axis in range(3):
        if getattr(grid, 'is_traced', lambda axis: False)(axis):
            raise RfxUnsupported(f'cell geometry table requires concrete cells on axis {"xyz"[axis]}')
    axis_cells = [grid.cells(axis) for axis in range(3)]
    for axis, cells in enumerate(axis_cells):
        if is_tracer(cells):
            raise RfxUnsupported(f'cell geometry table requires concrete cells on axis {"xyz"[axis]}')
    if not pec_shapes:
        shape = tuple(n + 2 for n in grid.shape)
        return CellGeometryTable(tuple(np.ones(shape, dtype=np.float64) for _ in range(3)),
                                 tuple(np.ones(shape, dtype=np.float64) for _ in range(3)))
    if hasattr(grid, 'domain') and grid.domain is None:
        domain = tuple(float(np.sum(axis_cells[axis])) if name in grid.periodic_axes else
                       grid.node_of(axis, grid.shape[axis] - getattr(grid, f'pad_{name}_hi') - 1)
                       for axis, name in enumerate('xyz'))
        grid = grid._replace(domain=domain)
    from rfx.geometry.rasterize_grid import drawn_high_faces, volume_domain_faces
    from rfx.geometry.smoothing import _get_sdf_fn

    drawn_faces, wall_faces = drawn_high_faces(grid), volume_domain_faces(grid)
    periodic_axes = getattr(grid, 'periodic_axes', '')
    pec_walls, pmc_walls = resolve_wall_faces(grid, tuple(a in periodic_axes for a in 'xyz'))
    walls = pec_walls | pmc_walls
    axis_nodes = []
    lines, widths, max_widths, sample_lines = [], [], [], []
    lattice: list[tuple[Any, float | None, bool]] = []
    for axis, cells in enumerate(axis_cells):
        cells = np.asarray(cells, dtype=np.float64)
        uniform = bool(np.all(cells == cells[0]))
        width = float(np.min(cells))
        periodic = 'xyz'[axis] in getattr(grid, 'periodic_axes', '')
        end_width = float(cells[-1 if periodic or len(cells) == 1 else -2])
        nodes = _axis_node_positions(cells, getattr(grid, f'pad_{"xyz"[axis]}_lo'))
        axis_nodes.append(nodes)
        line = np.concatenate(([nodes[0] - float(cells[0])], nodes, [nodes[-1] + end_width]))
        line = np.concatenate((line, [nodes[-1] + 2 * end_width]))
        admission_line = line if include_trailing_node else line[:-1]
        lattice.append((admission_line, None, uniform))
        sample_lines.append(line)
        if axis == 2 and getattr(grid, 'is_2d', False):
            line = np.full_like(line, nodes[0])
            sample_lines[-1] = line
            lattice[-1] = (None, None, uniform)
        elif periodic:
            if not uniform:
                line[0] = nodes[0] - end_width
                line[-1] = nodes[-1] + end_width + float(cells[0])
            lattice[-1] = (admission_line, float(grid.domain[axis]), uniform)
            line = np.mod(line, float(grid.domain[axis]))
            if not uniform:
                line[0] = line[-3]
                line[-2:] = line[1:3]
        lines.append(line)
        widths.append(width)
        max_widths.append(float(np.max(cells)))
    coords = np.meshgrid(*lines, indexing='ij', sparse=True)
    sdf = np.full(tuple(len(line) for line in lines), np.inf, dtype=np.float64)
    from rfx.geometry.csg import Box, PolylineWire
    from rfx.geometry.smoothing import _ContinuedSheetShape
    owner, nearest = np.zeros(sdf.shape, dtype=int), sdf
    tol = 1e-6 * min(widths)
    carried = []

    def continued(shape):
        if type(shape) is Box:
            return _continue_wall_box(grid, shape, wall_faces, walls)
        return _continue_wall_cylinder(
            grid, shape, axis_nodes, lines, axis_cells, drawn_faces, walls,
        )

    for index, (drawn, (shape, joined)) in enumerate(zip(pec_shapes, joined_rods(grid, pec_shapes), strict=True)):
        shape = continued(shape)
        fn = _get_sdf_fn(shape)
        if fn is None and isinstance(shape, PolylineWire) and float(shape.radius) < 0.5 * min(widths):
            continue
        sheet = shape.declared if isinstance(shape, _ContinuedSheetShape) else shape
        if isinstance(sheet, Box) and min(h - lo for lo, h in zip(sheet.corner_lo, sheet.corner_hi)) <= 0:
            _refuse_off_lattice_box(sheet, lattice, widths, drawn_faces, 'this zero-thickness sheet')
            continue
        if fn is None:
            raise NotImplementedError(
                f'conformal PEC requires a node signed distance for {type(shape).__name__}')
        shape_sdf = periodic_sdf(grid, shape, coords, fn, xp=np)
        held = shape_sdf if include_trailing_node else np.broadcast_to(shape_sdf, sdf.shape)[:-1, :-1, :-1]
        if not np.any(held < -1e-9 * min(widths)) and np.min(held) < max(max_widths):
            if isinstance(sheet, Box):
                _refuse_off_lattice_box(sheet, lattice, widths, drawn_faces, 'this PEC Box')
            else:
                raise NotImplementedError(
                    f'conformal PEC: the {type(shape).__name__} holds no grid node, so the cut-cell '
                    'operands would drop it; refine the mesh or use the staircase')
        carried.append((shape, fn))
        own = periodic_sdf(grid, continued(seamless(grid, [drawn])[0]), coords, _get_sdf_fn(drawn), xp=np) if joined else shape_sdf
        owner = np.where(own < nearest, index, owner)
        nearest, sdf = np.minimum(nearest, own), np.minimum(sdf, shape_sdf)
    base = sdf[:-1, :-1, :-1]

    def union_at(half_axes):
        sample = []
        for a, line in enumerate(sample_lines):
            values = (line[:-1] + line[1:]) / 2 if a in half_axes else line[:-1]
            if lattice[a][1] is not None:
                values = np.mod(values, lattice[a][1])
            sample.append(values)
        points = np.meshgrid(*sample, indexing='ij', sparse=True)
        distance = np.full(base.shape, np.inf)
        for shape, fn in carried:
            distance = np.minimum(distance, periodic_sdf(grid, shape, points, fn, xp=np))
        return distance

    lengths, areas = [], []
    for axis in range(3):
        end = [slice(None, -1)] * 3
        end[axis] = slice(1, None)
        other = sdf[tuple(end)]
        on_edge = (base <= tol) & (other <= tol) & ((np.abs(base) <= tol) | (np.abs(other) <= tol))
        lengths.append(np.where(on_edge, union_at((axis,)) > tol, edge_fraction(base, other)))
        u, v = [a for a in range(3) if a != axis]
        corners = [base]
        for moved in ((u,), (u, v), (v,)):
            corner = [slice(None, -1)] * 3
            for a in moved:
                corner[a] = slice(1, None)
            corners.append(sdf[tuple(corner)])
        distances = np.stack(corners)
        on_face = np.all(distances <= tol, axis=0) & np.any(np.abs(distances) <= tol, axis=0)
        areas.append(np.where(on_face, union_at((u, v)) > tol,
                              face_fraction(corners, (widths[u], widths[v]))))
    from rfx.geometry.cell_table.box_overlap import exact_box_overlap

    if any(isinstance(shape, Box) for shape, _ in carried):
        exact_lengths, exact_areas, edge_mask, face_mask = exact_box_overlap(
            grid, carried, lines, sample_lines, tol)
        lengths = [np.where(mask, exact, old) for mask, exact, old in zip(edge_mask, exact_lengths, lengths)]
        areas = [np.where(mask, exact, old) for mask, exact, old in zip(face_mask, exact_areas, areas)]
    return CellGeometryTable(tuple(lengths), tuple(areas), owner[:-1, :-1, :-1])
