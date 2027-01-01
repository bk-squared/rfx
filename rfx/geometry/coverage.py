"""Cell and tangential edge coverage on physical Yee coordinates."""

from itertools import product
from typing import NamedTuple

import jax.numpy as jnp
import numpy as np

from rfx._internal._grid_metric import half_open_volume_mask, node_tie_tol
from rfx.core.jax_utils import is_tracer
from rfx.geometry.csg import Box, Cylinder


def box_axis_volume(centres, lo: float, hi: float, cell_widths, domain_face=None):
    """§1.1 half-open CELL CENTRE window with the on-lattice band.

    ``cell_widths[i]`` is the primal width of the cell at ``centres[i]``,
    supplied by the same grid spine that produced the centres. On a graded
    axis this is not the distance between neighbouring centres.
    """
    if is_tracer(centres):
        c = jnp.asarray(centres)
    else:
        c = np.asarray(centres, dtype=np.float64)
    if domain_face is not None:
        hi = end_at_the_wall(lo, hi, domain_face, cell_widths, c.dtype)
    return half_open_volume_mask(c, lo, hi, cell_widths)


def cell_sampler(shape):
    """The sampler that also reads cell widths, or None where a subclass draws its own ``mask_on_coords``."""
    kind = type(shape)
    owner = next((k for k in kind.__mro__ if "_mask_on_cells" in vars(k)), None)
    if owner is None or getattr(kind, "mask_on_coords", None) is not getattr(owner, "mask_on_coords", None):
        return None
    return shape._mask_on_cells


def end_at_the_wall(lo, hi, face, widths, dtype=np.float64):
    """The solved wall for a drawn end on the declared high face, else the drawn end."""
    declared, wall = face
    xp = jnp if any(is_tracer(v) for v in (lo, hi, widths, declared, wall)) else np
    return xp.where((declared > 0) & (wall > declared) & (hi > lo) &
                    (abs(hi - declared) <= node_tie_tol(declared, widths, dtype)), wall, hi)


def lines_to_the_wall(lines, cell_widths, faces):
    """Cell centres on which a body drawn to a declared face reaches its wall.

    Only the centre of the last solved cell moves: its cell ends on the wall.
    A sample at another place of that cell keeps its place.
    """
    def moved(line, widths, face):
        if face is None:
            return line
        declared, wall = face
        xp = jnp if any(is_tracer(v) for v in (line, widths, declared, wall)) else np
        inside = declared - 2 * node_tie_tol(declared, widths)
        last = abs(line + .5 * widths - wall) <= node_tie_tol(wall, widths, line.dtype)
        return xp.where((declared > 0) & (declared < wall) & (line > inside) & last, inside, line)

    return [moved(*row) for row in zip(lines, cell_widths, faces, strict=True)]


def nodes_to_the_wall(nodes, faces):
    """Node lines on which a sheet drawn to a declared face reaches its wall.

    The node on the wall moves just inside the declared face. A node on that
    face keeps its place before it, so no edge gets the length zero.
    """
    def moved(line, face):
        if face is None:
            return line
        declared, wall = face
        xp = jnp if any(is_tracer(v) for v in (line, declared, wall)) else np
        before = xp.concatenate((line[:1], line[:-1]))
        cell = line - before
        tol = node_tie_tol(declared, abs(wall - declared))
        on_wall = (cell > 0) & (abs(line - wall) <= node_tie_tol(wall, cell, line.dtype))
        on_face = (line > declared - 4 * tol) & (line <= declared + tol)
        placed = xp.where(on_wall, declared - 2 * tol, xp.where(on_face, declared - 4 * tol, line))
        return xp.where((declared > 0) & (declared < wall), placed, line)

    return [moved(*row) for row in zip(nodes, faces, strict=True)]


def cell_volume_coverage(shape, grid, *, centres, cell_sizes, domain_faces=None):
    """CELL occupancy of a PEC VOLUME (§1.1): centre-sampled.

    Box: the shared half-open window and on-lattice band per axis, using
    the primal ``cell_sizes`` at each centre. The Box's own node sampler
    carries a thin-sheet branch that must never decide a PEC volume.
    Other volumes receive the same primal widths, including periodic
    images. Custom coordinate-only samplers receive cell centres.
    """
    from rfx.geometry.rasterize_grid import GridCoords, volume_domain_faces

    if domain_faces is None:
        domain_faces = volume_domain_faces(grid)
    faces = domain_faces if domain_faces is not None else (None,) * 3
    lines = lines_to_the_wall(centres[:3], cell_sizes, faces)
    sampler = cell_sampler(shape)
    if sampler is not None:
        from rfx._internal._periodic import periodic_mask
        return jnp.asarray(periodic_mask(
            grid, shape, lines, sample=lambda *at: sampler(at, cell_sizes)))
    if getattr(grid, 'periodic_axes', ''):
        from rfx._internal._periodic import periodic_mask
        if getattr(shape, 'corner_lo', None) is None or getattr(shape, 'corner_hi', None) is None:
            return periodic_mask(grid, shape, lines)
        def sample(x, y, z):
            return cell_volume_coverage(
                shape, None, centres=GridCoords(x, y, z, (len(x), len(y), len(z))),
                cell_sizes=cell_sizes, domain_faces=domain_faces)
        box_lo, box_hi = shape.corner_lo, shape.corner_hi
        return jnp.asarray(periodic_mask(
            grid, shape, centres[:3], sample=sample,
            axis_samplers=tuple(
                (lambda line, t=t: box_axis_volume(
                    line, float(box_lo[t]), float(box_hi[t]), cell_sizes[t], faces[t]))
                for t in range(3))))
    lo = getattr(shape, "corner_lo", None)
    hi = getattr(shape, "corner_hi", None)
    if lo is not None and hi is not None:
        mx = box_axis_volume(centres.x, float(lo[0]), float(hi[0]), cell_sizes[0], faces[0])
        my = box_axis_volume(centres.y, float(lo[1]), float(hi[1]), cell_sizes[1], faces[1])
        mz = box_axis_volume(centres.z, float(lo[2]), float(hi[2]), cell_sizes[2], faces[2])
        return jnp.asarray(mx[:, None, None] & my[None, :, None] & mz[None, None, :])
    return jnp.asarray(shape.mask_on_coords(*lines))


class SheetCoverage(NamedTuple):
    """Tangential edges, their endpoint nodes, and enclosed primal faces."""

    edge_u: object
    edge_v: object
    footprint: object
    faces4: object


def box_axis_sheet_edges(nodes, lo, hi):
    """Cover an edge when both endpoints lie in the closed drawn span."""
    xp = jnp if any(is_tracer(v) for v in (nodes, lo, hi)) else np
    nodes = xp.asarray(nodes) if is_tracer(nodes) else np.asarray(nodes, dtype=np.float64)
    left, right = nodes[:-1], nodes[1:]
    width = right - left
    return ((left >= lo - node_tie_tol(lo, width, nodes.dtype)) &
            (right <= hi + node_tie_tol(hi, width, nodes.dtype)))


def spans_period(lo, hi, period):
    """Whether a drawn span closes on itself, so that its two ends open no edge."""
    from rfx._internal._periodic import drawn_tol
    lo, hi = (v if is_tracer(v) else float(v) for v in (lo, hi))
    return hi - lo >= period - drawn_tol(period)


def edge_endpoints(edges, xp=np):
    """Return the union of the endpoints of adjacent axis segments."""
    return xp.pad(edges, (0, 1)) | xp.pad(edges, (1, 0))


def box_axis_sheet_nodes(nodes, lo, hi):
    """Retain closed-span nodes, including rows that own no whole edge."""
    xp = jnp if any(is_tracer(v) for v in (nodes, lo, hi)) else np
    nodes = xp.asarray(nodes) if xp is jnp else np.asarray(nodes, dtype=np.float64)
    widths = xp.diff(nodes)
    width = xp.min(widths) if len(nodes) > 1 else 1.0
    return ((nodes >= lo - node_tie_tol(lo, width, nodes.dtype)) &
            (nodes <= hi + node_tie_tol(hi, width, nodes.dtype)))


def periodic_sheet_edge_closure(edges, nodes, axis, *, xp=np):
    """Close a periodic carrier when the entire cross-section row is covered."""
    complete = xp.all(edges, axis=axis, keepdims=True)
    complete = complete & xp.all(nodes, axis=axis, keepdims=True)
    return xp.concatenate((edges, complete), axis=axis)


def enclosed_faces(edge_u, edge_v):
    """Select faces with all four boundary edges covered."""
    return edge_u[:, :-1] & edge_u[:, 1:] & edge_v[:-1, :] & edge_v[1:, :]


def sheet_edge_coverage(shape, grid, *, normal_axis, plane, coords, cell_sizes, domain_faces=None):
    """Sample a sheet on the two tangential Yee edge carriers.

    Tangential periodic coordinates include the period endpoint. Consumers
    fold the endpoint nodes and the edge origins after enumerating edges.
    """
    from rfx._internal._periodic import _fill_image_range
    from rfx.geometry.mesh_import import MeshShape

    from rfx.geometry.rasterize_grid import volume_domain_faces

    u, v = tangents = tuple(t for t in range(3) if t != normal_axis)
    faces = domain_faces if domain_faces is not None else volume_domain_faces(grid)
    if faces is not None:
        faces = tuple(None if t == normal_axis else face for t, face in enumerate(faces))
        if isinstance(shape, Box):
            ends = list(shape.corner_hi)
            for t in tangents:
                if faces[t] is not None and len(coords[t]) > 1:
                    ends[t] = end_at_the_wall(shape.corner_lo[t], ends[t], faces[t], abs(faces[t][1] - faces[t][0]))
            shape = Box(shape.corner_lo, (ends[0], ends[1], ends[2]))
        else:
            coords = nodes_to_the_wall(coords, faces)
    periodic = getattr(grid, "periodic_axes", "")
    images = tuple(_fill_image_range(grid, shape, t, closed_footprint=True)
                   if "xyz"[t] in periodic else (0,) for t in tangents)

    def shifted(t, k):
        return coords[t] + k * float(grid.domain[t]) if k else coords[t]

    if isinstance(shape, Box):
        edges, node_masks = [], []
        xp = jnp if any(is_tracer(v) for v in (*coords, *shape.corner_lo, *shape.corner_hi)) else np
        for t, offsets in zip(tangents, images):
            covered = box_axis_sheet_edges(coords[t], shape.corner_lo[t], shape.corner_hi[t])
            for k in offsets:
                if k:
                    covered = covered | box_axis_sheet_edges(
                        shifted(t, k), shape.corner_lo[t], shape.corner_hi[t])
            edges.append(covered)
            selected = xp.zeros(len(coords[t]), dtype=bool)
            for k in offsets:
                selected = selected | box_axis_sheet_nodes(
                    shifted(t, k), shape.corner_lo[t], shape.corner_hi[t])
            if "xyz"[t] in periodic:
                around = spans_period(shape.corner_lo[t], shape.corner_hi[t], float(grid.domain[t]))
                covered, selected = covered | around, selected | around
                edges[-1] = covered
            node_masks.append(selected)
        eu, ev = edges
        nu, nv = node_masks
        edge_u, edge_v = eu[:, None] & nv[None, :], nu[:, None] & ev[None, :]
    else:
        traced = any(is_tracer(line) for line in coords)
        xp = jnp if traced else np

        def disc(line, cross, along, across):
            left, right = line[:-1, None], line[1:, None]
            width = right - left
            chord2 = shape.radius**2 - (cross[None, :] - shape.center[across])**2
            radius = xp.sqrt(xp.maximum(chord2, 0))
            lo, hi = shape.center[along] - radius, shape.center[along] + radius
            clipped = xp.minimum(right, hi) - xp.maximum(left, lo)
            return (chord2 >= 0) & (clipped >= width -
                                    node_tie_tol(shape.center[along], width, line.dtype))

        def sample(line, cross, along, across):
            points = list(coords)
            points[normal_axis] = xp.asarray(plane).reshape(1)
            points[across] = cross
            sampler = getattr(shape, "mask_on_sheet_coords", shape.mask_on_coords)
            masks = []
            for positions in (line[:-1], line[1:], 0.5 * (line[:-1] + line[1:])):
                points[along] = positions
                masks.append(xp.squeeze(xp.asarray(sampler(*points)), axis=normal_axis))
            return masks[0] & masks[1] & masks[2]

        edge_u = xp.zeros((len(coords[u]) - 1, len(coords[v])), dtype=bool)
        edge_v = xp.zeros((len(coords[u]), len(coords[v]) - 1), dtype=bool)
        for ku, kv in product(*images):
            ul, vl = shifted(u, ku), shifted(v, kv)
            if isinstance(shape, Cylinder) and shape.axis == "xyz"[normal_axis]:
                eu, ev = disc(ul, vl, u, v), disc(vl, ul, v, u).T
            elif isinstance(shape, MeshShape):
                eu, ev = shape.projected_edge_coverage(normal_axis, ul, vl)
            else:
                eu, ev = sample(ul, vl, u, v), sample(vl, ul, v, u)
            edge_u, edge_v = edge_u | eu, edge_v | ev
    footprint = (xp.pad(edge_u, ((0, 1), (0, 0))) |
                 xp.pad(edge_u, ((1, 0), (0, 0))) |
                 xp.pad(edge_v, ((0, 0), (0, 1))) |
                 xp.pad(edge_v, ((0, 0), (1, 0))))
    if isinstance(shape, Box):
        footprint = nu[:, None] & nv[None, :]
    return SheetCoverage(edge_u, edge_v, footprint, enclosed_faces(edge_u, edge_v))


def declared_area(shape, normal_axis):
    """Read a positive analytic or projected area when the shape supplies one."""
    area = getattr(shape, "footprint_area", None)
    try:
        value = None if area is None else area(normal_axis)
    except NotImplementedError:
        return None
    if value is None or not np.isfinite(value) or value <= 0:
        return None
    return float(value)


class SheetSizeMetrics(NamedTuple):
    """Effective and declared areas, with optional per-axis Box comparisons.

    ``stepped_cell`` is the largest cell across a sheet, in metres, where its outline is round or slanted.
    Such a sheet has no effective area: the mesh gives it steps, and where the fields end on them depends on the mode.
    """

    realized_area: float | None
    declared_area: float | None
    axis_misses: tuple = ()
    edge_offsets: tuple = ()
    stepped_cell: float | None = None

    @property
    def linear_miss(self):
        if self.realized_area is None or self.declared_area is None:
            return None
        return np.sqrt(self.realized_area / self.declared_area) - 1.


SHEET_REMEDIES = {
    "sheet_effective_size": "refine the local cell size across the sheet so its enclosed faces follow the drawn outline",
    "sheet_outline_unjudged": "compare the result on three cell sizes; only edges along the grid axes have a known solved size",
    "sheet_size_unjudged": "the sheet encloses no face of the mesh, or its shape reports no drawn area: refine the local cell "
                           "size or enlarge the sheet until it encloses a face, or draw it as an axial Cylinder or a mesh",
}


def sheet_area_finding(metrics, snap, tolerance):
    """Return the shared verdict for an area-equivalent sheet dimension."""
    miss = metrics.linear_miss
    if metrics.stepped_cell is not None:
        return ("sheet_outline_unjudged", "warning",
                "its outline is round or slanted, so the size at which it is solved is not known. The mesh gives such an "
                "edge steps, and where the fields end on them depends on the mode. Its cells are up to "
                f"{1e3 * metrics.stepped_cell:.4g} mm wide. Compare the result on three cell sizes.")
    if miss is None:
        return ("sheet_size_unjudged", "warning", "sheet size unjudged. "
                "A positive declared area and at least one enclosed face are required.")
    if abs(miss) > tolerance:
        used = sorted(set(map(str, metrics.edge_offsets)))
        return ("sheet_effective_size", "error" if snap == "strict" else "warning",
                f"conductor sheet equivalent linear size miss {miss:+.2%} "
                f"(limit {tolerance:.0%}), effective area {metrics.realized_area:.6g} m², "
                f"declared area {metrics.declared_area:.6g} m²."
                + (f" Its free edges are solved past their last nodes: {'; '.join(used)}."
                   if used else ""))
    return None


def straight_outline(shape, normal_axis) -> bool:
    """Whether a sheet's outline in its plane runs along the grid axes.

    The outline of a mesh is the set of directed triangle sides that no
    neighbouring triangle runs back along. It is straight where these sides
    leave the axes by less than 1e-3 of the sheet's size, added up, as an
    exported drawing rounds its corners. A shape without triangles is read
    from its mask.
    """
    if isinstance(shape, Cylinder):
        return False
    triangles = getattr(shape, "_projected_triangles", None)
    if triangles is None:
        return not _mask_leaves_axes(shape, normal_axis)
    corners = np.asarray(triangles(normal_axis), dtype=float)
    size = float(np.max(np.ptp(corners.reshape(-1, 2), axis=0), initial=0.0))
    if size <= 0.0:
        return False
    a, b = corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]
    area = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
    flat = np.abs(area) > 1e-12 * size**2
    corners = np.where((area < 0)[:, None, None], corners[:, ::-1], corners)[flat]
    points = np.round((corners - corners.reshape(-1, 2).min(axis=0)) / (1e-9 * size)).astype(np.int64)
    sides = {(tuple(p), tuple(q)) for tri in points.tolist()
             for p, q in zip(tri, tri[1:] + tri[:1])}
    outline = [(p, q) for p, q in sides if (q, p) not in sides]
    offs = np.sort(np.abs([np.subtract(p, q) for p, q in outline]).reshape(-1, 2), axis=1)
    return bool(outline) and bool(np.sum(offs[:, 0]) <= 1e6)


def _mask_leaves_axes(shape, normal_axis) -> bool:
    """Whether the outline of a shape's mask is round or slanted, read on a thousand lines along each axis of its plane.

    Nine finer lines go into every interval in which the mask changes. A straight side moves once between them, a round or
    slanted one on most of them, however narrow the part is that it belongs to.
    """
    lo, hi = (np.asarray(end, dtype=float) for end in shape.bounding_box())
    plane = [a for a in range(3) if a != normal_axis]
    lines = [lo[a] + (hi[a] - lo[a]) * (np.arange(-1, 1001) + 0.5) / 1000 for a in plane]
    sampler = getattr(shape, "mask_on_sheet_coords", shape.mask_on_coords)

    def held(first, second):
        at = [first, second]
        at.insert(normal_axis, np.array([(lo[normal_axis] + hi[normal_axis]) / 2]))
        return np.squeeze(np.asarray(sampler(*at)), axis=normal_axis)

    whole = held(*lines)
    if not whole.any():
        return True
    for axis, rows in enumerate((whole, whole.T)):
        own, across = lines[axis], lines[1 - axis]
        changed = rows[1:] != rows[:-1]
        intervals = np.flatnonzero(changed.any(axis=1))
        for first in range(0, intervals.size, 16):
            owner, points = [], []
            for k in intervals[first:first + 16]:
                cells = np.flatnonzero(changed[k])
                for run in np.split(cells, np.flatnonzero(np.diff(cells) > 1) + 1):
                    owner.append(np.linspace(own[k], own[k + 1], 9))
                    points.append(np.linspace(across[max(run[0] - 1, 0)], across[min(run[-1] + 1, across.size - 1)], 17))
            between, row = np.unique(owner, return_inverse=True)
            at, place = np.unique(points, return_inverse=True)
            finer = held(between, at) if axis == 0 else held(at, between).T
            finer = finer[row.reshape(-1, 9, 1), place.reshape(-1, 1, 17)]
            if np.any(np.sum(np.any(finer[:, 1:] != finer[:, :-1], axis=2), axis=1) > 3):
                return True
    return False


def _judged_fringe(faces, along, across, axis, spec, surroundings, walls):
    """Area past the free edges across ``axis``, each with its own offset.

    The least and the most it can be: they differ where a traced material
    leaves two offsets open.
    """
    periodic = surroundings.periodic[axis]
    count = faces.shape[1]
    cells = np.arange(count)
    least, most, used = 0.0, 0.0, []
    for side in (1, -1):
        beyond = np.roll(faces, -side, axis=1)
        second = np.roll(faces, -2 * side, axis=1)
        inner = np.roll(faces, side, axis=1)
        if not periodic:
            last = cells if side > 0 else cells[::-1]
            second[:, last[-2:]] = False
            inner[:, last[0]] = True
        free = faces & ~beyond
        for cell in np.flatnonzero(free.any(axis=0)):
            node = int(cell) + (side > 0)
            if not periodic and (node in walls or node in (0, count)):
                continue
            columns = np.flatnonzero(free[:, cell])
            rows = np.zeros(len(along) + 1, dtype=bool)
            rows[columns] = rows[columns + 1] = True
            offset = surroundings.edge(
                axis, node, side, spec.normal_axis, int(spec.plane),
                rows[:surroundings.shape[3 - axis - spec.normal_axis]],
                width=2 if inner[columns, cell].all() else 1,
                one_cell_gap=bool(second[columns, cell].any()))
            values = (offset.cells, offset.cells if offset.other is None else offset.other)
            strip = across[(cell + side) % count] * float(along[columns].sum())
            least += min(values) * strip
            most += max(values) * strip
            used.append(offset)
    return least, most, used


def realized_sheet_size_metrics(shape, spec, grid, *, normal_axis, solved_spans=None,
                                surroundings=None):
    """Judge Box spans or the effective area of enclosed non-Box faces.

    A shape whose outline runs along the grid axes uses the edge offset that
    ``surroundings`` finds at each free side. Where a traced material leaves
    two offsets open, the area between them that lies closest to the drawn
    one counts. A curved or slanted outline gets no area.
    """
    if isinstance(shape, Box):
        rows = []
        for a, span in solved_spans or ():
            lo, hi = span.comparison_bounds(
                shape.corner_lo[a], shape.corner_hi[a], grid.domain[a])
            if hi > lo:
                rows.append((a, hi - lo, span.hi - span.lo))
        return SheetSizeMetrics(None, declared_area(shape, normal_axis), tuple(rows))
    from rfx.mesh_edges import EDGE_OFFSET

    drawn = declared_area(shape, normal_axis)
    if spec.edge_u is None or spec.edge_v is None:
        return SheetSizeMetrics(None, drawn)
    u, v = [a for a in range(3) if a != normal_axis]
    faces = enclosed_faces(np.asarray(spec.edge_u), np.asarray(spec.edge_v))
    widths = [np.asarray(grid.cells(a), dtype=float)[:n]
              for a, n in zip((u, v), faces.shape)]
    du, dv = widths
    area = float(np.sum(faces * du[:, None] * dv[None, :]))
    if not area:
        return SheetSizeMetrics(None, drawn)
    straight = straight_outline(shape, normal_axis)
    if drawn is not None and not straight:
        held = [w[faces.any(axis=1 - i)] for i, w in enumerate(widths)]
        return SheetSizeMetrics(None, drawn, stepped_cell=max(float(np.max(w)) for w in held))
    if straight and surroundings is not None:
        least = most = 0.
        used: list = []
        for f, along, across, axis in ((faces, du, dv, v), (faces.T, dv, du, u)):
            walls = (getattr(grid, f"pad_{'xyz'[axis]}_lo", 0),
                     f.shape[1] - getattr(grid, f"pad_{'xyz'[axis]}_hi", 0))
            low, high, offsets = _judged_fringe(f, along, across, axis, spec, surroundings, walls)
            least, most, used = least + low, most + high, used + offsets
        fringe = least if drawn is None else min(max(drawn - area, least), most)
        return SheetSizeMetrics(area + fringe, drawn, (), tuple(used))
    fringe = 0.
    for f, along, across, axis in ((faces, du, dv, v), (faces.T, dv, du, u)):
        left, right = f[:, :-1], f[:, 1:]
        free = (left & ~right) * across[1:] + (right & ~left) * across[:-1]
        walls = (getattr(grid, f"pad_{'xyz'[axis]}_lo", 0),
                 f.shape[1] - getattr(grid, f"pad_{'xyz'[axis]}_hi", 0))
        for wall in walls:
            if 0 < wall < f.shape[1]:
                free[:, wall - 1] = 0
        fringe += float(np.sum(along[:, None] * free))
        if "xyz"[axis] in getattr(grid, "periodic_axes", ""):
            seam = ((f[:, -1] & ~f[:, 0]) * across[0]
                    + (f[:, 0] & ~f[:, -1]) * across[-1])
            fringe += float(np.sum(along * seam))
    return SheetSizeMetrics(area + EDGE_OFFSET * fringe, drawn)
