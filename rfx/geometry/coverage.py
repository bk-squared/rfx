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
        declared, realized = domain_face
        xp = jnp if is_tracer(c) or is_tracer(cell_widths) or is_tracer(realized) else np
        hi = xp.where((declared > 0) & (realized > declared) & (hi > lo) &
                      (abs(hi - declared) <= node_tie_tol(declared, cell_widths, c.dtype)),
                      realized, hi)
    return half_open_volume_mask(c, lo, hi, cell_widths)


def cell_volume_coverage(shape, grid, *, centres, cell_sizes, domain_faces=None):
    """CELL occupancy of a PEC VOLUME (§1.1): centre-sampled.

    Box: the shared half-open window and on-lattice band per axis, using
    the primal ``cell_sizes`` at each centre. The Box's own node sampler
    carries a thin-sheet branch that must never decide a PEC volume.
    Sphere / Cylinder / any other shape: the centre
    lies inside the shape (``mask_on_coords`` on the centre coordinates).
    """
    from rfx.geometry.rasterize_grid import GridCoords, volume_domain_faces

    if domain_faces is None:
        domain_faces = volume_domain_faces(grid)
    faces = domain_faces if domain_faces is not None else (None,) * 3
    if getattr(grid, 'periodic_axes', ''):
        from rfx._internal._periodic import periodic_mask
        if getattr(shape, 'corner_lo', None) is None or getattr(shape, 'corner_hi', None) is None:
            return periodic_mask(grid, shape, centres[:3])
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
    return jnp.asarray(shape.mask_on_coords(centres.x, centres.y, centres.z))


class SheetCoverage(NamedTuple):
    """Tangential edges, their endpoint nodes, and enclosed primal faces."""

    edge_u: object
    edge_v: object
    footprint: object
    faces4: object


def box_axis_sheet_edges(nodes, lo, hi, *, pinned_span=None):
    """Mark segments with half-cell overlap and a half-open midpoint tie.

    For spans at least as wide as the local cell, evaluate the equivalent
    half-open predicate directly to share the volume rule's rounding.
    """
    xp = jnp if is_tracer(nodes) else np
    nodes = xp.asarray(nodes)
    left, right = nodes[:-1], nodes[1:]
    width = right - left
    mid = 0.5 * (left + right)
    clipped = xp.maximum(0, xp.minimum(hi, right) - xp.maximum(lo, left))
    tol = node_tie_tol(xp.where(hi <= right, hi, lo), width, nodes.dtype)
    residual = clipped - 0.5 * width
    clipped_coverage = (residual > tol) | ((xp.abs(residual) <= tol) & (hi > mid + tol))
    covered = xp.where(hi - lo >= width,
                       half_open_volume_mask(left + 0.5 * width, lo, hi, width),
                       clipped_coverage)
    if pinned_span is None:
        return covered
    first, last = pinned_span
    indices = xp.arange(len(nodes) - 1)
    if first is None:
        return (indices < last) & (covered | (indices == last - 1))
    if last is None:
        return (indices >= first) & (covered | (indices == first))
    return (first <= indices) & (indices < last)


def edge_endpoints(edges, xp=np):
    """Return the union of the endpoints of adjacent axis segments."""
    return xp.pad(edges, (0, 1)) | xp.pad(edges, (1, 0))


def box_axis_sheet_nodes(nodes, lo, hi):
    """Return the endpoint nodes of covered Box segments."""
    return edge_endpoints(
        box_axis_sheet_edges(nodes, lo, hi), jnp if is_tracer(nodes) else np)


def enclosed_faces(edge_u, edge_v):
    """Select faces with all four boundary edges covered."""
    return edge_u[:, :-1] & edge_u[:, 1:] & edge_v[:-1, :] & edge_v[1:, :]


def profile_sheet_spans(shape, grid):
    """Match explicitly pinned physical faces to padded terminal indices."""
    if not isinstance(shape, Box) or not getattr(grid, "sheet_pins", ()):
        return None
    spans = []
    for t, records in enumerate(grid.sheet_pins):
        pad = getattr(grid, f"pad_{'xyz'[t]}_lo")
        by_face = {(pos, side): idx + pad for pos, side, idx in records}
        ends = (by_face.get((shape.corner_lo[t], 1)),
                by_face.get((shape.corner_hi[t], -1)))
        spans.append(None if ends == (None, None) else ends)
    return tuple(spans)


def sheet_edge_coverage(shape, grid, *, normal_axis, plane, coords, cell_sizes,
                        pinned_edge_spans=None):
    """Sample a sheet on the two tangential Yee edge carriers.

    Tangential periodic coordinates include the period endpoint. Consumers
    fold the endpoint nodes and the edge origins after enumerating edges.
    """
    from rfx._internal._periodic import _fill_image_range
    from rfx.geometry.mesh_import import MeshShape

    u, v = tangents = tuple(t for t in range(3) if t != normal_axis)
    periodic = getattr(grid, "periodic_axes", "")
    images = tuple(_fill_image_range(grid, shape, t, closed_footprint=True)
                   if "xyz"[t] in periodic else (0,) for t in tangents)

    def shifted(t, k):
        return coords[t] + k * float(grid.domain[t]) if k else coords[t]

    if isinstance(shape, Box):
        if pinned_edge_spans is None:
            pinned_edge_spans = profile_sheet_spans(shape, grid)
        edges = []
        for t, offsets in zip(tangents, images):
            pin = None if pinned_edge_spans is None else pinned_edge_spans[t]
            covered = box_axis_sheet_edges(
                coords[t], shape.corner_lo[t], shape.corner_hi[t], pinned_span=pin)
            if pin is None:
                for k in offsets:
                    if k:
                        covered = covered | box_axis_sheet_edges(
                            shifted(t, k), shape.corner_lo[t], shape.corner_hi[t])
            edges.append(covered)
        xp = jnp if any(is_tracer(line) for line in coords) else np
        eu, ev = edges
        nu, nv = (edge_endpoints(e, xp) if len(coords[t]) > 1 else
                  ((coords[t] >= shape.corner_lo[t]) & (coords[t] <= shape.corner_hi[t]))
                  for t, e in zip(tangents, edges))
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
            return (chord2 >= 0) & (clipped >= 0.5 * width -
                                    node_tie_tol(shape.center[along], width, line.dtype))

        def sample(line, cross, along, across):
            points = list(coords)
            points[normal_axis] = xp.asarray(plane).reshape(1)
            points[along] = 0.5 * (line[:-1] + line[1:])
            points[across] = cross
            sampler = getattr(shape, "mask_on_sheet_coords", shape.mask_on_coords)
            return xp.squeeze(xp.asarray(sampler(*points)), axis=normal_axis)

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
    """Effective and declared areas, with optional per-axis Box comparisons."""

    realized_area: float | None
    declared_area: float | None
    axis_misses: tuple = ()

    @property
    def linear_miss(self):
        if self.realized_area is None or self.declared_area is None:
            return None
        return np.sqrt(self.realized_area / self.declared_area) - 1.


def sheet_area_finding(metrics, snap, tolerance):
    """Return the shared verdict for an area-equivalent sheet dimension."""
    miss = metrics.linear_miss
    if miss is None:
        return ("sheet_size_unjudged", "warning", "sheet size unjudged. "
                "A positive declared area and at least one enclosed face are required.")
    if abs(miss) > tolerance:
        return ("sheet_effective_size", "error" if snap == "strict" else "warning",
                f"conductor sheet equivalent linear size miss {miss:+.2%} "
                f"(limit {tolerance:.0%}), effective area {metrics.realized_area:.6g} m², "
                f"declared area {metrics.declared_area:.6g} m².")
    return None


def realized_sheet_size_metrics(shape, spec, grid, *, normal_axis, solved_spans=None):
    """Judge Box spans or the effective area of enclosed non-Box faces."""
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
