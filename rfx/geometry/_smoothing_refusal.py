"""Admission of dielectric surfaces for electric-only subpixel averaging."""
import numpy as np

from rfx._internal._grid_metric import node_tie_tol
from rfx.core.jax_utils import is_tracer
from rfx.errors import RfxUnsupported
from rfx.geometry.smoothing import _get_sdf_fn


def refuse_unsmoothable_dielectrics(pairs, sim, grid, *, mu_r_override=None):
    """Refuse a declared dielectric that subpixel smoothing cannot place.

    Called where a ``Simulation``'s declarations become smoothing operands. A
    shape with no signed distance function gives smoothing no surface: the bare
    builders paint its cell-centre mask at each E component's own index, half a
    cell off along that component's two transverse axes.
    """
    for shape, _ in pairs:
        if _get_sdf_fn(shape) is None:
            declared = getattr(shape, "declared", shape)
            raise RfxUnsupported(
                f"subpixel smoothing cannot place the dielectric {type(declared).__name__}: it has "
                "no signed distance function, so smoothing has no surface for it, and its cell "
                "staircase would sit half a cell off on each E component. Use "
                "subpixel_smoothing=False for this scene, or declare the body as a Box, Sphere "
                "or Cylinder; see docs/guides/support_matrix.md, \"Refused inputs\".")
    if mu_r_override is not None and not is_tracer(mu_r_override):
        mu = np.asarray(mu_r_override)
        if mu.shape == grid.shape and np.all(mu == 1.):
            return
    _refuse_magnetic_cuts(sim, grid)


def _aligned_box(shape, grid, nodes):
    """Use the same host node coordinates and ties as the volume sampler."""
    from rfx.geometry.box_content import is_exact_box

    if not is_exact_box(shape):
        return False
    for axis, line in enumerate(nodes):
        if axis == 2 and getattr(grid, "is_2d", False):
            continue
        if is_tracer(line):
            return False
        widths = grid.cells(axis)
        for face in (shape.corner_lo[axis], shape.corner_hi[axis]):
            if is_tracer(face):
                return False
            x = float(face)
            if "xyz"[axis] in grid.periodic_axes:
                period = float(grid.domain[axis])
                x %= period
                if period - x <= node_tie_tol(period, widths[-1]):
                    continue
            elif x <= line[0] or x >= line[-1]:
                continue
            if not np.any(np.abs(line - x) <= node_tie_tol(x, widths)):
                return False
    return True


def _may_overlap(shape, box, grid):
    """Exclude separated bounds, including translated periodic images."""
    from rfx.geometry.smoothing import _shape_parameters

    if any(is_tracer(v) for v in _shape_parameters(shape)):
        return True
    lo, hi = shape.bounding_box()
    for axis in range(2 if getattr(grid, "is_2d", False) else 3):
        a, b = float(box.corner_lo[axis]), float(box.corner_hi[axis])
        c, d = float(lo[axis]), float(hi[axis])
        if "xyz"[axis] in grid.periodic_axes:
            period = float(grid.domain[axis])
            shift = (c - a) % period
            if b - a <= shift and shift + (d - c) <= period:
                return False
        elif d <= a or b <= c:
            return False
    return True


def _refuse_magnetic_cuts(sim, grid):
    """Later non-PEC volumes also overwrite the magnetic material cells."""
    from rfx.geometry.cross_section import section_entries
    from rfx.geometry.csg import _grid_coords
    from rfx.model.materials import assembled_as_pec

    hosts: list = []
    nodes = None
    for entry in section_entries(sim, grid):
        if assembled_as_pec(sim, entry):
            continue
        name = entry.material_name
        mu = sim._resolve_material(name).mu_r
        magnetic = is_tracer(mu) or float(mu) != 1.
        if not magnetic and not hosts:
            continue
        if nodes is None:
            nodes = _grid_coords(grid)
        shape = entry.shape
        if _aligned_box(shape, grid, nodes):
            hosts = [host for host in hosts if not all(
                shape.corner_lo[a] <= host.shape.corner_lo[a] and
                shape.corner_hi[a] >= host.shape.corner_hi[a]
                for a in range(2 if getattr(grid, "is_2d", False) else 3))]
            if magnetic:
                hosts.append(entry)
            continue
        host = entry if magnetic else next(
            (prior for prior in hosts if _may_overlap(shape, prior.shape, grid)), None)
        if host is not None:
            raise RfxUnsupported(
                f"subpixel_smoothing cannot place {type(shape).__name__} {name!r} "
                f"at the magnetic interface of {host.material_name!r}. Only eps_r is "
                "smoothed. mu_r stays on whole cells, which can cause spurious reflection. "
                "Place magnetic interfaces on grid-aligned Box faces or use "
                "subpixel_smoothing=False.")


def surface_at_wall(shape, wall, half, nodes, periodic_axes):
    """Whether a Box, a Cylinder or a Sphere has a surface across a wall's axis within ``half`` of it in the domain.

    A body that is symmetric about the wall is its own mirror image and has none.
    """
    from rfx.geometry._smoothing_support import span
    from rfx.geometry.csg import declared_bounds
    low, high = (np.asarray(v, dtype=float) for v in declared_bounds(shape))
    a = wall.axis
    if abs(low[a] + high[a] - 2 * wall.plane) <= 32 * half * np.finfo(np.float32).eps:
        return False
    flat = span(shape, a) is not None
    if flat and min(abs(low[a] - wall.plane), abs(high[a] - wall.plane)) > half:
        return False
    nearest = farthest = 0.
    for b in range(3):
        if b == a:
            continue
        first, last = (-np.inf, np.inf) if "xyz"[b] in periodic_axes else (nodes[b][0], nodes[b][-1])
        if high[b] < first or low[b] > last:
            return False
        centre = (low[b] + high[b]) / 2
        if span(shape, b) is None:
            nearest += max(first - centre, centre - last, 0.) ** 2
            farthest += max(centre - first, last - centre) ** 2
    if flat:
        return True
    offset = abs((low[a] + high[a]) / 2 - wall.plane)
    radius = float(shape.radius)
    return bool(offset - half <= radius and nearest <= radius ** 2 - max(offset - half, 0.) ** 2
                and farthest >= radius ** 2 - (offset + half) ** 2)
