"""Which drawn faces reach an absorber pad, and where a continued shape ends in it."""

from itertools import product

import numpy as np

from rfx._internal._grid_metric import node_tie_tol

_PAD_REACH_TOL_CELLS = 1e-6
_PAD_CONTINUE_CELLS = 2.0

TRACED_SHAPE_PAD_MESSAGE = (
    "jax.jit or jax.vmap over a declared shape dimension is not supported with "
    "subpixel_smoothing in a domain with an absorbing boundary: whether the shape "
    "reaches the absorber, and is continued into it, depends on that dimension. "
    "Call run()/forward() with a concrete shape, run without subpixel_smoothing, "
    "or use a closed PEC domain, which has no absorber.")


def pad_values(unextendable) -> tuple[str, str]:
    """The declared properties and the corresponding vacuum background values."""
    held = {"eps_r": unextendable.eps_r, "mu_r": unextendable.mu_r}
    contrast = {k: v for k, v in held.items() if v != 1.0} or {"eps_r": held["eps_r"]}
    return (", ".join(f"{k} {'traced' if v is None else format(v, 'g')}" for k, v in contrast.items()),
            " and ".join(f"{k} = 1.0" for k in contrast))


def _axis_cells(nodes) -> tuple[float, float]:
    """Local cell width at the lo and the hi end of a 1-D node array."""
    n = len(nodes)
    if n < 2:
        return (0.0, 0.0)
    return (float(nodes[1] - nodes[0]), float(nodes[n - 1] - nodes[n - 2]))


def _reaches_pad_face(bounds, axis, side, edge, cell, declared_domain,
                      occupied_faces=None, length=0.):
    """Whether a drawn face reaches the absorber that starts at ``edge``.

    ``length`` is the last interior plane of the axis. The averages take a face within ``node_tie_tol`` of it as lying
    on a plane, so a shape that ends as close to the absorber is continued into it, and a layer thinner than that
    is not there.
    """
    from rfx.core.jax_utils import is_tracer
    lo, hi = bounds
    if is_tracer(lo[axis]) or is_tracer(hi[axis]):
        raise NotImplementedError(TRACED_SHAPE_PAD_MESSAGE)
    tol = max(_PAD_REACH_TOL_CELLS * cell, node_tie_tol(length, cell))
    reaches = ((float(lo[axis]) <= edge + tol if side == "lo" else float(hi[axis]) >= edge - tol)
               if occupied_faces is None else (axis, side) in occupied_faces)
    if declared_domain is not None and axis < len(declared_domain):
        from rfx.grid import CELL_COUNT_ULP_BUDGET
        face = 0.0 if side == "lo" else float(declared_domain[axis])
        slack = CELL_COUNT_ULP_BUDGET * np.finfo(float).eps * max(cell, abs(face))
        reaches = reaches or (float(lo[axis]) <= face+slack if side == "lo"
                              else float(hi[axis]) >= face-slack)
    return reaches and (occupied_faces is not None or float(hi[axis]) - float(lo[axis]) > tol)


def end_on_the_wall(shape, node_coords, grid):
    """Move the end of a Box or a Cylinder that is drawn on the declared high face to the solved wall.

    The two differ where the declared length is no whole number of cells. The body's cells reach the wall
    (:func:`rfx.geometry.coverage.end_at_the_wall`), so its averages do too. A conformal wall is solved where it is
    drawn, and a layer that ends there but is thinner than the band is not there.
    """
    from dataclasses import replace

    import jax
    import jax.numpy as jnp

    from rfx.core.jax_utils import is_tracer
    from rfx.geometry._smoothing_stack import keep_end_rounding
    from rfx.geometry._smoothing_support import double_number, end_rod_at_wall, in_double, keep_double
    from rfx.geometry.csg import Box, Cylinder
    from rfx.geometry.rasterize_grid import volume_domain_faces

    conformal = getattr(grid, "conformal_wall_ends", ())
    for axis, (nodes, face) in enumerate(zip(node_coords, volume_domain_faces(grid) or ())):
        rod = isinstance(shape, Cylinder) and "xyz".index(shape.axis) == axis
        if face is None or "xyz"[axis] in conformal or is_tracer(nodes) or not (rod or isinstance(shape, Box)):
            continue
        declared, wall = map(float, face)
        if wall - declared <= 32 * np.finfo(float).eps * wall:
            continue
        exact = drawn = in_double(shape)
        band = node_tie_tol(declared, _axis_cells(nodes)[1])

        def ended(body, there):
            if rod:
                return end_rod_at_wall(body, wall, there)
            corner = list(body.corner_hi)
            corner[axis] = jnp.where(there, wall, corner[axis]) if is_tracer(there) else wall
            return replace(body, corner_hi=tuple(corner))
        with jax.enable_x64():
            if rod:
                center, half = double_number(exact.center[axis]), double_number(exact.height) / 2
                lo, hi = center - half, center + half
            else:
                lo, hi = double_number(exact.corner_lo[axis]), double_number(exact.corner_hi[axis])
            ends_there = (abs(hi - declared) <= band) & (hi - lo > band)
            if not is_tracer(ends_there) and not ends_there:
                continue
            exact = ended(exact, ends_there)
        shape = keep_double(keep_end_rounding(ended(shape, ends_there), shape, (exact, drawn)), exact)
    return shape


def _continue_on_traced_axes(shape, node_coords, pads, faces):
    """The continuation of :func:`extend_shapes_into_cpml_pad` along an axis of traced cell widths.

    Whether a dielectric reaches the absorber depends on the widths, so its new end is a traced number.
    ``faces`` are the ``volume_domain_faces`` of the grid.
    """
    import jax

    from rfx.core.jax_utils import is_tracer
    from rfx.geometry._smoothing_stack import keep_end_rounding
    from rfx.geometry._smoothing_support import double_number, in_double, keep_double

    axes = [axis for axis, nodes in enumerate(node_coords) if is_tracer(nodes)]
    moved = _continued(shape, node_coords, pads, faces, axes)
    if moved is shape:
        return shape
    drawn = in_double(shape)
    with jax.enable_x64():
        exact = _continued(drawn, [double_number(nodes) if is_tracer(nodes) else nodes
                                              for nodes in node_coords], pads, faces, axes)
    return keep_double(keep_end_rounding(moved, shape, (exact, drawn)), exact)


def _continued(shape, node_coords, pads, faces, axes):
    """:func:`_continue_on_traced_axes` in the precision of the numbers given.

    ``axes`` are the traced ones. The double-precision nodes carry no derivative, so outside ``jit`` they are plain
    numbers and do not tell.
    """
    import jax.numpy as jnp

    from rfx.geometry.csg import Box, Cylinder

    for axis, nodes in enumerate(node_coords):
        along = isinstance(shape, Box) or isinstance(shape, Cylinder) and "xyz".index(shape.axis) == axis
        if axis not in axes or not along or not any(pads[axis]):
            continue
        if isinstance(shape, Box):
            lo, hi = shape.corner_lo[axis], shape.corner_hi[axis]
        else:
            lo, hi = shape.center[axis] - shape.height / 2, shape.center[axis] + shape.height / 2
        pad_lo, pad_hi = map(int, pads[axis])
        wall = nodes[len(nodes) - 1 - pad_hi]
        if pad_lo:
            cell = nodes[1] - nodes[0]
            tie = jnp.maximum(_PAD_REACH_TOL_CELLS * cell, node_tie_tol(wall, cell))
            reaches = (lo <= nodes[pad_lo] + tie) & (hi - lo > tie)
            lo = jnp.where(reaches, jnp.minimum(lo, nodes[0] - _PAD_CONTINUE_CELLS * cell), lo)
        if pad_hi:
            cell = nodes[-1] - nodes[-2]
            face = wall if faces is None or faces[axis] is None else faces[axis][0]
            tie = jnp.maximum(_PAD_REACH_TOL_CELLS * cell, node_tie_tol(wall, cell))
            reaches = ((hi >= wall - tie) | (hi >= face - node_tie_tol(face, cell))) & (hi - lo > tie)
            hi = jnp.where(reaches, jnp.maximum(hi, nodes[-1] + _PAD_CONTINUE_CELLS * cell), hi)
        if isinstance(shape, Box):
            corners: list = [list(shape.corner_lo), list(shape.corner_hi)]
            corners[0][axis], corners[1][axis] = lo, hi
            shape = Box(tuple(corners[0]), tuple(corners[1]))
        else:
            centre = list(shape.center)
            centre[axis] = (lo + hi) / 2
            shape = Cylinder(tuple(centre), shape.radius, hi - lo, shape.axis)
    return shape


def _drop_unseen(continued_faces, painted, grid, node_coords, pads):
    """Remove a face from each body that metal and later bodies hide on the last absorber plane behind it.

    ``painted`` holds the extended shapes in declared order. Each is sampled
    inside the solved cross-section, between its own and all other drawn
    bounds and in each half cell. A gap within the node band is a shared
    coordinate, so it is no sliver. Traced shapes hide nothing and stay. The
    metal is that of the assembled cells, wherever it was declared.
    """
    from rfx.model.realization_integrals import quantities
    from rfx._internal._grid_metric import node_tie_tol
    from rfx.core.jax_utils import is_tracer
    from rfx.geometry.csg import Box, declared_bounds
    from rfx.geometry.smoothing import _get_sdf_fn
    if any(is_tracer(nodes) for nodes in node_coords):
        return
    shapes = []
    for idx, shape in painted:
        bounds = declared_bounds(shape)
        if bounds is not None and not any(is_tracer(v) for v in (*bounds[0], *bounds[1])):
            shapes.append((idx, shape, np.array(bounds, dtype=float)))
    judged = {idx for idx, _, _ in shapes}

    def images(axis):
        length = float(grid.domain[axis]) if "xyz"[axis] in getattr(grid, "periodic_axes", "") else 0.
        return (0., -length, length) if length else (0.,)

    def solved_nodes(axis):
        nodes = np.asarray(node_coords[axis], dtype=float)
        nodes = nodes[int(pads[axis][0]):len(nodes) - int(pads[axis][1])]
        return np.append(nodes, nodes[0] + float(grid.domain[axis])) if len(images(axis)) > 1 else nodes

    def section(axis):
        nodes = solved_nodes(axis)
        if len(nodes) < 2:
            return nodes
        ends = np.array([bounds[:, axis] + shift for _, _, bounds in shapes for shift in images(axis)]).ravel()
        cuts = np.unique(np.clip(np.concatenate((nodes, (nodes[:-1] + nodes[1:]) / 2, ends)), nodes[0], nodes[-1]))
        wide = np.diff(cuts) > 2 * node_tie_tol(cuts[1:], np.min(np.diff(nodes)))
        return ((cuts[:-1] + cuts[1:]) / 2)[wide]

    def inside(shape, bounds, lines):
        if isinstance(shape, Box):
            x, y, z = ((bounds[0, a] <= lines[a]) & (lines[a] <= bounds[1, a]) for a in range(3))
            return x[:, None, None] & y[None, :, None] & z[None, None, :]
        distance = _get_sdf_fn(shape)
        if distance is None:
            return np.asarray(shape.mask_on_coords(*lines))
        return np.asarray(distance(*np.meshgrid(*lines, indexing="ij", sparse=True), shape, xp=np)) <= 0

    for axis, side in sorted(set().union(*continued_faces.values())):
        nodes = np.asarray(node_coords[axis], dtype=float)
        lines = [section(a) for a in range(3)]
        lines[axis] = np.array([(nodes[0] + nodes[1]) / 2 if side == "lo" else (nodes[-2] + nodes[-1]) / 2])
        owner = np.full([len(line) for line in lines], -1)
        for idx, shape, bounds in shapes:
            for shift in product(*(images(a) if a != axis else (0.,) for a in range(3))):
                owner[inside(shape, bounds, [line - move for line, move in zip(lines, shift)])] = idx
        metal = quantities(grid).get("metal_planes", {}).get((axis, side))
        if metal is not None:
            cells = [np.clip(np.searchsorted(solved_nodes(a), lines[a], "right") - 1, 0, size - 1)
                     for a, size in zip((a for a in range(3) if a != axis), metal.shape)]
            owner[np.expand_dims(metal[np.ix_(*cells)], axis)] = -1
        for idx in judged - set(np.unique(owner).tolist()):
            continued_faces.get(idx, set()).discard((axis, side))
