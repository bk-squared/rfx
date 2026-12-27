"""Which drawn faces reach an absorber pad, and where a continued shape ends in it."""

import numpy as np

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
                      occupied_faces=None):
    from rfx.core.jax_utils import is_tracer
    lo, hi = bounds
    if is_tracer(lo[axis]) or is_tracer(hi[axis]):
        raise NotImplementedError(TRACED_SHAPE_PAD_MESSAGE)
    reaches = ((float(lo[axis]) <= edge + _PAD_REACH_TOL_CELLS*cell
                if side == "lo" else
                float(hi[axis]) >= edge - _PAD_REACH_TOL_CELLS*cell)
               if occupied_faces is None else (axis, side) in occupied_faces)
    if declared_domain is not None and axis < len(declared_domain):
        from rfx.grid import CELL_COUNT_ULP_BUDGET
        face = 0.0 if side == "lo" else float(declared_domain[axis])
        slack = CELL_COUNT_ULP_BUDGET * np.finfo(float).eps * max(cell, abs(face))
        reaches = reaches or (float(lo[axis]) <= face+slack if side == "lo"
                              else float(hi[axis]) >= face-slack)
    return reaches


def _continue_on_traced_axes(shape, node_coords, pads, faces):
    """The continuation of :func:`extend_shapes_into_cpml_pad` along an axis of traced cell widths.

    Whether a dielectric reaches the absorber depends on the widths, so its new end is a traced number.
    ``faces`` are the ``volume_domain_faces`` of the grid.
    """
    import jax.numpy as jnp

    from rfx.core.jax_utils import is_tracer
    from rfx.geometry.csg import Box, Cylinder
    from rfx.grid import CELL_COUNT_ULP_BUDGET

    for axis, nodes in enumerate(node_coords):
        along = isinstance(shape, Box) or isinstance(shape, Cylinder) and "xyz".index(shape.axis) == axis
        if not is_tracer(nodes) or not along or not any(pads[axis]):
            continue
        if isinstance(shape, Box):
            lo, hi = shape.corner_lo[axis], shape.corner_hi[axis]
        else:
            lo, hi = shape.center[axis] - shape.height / 2, shape.center[axis] + shape.height / 2
        pad_lo, pad_hi = map(int, pads[axis])
        if pad_lo:
            cell = nodes[1] - nodes[0]
            reaches = lo <= nodes[pad_lo] + _PAD_REACH_TOL_CELLS * cell
            lo = jnp.where(reaches, jnp.minimum(lo, nodes[0] - _PAD_CONTINUE_CELLS * cell), lo)
        if pad_hi:
            cell, wall = nodes[-1] - nodes[-2], nodes[len(nodes) - 1 - pad_hi]
            face = wall if faces is None or faces[axis] is None else faces[axis][0]
            slack = CELL_COUNT_ULP_BUDGET * np.finfo(float).eps * jnp.maximum(cell, abs(face))
            reaches = (hi >= wall - _PAD_REACH_TOL_CELLS * cell) | (hi >= face - slack)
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
