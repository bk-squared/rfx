"""A microstrip port centred on a magnetic wall: half of the strip is in the domain."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from rfx.sources.msl_port import MSLPort


def msl_half_strip(grid, port: MSLPort, *, axes=None) -> str | None:
    """End (``"lo"``/``"hi"``) of the width axis whose PMC face halves the strip.

    A centre drawn on the declared high face lies on the realized wall,
    whichever of the two is farther out. A centre a full cell inside stays
    inside.

    A port centred on a magnetic wall is declared as in the whole model: its
    width and impedance are those of the whole strip, and the wall supplies
    the other half. A strip that reaches such a wall without being centred on
    it is refused, since its mirror image would make a different strip.
    """
    from rfx.boundaries.pmc import magnetic_image_faces
    from rfx.errors import RfxUnsupported
    from rfx.sources.msl_port import _MSL_AXIS_INDEX, _msl_grid_geometry, msl_axis_roles
    _prop, width, _normal, _sign = msl_axis_roles(port.direction)
    iw = _MSL_AXIS_INDEX[width]
    faces = magnetic_image_faces(
        getattr(grid, "pmc_faces", None) or (), grid.shape,
        tuple(a in getattr(grid, "periodic_axes", "") for a in "xyz"))
    ends = [end for end in ("lo", "hi") if f"{width}_{end}" in faces]
    if not ends:
        return None
    from rfx._internal._grid_metric import node_tie_tol
    from rfx.geometry.coverage import end_at_the_wall
    from rfx.geometry.rasterize_grid import volume_domain_faces

    if axes is None:
        axes = _msl_grid_geometry(grid)[0]
    nodes = axes[iw]
    domain_faces = volume_domain_faces(grid, axes)
    high = domain_faces[iw] if domain_faces is not None else None
    domain = getattr(grid, "domain", None)
    declared = high[0] if high is not None else None if domain is None else domain[iw]
    centre = 0.5 * (port.y_lo + port.y_hi)
    half = None
    for end in ends:
        wall, inner = (nodes[0], nodes[1]) if end == "lo" else (nodes[-1], nodes[-2])
        cell = abs(float(inner - wall))
        plane = centre
        edge = port.y_hi
        if end == "hi" and declared is not None:
            if (centre > inner + node_tie_tol(inner, cell)
                    and abs(centre - declared) <= node_tie_tol(declared, cell)):
                plane = float(wall)
            if high is not None:
                edge = float(end_at_the_wall(port.y_lo, edge, high, abs(high[1] - high[0])))
        if abs(plane - wall) <= 1e-6 * cell:
            half = end
            continue
        gap = port.y_lo - wall if end == "lo" else wall - edge
        if gap >= 0.5 * cell:
            continue
        raise RfxUnsupported(
            f"MSL port at {width} = {centre * 1e3:.6g} mm, width {(port.y_hi - port.y_lo) * 1e3:.6g} mm, "
            f"direction {port.direction!r}: the strip reaches the PMC face {width}_{end} without being "
            f"centred on it. On a magnetic wall a port is declared as in the whole model: centred on the "
            f"wall ({width} = {float(wall) * 1e3:.6g} mm), with the full width and impedance; the S-matrix is "
            "that of the whole line. Otherwise move the strip off the wall.")
    return half


def msl_solved_width(grid, port: MSLPort) -> tuple[float, float]:
    """The part of the strip's width that lies in the domain."""
    from rfx.sources.msl_port import _msl_grid_geometry, msl_axis_roles

    if not getattr(grid, "pmc_faces", None):
        return port.y_lo, port.y_hi
    width = msl_axis_roles(port.direction)[1]
    axes = _msl_grid_geometry(grid)[0]
    half = msl_half_strip(grid, port, axes=axes)
    return solved_width_bounds(port, axes["xyz".index(width)], half)


def solved_width_bounds(port, nodes, half):
    """Clip the physical strip at the node which supplies its magnetic image."""
    return (nodes[0] if half == "lo" else port.y_lo,
            nodes[-1] if half == "hi" else port.y_hi)


def msl_node_widths(widths, lo: int, hi: int, half: str | None = None) -> np.ndarray:
    """Length of the current loop at nodes ``lo..hi``: half of the cell on either side of each node.

    H along the loop stands at the nodes, so its share runs between the centres of the two cells beside it. Of a
    half strip the node and its image count together; the node on the wall has no image and carries the one cell
    beside it.
    """
    d = np.asarray(widths, dtype=float)
    pair = (d + np.r_[d[0], d[:-1]])[lo:hi + 1]
    if half is None:
        return 0.5 * pair
    if half == "lo":
        pair[0] = d[lo]
    else:
        pair[-1] = d[hi - 1]
    return pair
