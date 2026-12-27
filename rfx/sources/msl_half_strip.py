"""A microstrip port centred on a magnetic wall: half of the strip is in the domain."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from rfx.sources.msl_port import MSLPort


def msl_half_strip(grid, port: MSLPort) -> str | None:
    """End (``"lo"``/``"hi"``) of the width axis whose PMC face halves the strip.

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
    nodes = _msl_grid_geometry(grid)[0][iw]
    centre = 0.5 * (port.y_lo + port.y_hi)
    half = None
    for end in ends:
        wall, inner = (nodes[0], nodes[1]) if end == "lo" else (nodes[-1], nodes[-2])
        cell = abs(float(inner - wall))
        gap = port.y_lo - wall if end == "lo" else wall - port.y_hi
        if gap >= 0.5 * cell:
            continue
        domain = getattr(grid, "domain", None)
        planes = [float(wall)] + ([float(domain[iw])] if end == "hi" and domain is not None else [])
        if min(abs(centre - plane) for plane in planes) <= 1e-6 * cell:
            half = end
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
    half = msl_half_strip(grid, port)
    if half is None:
        return port.y_lo, port.y_hi
    centre = 0.5 * (port.y_lo + port.y_hi)
    return (centre, port.y_hi) if half == "lo" else (port.y_lo, centre)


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
