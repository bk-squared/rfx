"""Realized interfaces and the declared MSL trace footprint's solved sheet edges.

A port attached to a thick conductor still supplies a declared trace plane;
this module evaluates that footprint and introduces no volume-edge model.
"""

import numpy as np

from rfx.geometry.coverage import box_axis_sheet_nodes
from rfx._internal._axis_frame import line_coordinate
from rfx.mesh_edges import edge_offsets_text, settled_offsets, solved_sheet_span
from rfx.model.sheet_surroundings import SheetSurroundings
from rfx.preflight._common import profile_boundary_cell, report_tracer_error
from rfx.preflight.msl_codes import msl_join, msl_text


def clearance_face(grid, axis_nodes, domain, dx, thick, axis, index, end, profile=None):
    """Return the interface and end cell on realized or declared coordinates.

    Without realized nodes the absorber starts at the declared domain face;
    its end cell is the declared profile's first or last cell, or scalar dx.
    Absorber thickness never enters the distance.
    """
    if axis_nodes is None:
        return (0.0 if end == "lo" else float(domain[index])), profile_boundary_cell(dx, profile, end)
    nodes = axis_nodes[index]
    pad = getattr(grid, f"pad_{axis}_{end}")
    k = int(pad) if end == "lo" else len(nodes) - int(pad) - 1
    cell = (nodes[k] - nodes[k - 1] if end == "lo" and pad
            else nodes[k + 1] - nodes[k] if end == "hi" and pad
            else nodes[1] - nodes[0] if end == "lo"
            else nodes[-1] - nodes[-2])
    return float(nodes[k]), float(cell)


def clearance_rule(realized, boundary, axis, end, height, thick, cell, end_cells):
    """Return the face's threshold and the measurement scope of its evidence."""
    scope = "" if realized else msl_text("clearance_unrealized")
    wall = getattr(getattr(boundary, axis), end)
    if wall in ("pec", "pmc") or thick <= 0:
        evidence = msl_text(
            "clearance_wall" if wall in ("pec", "pmc") else "clearance_inactive",
            wall=wall.upper(),
        )
        return 2.0 * height, msl_join(" ", (scope, evidence)) if scope else evidence
    threshold = max(end_cells / 3.0 * height, end_cells * cell)
    mesh_ratio = height / cell
    evidence = msl_text("clearance_measured")
    if abs(mesh_ratio - 3.0) > 1e-6 * 3.0:
        evidence = msl_join(" ", (evidence, msl_text(
            "clearance_unmeasured", mesh_height_ratio=mesh_ratio,
            threshold_end_cells=end_cells, end_cell_m=cell,
        )))
    return threshold, msl_join(" ", (scope, evidence)) if scope else evidence


def clearance_span(grid, nodes, axis, lo, hi, centre, domain_hi, *, offset_at=None):
    """Apply the shared sheet-edge model to the declared port footprint.

    An empty footprint retains the declared bounds; the conductor-attachment
    check reports the missing conductor independently. ``offset_at(node, side,
    width)`` gives the ``EdgeOffset`` of one end; without it both ends use the
    fixed offset. Returns the two solved edges and a phrase that names the
    offset used, "" without ``offset_at``.
    """
    footprint = box_axis_sheet_nodes(nodes, lo, hi)
    pad_lo = getattr(grid, f"pad_{axis}_lo")
    pad_hi = getattr(grid, f"pad_{axis}_hi")
    footprint[:pad_lo] = False
    if pad_hi:
        footprint[-pad_hi:] = False
    span = solved_sheet_span(
        footprint, 0, nodes, lo, hi, domain_hi,
        periodic=axis in getattr(grid, "periodic_axes", ""),
    )
    if span is None:
        return lo, hi, ""
    if offset_at is None:
        return span.lo, span.hi, ""
    line, count = np.asarray(nodes, dtype=float), len(footprint)
    periodic = axis in getattr(grid, "periodic_axes", "")

    def position(index):
        return line_coordinate(line, index, count, domain_hi) if periodic else float(line[index])

    used: list = [None, None]
    outside = [0.0, 0.0]
    for end, (node, side, free) in enumerate(((span.i0, -1, span.free_lo), (span.i1, 1, span.free_hi))):
        if free and (periodic or 0 <= node + side < len(line)):
            used[end] = offset_at(node, side, span.i1 - span.i0)
            outside[end] = abs(position(node + side) - position(node))
    used = list(settled_offsets(used, outside, hi - lo - (position(span.i1) - position(span.i0))))
    solved = [span.lo, span.hi]
    for end, (node, side) in enumerate(((span.i0, -1), (span.i1, 1))):
        if used[end] is not None:
            at = position(node)
            image = round((solved[end] - at) / domain_hi) * domain_hi if periodic else 0.
            solved[end] = image + at + side * used[end].cells * outside[end]
    return solved[0], solved[1], edge_offsets_text(*used)


def trace_edge_offset(grid, nodes, domain, assembled, axes, feed, trace):
    """The ``offset_at`` of a port's trace plane, read at its feed.

    ``axes`` are the propagation, width and normal axis indices, ``feed`` and
    ``trace`` the feed and trace plane coordinates in metres. Metal one cell
    thick or thicker above the trace plane keeps the fixed offset.
    """
    along, across, normal = axes
    periodic = tuple(name in getattr(grid, "periodic_axes", "") for name in "xyz")
    around = SheetSurroundings(
        nodes, grid.shape, periodic, domain,
        materials=None if assembled is None else assembled[1],
        metal=None if assembled is None else getattr(assembled[4], "pec_cells", None))
    plane = int(np.argmin(np.abs(np.asarray(nodes[normal], dtype=float) - trace)))
    rows = np.zeros(grid.shape[along], dtype=bool)
    rows[int(np.argmin(np.abs(np.asarray(nodes[along], dtype=float) - feed)))] = True

    def offset_at(node, side, width):
        return around.edge(across, node, side, normal, plane, rows, width=width)
    return offset_at


def trace_span(grid, nodes, domain, assembled, axes, feed, trace, centre, width):
    """The two edges of a port's trace along its width axis, and which edges they are."""
    lo, hi = centre - width / 2.0, centre + width / 2.0
    if nodes is None:
        return lo, hi, "declared trace edge"
    across = axes[1]
    lo, hi, text = clearance_span(
        grid, nodes[across], "xyz"[across], lo, hi, centre, float(domain[across]),
        offset_at=trace_edge_offset(grid, nodes, domain, assembled, axes, feed, trace))
    return lo, hi, f"solved trace edge ({text})" if text else "solved trace edge"


def strip_wall_end(grid, entry):
    """The end of the width axis whose magnetic wall halves the declared strip, or None."""
    if grid is None:
        return None
    from rfx.sources.msl_port import msl_half_strip, msl_port_from_entry
    try:
        return msl_half_strip(grid, msl_port_from_entry(entry))
    except (ValueError, TypeError, NotImplementedError) as exc:
        report_tracer_error(exc, "_check_msl_port_geometry")
        return None
