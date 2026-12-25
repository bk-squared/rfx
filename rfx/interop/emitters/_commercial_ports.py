"""Plan the ports of an ``rfx-design-ir/v2`` document for the CST and HFSS emitters.

``plan_ports`` reads the lumped, microstrip and waveguide ports, refuses every
other excitation, and returns the ports, the band and, where the document
defines it, the frequency grid rfx reports S on.

A lumped port runs from rfx's lower node to its upper node along +component,
whatever the sign of ``extent``, as rfx orients it
(``rfx.measurement.ports.lumped_wire_owner``). rfx's staircase PEC makes a
cell PEC when its centre lies inside a declared PEC volume
(``rfx.geometry.coverage.cell_volume_coverage``) and zeroes an E edge when one
of the four cells sharing it is PEC (``rfx.model.occupancy._edge_factors``); a
PEC sheet zeroes the edges of its nearest node plane. So the cells around a
port, sampled with rfx's own coverage, decide whether a solid meets the port
at an end node (the four beyond it) and whether it kills a port edge (the four
around that edge, ``rfx.model.lumped_stamp._wire_port_live_cells``).
The tool's end moves to the declared face of the one conductor in contact
where the port line reaches it within half a cell; every other conductor near
the node, and any on the port's own cells, is refused. So is a PEC sheet the
port line crosses at an interior node (rfx keeps an edge normal to a sheet
live) or one along the line on the port's edges or inside its span, and any
via within a cell of the port's cells: rfx samples a via whole, its pads on the
grid's whole centre line, which the cells sampled here are not. A resistive
sheet on an end node moves the end as a PEC sheet does where rfx's in-plane
rule and the declared sheet both join it to the port, and is refused where
only one of them does, on an interior node, or along the line (``_films``). A
port whose sampled cells reach past an absorbing face is refused, as is every
lumped port of a document with ``refinement``: rfx has pad or partial cells
past that face, and places ports and samples conductors on its fine grid
under refinement.

The band rule of ``waveform_band`` (f0 -/+ bandwidth*f0, the low end at least
0.02*f0) copies the openEMS emitter's ``_default_freqs``. A waveguide port
without ``freqs`` reports on linspace(freq_max/10, freq_max, n_freqs), as
``rfx.preflight.waveguide.resolve_waveguide_port_freqs`` defines it.
"""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np

from rfx.interop.emitters._commercial import (
    AXES,
    MM_PER_M,
    REFUSED_EXCITATIONS,
    TOL_MM,
    Mesh,
    Notes,
    PortPlan,
    Reader,
    SheetPlan,
    SolidPlan,
    face_name,
    inside,
    mm,
    mm3,
    triple,
)

MSL_PORT_WIDTHS = 5.0
MSL_PORT_HEIGHTS = 8.0
_CONFORMAL = ("and rfx weights PEC by Dey-Mittra conformal fill when a boundary axis is "
              "conformal, so whether it meets the port is not determined")

_COMPONENT_AXIS = {"ex": 0, "ey": 1, "ez": 2}
_DIRECTION = {"+x": (1, 0), "-x": (-1, 0), "+y": (1, 1), "-y": (-1, 1), "+z": (1, 2), "-z": (-1, 2)}


def waveform_band(rd: Reader, payload: Any, what: str, notes: Notes) -> tuple[float, float] | None:
    """Gaussian band f0 -/+ bandwidth*f0 in Hz, the low end at least 0.02*f0; None for a CW source."""
    if payload is None:
        return None
    wf = rd.mapping(payload, what)
    kind = rd.text(wf, "kind", what)
    params = rd.mapping(rd.get(wf, "params", what), f"{what}.params")
    pulse = ", ".join(f"{key}={params[key]!r}" for key in params if key not in ("f0", "bandwidth"))
    notes.not_carried.append(
        f"{what}: {pulse} scale and shape rfx's own {kind}; the tool drives the port with its own signal. "
        "S does not depend on it, a field or a far field scales with it"
    )
    if kind == "cw_source":
        return None
    if kind not in ("gaussian_pulse", "modulated_gaussian"):
        raise rd.refuse(f"{what} waveform kind {kind!r}", "unknown waveform kind")
    f0 = rd.number(params, "f0", f"{what}.params")
    bandwidth = rd.number(params, "bandwidth", f"{what}.params")
    if f0 <= 0.0 or bandwidth <= 0.0:
        raise rd.refuse(f"{what} waveform", f"f0={f0!r}, bandwidth={bandwidth!r} define no band")
    return (max(f0 - bandwidth * f0, 0.02 * f0), f0 + bandwidth * f0)


def _line_interval(solid: SolidPlan, axis: int, point: Sequence[float]) -> tuple[float, float] | None:
    """Where the line through *point* along *axis* runs inside *solid*, or None."""
    t1, t2 = [a for a in range(3) if a != axis]
    if solid.kind == "box":
        if all(solid.lo[a] - TOL_MM <= point[a] <= solid.hi[a] + TOL_MM for a in (t1, t2)):
            return (solid.lo[axis], solid.hi[axis])
        return None
    center, radius, height, along = solid.center, solid.radius, solid.height, solid.axis
    assert center is not None and radius is not None
    if solid.kind == "cylinder":
        assert height is not None and along is not None
        if along == axis:
            if sum((point[a] - center[a]) ** 2 for a in (t1, t2)) > (radius + TOL_MM) ** 2:
                return None
            return (center[axis] - height / 2.0, center[axis] + height / 2.0)
        if abs(point[along] - center[along]) > height / 2.0 + TOL_MM:
            return None
        rho2 = sum((point[a] - center[a]) ** 2 for a in (t1, t2) if a != along)
    else:
        rho2 = sum((point[a] - center[a]) ** 2 for a in (t1, t2))
    if rho2 > (radius + TOL_MM) ** 2:
        return None
    half = math.sqrt(max(radius * radius - rho2, 0.0))
    return (center[axis] - half, center[axis] + half)


def _distance(solid: SolidPlan, point: Sequence[float]) -> float:
    """Distance (mm) from *point* to the declared solid, 0 inside it."""
    if solid.kind == "box":
        return math.sqrt(sum(max(solid.lo[a] - point[a], 0.0, point[a] - solid.hi[a]) ** 2 for a in range(3)))
    center, radius = solid.center, solid.radius
    assert center is not None and radius is not None
    if solid.kind == "sphere":
        return max(math.dist(point, center) - radius, 0.0)
    along, height = solid.axis, solid.height
    assert along is not None and height is not None
    rho = math.sqrt(sum((point[a] - center[a]) ** 2 for a in range(3) if a != along))
    return math.hypot(max(rho - radius, 0.0), max(abs(point[along] - center[along]) - height / 2.0, 0.0))


def _rfx_cells(mesh: Mesh, axis: int, node: Sequence[int], first: int, last: int) -> tuple[Any, Any, list[int]]:
    """rfx's cell centres and sizes (metres) around a port, by rfx's own centre rule.

    Along *axis* the cells *first* to *last* that lie on rfx's grid; on each
    other axis the two cells that share the port's node line. Returns the
    centres, the sizes and the cell indices kept along *axis*. A cell off the
    grid lies beyond a PEC or PMC wall, where rfx reads no conductor: ``_lumped``
    refuses a port whose cells reach past an absorbing face, and ``_plan_faces``
    every periodic axis, before these cells are read.
    """
    from rfx.geometry.rasterize_grid import GridCoords, cell_centres_from_nodes

    lines: list[Any] = []
    sizes: list[Any] = []
    kept: list[int] = []
    for a in range(3):
        span = range(first, last + 1) if a == axis else range(node[a] - 1, node[a] + 1)
        cells = [(k, d) for k, d in ((k, mesh.cell(a, k)) for k in span) if d is not None]
        if a == axis:
            kept = [k for k, _ in cells]
        lines.append(np.array([mesh.node(a, k, "rfx's cells around a port") for k, _ in cells], dtype=np.float64))
        sizes.append(np.array([d for _, d in cells], dtype=np.float64))
    nodes = GridCoords(lines[0], lines[1], lines[2], (len(lines[0]), len(lines[1]), len(lines[2])))
    return cell_centres_from_nodes(nodes, tuple(sizes)), tuple(sizes), kept


def _rfx_hits(solid: SolidPlan, sampled: tuple[Any, Any, list[int]], axis: int) -> dict[int, bool]:
    """Per cell index along *axis*: whether rfx's PEC volume coverage of *solid* takes one of its sampled cells."""
    from rfx.geometry.coverage import cell_volume_coverage

    centres, sizes, kept = sampled
    mask = np.asarray(cell_volume_coverage(solid.shape, None, centres=centres, cell_sizes=sizes))
    across = mask.any(axis=tuple(a for a in range(3) if a != axis))
    return {k: bool(v) for k, v in zip(kept, across)}


def _line(mesh: Mesh, axis: int, first: int, last: int) -> tuple[list[int], Any]:
    """rfx's node indices *first* to *last* along *axis* that lie on its grid, and their coordinates (m)."""
    kept = [k for k in range(first, last + 1)
            if k >= 0 and (mesh.cell(axis, k) is not None or mesh.cell(axis, k - 1) is not None)]
    return kept, np.array([mesh.node(axis, k, "rfx's nodes around a port") for k in kept], dtype=np.float64)


def _holds(mesh: Mesh, axis: int, k: int, lo_m: float, hi_m: float) -> bool:
    """Whether node *k* along *axis* lies in a sheet's closed drawn span, by rfx's rule
    (``rfx.geometry.coverage.box_axis_sheet_nodes``)."""
    from rfx.geometry.coverage import box_axis_sheet_nodes

    kept, nodes = _line(mesh, axis, k - 1, k + 1)
    return bool(np.asarray(box_axis_sheet_nodes(nodes, lo_m, hi_m))[kept.index(k)])


def _fate(single: bool) -> str:
    if single:
        return ("rfx releases the port's one driven edge from it again "
                "(rfx.model.conductors.lumped_port_stage) and drives the port there")
    return "rfx runs the port on its live cells (rfx.model.lumped_stamp)"


def _vias(rd: Reader, where: str, mesh: Mesh, axis: int, at: Sequence[int], cells: tuple[int, int],
          items: Sequence[SolidPlan | SheetPlan]) -> None:
    """Refuse a via that comes within a cell of the cells around the port.

    rfx realizes a via whole on its cell centres (``rfx.geometry.via.Via``):
    a pad, or a barrel about one cell wide, takes the one cell layer whose
    centre is nearest it on the grid's whole centre line, a tie to the lower
    (the thin branch of ``rfx.geometry.csg.Box``). The few cells sampled
    around a port are not that line, so a via there is not decided.
    """
    from rfx.geometry.via import Via

    reach: list[tuple[float, float]] = []
    for a in range(3):
        first, last = (cells[0] - 2, cells[1] + 2) if a == axis else (at[a] - 2, at[a] + 2)
        nodes = _line(mesh, a, first, last)[1]
        reach.append((mm(nodes[0]), mm(nodes[-1])))
    for item in items:
        if not isinstance(item.shape, Via):
            continue
        lo, hi = (mm3(corner) for corner in item.shape.bounding_box())
        if all(lo[a] <= reach[a][1] + TOL_MM and hi[a] >= reach[a][0] - TOL_MM for a in range(3)):
            raise rd.refuse(where, (
                f"{item.source} is part of a via that comes within a cell of the cells around the port; "
                "rfx realizes a via whole on its cell centres, a pad, or a barrel about one cell wide, "
                "as the one cell layer nearest it on the grid's whole centre line, a tie to the lower "
                "(rfx.geometry.via.Via, rfx.geometry.csg.Box), which this emitter does not sample, so "
                "whether the via meets the port or covers a port cell is not determined"))


def _sheets(rd: Reader, where: str, mesh: Mesh, axis: int, at: Sequence[int], cells: tuple[int, int],
            ends: tuple[Sequence[float], Sequence[float]], sheets: Sequence[SheetPlan], single: bool) -> None:
    """Refuse a PEC sheet the port line crosses at an interior node, or one along the line.

    rfx puts a sheet on its nearest node plane, a tie to the lower, and zeroes
    the E edges on that plane whose two end nodes lie in its closed drawn span
    (``rfx.boundaries.pec.realized_pec_edge_masks``,
    ``rfx.geometry.coverage.box_axis_sheet_edges``); an edge normal to the
    sheet stays live. A sheet along the line that rfx puts on a port edge, that
    the tool would run along inside the span, or that rfx joins to an end node
    edge-on where the declared sheet does not reach that node, is refused.
    """
    from rfx.geometry.coverage import box_axis_sheet_edges

    i_lo, i_hi = cells
    start, stop = ends
    kept, line = _line(mesh, axis, i_lo, i_hi)
    for sh in sheets:
        if sh.resistance_ohm is not None:
            continue
        n = sh.normal
        lo_m = [v / MM_PER_M for v in sh.lo]
        hi_m = [v / MM_PER_M for v in sh.hi]
        plane = mesh.index(n, .5 * (lo_m[n] + hi_m[n]), where)
        if n == axis:
            if i_lo < plane < i_hi and all(_holds(mesh, a, at[a], lo_m[a], hi_m[a]) for a in range(3) if a != n):
                raise rd.refuse(where, (
                    f"the PEC sheet {sh.source} crosses the port line at rfx's interior node "
                    f"{mm(mesh.node(n, plane, where))!r} mm; rfx keeps the port's edges normal to a sheet "
                    "live, so in rfx the sheet floats across the port's gap, while the tool's port element "
                    "runs through the sheet, and that the tool leaves the two unjoined was not confirmed"))
            continue
        t = 3 - axis - n
        if plane != at[n] or not _holds(mesh, t, at[t], lo_m[t], hi_m[t]):
            continue
        covered = np.asarray(box_axis_sheet_edges(line, lo_m[axis], hi_m[axis]))
        dead = [k for k, hit in zip(kept, covered) if hit]
        if dead:
            a, b = (mm(mesh.node(axis, k, where)) for k in (dead[0], dead[0] + 1))
            raise rd.refuse(where, (
                f"the PEC sheet {sh.source} lies along the port line on rfx's node plane {AXES[n]} = "
                f"{mm(mesh.node(n, plane, where))!r} mm and covers the port's edge {a!r}..{b!r} mm, "
                f"which rfx's sheet zeroes; {_fate(single)}, while the tool's port would run along the sheet"))
        on_line = abs(sh.lo[n] - start[n]) <= TOL_MM
        s0, s1 = max(sh.lo[axis], start[axis]), min(sh.hi[axis], stop[axis])
        if on_line and s1 - s0 > TOL_MM:
            raise rd.refuse(where, (
                f"the PEC sheet {sh.source} lies along the port line inside the port's span, {s0!r}..{s1!r} mm, "
                "where the tool's port would run along it, while rfx's realized sheet covers none of the "
                "port's edges"))
        for k, point, edge in ((i_lo, start, sh.hi[axis]), (i_hi, stop, sh.lo[axis])):
            gap = round(abs(edge - point[axis]) if on_line else abs(sh.lo[n] - point[n]), 6)
            if _holds(mesh, axis, k, lo_m[axis], hi_m[axis]) and gap > TOL_MM:
                raise rd.refuse(where, (
                    f"rfx's realized PEC sheet {sh.source} takes the port's {'upper' if k == i_hi else 'lower'} "
                    f"end node at {point[axis]!r} mm edge-on, but the declared sheet "
                    + (f"ends {gap!r} mm from that node" if on_line else f"lies {gap!r} mm off the port line")
                    + ", so the tool's port would not meet it there"))


def _reach(mesh: Mesh, sh: SheetPlan, a: int, first: int, last: int, single: bool) -> bool | None:
    """Whether rfx joins the resistive sheet *sh*, on its node plane, to one of the nodes
    *first* to *last* along its in-plane axis *a*; None where that is not shown.

    A Leontovich sheet takes the nodes of its closed drawn span, as a PEC
    sheet does (``rfx.geometry.rasterize_grid.sheet_spec_from_shape``,
    ``rfx.geometry.coverage.box_axis_sheet_nodes``). A lossy film loads each
    tangential edge of its plane by the share of the edge's cells its
    footprint covers (``rfx.model.thin_conductors._fold_dc_plane``,
    ``rfx.model.materials.edge_coverage_weights``), so it joins a node when it
    takes a cell beside it. A Box footprint more than 1.01 cells wide takes the
    cells whose centres lie in its half-open window (``rfx.geometry.csg.Box``,
    ``rfx._internal._grid_metric.half_open_volume_mask``); that is read here on
    a uniform axis inside the domain, with no other film on the plane
    (``rfx.model.thin_conductors.separate_film_footprints``). A narrower one
    takes the cell nearest its middle, so a film more than a cell clear of the
    cells beside the nodes takes none of them.
    """
    from rfx._internal._grid_metric import half_open_volume_mask
    from rfx.geometry.coverage import box_axis_sheet_nodes

    lo_m, hi_m = sh.lo[a] / MM_PER_M, sh.hi[a] / MM_PER_M
    if not sh.dc_film:
        kept, nodes = _line(mesh, a, first - 1, last + 1)
        held = np.asarray(box_axis_sheet_nodes(nodes, lo_m, hi_m))
        return any(bool(h) for k, h in zip(kept, held) if first <= k <= last)
    far = _line(mesh, a, first - 2, last + 2)[1]
    if sh.lo[a] > mm(far[-1]) + TOL_MM or sh.hi[a] < mm(far[0]) - TOL_MM:
        return False
    cells = range(first - 1, last + 1)
    dx = mesh.dx
    if dx is None or not single or mesh.profiles[a] is not None:
        return None
    if any(mesh.cell(a, k) is None for k in cells) or sh.hi[a] - sh.lo[a] <= 1.01 * mm(dx):
        return None
    centres = np.array([mesh.node(a, k, "rfx's cells beside a port node") + dx / 2.0 for k in cells])
    return bool(np.asarray(half_open_volume_mask(centres, lo_m, hi_m, dx)).any())


def _both(first: bool | None, second: bool | None) -> bool | None:
    return False if False in (first, second) else None if None in (first, second) else True


def _join(rfx: bool | None, what: str) -> str:
    if rfx is None:
        return f"whether rfx's realized sheet reaches {what} is not determined"
    if rfx:
        return f"rfx's realized sheet reaches {what}"
    return f"the declared sheet meets {what}, which rfx's realized sheet does not reach"


def _films(rd: Reader, where: str, mesh: Mesh, axis: int, at: Sequence[int], cells: tuple[int, int],
           ends: tuple[Sequence[float], Sequence[float]], sheets: Sequence[SheetPlan]) -> list[tuple[float, str]]:
    """The resistive sheets rfx and the tool both join to a port's end node, for the end rule.

    rfx puts a lossy film or a Leontovich sheet on the node nearest its
    mid-plane, a tie to the lower (``rfx.model.thin_conductors.dc_film_plane``,
    ``rfx.geometry.rasterize_grid.sheet_spec_from_shape``), and loads the
    tangential E edges of that plane that ``_reach`` reads. A sheet on an end
    node that rfx joins to the port and whose declared footprint holds the
    port line is returned, so the end moves to it as to a PEC sheet; one that
    only one of them joins there, or whose join in rfx is not shown, is
    refused. So is one on an interior node, or on a node plane through the
    line, that either joins to the port: rfx keeps the port's edges normal to
    a sheet live and loads the sheet's edges at the port's nodes, while the
    tool's port element runs through or along the sheet.
    """
    i_lo, i_hi = cells
    start, stop = ends
    joined: list[tuple[float, str]] = []
    for sh in sheets:
        if sh.resistance_ohm is None:
            continue
        n = sh.normal
        plane = mesh.index(n, .5 * (sh.lo[n] + sh.hi[n]) / MM_PER_M, where)
        single = [s.dc_film and s.normal == n
                  and mesh.index(n, .5 * (s.lo[n] + s.hi[n]) / MM_PER_M, where) == plane
                  for s in sheets].count(True) == 1
        name = f"{'lossy film' if sh.dc_film else 'Leontovich sheet'} {sh.source}"
        u, v = [a for a in range(3) if a != n]
        if n != axis:
            t = 3 - axis - n
            if plane != at[n]:
                continue
            node = mm(mesh.node(n, plane, where))
            rfx =_both(_reach(mesh, sh, t, at[t], at[t], single), _reach(mesh, sh, axis, i_lo, i_hi, single))
            tool = (abs(sh.lo[n] - start[n]) <= TOL_MM and sh.lo[t] - TOL_MM <= start[t] <= sh.hi[t] + TOL_MM
                    and sh.lo[axis] <= stop[axis] + TOL_MM and sh.hi[axis] >= start[axis] - TOL_MM)
            if tool or rfx is not False:
                raise rd.refuse(where, (
                    f"the {name} lies along the port line on rfx's node plane {AXES[n]} = {node!r} mm, and "
                    f"{_join(rfx, 'the port line')}; rfx loads the E edges of that plane the sheet covers, the "
                    "port's own edges where it covers the line, while the tool's port element runs along the "
                    "sheet, and that the two agree there was not confirmed"))
            continue
        if not i_lo <= plane <= i_hi:
            continue
        node = mm(mesh.node(n, plane, where))
        rfx = _both(_reach(mesh, sh, u, at[u], at[u], single), _reach(mesh, sh, v, at[v], at[v], single))
        tool = all(sh.lo[a] - TOL_MM <= start[a] <= sh.hi[a] + TOL_MM for a in (u, v))
        if rfx is False and not tool:
            continue
        if i_lo < plane < i_hi:
            raise rd.refuse(where, (
                f"the {name} lies on rfx's node plane {AXES[n]} = {node!r} mm, an interior node of the port, "
                f"and {_join(rfx, 'the port line there')}; rfx keeps the port's edges normal to the sheet live "
                "and loads the sheet's edges at that node, while the tool's port element runs through the "
                f"sheet at {sh.lo[n]!r} mm, and that the two agree there was not confirmed"))
        if rfx and tool:
            joined.append((sh.lo[n], name))
            continue
        end = f"{where}, {'upper' if plane == i_hi else 'lower'} end at {node!r} mm"
        if rfx is None:
            raise rd.refuse(end, (
                f"the {name} lies on rfx's node plane at the port's end node, and whether rfx's realized "
                "film reaches the port there is not determined: rfx loads its edges by the cells its "
                "footprint covers, read here only on a uniform in-plane mesh inside the domain, for a "
                "footprint more than a cell wide and no other film on that plane"))
        raise rd.refuse(end, (
            f"rfx puts the {name} on the port's end node at {node!r} mm and joins it to the port there, "
            "but the declared sheet does not reach the port line, so the tool's port would not meet it"
            if rfx else
            f"the declared {name} holds the port line, but rfx's realized sheet on the port's end node at "
            f"{node!r} mm does not reach the port there, so the two disagree on whether the port ends on it"))
    return joined


def _span(rd: Reader, where: str, mesh: Mesh, axis: int, cells: tuple[int, int], span: tuple[float, float],
          pec: Sequence[tuple[SolidPlan, tuple[float, float] | None, dict[int, bool]]], single: bool) -> None:
    """Refuse a declared PEC solid on the port's own cells or inside its span along the port line."""
    lo, hi = span
    for solid, chord, hits in pec:
        dead = [k for k in range(*cells) if hits.get(k)]
        if dead:
            a, b = (mm(mesh.node(axis, k, where)) for k in (dead[0], dead[0] + 1))
            raise rd.refuse(where, (
                f"{solid.source} covers rfx's port cell {a!r}..{b!r} mm (a cell sharing the "
                f"port's edge there has its centre inside it), so rfx zeroes that edge; {_fate(single)}, "
                "while the tool's port has no such cell"))
        if (chord is not None and chord[0] >= lo - TOL_MM and chord[1] <= hi + TOL_MM
                and min(chord[1], hi) - max(chord[0], lo) > TOL_MM):
            raise rd.refuse(where, (
                f"{solid.source} lies on the port line inside the port's span, {chord[0]!r}.."
                f"{chord[1]!r} mm; the tool's port would run through it, while no centre of "
                "rfx's cells around the port's edges lies inside it"))


def _end(rd: Reader, where: str, upper: bool, point: Sequence[float], axis: int,
         halves: tuple[float, float], pec: Sequence[tuple[SolidPlan, tuple[float, float] | None, bool]],
         planes: Sequence[tuple[float, str]], conformal: bool, moves: list[str]) -> float:
    """The tool's endpoint at one end of a lumped port, decided by rfx's staircase PEC at its node.

    *pec* holds each declared PEC solid, the port line's chord through it
    and whether the centre of one of rfx's four cells beyond the node lies
    inside it; *planes* the sheets normal to the port that hold its line,
    each named with its kind (PEC sheets by their declared footprint,
    resistive sheets where ``_films`` finds rfx joins them too); *halves* half
    the cell inside the port and half the cell beyond the node (mm). An offset
    is a declared face's distance beyond the node, negative inside the port.
    """
    sign = 1.0 if upper else -1.0
    node = point[axis]
    half_in, half_out = halves
    found: list[tuple[float, str]] = []
    problems: list[str] = []
    for solid, chord, beyond in pec:
        name = solid.source
        s: float | None = None
        if chord is not None and sign * ((chord[1] if upper else chord[0]) - node) > TOL_MM:
            s = sign * ((chord[0] if upper else chord[1]) - node)
        gap = round(abs(s) if s is not None else _distance(solid, point), 6)
        if s is not None and abs(s) <= TOL_MM and (beyond or conformal):
            found.append((0.0, f"conductor {name}"))
        elif conformal:
            if beyond or (s is not None and s <= 2.0 * half_out + TOL_MM):
                problems.append(f"{name} lies {gap!r} mm from the node, within a cell, {_CONFORMAL}")
        elif s is not None and min(abs(s - half_out), abs(s + half_in)) <= TOL_MM:
            problems.append(
                f"the declared face of {name} lies {gap!r} mm from the node, exactly half a cell, on "
                "rfx's cell centre, where whether rfx's cell is conductor rests on rfx's tie convention "
                "for that shape rather than on the geometry; the tool's end is not decided on such a tie")
        elif s is not None and s < -half_in:
            problems.append(f"{name} covers the port line for {gap!r} mm inside the node, more than "
                            "half the port's end cell")
        elif beyond and s is not None and s < half_out:
            found.append((s, f"conductor {name}"))
        elif beyond:
            problems.append(
                f"rfx's cell centres beyond the node lie inside {name}, so rfx's conductor meets the "
                "port there, but the port line misses its declared surface within half a cell "
                f"({gap!r} mm away)")
        elif s is not None and s < half_out:
            problems.append(
                f"the port line meets the declared surface of {name} {gap!r} mm from the node, but "
                "no centre of rfx's cells beyond the node lies inside it, so rfx leaves a gap there "
                "that the tool's port would close")
    for plane, name in planes:
        off = sign * (plane - node)
        half = half_out if off > 0 else half_in
        if abs(off) > max(half_in, half_out) + TOL_MM:
            continue
        if abs(off) <= TOL_MM:
            found.append((0.0, name))
        elif conformal and abs(off) <= 2.0 * half + TOL_MM:
            problems.append(f"the {name} lies {round(abs(off), 6)!r} mm from the node, {_CONFORMAL}")
        elif abs(abs(off) - half) <= TOL_MM or (off < 0 and abs(off) > half):
            problems.append(f"the {name} lies {round(abs(off), 6)!r} mm from the node, where "
                            "rfx's nearest-node snap ties or puts it inside the port")
        elif abs(off) < half:
            found.append((off, name))
    if problems:
        raise rd.refuse(where, "; ".join(problems))
    if len({round(o, 6) for o, _ in found}) > 1:
        listed = "; ".join(f"{n} at {node + sign * o!r} mm" for o, n in found)
        raise rd.refuse(where, (
            f"more than one declared conductor meets the port at the node in rfx ({listed}), so "
            "the face the tool's port ends on is not determined"))
    if not found or abs(found[0][0]) <= TOL_MM:
        return node
    offset, name = found[0]
    face = node + sign * offset
    moves.append(
        f"{where}: rfx's realized {name} meets the port at the node; its declared face is "
        f"{round(abs(offset), 6)!r} mm away and the tool port is "
        f"{'extended' if offset > 0 else 'shortened'} to it at {face!r} mm"
    )
    return face


def _moved(point: tuple[float, float, float], axis: int, value: float) -> tuple[float, float, float]:
    out = list(point)
    out[axis] = value
    return triple(out)


def _lumped(rd: Reader, raw: Any, k: int, number: int, mesh: Mesh, domain, faces, solids, sheets,
            conformal: bool, notes: Notes):
    what = f"excitations.lumped_ports[{k}]"
    entry = rd.mapping(raw, what)
    position = rd.vector(entry, "position", what, 3)
    component = rd.text(entry, "component", what)
    impedance = rd.number(entry, "impedance", what)
    extent = rd.optional_number(entry, "extent", what)
    radius = rd.optional_number(entry, "radius", what) if "radius" in entry else None
    excite = rd.flag(entry, "excite", what)
    direction = rd.get(entry, "direction", what)
    shift = rd.get(entry, "reference_plane_cells", what)
    terminates = rd.get(entry, "terminates", what)
    if rd.flag(entry, "allow_in_absorber", what):
        notes.not_carried.append(
            f"{what}.allow_in_absorber = True: a permission rfx asks for; the tool holds the port where it was declared"
        )
    band = waveform_band(rd, rd.get(entry, "waveform", what), f"{what}.waveform", notes)
    if component not in _COMPONENT_AXIS:
        raise rd.refuse(f"{what}.component {component!r}", "expected 'ex', 'ey' or 'ez'")
    if radius is not None:
        raise rd.refuse(
            f"{what} wire port of radius {radius!r} m",
            "rfx's finite-radius wire port is a sub-cell wire model; the meaning "
            "of the tool's port radius was not confirmed to be the same",
        )
    if shift is not None:
        raise rd.refuse(
            f"{what}.reference_plane_cells = {shift!r}",
            "rfx shifts this port's reference plane by whole cells along its "
            "direction; the tool's lumped port has no reference-plane shift",
        )
    if impedance <= 0.0:
        raise rd.refuse(f"{what}.impedance = {impedance!r}", "a port needs a positive impedance")
    axis = _COMPONENT_AXIS[component]
    first = mesh.index(axis, position[axis], what)
    second = first + 1 if extent is None else mesh.index(axis, position[axis] + extent, what)
    i_lo, i_hi = min(first, second), max(first, second)
    if i_lo == i_hi:
        raise rd.refuse(f"{what} extent {extent!r} m", "the port snaps to zero length")
    start = [mesh.snap(a, position[a], what) for a in range(3)]
    stop = list(start)
    start[axis] = mesh.node(axis, i_lo, what)
    stop[axis] = mesh.node(axis, i_hi, what)
    start_mm, stop_mm = mm3(start), mm3(stop)
    if not (inside(start_mm, start_mm, domain) and inside(stop_mm, stop_mm, domain)):
        raise rd.refuse(f"{what} endpoints {start_mm}..{stop_mm} mm", "the port leaves the domain")
    from rfx.geometry.via import Via

    label = f"lumped port {number} ({what})"
    at = [mesh.index(a, position[a], what) for a in range(3)]
    for a in range(3):
        for cell, side in zip((i_lo - 1, i_hi) if a == axis else (at[a] - 1, at[a]), (0, 1)):
            if mesh.cell(a, cell) is None and faces[face_name(a, side)] == "absorbing":
                raise rd.refuse(label, (
                    f"the cells rfx samples around the port reach past the absorbing face {face_name(a, side)}, "
                    "where rfx continues its grid into the absorber pad, whose cells can hold the conductors "
                    "drawn to that face, and ends an axis that is not a whole number of cells with a "
                    "partial cell (rfx.geometry.coverage.box_axis_volume); this emitter samples no cell there"))
    _vias(rd, label, mesh, axis, at, (i_lo, i_hi), [*solids, *sheets])
    sampled = _rfx_cells(mesh, axis, at, i_lo - 1, i_hi)
    pec = [(s, _line_interval(s, axis, start_mm), _rfx_hits(s, sampled, axis))
           for s in solids if s.is_pec and s.shape is not None and not isinstance(s.shape, Via)]
    _span(rd, label, mesh, axis, (i_lo, i_hi), (start_mm[axis], stop_mm[axis]), pec, extent is None)
    _sheets(rd, label, mesh, axis, at, (i_lo, i_hi), (start_mm, stop_mm), sheets, extent is None)
    planes = [(sh.lo[axis], f"PEC sheet {sh.source}") for sh in sheets if sh.resistance_ohm is None
              and sh.normal == axis
              and all(sh.lo[a] - TOL_MM <= start_mm[a] <= sh.hi[a] + TOL_MM for a in range(3) if a != axis)]
    planes += _films(rd, label, mesh, axis, at, (i_lo, i_hi), (start_mm, stop_mm), sheets)
    moves: list[str] = []
    ends: list[float] = []
    for upper, point, k_in, k_out in ((False, start_mm, i_lo, i_lo - 1), (True, stop_mm, i_hi - 1, i_hi)):
        cell_in, cell_out = mesh.cell(axis, k_in), mesh.cell(axis, k_out)
        halves = (0.0 if cell_in is None else mm(cell_in) / 2.0, 0.0 if cell_out is None else mm(cell_out) / 2.0)
        ends.append(_end(rd, f"{label}, {'upper' if upper else 'lower'} end at {point[axis]!r} mm", upper,
                         point, axis, halves, [(s, chord, hits.get(k_out, False)) for s, chord, hits in pec],
                         planes, conformal, moves))
    tool_start, tool_stop = _moved(start_mm, axis, ends[0]), _moved(stop_mm, axis, ends[1])
    normal = None
    if isinstance(direction, str) and direction in _DIRECTION and _DIRECTION[direction][1] != axis:
        normal = _DIRECTION[direction][1]
    width_axis = next(a for a in range(3) if a != axis and a != normal)
    width = mm(mesh.node(width_axis, mesh.index(width_axis, position[width_axis], what) + 1, what)
               - mesh.snap(width_axis, position[width_axis], what))
    notes.approx.append(
        f"{label}: rfx's port runs between its nodes {list(start_mm)} and {list(stop_mm)} mm, "
        f"ordered along +{component[1]} as rfx orients it; the tool's port runs {list(tool_start)} "
        f"to {list(tool_stop)} mm" + (", an end moved to a declared face as listed next" if moves else "")
    )
    notes.approx.extend(moves)
    if direction is not None or terminates:
        notes.not_carried.append(
            f"{what}: direction={direction!r}, terminates={terminates!r} are rfx's "
            "one-sided port and conductor-termination bookkeeping; the tool's port "
            "is the element between the two endpoints"
        )
    port = PortPlan(
        number=number, name=f"P{number}", family="lumped", excite=excite,
        impedance_ohm=impedance, start=tool_start, stop=tool_stop, width_axis=width_axis,
        width=width, line_start=tool_start, line_stop=tool_stop, mode="lumped",
    )
    return port, (band if excite else None)


def _pec_covers(solids, sheets, z: float, ranges: dict[int, tuple[float, float]]) -> bool:
    def spans(lo, hi):
        return all(lo[a] <= r0 + TOL_MM and hi[a] >= r1 - TOL_MM for a, (r0, r1) in ranges.items())
    for s in solids:
        if s.is_pec and s.kind == "box" and s.lo[2] - TOL_MM <= z <= s.hi[2] + TOL_MM and spans(s.lo, s.hi):
            return True
    for s in sheets:
        if s.resistance_ohm is None and s.normal == 2 and abs(s.lo[2] - z) <= TOL_MM and spans(s.lo, s.hi):
            return True
    return False


def _msl(rd: Reader, raw: Any, k: int, number: int, mesh: Mesh, domain, faces, solids, sheets, notes: Notes):
    what = f"excitations.msl_ports[{k}]"
    entry = rd.mapping(raw, what)
    name = rd.text(entry, "name", what)
    position = rd.vector(entry, "position", what, 3)
    width_m = rd.number(entry, "width", what)
    height_m = rd.number(entry, "height", what)
    direction = rd.text(entry, "direction", what)
    impedance = rd.number(entry, "impedance", what)
    excite = rd.flag(entry, "excite", what)
    mode = rd.text(entry, "mode", what)
    for key in ("n_probe_offset", "n_probe_spacing", "n_probes"):
        rd.integer(entry, key, what)
    eps_sub = rd.get(entry, "eps_r_sub", what)
    terminates = rd.get(entry, "terminates", what)
    band = waveform_band(rd, rd.get(entry, "waveform", what), f"{what}.waveform", notes)
    if direction not in ("+x", "-x", "+y", "-y"):
        raise rd.refuse(f"{what}.direction {direction!r}", "rfx's microstrip port runs along x or y")
    sign, p = _DIRECTION[direction]
    t = 1 - p
    side = 0 if sign > 0 else 1
    face = face_name(p, side)
    face_mm = 0.0 if side == 0 else domain[p]
    feed = mm(mesh.snap(p, position[p], what))
    c, w, zg, h = mm(position[t]), mm(width_m), mm(position[2]), mm(height_m)
    run = (min(face_mm, feed), max(face_mm, feed))
    strip = _pec_covers(solids, sheets, zg + h, {p: run, t: (c - w / 2.0, c + w / 2.0)})
    ground = (faces["zmin"] == "pec" and abs(zg) <= TOL_MM) or _pec_covers(
        solids, sheets, zg, {p: run, t: (c - w / 2.0, c + w / 2.0)})
    if not (strip and ground):
        raise rd.refuse(
            f"microstrip port {name!r}",
            f"the tool's port sits on the domain face {face}, so the strip (at "
            f"z = {zg + h!r} mm) and its ground (at z = {zg!r} mm) must run as PEC "
            f"from that face to the feed plane at {feed!r} mm; the document's "
            "geometry does not show both, so de-embedding to the feed plane would "
            "not be along a uniform line",
        )
    lo = [0.0, 0.0, 0.0]
    hi = [0.0, 0.0, 0.0]
    lo[p] = hi[p] = face_mm
    lo[t] = max(c - MSL_PORT_WIDTHS * w / 2.0, 0.0)
    hi[t] = min(c + MSL_PORT_WIDTHS * w / 2.0, domain[t])
    lo[2] = zg
    hi[2] = min(zg + MSL_PORT_HEIGHTS * h, domain[2])
    line_start = list(lo)
    line_start[t] = c
    line_stop = list(line_start)
    line_stop[2] = zg + h
    notes.approx.append(
        f"microstrip port {number} ({name}): the tool's port is on face {face}, a "
        f"rectangle {MSL_PORT_WIDTHS!r} strip widths wide and {MSL_PORT_HEIGHTS!r} "
        "substrate heights tall from the ground (clipped to the domain); the tool "
        "solves its quasi-TEM mode there and de-embeds "
        f"{abs(feed - face_mm)!r} mm along the line to rfx's feed plane at {feed!r} mm. "
        f"Both renormalize to {impedance!r} ohm, but from different line impedances: "
        "the tool from its 2-D port solution, rfx from its closed-form "
        "Hammerstad-Jensen impedance (rfx.sparams.msl). rfx launches its "
        f"{mode!r} profile and fits waves on its probe ladder"
    )
    notes.not_carried.append(
        f"{what}: n_probe_offset, n_probe_spacing, n_probes and eps_r_sub={eps_sub!r} "
        "are rfx's extraction ladder and source estimate, terminates="
        f"{terminates!r} its conductor-termination bookkeeping; the tool reads "
        "the substrate and the line from the geometry"
    )
    port = PortPlan(
        number=number, name=f"P{number}", family="msl", excite=excite, impedance_ohm=impedance,
        face=face, rect_lo=triple(lo), rect_hi=triple(hi), deembed=abs(feed - face_mm),
        line_start=triple(line_start), line_stop=triple(line_stop), mode="quasi-TEM", reference_mm=feed,
    )
    return port, (band if excite else None)


def _waveguide(rd: Reader, raw: Any, k: int, number: int, mesh: Mesh, domain, faces,
               walls: dict[int, tuple[float, float]], freq_max: float, notes: Notes):
    what = f"excitations.waveguide_ports[{k}]"
    entry = rd.mapping(raw, what)
    name = rd.text(entry, "name", what)
    x_position = rd.number(entry, "x_position", what)
    direction = rd.text(entry, "direction", what)
    m, n = rd.index_pair(entry, "mode", what)
    mode_type = rd.text(entry, "mode_type", what)
    n_modes = rd.integer(entry, "n_modes", what)
    preset = rd.get(entry, "calibration_preset", what)
    reference = rd.optional_number(entry, "reference_plane", what)
    probe_plane = rd.optional_number(entry, "probe_plane", what)
    ref_offset = rd.integer(entry, "ref_offset", what)
    f0 = rd.optional_number(entry, "f0", what)
    bandwidth = rd.number(entry, "bandwidth", what)
    freqs = rd.get(entry, "freqs", what)
    profile = rd.text(entry, "mode_profile", what)
    amplitude = rd.number(entry, "amplitude", what)
    probe_offset = rd.integer(entry, "probe_offset", what)
    n_freqs = rd.integer(entry, "n_freqs", what)
    waveform = rd.text(entry, "waveform", what)
    notes.not_carried.append(
        f"{what}: amplitude={amplitude!r}, probe_offset={probe_offset!r}, "
        f"ref_offset={ref_offset!r}, waveform={waveform!r}, f0={f0!r}, bandwidth={bandwidth!r} are rfx's "
        "source scaling, measuring planes and source pulse; S does not depend on the "
        "amplitude, the tool sets its own excitation, and ref_offset moves the "
        "reported plane only with calibration_preset='measured'"
    )
    if direction not in _DIRECTION:
        raise rd.refuse(f"{what}.direction {direction!r}", "expected one of +x, -x, +y, -y, +z, -z")
    sign, axis = _DIRECTION[direction]
    u, v = [a for a in range(3) if a != axis]
    if rd.get(entry, f"{AXES[axis]}_range", what) is not None:
        notes.not_carried.append(
            f"{what}.{AXES[axis]}_range: a range along the port's own normal, "
            "which the port aperture does not use"
        )
    spans: list[tuple[float, float]] = []
    for a in (u, v):
        if rd.get(entry, f"{AXES[a]}_range", what) is None:
            spans.append((0.0, domain[a]))
        else:
            s0, s1 = rd.vector(entry, f"{AXES[a]}_range", what, 2)
            spans.append((mm(s0), mm(s1)))
    for i, a in enumerate((u, v)):
        full = abs(spans[i][0]) <= TOL_MM and abs(spans[i][1] - domain[a]) <= TOL_MM
        if full and "absorbing" in (faces[face_name(a, 0)], faces[face_name(a, 1)]):
            raise rd.refuse(
                f"waveguide port {name!r} spanning the absorbing {AXES[a]} faces",
                "rfx keeps electric walls there for a guide whose boundary was "
                "not declared or whose provenance is unknown "
                "(rfx.boundaries.features, rfx.boundaries.serialization), and "
                "the document does not record which, so the realized wall "
                "cannot be shown",
            )
    a_len = spans[0][1] - spans[0][0]
    b_len = spans[1][1] - spans[1][0]
    fundamental = mode_type == "TE" and (((m, n) == (1, 0) and a_len > b_len + TOL_MM)
                                         or ((m, n) == (0, 1) and b_len > a_len + TOL_MM))
    if n_modes != 1 or not fundamental:
        raise rd.refuse(
            f"waveguide port {name!r} mode {mode_type}{m}{n} (n_modes={n_modes})",
            "the tool numbers its port modes by cutoff and this emitter asks for "
            "one; only the fundamental TE mode of a rectangular aperture with "
            "unequal sides maps one to one",
        )
    side = 0 if sign > 0 else 1
    face = face_name(axis, side)
    if faces[face] != "absorbing":
        raise rd.refuse(
            f"waveguide port {name!r} backing onto a {faces[face]} face",
            "rfx's port backs onto an absorber; the tool's port on that face "
            "would replace the wall that reflects behind rfx's source plane",
        )
    i_src = mesh.index(axis, x_position, what)
    source = mesh.node(axis, i_src, what)
    if probe_plane is not None:
        raise rd.refuse(
            f"waveguide port {name!r} with probe_plane={probe_plane!r}",
            "rfx reports transmission at a separate probe plane on its two-port "
            "path and refuses probe_plane in its S-matrix "
            "(rfx.sparams._waveguide_stages); the tool's S-matrix has one "
            "reference plane per port",
        )
    if reference is not None:
        ref_m, label = reference, "reference_plane"
    elif preset == "measured":
        ref_m, label = mesh.node(axis, i_src + sign * ref_offset, what), "measured (source + ref_offset cells)"
    else:
        ref_m, label = source, "snapped source plane"
    face_mm = 0.0 if side == 0 else domain[axis]
    ref_mm = mm(ref_m)
    lo = [0.0, 0.0, 0.0]
    hi = [0.0, 0.0, 0.0]
    lo[axis] = hi[axis] = face_mm
    lo[u], hi[u] = spans[0]
    lo[v], hi[v] = spans[1]
    line_start = list(lo)
    line_stop = list(lo)
    if (m, n) == (1, 0):
        line_start[u] = line_stop[u] = 0.5 * (spans[0][0] + spans[0][1])
        line_start[v], line_stop[v] = spans[1]
    else:
        line_start[v] = line_stop[v] = 0.5 * (spans[1][0] + spans[1][1])
        line_stop[u], line_start[u] = spans[0]

    def bounded(i: int, a: int) -> bool:
        lo_a, hi_a = walls.get(a, (0.0, domain[a]))
        return (abs(spans[i][0] - lo_a) <= TOL_MM and abs(spans[i][1] - hi_a) <= TOL_MM
                and faces[face_name(a, 0)] == faces[face_name(a, 1)] == "pec")

    if not (bounded(0, u) and bounded(1, v)):
        notes.approx.append(
            f"waveguide port {number} ({name}): the aperture is not bounded by the "
            "domain's electric walls; the tool solves the mode of whatever "
            "cross-section the geometry gives on its face, rfx imposes the "
            f"TE{m}{n} profile of the aperture rectangle"
        )
    notes.approx.append(
        f"waveguide port {number} ({name}): the tool's port is on face {face} and "
        f"de-embeds {abs(ref_mm - face_mm)!r} mm to rfx's reported plane at "
        f"{ref_mm!r} mm ({label}); exact only if the guide is uniform over that "
        f"length. Mode TE{m}{n} solved by the tool's 2-D port solver (rfx: "
        f"{profile!r} profile); S is power-wave normalized to the mode, as rfx's is"
    )
    if freqs is not None:
        values = rd.array(freqs, f"{what}.freqs")
    elif n_freqs > 1:
        first_f = freq_max / 10.0
        values = tuple(first_f + (freq_max - first_f) * j / (n_freqs - 1) for j in range(n_freqs))
    else:
        values = (freq_max / 10.0,) if n_freqs == 1 else ()
    port = PortPlan(
        number=number, name=f"P{number}", family="waveguide", excite=True, impedance_ohm=None,
        face=face, rect_lo=triple(lo), rect_hi=triple(hi), deembed=abs(ref_mm - face_mm),
        line_start=triple(line_start), line_stop=triple(line_stop), mode=f"TE{m}{n}", reference_mm=ref_mm,
    )
    return port, values


def _check_magnetic_walls(rd: Reader, doc: dict) -> None:
    from rfx.boundaries.pmc import magnetic_image_faces, refuse_waveguide_pmc
    from rfx.boundaries.wall_ports import _impedance_port_walls, _microstrip_walls, drive_beside_a_port_wall
    from rfx.interop._design import simulation_from_design

    try:
        sim = simulation_from_design(doc)
        refuse_waveguide_pmc(sim)
        mixed = drive_beside_a_port_wall(sim)
        grid = sim._build_realized_grid()
        faces = magnetic_image_faces(sim._boundary_spec.pmc_faces(), grid.shape, sim._periodic_flags())
        ports = [(f"lumped_ports[{i}]", _impedance_port_walls(grid, faces, entry))
                 for i, entry in enumerate(sim._ports) if entry.is_port]
        ports.extend((f"msl_ports[{i}]", _microstrip_walls(grid, entry))
                     for i, entry in enumerate(sim._msl_ports))
    except (ValueError, NotImplementedError) as exc:
        raise rd.refuse("ports with PMC boundaries", str(exc)) from exc
    if mixed:
        raise rd.refuse("ports on and off a PMC wall", mixed)
    for label, walls in ports:
        if walls:
            raise rd.refuse(f"excitations.{label} on PMC face {', '.join(sorted(walls))}",
                            "rfx includes the mirrored current. This exporter cannot represent the "
                            "partial port and its impedance. Model the full structure")


def plan_ports(rd: Reader, doc: dict, mesh: Mesh, domain, faces: dict[str, str],
               solids: Sequence[SolidPlan], sheets: Sequence[SheetPlan],
               walls: dict[int, tuple[float, float]], freq_max: float, notes: Notes,
               ) -> tuple[tuple[PortPlan, ...], tuple[float, float] | None, tuple[float, ...] | None]:
    """The ports, the band they set, and the frequencies rfx reports S on where the document fixes them."""
    ex = rd.mapping(rd.get(doc, "excitations", "document"), "excitations")
    for key, reason in REFUSED_EXCITATIONS.items():
        if rd.listing(rd.get(ex, key, "excitations"), f"excitations.{key}"):
            raise rd.refuse(f"excitations.{key}", reason)
    if rd.get(ex, "tfsf", "excitations") is not None:
        raise rd.refuse(
            "excitations.tfsf (TFSF plane-wave source)",
            "rfx's TFSF injects on a box with its own phase reference and "
            "incident-field subtraction; the CST PlaneWave and HFSS plane-wave "
            "phase-origin properties were not confirmed from vendor documentation, "
            "so the same direction, polarization and phase reference cannot be shown",
        )
    lumped = rd.listing(rd.get(ex, "lumped_ports", "excitations"), "excitations.lumped_ports")
    msl = rd.listing(rd.get(ex, "msl_ports", "excitations"), "excitations.msl_ports")
    guides = rd.listing(rd.get(ex, "waveguide_ports", "excitations"), "excitations.waveguide_ports")
    families = [f for f, items in (("lumped", lumped), ("msl", msl), ("waveguide", guides)) if items]
    if len(families) > 1:
        raise rd.refuse(
            f"ports of mixed families {families}",
            "rfx forms the S-matrix of one port family per run, so the "
            "normalization of a mixed matrix has no rfx reference",
        )
    if lumped and rd.get(doc, "refinement", "document") is not None:
        raise rd.refuse(
            "excitations.lumped_ports on a refined mesh (refinement)",
            "rfx stamps lumped and wire ports on the subgrid's fine indices and samples the "
            "conductors at its fine cell centres (rfx.runners.subgridded), while this emitter reads "
            "each port's nodes and the conductors meeting it on the coarse grid and does not rebuild "
            "the fine grid, so the port rfx realizes is not determined",
        )
    if families and "pmc" in faces.values():
        _check_magnetic_walls(rd, doc)
    planned: list[tuple[PortPlan, tuple[float, float] | None]] = []
    for k, raw in enumerate(lumped):
        planned.append(_lumped(rd, raw, k, len(planned) + 1, mesh, domain, faces, solids, sheets,
                               bool(walls), notes))
    for k, raw in enumerate(msl):
        planned.append(_msl(rd, raw, k, len(planned) + 1, mesh, domain, faces, solids, sheets, notes))
    grid: set[float] = set()
    for k, raw in enumerate(guides):
        port, values = _waveguide(rd, raw, k, len(planned) + 1, mesh, domain, faces, walls, freq_max, notes)
        grid.update(values)
        planned.append((port, (min(values), max(values)) if values else None))
    bands = [band for _, band in planned if band is not None]
    band = (min(lo for lo, _ in bands), max(hi for _, hi in bands)) if bands else None
    return tuple(port for port, _ in planned), band, (tuple(sorted(grid)) if grid else None)
