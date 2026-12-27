"""The part of a cross-section through which the power of one microstrip line is counted."""
import numpy as np

from rfx.errors import RfxRefusal
from rfx.measurement.port_span import FIELD_REACH, chambers, connected, conducting_edges, grid_nodes
from rfx.probes.refplane import _plane_section


def _extent(rows, nodes, period):
    """The two ends of a conductor on the ``rows`` of its section, unwrapped at the widest gap of a periodic axis."""
    if period is None or len(rows) == 1:
        return nodes[rows[0]], nodes[rows[-1]]
    at = nodes[rows]
    widest = int(np.argmax(np.append(np.diff(at), at[0] + period - at[-1])))
    return (at[0], at[-1]) if widest == len(rows) - 1 else (at[widest + 1], at[widest] + period)


def _distance(at, extent, period):
    """Distance to a strip, including its nearest periodic image."""
    low, high = extent
    offset = at - (low + high) / 2
    if period:
        offset = (offset + period / 2) % period - period / 2
    return np.maximum(0., np.abs(offset) - (high - low) / 2)


def _rectangles(mask, nodes, grid, metal, plane):
    """Tile the measurement cells with disjoint rectangles, leaving a full plane unwindowed."""
    y, z = (at[getattr(grid, f"pad_{a}_lo"):len(at) - getattr(grid, f"pad_{a}_hi")] for a, at in zip("yz", nodes))
    j, k = grid.pad_y_lo, grid.pad_z_lo
    mask = mask[j:j + len(y) - 1, k:k + len(z) - 1]
    if mask.all():
        return None
    x, y_edge, z_edge = (edge[plane] for edge in metal)
    solid = x & np.roll(x, -1, 0)
    solid &= np.roll(solid, -1, 1)
    for axis, edge in enumerate((z_edge, y_edge)):
        solid &= edge & np.roll(edge, -1, axis)
    if (mask | solid[j:j + len(y) - 1, k:k + len(z) - 1]).all():
        return None
    cuts = np.r_[0, np.flatnonzero(np.diff(mask, axis=0).any(axis=1)) + 1, len(mask)]
    pieces = []
    for a, b in zip(cuts, cuts[1:]):
        for c, d in np.flatnonzero(np.diff(mask[a], prepend=False, append=False)).reshape(-1, 2):
            pieces.append(dict(size=(y[b] - y[a], z[d] - z[c]), center=((y[b] + y[a]) / 2, (z[d] + z[c]) / 2)))
    return pieces


def power_windows(sim, entries, spans, trace_planes, edges, grid):
    """Divide each chamber halfway between the port strips that actually cross the probe plane."""
    periodic = sim._periodic_flags()
    metal = conducting_edges(grid, edges, periodic)
    coordinates, periods = grid_nodes(grid)
    nodes, period = coordinates[1], periods[1]
    centres = (nodes[1:] + nodes[:-1]) / 2
    slack = 1e-6 * min(np.diff(nodes))
    seeds = [(at.get("j_substrate", at["j_centre"]), low - 1) for at, (low, _) in zip(spans, trace_planes, strict=True)]
    sheets = {}
    windows = []
    for p, (port, at) in enumerate(zip(entries, spans, strict=True)):
        plane = at["i_feed"] + (1 if port.direction[0] == "+" else -1) * int(port.n_probe_offset)
        rooms = chambers(metal, 0, plane, periodic)
        mask = rooms == rooms[seeds[p]]
        label = _plane_section(metal, plane, (0, 1, 2), periodic).label
        own = label[at["j_centre"], trace_planes[p][0]]
        extent = _extent(np.flatnonzero((label == own).any(axis=1)), nodes, period)
        distance = _distance(centres, extent, period)
        for q, other in enumerate(spans):
            if q == p or rooms[seeds[q]] != rooms[seeds[p]]:
                continue
            k = trace_planes[q][0]
            if k not in sheets:
                sheets[k] = connected([np.asarray(m, bool)[:, :, k] for m in edges[:2]], periodic[:2])
            sheet = sheets[k]
            crossing = sheet[plane] == sheet[other["i_feed"], other["j_centre"]]
            for name in np.unique(label[crossing, k]):
                if name in (0, own):
                    continue
                neighbour = _extent(np.flatnonzero((label == name).any(axis=1)), nodes, period)
                gap = _distance(sum(extent) / 2, neighbour, period) - (extent[1] - extent[0]) / 2
                if gap < 2 * FIELD_REACH * port.height * (1 - 1e-6):
                    raise RfxRefusal(
                        f"compute_mixed_s_matrix: the strips of the microstrip ports {port.name!r} and "
                        f"{entries[q].name!r} are {1e3 * max(0., gap):.3g} mm apart at the first probe of "
                        f"{port.name!r}, less than {2 * FIELD_REACH:.0f} board heights. "
                        "Move the ports farther apart, or use magnitude_channel='wave'.")
                mask &= (distance <= _distance(centres, neighbour, period) + slack)[:, None]
        windows.append(_rectangles(mask, coordinates[1:], grid, metal, plane))
    return windows
