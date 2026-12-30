"""Resolve finite flux windows against the cells the monitor integrates.

Geometry-only host arithmetic shared by runners and preflight. Full-plane
``size=None`` keeps its existing runtime convention and has no finite window.
"""
from __future__ import annotations
from rfx._warning_origin import user_stacklevel

from rfx.errors import ConfigurationWarning
import warnings
from math import ulp

import numpy as np


def validate_flux_region_inputs(size, center):
    """Require exactly two finite tangential coordinates/extents."""
    result = []
    for name, value in (("size", size), ("center", center)):
        if value is None:
            result.append(None)
            continue
        array = np.asarray(value)
        if array.shape != (2,) or np.iscomplexobj(array):
            raise ValueError(f"flux monitor {name} must contain exactly two real tangential values")
        try:
            array = array.astype(float)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"flux monitor {name} must contain exactly two real tangential values") from exc
        if not np.isfinite(array).all() or (name == "size" and np.any(array <= 0)):
            raise ValueError(f"flux monitor {name} must be finite" + (" and positive" if name == "size" else ""))
        result.append(tuple(float(x) for x in array))
    return tuple(result)


def resolve_flux_axis(edges, pad_lo, center, size, *, indices=None):
    """Nearest-edge finite CELL slice, clamped to the physical interior.

    ``indices`` may supply uniform indices; both lanes use the shared tie rule.

    ``clamped_low`` and ``clamped_high`` are true only when a requested
    endpoint passes the interior boundary by more than one rounding of each
    of the centre, the size, the endpoint and the boundary.
    """
    edges = np.asarray(edges, dtype=float)
    if edges.ndim != 1 or edges.size < 2 or not np.isfinite(edges).all() or np.any(np.diff(edges) <= 0):
        raise ValueError("flux monitor needs increasing finite interior cell edges")
    try:
        size = float(size)
        center = float((edges[0] + edges[-1]) / 2 if center is None else center)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("flux monitor requires a finite center and positive finite size") from exc
    if not np.isfinite([center, size]).all() or size <= 0:
        raise ValueError("flux monitor requires a finite center and positive finite size")
    requested = (center - size / 2, center + size / 2)
    if not np.isfinite(requested).all():
        raise ValueError("flux monitor endpoints must be finite")
    if indices is None:
        from rfx._internal._grid_metric import nearest_node_index
        from rfx.geometry.rasterize_grid import _local_cell
        cells = np.diff(edges)
        indices = [nearest_node_index(edges, endpoint,
                   _local_cell(edges, cells, endpoint)) for endpoint in requested]
    lo, hi = (max(0, min(int(i), edges.size - 1)) for i in indices)
    if hi <= lo:
        raise ValueError("flux monitor resolves to a degenerate aperture with no interior cell; widen size or move center")
    roundoff = [
        .5 * ulp(center) + .25 * ulp(size) + .5 * ulp(endpoint) + .5 * ulp(float(boundary))
        for endpoint, boundary in zip(requested, (edges[0], edges[-1]))
    ]
    return dict(
        cell_slice=(int(pad_lo) + lo, int(pad_lo) + hi),
        requested_bounds_m=requested,
        realized_bounds_m=(float(edges[lo]), float(edges[hi])),
        clamped_low=bool(edges[0] - requested[0] > roundoff[0]),
        clamped_high=bool(requested[1] - edges[-1] > roundoff[1]),
    )


def flux_region_message(record):
    axes = record["tangential_axes"]
    parts = []
    for axis, requested, realized in zip(axes, record["requested_bounds_m"], record["realized_bounds_m"]):
        parts.append(f"{axis}: requested [{requested[0]:.12g}, {requested[1]:.12g}] m, "
                     f"realized [{realized[0]:.12g}, {realized[1]:.12g}] m")
    suffix = " CLAMPED to interior cells; CPML cells are excluded." if record["clamped"] else " Interior cells; endpoint snapping is included in the reported bounds."
    return (f"Flux monitor {record['name']!r}, {record['axis']} plane "
            f"requested {record['requested_coordinate_m']:.12g} m, "
            f"realized {record['realized_coordinate_m']:.12g} m: " + "; ".join(parts) + suffix)


def _region_grid(grid):
    """The mesh a finite region is laid on: the declared nominal widths where the cells are traced."""
    from rfx._traced_refusal import TracedStructureRefusal
    from rfx.model.graded_admission import nominal_cells
    fields = {}
    for axis, (store, exact) in enumerate((("dx_arr", "dx_arr_f64"), ("dy_arr", "dy_arr_f64"), ("dz", "dz_f64"))):
        if not grid.is_traced(axis):
            continue
        widths = nominal_cells(grid, axis, padded=True)
        if widths is None:
            name = "xyz"[axis]
            raise TracedStructureRefusal(
                f"A flux monitor on a mesh with traced cell widths along {name} finds its cells on the "
                f"declared nominal widths. Give Simulation(nominal_profiles={{{name!r}: widths}}), or use "
                "a concrete mesh.")
        fields.update({store: widths, exact: widths})
    return grid._replace(**fields) if fields else grid


def _refuse_moved_region(grid, axis, nodes, center, size, name):
    """Refuse a run whose mesh puts an edge of the region on another node than the nominal widths do.

    The edges are laid on the realized mesh as a concrete run lays them, its own middle for a default ``center`` and its
    own ends included. An edge midway between two nodes may take either, within the rounding of the traced widths.
    """
    from rfx._traced_check import traced_check
    from rfx._traced_refusal import TracedStructureRefusal

    widths, letter = grid._axis_store(axis), "xyz"[axis]
    pad_lo, pad_hi = (int(getattr(grid, f"pad_{letter}_{side}")) for side in ("lo", "hi"))

    def check(realized):
        realized = np.asarray(realized)
        edges = np.r_[0., np.cumsum(realized[:-1], dtype=float)]
        edges = (edges - edges[pad_lo])[pad_lo:len(realized) - pad_hi]
        middle = (edges[0] + edges[-1]) / 2 if center is None else center
        for side, node, end in zip(("low", "high"), nodes, (middle - size / 2, middle + size / 2)):
            distance = abs(edges - np.clip(end, edges[0], edges[-1]))
            now = int(np.argmin(distance))
            if distance[node] - distance[now] > 16 * np.finfo(realized.dtype).eps * edges[-1]:
                raise TracedStructureRefusal(
                    f"flux monitor {name!r}: the {side} edge of its region at {letter}={end:.9g} m is on interior node "
                    f"{node} of the declared nominal_profiles= profile, but on node {now} of the mesh the run built, so "
                    "the run would read other cells. Set nominal_profiles to the cell widths of this run, or draw the "
                    "region at the place it has now.")

    traced_check("graded mesh", f"flux region on {letter}", check, widths)


def resolve_flux_region(grid, entry, domain, *, warn=True):
    """Return a JSON-native finite-region record, or None for legacy full plane.

    On the uniform lane in 2D, the collapsed ``z`` axis is one extruded
    integration cell, not a pair of stored bounding nodes.
    """
    size, center = validate_flux_region_inputs(entry.size, getattr(entry, "center", None))
    if size is None:
        return None
    if entry.axis not in ("x", "y", "z") or not np.isfinite(entry.coordinate):
        raise ValueError("flux monitor requires a valid axis and finite coordinate")
    from rfx.geometry.rasterize_grid import coords_from_nonuniform_grid, coords_from_uniform_grid
    from rfx.nonuniform import NonUniformGrid, position_to_index

    nonuniform = isinstance(grid, NonUniformGrid)
    axis = "xyz".index(entry.axis)
    tangential = [i for i in range(3) if i != axis]
    point = tuple(float(entry.coordinate) if i == axis else 0.0 for i in range(3))
    index = int(position_to_index(grid, point)[axis] if nonuniform else grid.position_to_index(point)[axis])
    built = grid
    if nonuniform:
        grid = _region_grid(grid)
    coords = coords_from_nonuniform_grid(grid) if nonuniform else coords_from_uniform_grid(grid)
    axes = []
    for n, t in enumerate(tangential):
        letter = "xyz"[t]
        pad_lo = int(getattr(grid, f"pad_{letter}_lo"))
        pad_hi = int(getattr(grid, f"pad_{letter}_hi"))
        c = None if center is None else center[n]
        indices = None
        if nonuniform:
            edges = np.asarray(getattr(coords, letter))[pad_lo:grid.shape[t] - pad_hi]
            if letter in grid.periodic_axes:
                from rfx._internal._periodic import interval_coordinates
                edges = np.r_[edges, grid.domain[t]]
                c = grid.domain[t] / 2 if c is None else c
                interval_coordinates(grid, t, c - size[n] / 2, c + size[n] / 2)
        else:
            if getattr(grid, "is_2d", False) and t == 2:
                cells = 1
            else:
                cells = grid.shape[t] - pad_lo - pad_hi - (letter not in getattr(grid, "periodic_axes", ""))
            cell = float(grid.boundary_cell(letter, "lo"))
            edges = np.arange(cells + 1, dtype=float) * cell
            c = float(domain[t]) / 2 if c is None else c
            from rfx._internal._periodic import interval_coordinates
            interval_coordinates(grid, t, c - size[n] / 2, c + size[n] / 2)
            from rfx._internal._grid_metric import nearest_uniform_index
            indices = (nearest_uniform_index(c / cell - size[n] / (2 * cell)),
                       nearest_uniform_index(c / cell + size[n] / (2 * cell)))
        axes.append(resolve_flux_axis(edges, pad_lo, c, size[n], indices=indices))
        if nonuniform and built.is_traced(t):
            nodes = [cell - pad_lo for cell in axes[-1]["cell_slice"]]
            _refuse_moved_region(built, t, nodes, c, size[n], entry.name)
    record = dict(
        name=entry.name, axis=entry.axis, lane="nonuniform" if nonuniform else "uniform",
        requested_coordinate_m=float(entry.coordinate),
        realized_coordinate_m=float(getattr(coords, entry.axis)[index]), normal_index=index,
        tangential_axes=["xyz"[t] for t in tangential], requested_size_m=list(size),
        requested_center_m=None if center is None else list(center),
        cell_slices=[list(a["cell_slice"]) for a in axes],
        requested_bounds_m=[list(a["requested_bounds_m"]) for a in axes],
        realized_bounds_m=[list(a["realized_bounds_m"]) for a in axes],
        clamped_ends=[[a["clamped_low"], a["clamped_high"]] for a in axes],
        clamped=any(a["clamped_low"] or a["clamped_high"] for a in axes),
    )
    if warn and record["clamped"]:
        warnings.warn(flux_region_message(record), ConfigurationWarning, stacklevel=user_stacklevel())
    return record
