"""Admission of waveguide mesh deformations on fixed measurement cells."""
from contextvars import ContextVar
from functools import wraps
from typing import NoReturn

import numpy as np

from rfx._traced_refusal import TracedStructureRefusal
from rfx.core.jax_utils import is_tracer
from rfx.model.graded_admission import host_cells, traced_cell_mask

_flux_entry: ContextVar[bool | None] = ContextVar("waveguide_flux_mesh_entry", default=None)


def flux_mesh_entry(function):
    """Scope mesh admission to this calculator, restoring it even on refusal."""
    @wraps(function)
    def wrapped(sim, *args, **kwargs):
        token = _flux_entry.set(kwargs.get("normalize", False) == "flux")
        try:
            return function(sim, *args, **kwargs)
        finally:
            _flux_entry.reset(token)
    return wrapped


def admit_traced_window(sim, traced, prefix):
    """Separate run/forward (None) from flux (True) and other calculators (False)."""
    def refuse(reason: str) -> NoReturn:
        raise TracedStructureRefusal(f"{prefix}: {reason}; declare nominal_profiles= "
                                    "with a fixed-total interior x window.")

    if _flux_entry.get() is None:
        return _admit_translation(sim, traced, prefix)
    if not _flux_entry.get():
        refuse("traced waveguide meshes require compute_waveguide_s_matrix(normalize='flux'); "
               "normalize=True/False remain refused")
    if traced != ["x"] or any(e.direction[1] != "x" for e in sim._waveguide_ports):
        refuse("only port-normal x cell widths may be traced; transverse y/z and scalar dx are refused")
    grid = sim._build_nonuniform_grid()
    if is_tracer(grid.dt):
        refuse("the time step follows the traced cells; pin it with dt= and dt_min_cell=")
    mask = traced_cell_mask(grid, "x")
    if mask is None:
        refuse("the traced x axis needs a declared traced_cells window")
    interior = traced_cell_mask(grid, "x", padded=False)
    if interior[0] or interior[-1]:
        refuse("traced_cells touches an interior end copied into CPML pads")
    widths = host_cells(grid, "x")
    from rfx.geometry.rasterize_grid import _axis_node_positions
    from rfx.model.graded_grid import _nearest_on_line
    nodes = _axis_node_positions(widths, grid.pad_x_lo)
    for entry in sim._waveguide_ports:
        source = _nearest_on_line(nodes, widths, entry.x_position)
        sign = 1 if entry.direction.startswith("+") else -1
        planes = [source, source + sign * entry.ref_offset,
                  source + sign * entry.probe_offset]
        for coordinate in (entry.reference_plane, entry.probe_plane):
            if coordinate is not None:
                planes.append(_nearest_on_line(nodes, widths, coordinate))
        lo, hi = max(0, min(planes) - 1), min(len(mask), max(planes) + 2)
        if np.any(mask[lo:hi]):
            refuse(f"window overlaps source/probe/reference plane cells of waveguide port {entry.name!r}")
    from rfx.model.graded_grid import _assert_traced_window_total
    _assert_traced_window_total(sim._dx_profile, grid.nominal_cells["x"],
                                grid.traced_cells["x"], "x")


def _admit_translation(sim, traced, prefix):
    """Translate every guide between two windows with fixed combined length.

    The check constrains primals. Supply equal and opposite total tangents
    to move the aperture without stretching the domain.
    """
    from rfx.model.graded_grid import _assert_traced_window_total
    from rfx.model.waveguide_modes import _node_span_to_cell_span
    from rfx.runners.nonuniform import _range_to_slice_nu

    def refuse(reason: str) -> NoReturn:
        raise TracedStructureRefusal(f"{prefix}: run()/forward() {reason}")

    if len(traced) != 1 or traced[0] == "dx":
        refuse("require one traced transverse profile and concrete scalar dx")
    axis = traced[0]
    if any(e.direction[1] == axis for e in sim._waveguide_ports):
        refuse("require motion transverse to every port, not along its normal")
    grid = sim._build_nonuniform_grid()
    if is_tracer(grid.dt):
        refuse("require a fixed time step with dt= and dt_min_cell=")
    windows = (grid.traced_cells or {}).get(axis)
    if not windows or len(windows) != 2 or not isinstance(windows[0], tuple):
        refuse("require nominal_profiles= with two transverse traced_cells windows")
    left, right = sorted(windows)
    widths = grid.nominal_cells[axis]
    if left[0] == 0 or right[1] == len(widths):
        refuse("cannot move an interior end copied into CPML pads")
    pad = getattr(grid, f"pad_{axis}_lo")
    for entry in sim._waveguide_ports:
        span, _ = _range_to_slice_nu(grid, axis, getattr(entry, f"{axis}_range"))
        lo, hi = _node_span_to_cell_span(span)
        if left[1] + pad >= lo or right[0] + pad <= hi:
            refuse(f"require windows straddling the aperture of {entry.name!r} "
                   "with at least one fixed cell on each side at source, reference and probe")
    _assert_traced_window_total(getattr(sim, f"_d{axis}_profile"), widths,
                                windows, axis, combined=True)


def host_index(grid, axis, position):
    """Physical node lookup for a fixed guide plane; concrete lookup unchanged."""
    if not hasattr(grid, "is_traced") or not grid.is_traced(axis):
        return grid.index_of(axis, position)
    from rfx.geometry.rasterize_grid import _axis_node_positions
    from rfx.model.graded_grid import DECLARED_SPAN_TOL_M, _nearest_on_line, interior_cells
    from rfx.model.graded_admission import refuse_window_cells
    ax = "xyz"[axis] if isinstance(axis, int) else axis
    widths = host_cells(grid, axis)
    pad_lo, pad_hi = (getattr(grid, f"pad_{ax}_{side}") for side in ("lo", "hi"))
    nodes = _axis_node_positions(widths, pad_lo)[pad_lo:len(widths) - pad_hi]
    if not nodes[0] - DECLARED_SPAN_TOL_M <= position <= nodes[-1] + DECLARED_SPAN_TOL_M:
        raise ValueError(f"waveguide ports: coordinate {position} outside nominal_profiles= {ax!r} interior")
    cells = interior_cells(widths, pad_lo, pad_hi, periodic=ax in grid.periodic_axes)
    index = _nearest_on_line(nodes, cells, position) + pad_lo
    refuse_window_cells(grid, axis, slice(max(0, index - 1), index + 1), "waveguide ports")
    return index
