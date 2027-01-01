"""Fixed line-port geometry on a graded mesh with live interior widths."""

import jax
import numpy as np

from rfx._declarations import declaration_variant
from rfx._traced_refusal import TracedStructureRefusal
from rfx.core.jax_utils import is_tracer
from rfx.model.graded_admission import nominal_cells, traced_cell_mask
from rfx.model.graded_grid import _assert_traced_window_total


def traced_line_axes(sim):
    """Read declarations, since a compiled constant width store can also trace."""
    return tuple(axis for axis in "xyz" if is_tracer(getattr(sim, f"_d{axis}_profile")))


def line_port_layout_grid(sim, grid, *, feature):
    """Build host placement only. Keep the live grid for assembly and stepping."""
    axes = traced_line_axes(sim)
    if not axes:
        return grid
    if is_tracer(sim._dx) or is_tracer(grid.dt) or sim._dt_pin is None:
        raise TracedStructureRefusal(
            f"{feature}: a traced mesh needs concrete dx and a fixed dt= with dt_min_cell=.")
    profiles = {}
    for axis in axes:
        cells = nominal_cells(grid, axis)
        interior = traced_cell_mask(grid, axis, padded=False)
        if cells is None or interior is None or interior[0] or interior[-1]:
            raise TracedStructureRefusal(
                f"{feature}: a traced mesh needs nominal_profiles= with interior "
                f"traced_cells on {axis!r}, clear of both end cells.")
        windows = grid.traced_cells[axis]
        if isinstance(windows[0], tuple):
            ordered = sorted(windows)
            if any(left[1] > right[0] for left, right in zip(ordered, ordered[1:])):
                raise TracedStructureRefusal(
                    f"{feature}: traced_cells windows on {axis!r} must be disjoint.")
        key = f"_d{axis}_profile"
        _assert_traced_window_total(getattr(sim, key), cells, windows, axis, feature=feature)
        profiles[key] = cells
    with jax.ensure_compile_time_eval():
        layout = declaration_variant(sim, _nominal_profiles=None, **profiles)
        return layout._build_nonuniform_grid()


def admit_line_port_window(sim, grid, *, feature, protected):
    """Exclude all port metrics, in padded half-open slices, on the live grid."""
    for axis in traced_line_axes(sim):
        mask = traced_cell_mask(grid, axis)
        if mask is None or np.any(mask[protected[axis]]):
            raise TracedStructureRefusal(
                f"{feature}: nominal_profiles= must keep traced_cells on {axis!r} "
                "clear of the port, its probe planes and the connecting line.")
