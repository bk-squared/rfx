"""Host geometry of a coax feed on a locally uniform part of a graded grid."""

import numpy as np

from rfx.errors import RfxUnsupported
from rfx.model.graded_grid import NonUniformGrid, position_to_index


def _drawn_width(width):
    """A float32 profile holds 0.0005 as 0.00050000002, also after a cast; read the decimal it was drawn with."""
    single = np.float32(width)
    return float(str(single)) if float(single) == float(width) else float(width)


class CoaxMesh:
    """Feed pitch for TEM and the load, with physical nodes on the whole grid."""

    def __init__(self, grid, port, sim):
        self.live = grid
        self.sim = sim
        if any(grid.is_traced(a) for a in "xyz"):
            if sim is not None:
                from .line_port_mesh import line_port_layout_grid
                grid = line_port_layout_grid(sim, grid, feature="add_coaxial_port()")
            else:
                from .graded_grid import host_nominal_grid
                from .graded_admission import traced_cell_mask
                if any(grid.is_traced(a) and traced_cell_mask(grid, a) is None for a in "xyz"):
                    from rfx._traced_refusal import TracedStructureRefusal
                    raise TracedStructureRefusal("add_coaxial_port(): need nominal_profiles and traced_cells")
                import jax
                with jax.ensure_compile_time_eval():
                    grid = host_nominal_grid(grid)
        self.grid = grid
        centre = position_to_index(grid, port.position)
        self.dx = _drawn_width(grid.cells(0)[centre[0]])

    def __getattr__(self, name):
        return getattr(self.grid, name)

    def position_to_index(self, point):
        return position_to_index(self.grid, point)


def feed_mesh(grid, port, sim=None):
    if not isinstance(grid, NonUniformGrid):
        return grid
    return CoaxMesh(grid, port, sim)


def transverse_coordinates(grid, axis, *, centres):
    """Preserve the closed form for constant axes, including half-cell ties."""
    pad = grid.axis_pads[axis]
    if not isinstance(grid, CoaxMesh) or grid.is_constant(axis):
        width = grid.cells(axis)[0] if isinstance(grid, CoaxMesh) else grid.dx
        return (np.arange(grid.shape[axis]) - pad + (0.5 if centres else 0.0)) * float(width)
    from rfx.geometry.rasterize_grid import _axis_node_positions
    widths = grid.cells(axis)
    nodes = _axis_node_positions(widths, pad)
    return nodes + widths * 0.5 if centres else nodes


def check_feed(grid, port, shell, ref, far):
    """Include the line, cap, pin extension, plane ladder and both TEM sheets."""
    if not isinstance(grid, CoaxMesh):
        return
    from .coax_line import coax_pin_cells
    top = port.face == 'top'
    tip = ref + (-1 if top else 1) * coax_pin_cells(port.pin_length, grid.dx)
    spans = {a: slice(int(idx.min()), int(idx.max()) + 1)
             for a, idx in zip('xy', np.nonzero(shell))}
    spans['z'] = slice(max(0, tip if top else far - 1), far + 1 if top else tip)
    if grid.sim is not None and any(grid.live.is_traced(a) for a in 'xyz'):
        from .line_port_mesh import admit_line_port_window
        protected = {a: slice(max(0, s.start - 1), s.stop + 1) for a, s in spans.items()}
        admit_line_port_window(grid.sim, grid.live, feature="add_coaxial_port()", protected=protected)
    from rfx._internal._grid_metric import DECLARED_SPAN_TOL_M
    tolerance = max(DECLARED_SPAN_TOL_M, 4 * np.finfo(np.float32).eps * grid.dx)
    for axis, span in spans.items():
        cells = grid.cells(axis)[span]
        bad = np.flatnonzero(np.abs(cells - grid.dx) > tolerance)
        if bad.size:
            i = int(bad[0])
            raise RfxUnsupported(
                f'add_coaxial_port(): graded {axis} cell {span.start + i} inside the feed '
                f'has width {cells[i]} m; need equal cells of {grid.dx} m over the '
                'pin, shell, line, cap and voltage planes')


def admit_traced_coax(sim):
    """Check a traced footprint before host-side stub and metal inspection."""
    from rfx.core.jax_utils import is_tracer
    if not any(is_tracer(getattr(sim, f"_d{a}_profile")) for a in 'xyz'):
        return
    from .coax_line import coax_port_layout
    port = sim._coaxial_ports[0]
    grid = feed_mesh(sim._build_nonuniform_grid(), port, sim)
    pads = tuple(getattr(grid, f'pad_{a}_{s}') for a in 'xyz' for s in ('lo', 'hi'))
    coax_port_layout(grid, port, absorber_pads=pads, ntff=sim._ntff, freq_max=sim._freq_max)
