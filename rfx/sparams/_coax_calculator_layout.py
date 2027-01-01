"""Physical coax calculator frames, admission and exact feed indices."""
from dataclasses import dataclass
import numpy as np

from rfx.errors import RfxRefusal, RfxUnsupported
from rfx.grid import C0
from rfx.model.coax_line import coax_shield_gap_cells, coax_source_node
from rfx.model.coax_planes import coax_plane_rule, coax_freq_min, layout_kappa, PTFE_EPS_R


def probe_count_12(value):
    """Admit only the twelve-plane fit whose layout budget was measured."""
    if value is not None and (isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value != 12):
        raise RfxRefusal('coaxial line: probe_count must be 12; omit probe_count to use the physical layout')
    return 12


def _minimum(value, minimum, name):
    if value is None:
        return minimum
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < minimum:
        raise RfxRefusal(f'coaxial line: {name} must be an integer at least {minimum}; omit {name} to use the physical layout')
    return int(value)


def _permittivity(grid, port, eps_scale, low, high, behind):
    from rfx.measurement.msl_planes import readable_values
    if eps_scale is None:
        return PTFE_EPS_R
    values = readable_values(eps_scale)
    if values is None:
        raise RfxUnsupported('coaxial line: eps_scale under jax.jit has no readable primal; pass a concrete uniform eps_scale')
    if values.ndim > np.ndim(eps_scale):
        raise RfxUnsupported('coaxial line: eps_scale under jax.vmap is unsupported; pass a concrete uniform eps_scale')
    if values.ndim:
        try:
            values = np.broadcast_to(values, grid.shape)
        except ValueError as error:
            raise RfxRefusal('coaxial line: eps_scale must be scalar or grid-shaped') from error
        from rfx.model.coax_stamp import coax_cross_section
        fill = (coax_cross_section(grid, port.position[:2], port.outer_radius)
                & ~coax_cross_section(grid, port.position[:2], port.pin_radius))
        wall = values[:, :, behind][fill]
        values = values[:, :, low:high + 1][fill]
    else:
        wall = values
    if values.size == 0 or not np.all(np.isfinite(values)) or np.any(values <= 0) or not np.all(values == values.flat[0]):
        raise RfxUnsupported('coaxial line: spatially non-uniform or nonpositive eps_scale on coax line cells; pass a uniform positive eps_scale')
    if not (np.all(wall == 1) or np.all(wall == values.flat[0])):
        raise RfxUnsupported('coaxial line: eps_scale on the cells behind the feed resistor changes the capacitance '
                             'its load is matched to; leave it 1 there or give it the value of the line')
    return PTFE_EPS_R * float(values.flat[0])


def _rule(grid, port, freq_max, tolerance, spacing, eps_scale, low, high, behind):
    if not grid.is_constant(2):
        raise RfxUnsupported('coaxial line: non-uniform z cells are unsupported')
    declared = port.layout_tolerance
    if tolerance is None:
        tolerance = declared
    elif tolerance != declared:
        raise RfxRefusal(f'coaxial line: layout_tolerance={tolerance!r} differs from the port declaration {declared!r}; '
                         'declare it once on add_coaxial_port')
    dz = float(grid.dx)
    eps_r = _permittivity(grid, port, eps_scale, low, high, behind)
    args = dict(inner_radius=port.pin_radius, outer_radius=port.outer_radius,
        eps_r=eps_r, dz=dz, freq_max=freq_max, freq_min=port.freq_min,
        kappa=layout_kappa(tolerance), tolerance=tolerance)
    rule = coax_plane_rule(**args)
    count = _minimum(spacing, rule.spacing_cells, 'probe_spacing_cells')
    if spacing is not None:
        from rfx.model.waveguide_modes import PortMedium, guided_dispersion
        wave = guided_dispersion(np.float64(freq_max), 0., medium=PortMedium(eps_r=eps_r),
                                 dt=float(grid.dt), dx=dz, _table=True)
        largest = int(np.ceil(np.pi / (float(wave.beta.real) * dz)) - 1)
        if count > largest:
            raise RfxRefusal(f'coaxial line: probe_spacing_cells must be at most {largest} at freq_max '
                             f'{freq_max / 1e9:.6g} GHz; at {count} the planes stand half a wavelength of the mesh '
                             'or more apart, and the fit exchanges the incident and the reflected wave')
        phase_cell = 2 * np.pi * freq_max * np.sqrt(eps_r) / C0 * dz
        rule = coax_plane_rule(**dict(args, kappa=count * phase_cell))
    return rule


def _shortfall(cells, dz):
    if cells > 0:
        raise RfxRefusal(f'coaxial line: lengthen the line by {cells} cells ({cells * dz * 1e3:.6g} mm), or raise freq_min=')


@dataclass(frozen=True)
class CalculatorLayout:
    """One shielded cap, trimmed feed, exact source and ascending ladder."""
    cap: int
    feed: int
    source: int
    planes: tuple
    rule: object


def calculator_end(grid, port, *, face, cap, freq_max, layout_tolerance,
                   probe_count=None, probe_start_cells=None, probe_spacing_cells=None,
                   eps_scale=None, reference=None, opposite=None):
    """Resolve a reference-origin reflection ladder or a source-origin end ladder.

    eps_scale is read from the first cell in front of the feed resistor. Of the
    magnetic wall behind it only the first cell counts, whose permittivity the
    resistor's own edges read.
    """
    probe_count_12(probe_count)
    direction = -1 if face == 'top' else 1
    setback = coax_shield_gap_cells(port.outer_radius, grid.dx) + 1
    source = coax_source_node(cap, face, grid.pad_z_lo, setback=setback)
    feed = cap + direction * (1 + setback)
    first = feed if direction > 0 else feed - 1
    behind = first - direction
    low, high = sorted((first, reference if reference is not None else first))
    rule = _rule(grid, port, freq_max, layout_tolerance, probe_spacing_cells, eps_scale, low, high, behind)
    start = _minimum(probe_start_cells, rule.start_cells if reference is not None else rule.clearance_cells, 'probe_start_cells')
    if reference is not None:
        planes = tuple(reference - direction * (start + k * rule.spacing_cells) for k in range(12))
        _shortfall(max(rule.min_line_cells - abs(cap - reference),
            rule.clearance_cells - direction * (planes[-1] - source)), grid.dx)
    else:
        planes = tuple(source + direction * (start + k * rule.spacing_cells) for k in range(12))
        if opposite is not None:
            _shortfall(rule.start_cells - direction * (opposite - planes[-1]), grid.dx)
    if reference is None:
        inner = planes[-1] + direction * rule.start_cells
        low, high = sorted((first, inner))
        _permittivity(grid, port, eps_scale, low, high, behind)
    return CalculatorLayout(cap, feed, source, tuple(sorted(planes)), rule)


def reflection_layout(grid, port, freq_max, *, dut_offset_cells, layout_tolerance,
                      probe_count, probe_start_cells, probe_spacing_cells, eps_scale):
    reference = grid.pad_z_lo + int(dut_offset_cells)
    end = calculator_end(grid, port, face='top', cap=grid.shape[2]-grid.pad_z_hi-2,
        freq_max=freq_max, layout_tolerance=layout_tolerance, reference=reference,
        probe_count=probe_count, probe_start_cells=probe_start_cells,
        probe_spacing_cells=probe_spacing_cells, eps_scale=eps_scale)
    return reference, end


def two_port_layout(grid, port, freq_max, **kwargs):
    low, high = grid.pad_z_lo + 2, grid.shape[2] - grid.pad_z_hi - 2
    top = calculator_end(grid, port, face='top', cap=high, opposite=low, freq_max=freq_max, **kwargs)
    bottom = calculator_end(grid, port, face='bottom', cap=low, opposite=high, freq_max=freq_max, **kwargs)
    _shortfall(bottom.planes[-1] - top.planes[0] + 1, grid.dx)
    return top, bottom
