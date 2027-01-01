"""Build one stamped coax section with independently driven line ends."""

from dataclasses import dataclass
from typing import Any, NamedTuple

from .coax_admission import refuse_magnetic_bore
from .coax_mesh import check_feed, feed_mesh
from rfx.model.coax_stamp import (
    build_coaxial_tem_plane_source_specs,
    coax_cross_section,
    coax_pin_cross_section,
    coax_tube_cells,
    coaxial_impedance_scale,
    scale_coaxial_impedance,
    stamp_coaxial_annular_resistor,
    stamp_coaxial_feed_match,
    stamp_coaxial_line,
)


def coax_shield_gap_cells(outer_radius_m, dx_m):
    """Ceil the decimal representation ratio exactly, with two fill cells minimum."""
    from fractions import Fraction
    from math import ceil
    return max(2, ceil(Fraction(str(float(outer_radius_m))) / Fraction(str(float(dx_m)))))


def coax_pin_cells(pin_length_m, dx_m):
    """Round the decimal representation ratio exactly, with half ties to even."""
    from fractions import Fraction
    if not float(pin_length_m) >= 0:
        raise ValueError(f'add_coaxial_port(): pin_length must be zero or positive, got {pin_length_m}')
    return int(round(Fraction(str(float(pin_length_m))) / Fraction(str(float(dx_m)))))


def coax_source_node(far_index, face, pad_z_lo, *, setback):
    """Place a source with exact parity in the cap's inward direction."""
    if face == 'top':
        n = far_index - 3 - pad_z_lo
        return pad_z_lo + n - n % 2 - setback
    if face == 'bottom':
        n = far_index + 3 - pad_z_lo
        return pad_z_lo + n + n % 2 + setback
    raise ValueError("face must be 'top' or 'bottom'")


@dataclass(frozen=True)
class CoaxLineEnd:
    """A calculator's realized feed, source descriptor and voltage ladder.

    source_index is the actual TEM plane, including the descriptor's historical
    half-cell rounding. The descriptor carries the face and waveform without
    requiring a dependency on the calculator or source descriptor class.
    """

    feed_index: int
    source_index: int
    plane_indices: tuple[int, ...]
    feed_impedance: float
    port: Any
    shielded: bool = True


class CoaxLineEndResult(NamedTuple):
    """One end's source, measurement indices and realized TEM impedance."""

    source_spec: Any
    plane_indices: tuple[int, ...]
    z_tem_ohm: float


class CoaxLineResult(NamedTuple):
    """Stamped section and conductor entities before kernel realization."""

    materials: Any
    pec_cells: Any
    conductor_entities: list
    shell_inner_radius: float
    ends: tuple[CoaxLineEndResult, ...]


def build_coax_line(
    grid, materials, *, center_xy, pin_radius, outer_radius,
    z_lo_index, z_hi_index, ends, n_steps, field_scale,
    finish_line=None, stamp_line=stamp_coaxial_line,
    stamp_resistor=stamp_coaxial_annular_resistor,
    build_source=build_coaxial_tem_plane_source_specs, fill_admitted=False,
):
    """Stamp a common line, shield declared ends, then build feeds and sources.

    Shielded ends retain the extremity cell as a PEC cap and leave
    max(2, ceil(outer_radius / dx)) fill cells between it and the pin.
    A magnetic wall closes the tube half a cell behind their feed resistor.
    The fill then takes the drawn line's impedance from the stairs of the mesh
    (:func:`rfx.model.coax_stamp.scale_coaxial_impedance`), loads and sources included.
    A declared permeability in the tube is refused here, unless the caller read its own materials
    (``fill_admitted``) and gives probe values to find the cells that the line writes.
    Open ends retain the calculators' original masks and entity inventory.

    finish_line(materials, shell_inner_radius, pec_cells, impedance_scale) returns
    materials and PEC cells after calculator-owned DUT termination or junction splicing.
    It runs after all feed stamps and before source construction, preserving
    the source's view of the complete conductor mask. Optional operations
    retain the calculators' established instrumentation seams; model callers
    use the model-layer defaults. Axial placement remains caller-owned.
    """
    ends = tuple(ends)
    entities = []
    materials, shell_inner, pec_cells = stamp_line(
        grid, materials, center_xy=center_xy, z_lo_index=z_lo_index,
        z_hi_index=z_hi_index, pin_radius=pin_radius, outer_radius=outer_radius,
        realized_entities=entities,
    )
    tube = coax_tube_cells(grid, center_xy, shell_inner, z_lo_index, z_hi_index)
    if not fill_admitted:
        refuse_magnetic_bore(materials.mu_r, tube)
    for end in ends:
        if end.shielded:
            from rfx.model.coax_shield import shield_coax_end
            materials, pec_cells, entities = shield_coax_end(
                grid, materials, pec_cells, entities, end=end, center_xy=center_xy,
                outer_radius=outer_radius, z_lo_index=z_lo_index, z_hi_index=z_hi_index)
    section = ends[0].source_index if ends else (z_lo_index + z_hi_index) // 2
    scale = coaxial_impedance_scale(grid, center_xy, pin_radius, section, shell_inner, pec_cells)
    for end in ends:
        materials = stamp_resistor(
            grid, materials, center_xy=center_xy, z_index=end.feed_index,
            pin_radius=pin_radius, outer_radius=outer_radius,
            target_impedance=end.feed_impedance * scale, shell_inner_radius=shell_inner,
            pec_cell_mask=pec_cells,
        )
        if end.shielded:
            materials = stamp_coaxial_feed_match(
                grid, materials, center_xy=center_xy, z_index=end.feed_index,
                toward_line=-1 if end.port.face == 'top' else 1,
                outer_radius=shell_inner)
    materials = scale_coaxial_impedance(materials, scale, tube, pec_cells)
    if finish_line is not None:
        materials, pec_cells = finish_line(materials, shell_inner, pec_cells, scale)
    built_ends = []
    for end in ends:
        spec = build_source(
            grid=grid, port=end.port, n_steps=int(n_steps),
            plane_axial_index=end.source_index, field_scale=float(field_scale),
            magnetic_ratio=1.0, shell_inner_radius=shell_inner,
            pec_cell_mask=pec_cells, impedance_scale=scale,
        )
        built_ends.append(CoaxLineEndResult(spec, end.plane_indices, spec.z_tem_ohm))
    return CoaxLineResult(materials, pec_cells, entities, shell_inner, tuple(built_ends))


@dataclass(frozen=True)
class CoaxPortLayout:
    """Inclusive conductor cells and realized node indices for one port."""

    z_lo_index: int
    z_hi_index: int
    feed_index: int
    source_index: int
    plane_indices: tuple[int, ...]
    reference_index: int


def coax_port_layout(grid, port, *, absorber_pads, ntff=None, freq_max):
    """Lay out the locally uniform port behind its declared reference node.

    Pads are the six per-face cell counts in x-lo, x-hi, y-lo, y-hi,
    z-lo, z-hi order. A bottom line is a node mirror, including its
    cell ownership, of the corresponding top line. Twelve voltage planes
    follow the physical higher-mode budget and a shielded feed end.
    """
    import numpy as np
    from rfx.errors import RfxUnsupported
    from rfx.model.coax_stamp import SHELL_THICKNESS_M
    grid = feed_mesh(grid, port)
    dx = float(grid.dx)
    room: list[tuple[str, float]] = []
    for axis, name in enumerate('xy'):
        low, high = absorber_pads[2 * axis:2 * axis + 2]
        span = grid.node_of(axis, grid.shape[axis] - 1 - high)
        room.extend(((f'{name}-lo', port.position[axis]), (f'{name}-hi', span - port.position[axis])))
    face, clearance = min(room, key=lambda item: item[1])
    available = clearance - port.outer_radius - dx
    if available < dx:
        raise RfxUnsupported(
            f'add_coaxial_port(): {face} absorber leaves {available / dx:.2f} wall cells '
            'after keeping 1 cell of vacuum; needs at least 1 wall cell')
    radius = port.outer_radius + min(SHELL_THICKNESS_M, available)
    coax_pin_cross_section(grid, port.position[:2], port.pin_radius)
    shell = (coax_cross_section(grid, port.position[:2], radius)
             & ~coax_cross_section(grid, port.position[:2], port.outer_radius))
    indices = np.nonzero(shell)
    for axis, name in enumerate('xy'):
        low, high = absorber_pads[2 * axis:2 * axis + 2]
        if not indices[axis].size:
            raise RfxUnsupported('add_coaxial_port(): shell realizes 0 cells; needs at least 1 wall cell')
        first, last = int(indices[axis].min()), int(indices[axis].max()) + 1
        for face, gap in ((f'{name}-lo', first - low), (f'{name}-hi', grid.shape[axis] - 1 - high - last)):
            if gap < 1:
                raise RfxUnsupported(f'add_coaxial_port(): shell is {gap} cells from the {face} absorber; needs at least 1 cell of vacuum')
        if ntff is not None and (grid.node_of(axis, first) < ntff[0][axis] or grid.node_of(axis, last) > ntff[1][axis]):
            raise RfxUnsupported('add_coaxial_port(): NTFF box must contain the realized shell')
    ref = int(grid.position_to_index(port.position)[2])
    dz = float(grid.dx)
    direction = 1 if port.face == 'top' else -1
    far = (grid.shape[2] - int(absorber_pads[5]) - 2 if direction == 1
           else int(absorber_pads[4]) + 1)
    if ntff is not None:
        lo, hi = ntff[:2]
        bound = int(grid.position_to_index(hi if direction == 1 else lo)[2]) - 2 * direction
        far = min(far, bound) if direction == 1 else max(far, bound)
        for axis in (0, 1):
            if not (lo[axis] < port.position[axis] - port.outer_radius
                    and hi[axis] > port.position[axis] + port.outer_radius):
                raise RfxUnsupported('add_coaxial_port(): NTFF box must contain the shell')
        tip = port.position[2] - direction * port.pin_length
        if not lo[2] <= tip <= hi[2] or not lo[2] <= port.position[2] <= hi[2]:
            raise RfxUnsupported('add_coaxial_port(): NTFF box must contain the reference and pin')
    distance = direction * (far - ref)
    from .coax_planes import coax_plane_rule, layout_kappa
    check_feed(grid, port, shell, ref, far)
    tolerance = port.layout_tolerance
    rule = coax_plane_rule(inner_radius=port.pin_radius, outer_radius=port.outer_radius,
        eps_r=2.1, dz=dz, freq_max=freq_max, freq_min=port.freq_min,
        kappa=layout_kappa(tolerance), tolerance=tolerance)
    gap = coax_shield_gap_cells(port.outer_radius, dz)
    setback = gap + 1
    source = coax_source_node(far, port.face, grid.pad_z_lo, setback=setback)
    planes = tuple(ref + direction * (rule.start_cells + rule.spacing_cells * k) for k in range(12))
    shortfall = max(rule.min_line_cells - distance,
                    rule.clearance_cells - direction * (source - planes[-1]))
    if shortfall > 0:
        from .coax_planes import shorter_line_frequency
        low = port.freq_min or freq_max / 10
        better = shorter_line_frequency(rule, inner_radius=port.pin_radius, outer_radius=port.outer_radius,
            eps_r=2.1, dz=dz, freq_min=low, kappa=layout_kappa(tolerance), tolerance=tolerance)
        advice = '' if better is None else (
            f' With Simulation(freq_max={better[0]:.3g}) and freq_min={low:.6g} it needs {better[1] * dz * 1e3:.4g} mm on these cells.')
        raise RfxUnsupported(
            f'add_coaxial_port(): domain too short; needs at least {rule.min_line_cells} line cells; lengthen the '
            f'line by {shortfall} cells ({shortfall * dz * 1e3:.6g} mm), or raise freq_min=. '
            f'The line needs {rule.min_line_cells * dz * 1e3:.4g} mm at freq_max={freq_max:.6g}; '
            f'{11 * rule.spacing_cells * dz * 1e3:.4g} mm of it hold the twelve voltage planes that separate the two waves.{advice}')
    return CoaxPortLayout(ref if direction == 1 else far - 1,
                          far if direction == 1 else ref - 1,
                          far - direction * (1 + setback), source, planes, ref)


def build_coax_port_line(grid, materials, port, *, absorber_pads, ntff=None, freq_max,
                         n_steps, finish_line=None):
    """Build the single uniform port with the calculator's feed and TEM drive."""
    from rfx.sources.coaxial_port import coaxial_tem_characteristic_impedance
    grid = feed_mesh(grid, port)
    layout = coax_port_layout(grid, port, absorber_pads=absorber_pads, ntff=ntff, freq_max=freq_max)
    end = CoaxLineEnd(layout.feed_index, layout.source_index, layout.plane_indices,
                      float(coaxial_tem_characteristic_impedance(
                          port.pin_radius, port.outer_radius)), port, shielded=True)
    try:
        line = build_coax_line(grid, materials, center_xy=port.position[:2],
            pin_radius=port.pin_radius, outer_radius=port.outer_radius,
            z_lo_index=layout.z_lo_index, z_hi_index=layout.z_hi_index,
            ends=(end,), n_steps=n_steps, field_scale=1.0e4, finish_line=finish_line,
            fill_admitted=True)
    except ValueError as error:
        if 'absorber' not in str(error):
            raise
        from rfx.errors import RfxUnsupported
        raise RfxUnsupported(f'add_coaxial_port(): {error}') from error
    if ntff is not None:
        import numpy as np
        from rfx.errors import RfxUnsupported
        indices = np.nonzero(line.pec_cells)
        for axis, name in enumerate('xyz'):
            lo = grid.node_of(axis, indices[axis].min())
            hi = grid.node_of(axis, indices[axis].max() + 1)
            if lo < ntff[0][axis] or hi > ntff[1][axis]:
                raise RfxUnsupported('add_coaxial_port(): NTFF box must contain the realized shell')
    return layout, line
