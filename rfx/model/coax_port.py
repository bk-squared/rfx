"""Uniform coax port assembly, bore ownership and deferred TEM injection."""
from dataclasses import dataclass, replace

import numpy as np

from rfx.errors import RfxUnsupported
from rfx.model.coax_line import (
    _stamp_coax_port_line,
    build_coax_port_line as build_coax_port_line,
    coax_port_layout,
    coax_pin_cells,
)


@dataclass(frozen=True)
class CoaxBoreRelease:
    """User metal removed before the port adds its own pin and shell."""

    cells: object
    edges: tuple
    occupancy_cells: object
    layout: object
    z_tem_ohm: float | None = None
    source_cells: tuple = ()


def radial_mask(grid, port, radius):
    x = (np.arange(grid.shape[0]) - grid.pad_x_lo) * float(grid.dx)
    y = (np.arange(grid.shape[1]) - grid.pad_y_lo) * float(grid.dx)
    return ((x[:, None] - port.position[0]) ** 2
            + (y[None, :] - port.position[1]) ** 2) < radius ** 2


def clear_coax_bore(root, bore, layout, *, edge_bore=None):
    """Clear user cells and already realized edges before the stamp's union."""
    cells = np.zeros(root.grid.shape, bool) if root.pec_cells is None else np.asarray(root.pec_cells)
    edges = root.edges
    edge_bore = (bore,) * 3 if edge_bore is None else edge_bore
    cleared = CoaxBoreRelease(np.argwhere(cells & bore),
        tuple(np.argwhere(np.asarray(e) & mask) for e, mask in zip(edges, edge_bore)), np.argwhere(bore), layout)
    root = replace(root, pec_cells=cells & ~bore,
                   pec_edges=tuple(np.asarray(e) & ~mask for e, mask in zip(edges, edge_bore)),
                   coax_bore_release=cleared)
    return root


def _pin_tip_node(grid, port, layout):
    return layout.reference_index + (-1 if port.face == 'top' else 1) * coax_pin_cells(port.pin_length, grid.dx)


def stamp_coax_pin(grid, port, layout):
    """Only the pin continues in front; cell faces terminate at the tip node."""
    direction = -1 if port.face == 'top' else 1
    tip = _pin_tip_node(grid, port, layout)
    low, high = grid.pad_z_lo + 1, grid.shape[2] - 2 - grid.pad_z_hi
    if not low <= tip <= high:
        available = (layout.reference_index - low if direction < 0 else high - layout.reference_index) * grid.dx
        raise RfxUnsupported(f'add_coaxial_port(): pin_length={port.pin_length} puts tip node {tip} within 1 cell of a z absorber; needs pin_length <= {available} m')
    cells = np.zeros(grid.shape, bool)
    lo, hi = sorted((layout.reference_index, tip))
    cells[:, :, lo:hi] = radial_mask(grid, port, port.pin_radius)[:, :, None]
    return cells


def _refuse_front_pec(sim, root, port, layout):
    """In front of the reference node the port owns only the pin's span to its tip node; metal there shorts the pin unnamed or covers the aperture, and metal beyond the tip is the device's load."""
    from rfx.boundaries.pec import realized_pec_edge_masks
    front = np.zeros(root.grid.shape, bool)
    ref = layout.reference_index
    tip = _pin_tip_node(root.grid, port, layout)
    window = slice(tip - 1, ref) if port.face == 'top' else slice(ref, tip + 1)
    front[:, :, window] = radial_mask(root.grid, port, port.outer_radius)[:, :, None]
    front_edges = [front.copy() for _ in range(3)]
    if port.face == 'bottom':
        for mask in front_edges[:2]:
            mask[:, :, ref] = False
    allowed_cells = np.zeros(root.grid.shape, bool)
    allowed_edges = [np.zeros(root.grid.shape, bool) for _ in range(3)]
    pin = stamp_coax_pin(root.grid, port, layout)
    pin_edges = realized_pec_edge_masks(pin, periodic=root.periodic)
    for key, cells, sheet, wire, shape in root.assembly_entries:
        if any(key == id(ref.entry) for ref in port.terminates):
            owned = realized_pec_edge_masks(cells, sheets=() if sheet is None else (sheet,),
                wires=() if wire is None else (wire,), periodic=root.periodic)
            if any(np.any(e & p) for e, p in zip(owned, pin_edges)):
                if cells is not None:
                    allowed_cells |= np.asarray(cells)
                allowed_edges = [a | e for a, e in zip(allowed_edges, owned)]
    if ((root.pec_cells is not None and np.any(np.asarray(root.pec_cells) & front & ~allowed_cells))
            or any(np.any(np.asarray(e) & mask & ~a) for e, mask, a in zip(root.edges, front_edges, allowed_edges))):
        raise RfxUnsupported(f"add_coaxial_port(): user PEC in front of the reference plane inside the bore, between the reference node {ref} and the pin's tip node {tip}; name the pin contact in terminates=; a named entry that also reaches the outer conductor terminates the line in a short at the reference plane")


def deferred_coax_sources(*, spec, magnetic_sources, materials):
    """Resolve both drive families at the same queue seam as other ports."""
    magnetic_sources.extend(spec.magnetic_sources)
    return list(spec.electric_sources)


def coax_port_stage(sim, grid, materials, root, *, n_steps):
    """Build the shared coax stage without delivering a product.

    Return ``(root, layout, line, bore, edge_bore, cells, edges)``:
    root is the bore-cleared realized conductor product; layout holds the
    line, source and measurement indices; line holds the coax materials,
    conductors and drive; bore is the cleared cell mask; edge_bore holds
    the three cleared edge masks; cells is the line-and-pin PEC cell mask;
    edges holds that stamp's three realized PEC edge masks.

    Raise RfxUnsupported for insufficient absorber clearance or line length,
    an NTFF box that does not contain the shell/reference/pin, traced materials,
    dispersive or Kerr material, mu_r != 1, sigma_film, surface_impedance_f0
    or a lumped RLC stamp inside the bore, user PEC in front of the reference
    plane not admitted by terminates=, or a pin tip within one cell of a
    z absorber. Other exceptions propagate.
    """
    from rfx.boundaries.pec import realized_pec_edge_masks
    port = sim._coaxial_ports[0]
    pads = tuple(getattr(grid, f'pad_{a}_{s}') for a in 'xyz' for s in ('lo', 'hi'))
    layout = coax_port_layout(grid, port, absorber_pads=pads, ntff=sim._ntff, freq_max=sim._freq_max)
    bore = np.zeros(grid.shape, bool)
    bore[:, :, layout.z_lo_index:layout.z_hi_index + 1] = radial_mask(grid, port, port.outer_radius)[:, :, None]
    edge_bore = [bore.copy() for _ in range(3)]
    for mask in edge_bore[:2]:
        mask[:, :, layout.z_hi_index + 1] = radial_mask(grid, port, port.outer_radius)
    from rfx.model.coax_admission import refuse_bore_materials
    refuse_bore_materials(sim, root, materials, bore, edge_bore)
    _refuse_front_pec(sim, root, port, layout)
    root = clear_coax_bore(root, bore, layout, edge_bore=edge_bore)
    from rfx.model.terminal_readback import refuse_terminal_source_preparation
    refuse_terminal_source_preparation(sim, "coax annular-load and source preparation")
    line = _stamp_coax_port_line(grid, materials, port, layout, ntff=sim._ntff, n_steps=n_steps)
    pin = stamp_coax_pin(grid, port, layout)
    if pin.any():
        from rfx.model.coax import StampedEntity
        from rfx.geometry.csg import Cylinder
        center = list(port.position)
        center[2] += (-1 if port.face == 'top' else 1) * port.pin_length / 2
        line.conductor_entities.append(StampedEntity('coaxial_port[0]/pin_extension',
            'coaxial_port[0]', 'volume', pin,
            Cylinder(tuple(center), port.pin_radius, port.pin_length, axis='z'),
            (0., port.pin_radius), (0., port.pin_radius)))
    cells = line.pec_cells | pin
    edges = realized_pec_edge_masks(cells, periodic=root.periodic)
    return root, layout, line, bore, edge_bore, cells, edges


def assemble_coax_port(sim, grid, materials, root, sources, mag_sources, *, n_steps,
                       occupancy=None):
    """Cut the user bore, stamp line and protruding pin, and queue the TEM pair."""
    if not sim._coaxial_ports:
        return materials, root, occupancy
    from rfx.model.conductors import coax_kernel_conductors
    root, layout, line, bore, edge_bore, cells, edges = coax_port_stage(
        sim, grid, materials, root, n_steps=n_steps)
    spec = line.ends[0].source_spec
    source_cells = tuple({(int(source.i), int(source.j), int(source.k))
                          for source in (*spec.electric_sources, *spec.magnetic_sources)})
    root = replace(root, coax_bore_release=replace(root.coax_bore_release,
        z_tem_ohm=line.ends[0].z_tem_ohm, source_cells=source_cells))
    released = np.argwhere(bore | cells)
    root = replace(root, released_cells=np.unique(np.concatenate((root.released_cells, released)), axis=0))
    root = coax_kernel_conductors(sim, grid, line.materials, cells, edges,
        line.conductor_entities, root=root, skip_preflight=True)
    sources.defer(deferred_coax_sources, spec=line.ends[0].source_spec, magnetic_sources=mag_sources)
    return line.materials, root, occupancy
