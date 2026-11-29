"""Host metal predicates for the shared coax stage, without product delivery."""
from dataclasses import dataclass

import numpy as np

from rfx.preflight.realization import _RealizedPEC, _component_is_dead


@dataclass(frozen=True)
class CoaxMetal:
    """Frozen host metal predicates and stamped owners, without product state."""
    lane: str
    grid: object
    periodic: tuple
    edges: tuple
    pec_mask: object
    stamped: tuple
    declared_shorts: tuple

    @property
    def empty(self):
        """Return whether every realized electric edge is live."""
        return not any(np.any(edge) for edge in self.edges)

    wall_planes = _RealizedPEC.wall_planes
    is_pec_edge = _RealizedPEC.is_pec_edge
    wall_nodes_on_plane = _RealizedPEC.wall_nodes_on_plane
    component_is_dead = _RealizedPEC.component_is_dead

    def owners(self, component, idx):
        """Return stamped owners whose edges freeze the requested component."""
        return tuple(dict.fromkeys(owner for owner, edges in self.stamped
                                   if _component_is_dead(edges, component, idx)))


def coax_port_metal(sim, root):
    """Build coax metal and declared pin-to-shell shorts without writing sim or root."""
    from rfx.boundaries.pec import realized_pec_edge_masks
    from rfx.model.coax_port import coax_port_stage, radial_mask, stamp_coax_pin
    from rfx.model.conductors import coax_metal_union

    staged, layout, line, bore, edge_bore, cells, edges = coax_port_stage(
        sim, root.grid, root.materials, root, n_steps=1)
    cells, edges = coax_metal_union(staged, cells, edges)
    port = sim._coaxial_ports[0]
    stamped = tuple((entity.port_id, tuple(np.asarray(edge, dtype=bool) for edge in
        realized_pec_edge_masks(entity.cells, periodic=root.periodic)))
        for entity in line.conductor_entities if entity.kind != 'material')
    pin_edges = realized_pec_edge_masks(stamp_coax_pin(root.grid, port, layout),
                                        periodic=root.periodic)
    shell = line.pec_cells & ~radial_mask(root.grid, port, port.outer_radius)[:, :, None]
    shell_edges = realized_pec_edge_masks(shell, periodic=root.periodic)
    names = {id(entry): f'{label}[{i}]' for collection, label in
             (('_geometry', 'geometry'), ('_thin_conductors', 'thin_conductor'))
             for i, entry in enumerate(getattr(sim, collection))}
    shorts = []
    for key, owned_cells, sheet, wire, shape in root.assembly_entries:
        if not any(key == id(ref.entry) for ref in port.terminates):
            continue
        owned = realized_pec_edge_masks(owned_cells,
            sheets=() if sheet is None else (sheet,),
            wires=() if wire is None else (wire,), periodic=root.periodic)
        if (any(np.any(e & p) for e, p in zip(owned, pin_edges))
                and any(np.any(e & s) for e, s in zip(owned, shell_edges))):
            shorts.append(names[key])
    return CoaxMetal(root.lane, root.grid, root.periodic,
        tuple(np.asarray(edge, dtype=bool) for edge in edges),
        np.asarray(cells, dtype=bool), stamped, tuple(shorts))
