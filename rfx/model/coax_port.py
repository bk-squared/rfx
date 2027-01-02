"""Locally uniform coax port assembly, bore ownership and deferred TEM injection."""
from dataclasses import dataclass, replace

import numpy as np

from rfx.errors import RfxUnsupported
from rfx.model.coax_line import build_coax_port_line, coax_port_layout, coax_pin_cells
from .coax_mesh import feed_mesh
from rfx.model.coax_stamp import coax_cross_section, coax_interior_edges


@dataclass(frozen=True)
class CoaxBoreRelease:
    """User metal removed before the port adds its own pin and shell.

    ``cells`` and the three ``edges`` are None when the metal is traced: the
    removed set is then an array of the compiled program, not a host list.
    """

    cells: object
    edges: tuple
    occupancy_cells: object
    layout: object
    z_tem_ohm: float | None = None
    source_cells: tuple = ()


def radial_mask(grid, port, radius):
    return coax_cross_section(feed_mesh(grid, port), port.position[:2], radius)


def _traced_metal(root):
    from rfx.core.jax_utils import is_tracer
    return any(is_tracer(a) for a in (root.pec_cells, *(root.pec_edges or ())))


def named_contact_edges(root, port):
    """Return the same declared conductors for the contact check and the bore cut."""
    from rfx.boundaries.pec import realized_pec_edge_masks
    keys = {id(ref.entry) for ref in port.terminates}
    for key, cells, sheet, wire, _ in root.assembly_entries:
        if key in keys:
            yield key, cells, realized_pec_edge_masks(
                cells, sheets=() if sheet is None else (sheet,),
                wires=() if wire is None else (wire,), periodic=root.periodic)


def reference_face_edges(grid, root, port, layout, named):
    """Transverse edges that metal in front of the line owns on the reference node.

    The bore ends at that node, so they are the device's, not the line's. They
    belong to the cells just outside the line. A named sheet or filament
    keeps its transverse edges there unless a pin passes through the bore.
    """
    from rfx.boundaries.pec import realized_pec_edge_masks
    shape, ref = root.grid.shape, layout.reference_index
    node, front = np.zeros(shape, bool), np.zeros(shape, bool)
    node[:, :, ref] = True
    front[:, :, ref - 1 if port.face == 'top' else ref] = True
    owned = []
    if root.pec_cells is not None:
        owned.append(realized_pec_edge_masks(root.pec_cells.astype(bool) & front, periodic=root.periodic))
    contacts = [edges for cells, edges in named if cells is None]
    if coax_pin_cells(port.pin_length, grid.dx) == 0:
        owned.extend(contacts)
    elif contacts:
        from rfx._traced_check import traced_check
        traced_check("add_coaxial_port()", "sheet or wire across the bore on the reference plane",
                     lambda edges: _refuse_contact_across_bore(grid, port, layout, edges, root.periodic), contacts)
    keep = [np.zeros(shape, bool) for _ in range(3)]
    for edges in owned:
        for axis in (0, 1):
            keep[axis] = keep[axis] | (edges[axis] & node)
    return tuple(keep)


def _refuse_contact_across_bore(grid, port, layout, contacts, periodic):
    pin = coax_contact_edges(grid, port, layout, periodic=periodic)
    aperture = coax_interior_edges(radial_mask(grid, port, port.outer_radius))
    ref = layout.reference_index
    if any(np.any(np.asarray(edges[axis], bool)[:, :, ref] & aperture[axis] & ~pin[axis][:, :, ref])
           for edges in contacts for axis in (0, 1)):
        raise RfxUnsupported(
            'add_coaxial_port(): a sheet or wire named in terminates= lies on the reference plane across the bore, '
            f'and pin_length={port.pin_length} passes through it. A ground plane there is not a pin contact: '
            'leave it out of terminates= and the port opens its hole. For a short at the reference plane, use pin_length=0')


def clear_coax_bore(root, bore, layout, *, edge_bore=None, keep=None):
    """Clear user cells and already realized edges before the stamp's union, except the edges in ``keep``."""
    edge_bore = (bore,) * 3 if edge_bore is None else edge_bore
    if keep is not None:
        edge_bore = tuple(mask & ~kept for mask, kept in zip(edge_bore, keep))
    if _traced_metal(root):
        return replace(root,
            pec_cells=None if root.pec_cells is None else root.pec_cells.astype(bool) & ~bore,
            pec_edges=None if root.pec_edges is None else tuple(
                e.astype(bool) & ~mask for e, mask in zip(root.pec_edges, edge_bore)),
            coax_bore_release=CoaxBoreRelease(None, (None,) * 3, np.argwhere(bore), layout))
    cells = np.zeros(root.grid.shape, bool) if root.pec_cells is None else np.asarray(root.pec_cells)
    edges = root.edges
    cleared = CoaxBoreRelease(np.argwhere(cells & bore),
        tuple(np.argwhere(np.asarray(e) & mask) for e, mask in zip(edges, edge_bore)), np.argwhere(bore), layout)
    root = replace(root, pec_cells=cells & ~bore,
                   pec_edges=tuple(np.asarray(e) & ~mask for e, mask in zip(edges, edge_bore)),
                   coax_bore_release=cleared)
    return root


def _pin_tip_node(grid, port, layout):
    return layout.reference_index + (-1 if port.face == 'top' else 1) * coax_pin_cells(port.pin_length, feed_mesh(grid, port).dx)


def stamp_coax_pin(grid, port, layout):
    """Only the pin continues in front; cell faces terminate at the tip node."""
    grid = feed_mesh(grid, port)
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


def coax_contact_edges(grid, port, layout, *, periodic):
    """Edges on which drawn metal joins the inner conductor in front of the line.

    They are the pin's own edges. A pin shorter than half a cell has none; the
    line then ends in a face at the reference node, and metal joins it there.
    """
    from rfx.boundaries.pec import realized_pec_edge_masks
    pin = stamp_coax_pin(grid, port, layout)
    if pin.any():
        return tuple(np.asarray(e) for e in realized_pec_edge_masks(pin, periodic=periodic))
    grid = feed_mesh(grid, port)
    ref, top = layout.reference_index, port.face == 'top'
    pin[:, :, ref - 1 if top else ref] = radial_mask(grid, port, port.pin_radius)
    edges = tuple(np.array(e) for e in realized_pec_edge_masks(pin, periodic=periodic))
    for transverse in edges[:2]:
        transverse[:, :, ref - 1 if top else ref + 1] = False
    return edges


def refuse_front_metal(grid, root, port, layout, named):
    """In front of the reference node the port owns only the pin's span to its tip node; metal there shorts the pin unnamed or covers the aperture, and metal beyond the tip is the device's load."""
    from rfx._traced_check import traced_check
    grid = feed_mesh(grid, port)
    shape, periodic = root.grid.shape, root.periodic

    def check(cells, edges, named):
        _refuse_front_pec(grid, port, layout, shape, periodic, cells, edges, named)

    traced_check("add_coaxial_port()", "metal in front of the reference plane", check,
                 root.pec_cells, root.pec_edges, named)


def _refuse_front_pec(grid, port, layout, shape, periodic, pec_cells, pec_edges, named):
    """Judge realized masks; ``named`` holds the terminates= entries' cells and edges."""
    front = np.zeros(shape, bool)
    ref = layout.reference_index
    tip = _pin_tip_node(grid, port, layout)
    window = slice(tip - 1, ref) if port.face == 'top' else slice(ref, tip + 1)
    cross = radial_mask(grid, port, port.outer_radius)
    front[:, :, window] = cross[:, :, None]
    front_edges = [np.zeros(shape, bool) for _ in range(3)]
    for mask, inside in zip(front_edges, coax_interior_edges(cross)):
        mask[:, :, window] = inside[:, :, None]
    if port.face == 'bottom':
        for mask in front_edges[:2]:
            mask[:, :, ref] = False
    allowed_cells = np.zeros(shape, bool)
    allowed_edges = [np.zeros(shape, bool) for _ in range(3)]
    pin_edges = coax_contact_edges(grid, port, layout, periodic=periodic)
    for cells, owned in named:
        owned = [np.asarray(e, dtype=bool) for e in owned]
        if any(np.any(e & p) for e, p in zip(owned, pin_edges)):
            if cells is not None:
                allowed_cells |= np.asarray(cells, dtype=bool)
            allowed_edges = [a | e for a, e in zip(allowed_edges, owned)]
    if ((pec_cells is not None and np.any(np.asarray(pec_cells, dtype=bool) & front & ~allowed_cells))
            or any(np.any(np.asarray(e, dtype=bool) & mask & ~a)
                   for e, mask, a in zip(pec_edges or (), front_edges, allowed_edges))):
        raise RfxUnsupported(f"add_coaxial_port(): user PEC in front of the reference plane inside the bore, between the reference node {ref} and the pin's tip node {tip}; name the pin contact in terminates=; a named entry that also reaches the outer conductor terminates the line in a short at the reference plane")


def deferred_coax_sources(*, spec, magnetic_sources, materials):
    """Resolve both drive families at the same queue seam as other ports."""
    magnetic_sources.extend(spec.magnetic_sources)
    return list(spec.electric_sources)


def _build_line_on(grid, materials, port, **options):
    """Build the port's line, laying its stamp over materials that follow a traced mesh.

    The stamp is made on two host scenes that differ in every value. A cell
    equal in both is written by the port and takes the stamp. Elsewhere the
    port can only add, as its load does on edges of cells outside the bore,
    and what it adds goes on top of the live value.
    """
    from rfx.core.jax_utils import is_tracer
    fields = ('eps_r', 'sigma', 'mu_r')
    if not any(is_tracer(getattr(materials, name)) for name in fields):
        return build_coax_port_line(grid, materials, port, **options)
    import jax
    import jax.numpy as jnp

    def host(eps_r, sigma, mu_r):
        with jax.ensure_compile_time_eval():
            return materials._replace(**{name: jnp.full(grid.shape, value, getattr(materials, name).dtype)
                                         for name, value in zip(fields, (eps_r, sigma, mu_r))})

    empty = host(1., 0., 1.)
    with jax.ensure_compile_time_eval():
        layout, line = build_coax_port_line(grid, empty, port, **options)
        _, other = build_coax_port_line(grid, host(3., 1., 2.), port, **options)
    laid = {}
    for name in fields:
        stamp, base = np.asarray(getattr(line.materials, name)), np.asarray(getattr(empty, name))
        owned = stamp == np.asarray(getattr(other.materials, name))
        live = getattr(materials, name)
        laid[name] = jnp.where(owned, stamp, live + (stamp - base))
    return layout, line._replace(materials=line.materials._replace(**laid))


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
    dispersive or Kerr material, mu_r != 1, sigma_film, surface_impedance_f0,
    a lumped RLC stamp or a volume other than lossless PTFE inside the bore, user PEC in front of the reference
    plane not admitted by terminates=, or a pin tip within one cell of a
    z absorber. Other exceptions propagate.
    """
    from rfx.boundaries.pec import realized_pec_edge_masks
    port = sim._coaxial_ports[0]
    grid = feed_mesh(grid, port, sim)
    pads = tuple(getattr(grid, f'pad_{a}_{s}') for a in 'xyz' for s in ('lo', 'hi'))
    layout = coax_port_layout(grid, port, absorber_pads=pads, ntff=sim._ntff, freq_max=sim._freq_max)
    cross = radial_mask(grid, port, port.outer_radius)
    line_cells = slice(layout.z_lo_index, layout.z_hi_index + 1)
    line_nodes = slice(layout.z_lo_index, layout.z_hi_index + 2)
    bore = np.zeros(grid.shape, bool)
    bore[:, :, line_cells] = cross[:, :, None]
    edge_bore = [np.zeros(grid.shape, bool) for _ in range(3)]
    for mask, inside, span in zip(edge_bore, coax_interior_edges(cross),
                                  (line_nodes, line_nodes, line_cells)):
        mask[:, :, span] = inside[:, :, None]
    from rfx.model.coax_admission import refuse_bore_fill, refuse_bore_materials
    refuse_bore_materials(sim, root, materials, bore, edge_bore, getattr(grid, 'grid', None))
    refuse_bore_fill(sim, root, materials, bore, port)
    named = [(cells, edges) for _, cells, edges in named_contact_edges(root, port)]
    refuse_front_metal(grid, root, port, layout, named)
    root = clear_coax_bore(root, bore, layout, edge_bore=edge_bore,
                           keep=reference_face_edges(grid, root, port, layout, named))
    from rfx.model.terminal_readback import refuse_terminal_source_preparation
    refuse_terminal_source_preparation(sim, "coax annular-load and source preparation")
    layout, line = _build_line_on(grid, materials, port, absorber_pads=pads,
        ntff=sim._ntff, freq_max=sim._freq_max, n_steps=n_steps)
    pin = stamp_coax_pin(grid, port, layout)
    if pin.any():
        from rfx.model.coax import StampedEntity
        from rfx.geometry.csg import Cylinder
        center = list(port.position)
        center[2] += (-1 if port.face == 'top' else 1) * port.pin_length / 2
        line.conductor_entities.append(StampedEntity('coaxial_port[0]/pin_extension',
            'coaxial_port[0]', 'volume', pin,
            Cylinder(tuple(center), port.pin_radius, port.pin_length, axis='z'),
            (0., float(np.sqrt(pin.any(axis=2).sum() * float(grid.dx) ** 2 / np.pi))),
            (0., port.pin_radius)))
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
