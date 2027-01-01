"""One group of shapes smoothed at one Yee component."""

from functools import partial
from typing import Any

import jax
import numpy as np

from rfx.geometry._smoothing_solid import capture_solid
from rfx.geometry._smoothing_support import Surface, entry_rounding, normal_support


def group_surface(xp, grid, points, cell, shapes, positions, contacts, stacks, component, *, selected=None):
    """The union surface and the contact readers that extend its pieces."""
    from rfx._internal._periodic import periodic_sdf
    from rfx.geometry.smoothing import _get_sdf_fn, _grid_normal_fn
    contact_fn = None if contacts is None else partial(contacts.contact, component)
    surface = Surface(xp, grid, points, cell)
    readers: dict[Any, Any] = {}
    if selected is not None and len(shapes) > 1:
        def single(i):
            result, _ = group_surface(xp, grid, points, cell, [shapes[i]], [positions[i]], contacts, stacks,
                                      component)
            return result.distance, result.normal, result.image
        cases = [partial(single, i) for i in range(len(shapes))]
        surface.distance, surface.normal, surface.image = jax.lax.switch(selected - positions[0], cases)
        surface.source = selected - positions[0]
        return surface, readers
    for i, shape in enumerate(shapes):
        normal_fn = _grid_normal_fn(grid, shape)
        lookup, carried = stacks.reader(xp, component, positions[i], points, cell, contact_fn, normal_fn)
        s, n, image = periodic_sdf(grid, shape, points, _get_sdf_fn(shape), xp=xp,
                                   normal_fn=normal_fn, return_image=True, contact_fn=lookup)
        if selected is None:
            readers.update({(positions[i], k): reader for k, reader in carried.items()})
        else:
            readers.update(carried)
        surface.add(i, shape, s, n, image, carried.values())
    return surface, readers


def smooth_component(xp, groups, key, shapes, positions, medium, grid, points, cell, lattice,
                     contacts, stacks, component, background, edges, comp, masks, nominal_h_max,
                     capture, media, *, selected=None, plan=None):
    """Paint one group at one Yee component, either directly or inside the edge stream."""
    from rfx.geometry._smoothing_cells import box_fill, box_support, read_cells
    from rfx.geometry.outside_content import _outside_pieces
    from rfx.model.realization_integrals import recording

    surface, readers = group_surface(xp, grid, points, cell, shapes, positions, contacts, stacks,
                                     component, selected=selected)
    normal = surface.normal
    source = surface.source if selected is None else selected - positions[0]
    support = normal_support(xp, cell, normal)
    f = support.fill(xp, surface.distance)
    pieces = _outside_pieces(
        xp, groups, key, points, surface.distance, normal, support, background, masks, grid,
        normal_source=source if selected is None else selected, normal_image=surface.image,
        nominal_h_max=nominal_h_max, own_fill=True, contacts=contacts, component=component,
        readers=readers, selected=selected, candidates=positions)
    if pieces.own is not None:
        f = xp.where(pieces.own.thin, pieces.own.fill, f)
    f, corner, boxes = box_support(xp, lattice, component, pieces.bodies, positions, f, selected=selected)
    touched, entered = None, f
    if xp is not np and corner is None:
        touched = f * support.length <= entry_rounding(surface, shapes, support.length)
        entered = xp.where(touched, 0., f)
    cells = None if corner is not None else read_cells(
        xp, lattice, contacts, component, normal, support, entered, medium, background, pieces,
        (positions, source, surface.image), readers, media=media, boxes=boxes, plan=plan)
    if plan is None:
        drawn = f if cells is None or surface.owner is None else cells.fill(f)
        if corner is None and recording(grid):
            drawn = box_fill(lattice, component, pieces.bodies, positions, boxes, drawn)
        capture_solid(grid, lattice, capture, groups, key, shapes, drawn, surface.owner, normal, component)
    inside = f >= 1.0
    bnd = (f > 0.0) & (f < 1.0)
    for n, table in enumerate(edges):
        table.cut(comp, medium, pieces, bnd, inside, (support, f, normal, corner),
                  None if cells is None else cells._replace(table=n), touched, component=component)
