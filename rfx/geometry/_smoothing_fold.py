"""One traced edge reading for dielectric groups.

Each scan iteration chooses a drawing for the surface and the contact stack.
The line and its cut cells always see all declarations in their original order.
"""
from copy import copy
from dataclasses import replace
from functools import partial
from typing import Any, Callable, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from rfx._traced_check import host_callbacks_admitted
from rfx.core.jax_utils import is_tracer
from rfx.geometry._smoothing_cells import (
    MAX_TRACED_CUTS, CellReading, _Samples, _check_faces, _cut_lines, _sample_planes,
)
from rfx.geometry._smoothing_contact import Contact, _batch_hit
from rfx.geometry._smoothing_media import MidpointEdges, midpoint_value
from rfx.geometry._smoothing_support import omitted, wall_end
from rfx.geometry.csg import Box, Cylinder, Sphere, declared_bounds
from rfx.geometry.outside_content import _outside_images
from rfx.model.line_streams import _checked_stream, _edge_stream, _largest


def _stack(rows):
    return jax.tree.map(lambda *xs: jnp.stack(xs), *rows)


def _at(rows, index):
    return jax.tree.map(lambda x: jax.lax.dynamic_index_in_dim(x, index, keepdims=False,
                                                              allow_negative_indices=False), rows)


BLOCK = 256
GROUP = 64


class _Lattice:
    """Widths and contacts of the current component, decided before mapping."""

    def __init__(self, grid, widths, contacts):
        self.grid = grid
        self.widths = widths
        self.contacts = contacts

    def widths_at(self, component, a):
        return self.widths[a]

    def contact(self, component, shape, image):
        return self.contacts[id(shape), image]


def _drawing(shape):
    if type(shape) is Box:
        return tuple(shape.corner_lo), tuple(shape.corner_hi)
    return tuple(shape.center), shape.radius, shape.height


class _Image(NamedTuple):
    index: int  # type: ignore[assignment]
    shape: Box | Cylinder | Sphere
    image: tuple


class _CellPlan(NamedTuple):
    """Per-axis sample masks and shared bounds for the volume stream."""
    planes: tuple
    size: int
    limits: list
    layers: Callable | None = None
    maxima: list | None = None


def _cells(lattice, bodies, shape):
    """Every declaration contributes every image, including all pieces of a union.

    For concrete planes the sum of their areas bounds the union. A moving
    face may meet overlapping rounded supports, so reserve the entire grid
    on traced planes. Each axis keeps the largest cut count over the three
    components, with every moving end counted separately by _cut_lines.
    """
    planes, sizes = [], []
    limits: list[Any] = []
    for axis in range(3):
        lines = [_cut_lines(lattice, axis, a, bodies) for a in range(3)]
        _, size = _sample_planes(lines, shape, True)
        planes.append(tuple(cut for cut, _, _ in lines))
        sizes.append(size)
        limits.append([limit for _, _, limit in lines])
    limits = [(max(most for most, _ in axis), axis[0][1]) for axis in zip(*limits)]
    return _CellPlan(_stack(planes), max(sizes), limits)


def _partners(stacks, count):
    """Common axes and partners; the order of the axes is a table of its own (:func:`_orders`)."""
    rows = [stacks.found.get((a, i), {}) for i in range(count) for a in range(3)]
    if not any(rows):
        return {}
    if any(set(row) != set(rows[0]) for row in rows):
        return None
    for i, row in enumerate(rows):
        others = [k for k in range(count) if k != i // 3]
        for found in row.values():
            if [p.index for p in found] != others or any(any(p.shift) or p.joined or p.same for p in found):
                return None
    return rows[0]


def _painted_between(stacks, count):
    """For a piece, a partner and a third body, whether the third was painted between them and can cover the partner."""
    table = np.zeros((count,) * 3, dtype=bool)
    for (i, j), found in stacks.between.items():
        table[i, j, [k for k, _ in found]] = True
    return table


def _orders(stacks, count):
    """For each pair of axes, whether the first is met before the second, by body and component where that differs."""
    orders = {}
    for pair in stacks.first[0, 0]:
        rows = [[stacks.first[c, i][pair] for c in range(3)] for i in range(count)]
        flat = [value for row in rows for value in row]
        same = not any(map(is_tracer, flat)) and len(set(map(bool, flat))) == 1
        orders[pair] = bool(flat[0]) if same else jnp.asarray(rows)
    return orders


def _layers(carried, entries):
    """Insert the selected piece back in declaration order before painting the side of the stack."""
    layers = []
    for image, reader in carried.items():
        for layer in reader.layers:
            met = [member[-1] for member in layer.members[1:]]
            for i in range(len(entries)):
                hits = [*met[:i], True, *met[i:]]
                members = [(k, shape, eps, 0., hits[k]) for k, (shape, eps) in enumerate(entries)]
                layers.append((i, image, reader, replace(layer, members=members)))
    return layers


def _midpoint(surface, medium, pieces, component):
    """A stationary face can affect the mean only on a nonempty interval."""
    def read(sides):
        return midpoint_value(jnp, surface, medium, pieces._replace(sides=sides), axis=component)

    if pieces.sides is None:
        return read(None)
    hit = False
    for lo, hi, _, _, sides in pieces.sides.intervals:
        for lower, upper in sides.values():
            hit = hit | ((hi > lo) & (lower | upper))
    mixed = (surface[1] > 0) & (surface[1] < 1)

    return jax.lax.cond(jnp.any(hit & mixed),
                        jax.checkpoint(lambda: read(pieces.sides), prevent_cse=False),
                        jax.checkpoint(lambda: read(None), prevent_cse=False))


def _partition(edge, size, wanted, read, maxima):
    """Pack the union of eligible sample planes into fixed blocks.

    Off a layer or box corner a cut matters only across the normal or
    beside an oblique tangent. A unit normal along the cut axis excludes
    both. The outer checkpoint releases the full arrays between blocks,
    the inner one keeps the empty branch free of the cell stream's tape.
    In a batched call a block is left out where it is empty in every drawing.
    """
    shape = edge.shape
    width = min(BLOCK, size)
    blocks = -(-size // width)
    group = blocks if blocks <= GROUP else GROUP
    groups = -(-blocks // group)
    slots = groups * group * width
    packed = jnp.nonzero(wanted, size=slots, fill_value=shape)

    def block(indices):
        def occupied():
            samples = _Samples(jnp, shape, indices)
            counts: list[Any] | None = [] if maxima is not None else None
            _, mask, edges, *_ = read(samples, counts)
            return mask, edges[0][0], _largest(counts)

        def empty():
            return (jnp.zeros(width, dtype=bool), jnp.zeros(width, dtype=edge.dtype),
                    None if maxima is None else jnp.asarray(0))
        return jax.lax.cond(_batch_hit(indices[0][0] < shape[0]), jax.checkpoint(occupied, prevent_cse=False), empty)

    def row(indices):
        return jax.lax.map(jax.checkpoint(block, prevent_cse=False), indices)

    def several(indices):
        def none():
            return jax.tree.map(lambda x: jnp.zeros(x.shape, x.dtype), jax.eval_shape(row, indices))
        return jax.lax.cond(_batch_hit(indices[0][0, 0] < shape[0]), lambda: row(indices), none)

    if groups == 1:
        mask, values, counts = row(tuple(v.reshape(-1, width) for v in packed))
    else:
        mask, values, counts = jax.lax.map(jax.checkpoint(several, prevent_cse=False),
                                           tuple(v.reshape(groups, group, width) for v in packed))
    if maxima is not None:
        maxima.append(jnp.max(counts))
    return CellReading(_Samples(jnp, shape, packed), mask.ravel(), [(values.ravel(), [])], None, None)


def _contacts(contacts, shape, image):
    """A missing contact has false masks, with the same axes as its neighbours."""
    hits = [contacts.contact(c, shape, image) for c in range(3)]
    if len({jax.tree.structure(hit) for hit in hits}) == 1:
        return _stack(hits)
    planes = {a: plane for hit in hits if hit for a, plane in hit.planes.items()}
    wall = next((hit.wall for hit in hits if hit and hit.wall is not None), None)
    rows = []
    for hit in hits:
        row = hit or Contact({})
        flat = {a: row.planes[a] if a in row.planes else jax.tree.map(jnp.zeros_like, plane)
                for a, plane in planes.items()}
        side = row.wall if wall is None or row.wall is not None else jnp.zeros_like(wall)
        active = row.active
        if hit is None and any(h and h.active is not None for h in hits):
            active = False
        rows.append(Contact(flat, side, active))
    return _stack(rows)


def _runs(groups, stacks, lookups, images):
    """Combine consecutive declarations only if they see the same candidate bodies.

    A traced bound disables distance pruning. A single fixed body also sees
    all bodies when the others are traced. Rebuilding a periodic shape from
    stacked numbers is safe only where the period already has traced bounds.
    """
    entries = groups.declared
    partners = _partners(stacks, len(entries))
    bounds = [declared_bounds(s) for s, _ in entries]
    traced = [any(map(is_tracer, jax.tree.leaves(pair))) for pair in bounds]
    periodic = stacks.grid.periodic_axes

    def layout(i):
        shape = entries[i][0]
        if (type(shape) not in (Box, Cylinder) or wall_end(shape) is not None or omitted(shape) is not None
                or groups.images or (not traced[i] and traced.count(False) > 1)):
            return None
        if any(not all(is_tracer(end[a]) for end in bounds[i]) for a, name in enumerate("xyz") if name in periodic):
            return None
        if partners is None and any(stacks.found.get((c, i)) for c in range(3)):
            return None
        return (type(shape), getattr(shape, "axis", None), images[i],
                tuple(jax.tree.structure(lookups.get((id(shape), image))) for image in images[i]))

    if partners and (len(groups) != len(entries) or any(layout(i) != layout(0) for i in range(1, len(entries)))):
        partners = None
    pending: list[Any] = []
    previous = None
    for key, (_, shapes) in groups.items():
        positions = [i for i, owner in enumerate(groups.declaration_groups) if owner == key and i not in groups.images]
        form = layout(positions[0]) if len(shapes) == 1 else None
        if pending and (not form or not previous or positions[0] != pending[-1][1][-1] + 1
                        or (form != previous and (periodic or partners))):
            yield pending, partners
            pending = []
        pending.append((key, positions, form))
        previous = form
    if pending:
        yield pending, partners


def fold_edges(groups, sample_coords, cell_len, eps, grid, lattice, contacts, stacks):
    """Scan the three components of each group, and compatible neighbours in paint order.

    Only where a size or position is traced. A fixed drawing keeps the direct reading, traced permittivities
    included: its concrete fills feed the realization report, and its results keep their bits.
    """
    from rfx.geometry._smoothing_component import smooth_component
    from rfx.geometry.smoothing import _has_sdf

    entries = groups.declared
    if not entries or len(sample_coords) != 3 or not all(_has_sdf(s) for s, _ in entries):
        return None
    if not any(map(is_tracer, jax.tree.leaves([declared_bounds(s) for s, _ in entries]))):
        return None
    if eps[0].dtype != jnp.asarray(0.).dtype or any(is_tracer(grid.cells(a)) for a in range(3)):
        return None
    h_max = max(float(np.max(grid.cells(a))) for a in range(3))
    images = [tuple(_outside_images(grid, s, h_max)) for s, _ in entries]
    bodies = [_Image(i, s, image) for i, ((s, _), row) in enumerate(zip(entries, images)) for image in row]
    lookups = {} if contacts is None else {
        (id(shape), image): _contacts(contacts, shape, image) for _, shape, image in bodies}
    names = ("ex", "ey", "ez")
    coords = _stack([sample_coords[name] for name in names])
    widths = _stack([tuple(lattice.widths_at(c, a) for a in range(3)) for c in range(3)])
    cells = _stack([cell_len[name] for name in names]) if isinstance(cell_len, dict) else None
    plan = _cells(lattice, bodies, grid.shape)
    check = any(most > MAX_TRACED_CUTS and any(map(any, moving.values())) for most, moving in plan.limits)
    if check and not host_callbacks_admitted():
        return None
    maxima = []
    edges = eps
    for run, partners in _runs(groups, stacks, lookups, images):
        key = run[0][0]
        positions = [i for _, own, _ in run for i in own]
        shapes = [entries[i][0] for i in positions]
        count = len(run)
        if count > 1:
            layouts = {form for _, _, form in run}
            drawings = _stack(list(map(_drawing, shapes))) if len(layouts) == 1 else None
            values = jnp.stack([entries[i][1] for i in positions])
            if partners:
                errors = _stack(groups.rounding)
                orders = _orders(stacks, len(entries))
                between = _painted_between(stacks, len(entries))
                covering = [k for k in range(count) if between[:, :, k].any()]
                between = jnp.asarray(between)

        def drawing_at(index):
            parts = _at(drawings, index)
            if type(shapes[0]) is Box:
                return Box(*parts)
            centre, radius, height = parts
            return Cylinder(centre, radius, height, axis=shapes[0].axis)

        def step(index, component, previous, counts=None):
            points = _at(coords, component)
            cell = cell_len if cells is None else _at(cells, component)
            local = _Lattice(grid, _at(widths, component), _at(lookups, component))
            active = local if lookups else None
            current = stacks.on(local)
            selected = None
            drawn = shapes
            medium = groups[key][0]
            layers = None
            if count > 1:
                selected = positions[0] + index
                medium = values[index]
                if drawings is not None:
                    shape = drawing_at(index)
                    drawn = [shape]
                if partners:
                    layers = partial(_layers, entries=entries)
                    first = _at(errors, index)
                    current.groups = copy(groups)
                    current.groups.rounding = (first,)
                    others = [1 - index] if count == 2 else [k + (index <= k).astype(index.dtype)
                                                            for k in range(count - 1)]
                    rows = [(drawing_at(j), values[j], _at(errors, j)) for j in others]
                    axes = {a: [p._replace(shape=s, eps=e, own_error=first, error=error, chosen=j)
                                for p, j, (s, e, error) in zip(found, others, rows, strict=True)]
                            for a, found in partners.items()}
                    current.found = {(c, 0): axes for c in range(3)}
                    met = next(iter(partners.values()))
                    current.between = {(0, p.index): [(k, between[index, j, k]) for k in covering]
                                       for p, j in zip(met, others, strict=True)}
                    order = {pair: rows if isinstance(rows, bool) else _at(_at(rows, index), component)
                             for pair, rows in orders.items()}
                    current.first = {(c, 0): order for c in range(3)}
                if lookups and drawings is not None:
                    for image in images[positions[0]]:
                        options = [local.contact(component, s, image) for s in shapes]
                        local.contacts[id(shape), image] = _at(_stack(options), index)
            table = MidpointEdges(jnp, None, {None: previous})
            smooth_component(jnp, groups, key, drawn, positions, medium, grid, points, cell, local, active,
                             current, component, eps[0], [table], None, {}, None, None, None, selected=selected,
                             plan=plan._replace(layers=layers, maxima=counts))
            return table.eps[None]

        if check:
            edges, most = _checked_stream(step, edges, count)
            maxima.append(most)
        else:
            edges = _edge_stream(step, edges, count)
    if check:
        _check_faces(_largest(maxima))
    return edges
