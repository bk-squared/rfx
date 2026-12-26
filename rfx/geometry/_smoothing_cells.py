"""The cells of an edge's support across its normal line.

The normal line through an edge reads the media along the surface normal. Across the normal the support is a
cell wide, and the flat face of another body can cut it beside the line. This module cuts the support there and
paints every cell in declaration order. As for a face on the line itself, the cells act side by side across the
E component and one after the other along it. With a medium table the cells are painted with medium codes, so two
media of equal permittivity stay apart, and the conductivity is the derivative of the edge along the table.

Only where the body that supplies the surface holds the whole support on the axis that is cut: next to that
body's own edge the one-face rule stays. A curved wall that crosses the support beside the line is read on the
line. On traced bounds at most ``MAX_TRACED_CUTS`` faces of one axis fit in a support; with more, that support
keeps the line.
"""
from __future__ import annotations

from itertools import product
from functools import partial
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from rfx.core.jax_utils import is_tracer
from rfx.geometry._smoothing_stack import span, support_ends
from rfx.geometry.csg import Box, Cylinder
from rfx.model.line_streams import _cell_stream

MAX_TRACED_CUTS = 3
_ON_LINE = 1e-9


class LineBody(NamedTuple):
    """One shape image on the normal line: its declared place, sample points, permittivity and interval."""
    index: int
    image: tuple
    shape: Any
    points: tuple
    eps: Any
    low: Any
    high: Any
    excluded: Any


class _Cuts(NamedTuple):
    """Face positions of one axis relative to the samples, per node; ``beside`` marks a face off the line."""
    faces: Any
    beside: Any
    usable: Any


def _axis_cuts(lattice, component, axis, bodies):
    """The faces inside each node's support, sorted and padded with its lower end; None without any."""
    below, above = support_ends(lattice, component, axis)
    offsets = []
    for body in bodies:
        ends = span(body.shape, axis)
        if ends is not None:
            line = lattice._local(axis, lattice._line(axis, component == axis, body.image[axis]))
            offsets += [end - line for end in ends]
    if not offsets:
        return None
    if any(map(is_tracer, (below, above, *offsets))):
        table = jnp.stack(jnp.broadcast_arrays(*(jnp.asarray(o) for o in offsets)))
        inside = (table > -below) & (table < above)
        table = jnp.sort(jnp.where(inside, table, above), axis=0)
        first = jnp.concatenate([jnp.ones_like(table[:1], dtype=bool),
                                 table[1:] - table[:-1] > _ON_LINE * above]) & (table < above)
        table = jnp.sort(jnp.where(first, table, above), axis=0)
        count = jnp.sum(first, axis=0)
        faces = table[:MAX_TRACED_CUTS]
        beside = jnp.any((faces < above) & (jnp.abs(faces) > _ON_LINE * above), axis=0)
        return _Cuts(jnp.where(faces < above, faces, -below), beside, count <= MAX_TRACED_CUTS)
    table = np.stack(np.broadcast_arrays(*(np.asarray(o, dtype=float) for o in offsets)))
    below, above = np.broadcast_to(below, table.shape[1:]), np.broadcast_to(above, table.shape[1:])
    table = np.sort(np.where((table > -below) & (table < above), table, np.inf), axis=0)
    repeated = np.zeros(table.shape, dtype=bool)
    repeated[1:] = np.isfinite(table[1:]) & (table[1:] <= np.where(np.isfinite(table[:-1]), table[:-1], np.inf)
                                             + _ON_LINE * above)
    table = np.sort(np.where(repeated, np.inf, table), axis=0)
    count = int(np.max(np.sum(np.isfinite(table), axis=0)))
    if not count:
        return None
    faces = table[:count]
    beside = np.any(np.isfinite(faces) & (np.abs(faces) > _ON_LINE * above), axis=0)
    return _Cuts(np.where(np.isfinite(faces), faces, -below), beside, np.ones_like(beside))


def _holds(xp, shape, points, axis, ends):
    """Whether a body spans the whole support on an axis; ``ends(b)`` is the support's reach on axis b."""
    flat = span(shape, axis)
    below, above = ends(axis)
    if flat is not None:
        slack = _ON_LINE * above
        return (flat[0] <= points[axis] - below + slack) & (flat[1] >= points[axis] + above - slack)
    if type(shape) is not Cylinder:
        return xp.asarray(False)
    square = 0.
    for b in range(3):
        if span(shape, b) is None:
            low, high = ends(b)
            offset = points[b] - shape.center[b]
            square = square + xp.maximum(xp.abs(offset - low), xp.abs(offset + high)) ** 2
    return square <= shape.radius ** 2


class _Samples:
    """The samples whose supports are cut, picked out of a full array, and the way back."""

    def __init__(self, xp, shape, axis=None, nodes=None, index=None):
        self.xp, self.shape, self.axis, self.nodes, self.index = xp, shape, axis, nodes, index

    def take(self, values):
        xp = self.xp
        full = xp.broadcast_to(xp.asarray(values), self.shape)
        if self.index is not None:
            return full[self.index]
        return xp.take(full, self.nodes, axis=self.axis, mode="clip")

    def put(self, values, mask, new):
        if self.index is not None and any(isinstance(v, jax.Array) for v in (values, new)):
            full = jnp.broadcast_to(values, self.shape)
            return full.at[self.index].set(jnp.where(mask, new, full[self.index]))
        if self.index is not None:
            result = np.array(np.broadcast_to(values, self.shape))
            result[self.index] = np.where(mask, new, result[self.index])
            return result
        where = tuple(self.nodes if a == self.axis else slice(None) for a in range(3))
        full = jnp.broadcast_to(values, self.shape)
        return full.at[where].set(jnp.where(mask, new, self.take(full)), mode="drop")


class CellReading(NamedTuple):
    """The values to write back: per block the samples, where they change, the edge value, its derivative along the
    conductivities of the medium table and the own share."""
    blocks: list

    def edge(self, values):
        for samples, mask, value, _, _, _ in self.blocks:
            values = samples.put(values, mask, value)
        return values

    def tangent(self, values):
        for samples, mask, _, tangent, _, _ in self.blocks:
            values = samples.put(values, mask, tangent)
        return values

    def fill(self, fraction):
        """The part of the fill that belongs to the piece itself, for its report."""
        for samples, _, _, _, layered, share in self.blocks:
            fraction = samples.put(fraction, layered, samples.take(fraction) * share)
        return fraction


def read_cells(xp, lattice, contacts, component, normal, support, fraction, medium, background, pieces, source, readers,
               *, media=None):
    """Paint the cut supports of one component; None where no support is cut.

    ``source`` is (declared positions, chosen position, chosen image) of the body that supplies each sample's
    surface, and ``readers`` maps (declared position, image) to its carried-on reading. ``medium``, ``background``
    and the bodies carry permittivities, or codes of the table ``media``.
    """
    bodies = pieces.bodies
    cuts = [_axis_cuts(lattice, component, axis, bodies) for axis in range(3)]
    if all(c is None for c in cuts):
        return None
    shape = np.broadcast_shapes(*(np.shape(a) for a in (fraction, *normal)))
    layers = [(index, image, reader, layer) for (index, image), reader in readers.items() for layer in reader.layers]
    inside = (fraction > 0) & (fraction < 1)
    if xp is np:
        wanted = np.zeros(shape, dtype=bool)
        for axis, cut in enumerate(cuts):
            if cut is not None:
                wanted |= (normal[axis] == 0) & cut.beside
        for _, _, _, layer in layers:
            wanted |= layer.mask
        index = np.nonzero(wanted & inside)
        blocks = [_Samples(np, shape, index=index)] if index[0].size else []
    else:
        blocks = []
        for axis, cut in enumerate(cuts):
            if cut is None:
                continue
            wanted = cut.beside
            if any(layer.axis == axis for *_, layer in layers):
                ops = jnp if is_tracer(cut.faces) else np
                wanted = wanted | ops.any(cut.faces > -support_ends(lattice, component, axis)[0], axis=0)
            line = wanted.reshape(-1)
            if is_tracer(line):
                size = min(len(line), sum(2 for body in bodies if span(body.shape, axis) is not None))
                nodes = jnp.nonzero(line, size=size, fill_value=len(line))[0]
            else:
                nodes = np.flatnonzero(np.asarray(line))
                if not nodes.size:
                    continue
            blocks.append(_Samples(jnp, shape, axis=axis, nodes=nodes))
    read = [_read_block(xp, samples, lattice, contacts, component, normal, support, fraction, medium, background,
                        pieces, cuts, source, layers, media) for samples in blocks]
    read = [block for block in read if block is not None]
    return CellReading(read) if read else None


def _match(samples, source, index, image):
    positions, chosen, chosen_image = source
    match = samples.take(chosen) == positions.index(index)
    for k, picked in zip(image, chosen_image):
        match = match & (samples.take(picked) == k)
    return match


def _edge_value(xp, geometry, mean, columns, own):
    """The edge permittivity from the content of its cells, all linear in the medium table."""
    from rfx.geometry._smoothing_media import _kottke_tensor_eps
    from rfx.geometry.outside_content import _SegmentContent
    f, normal, component, depth, widths, varies = geometry
    mean = xp.where(varies, mean, 1.)
    own = xp.where(varies, own, 1.)
    outside = xp.sum(depth * mean, axis=0)
    inverse = xp.sum(depth / mean, axis=0)
    content = _SegmentContent(outside, inverse, xp.zeros(f.shape, dtype=bool), None, None)
    projected = _kottke_tensor_eps(f, own, outside, *normal, outside_content=content, xp=xp)[component]
    used = widths > 0
    series = xp.sum(xp.where(used, widths / xp.where(used & varies, columns, 1.), 0.), axis=0)
    return xp.where(normal[component] == 0, 1 / xp.where(series > 0, series, 1.), projected)


def _read_block(xp, samples, lattice, contacts, component, normal, support, fraction, medium, background,
                pieces, cuts, source, layers, media):
    take = samples.take
    tables = [lambda painted: painted] if media is None else [
        table.__getitem__ for table in (media.eps, media.sigma) if table is not None]
    normal = tuple(take(n) for n in normal)
    f = take(fraction)
    reach = pieces.reach
    ends = [tuple(take(v) for v in support_ends(lattice, component, a)) for a in range(3)]
    tiny = [_ON_LINE * above for _, above in ends]
    points = {(body.index, body.image): tuple(take(p) for p in body.points) for body in pieces.bodies}

    layered = xp.zeros(f.shape, dtype=bool)
    ranges = [(-below, above) for below, above in ends]
    stacked = [xp.zeros(f.shape, dtype=bool) for _ in range(3)]
    members = []
    held = [xp.zeros(f.shape, dtype=bool) for _ in range(3)]
    for body in pieces.bodies:
        if body.index not in source[0]:
            continue
        match = _match(samples, source, body.index, body.image)
        if xp is np and not np.any(match):
            continue
        at = points[body.index, body.image]
        if type(body.shape) in (Box, Cylinder):
            for a in range(3):
                held[a] = xp.where(match, _holds(xp, body.shape, at, a, lambda b: ends[b]), held[a])
        for index, image, _, layer in layers:
            if (index, image) != (body.index, body.image):
                continue
            a = layer.axis
            mask = take(layer.mask) & match
            low, high = take(layer.low) - at[a], take(layer.high) - at[a]
            layered = layered | mask
            stacked[a] = stacked[a] | mask
            ranges[a] = (xp.where(mask, xp.maximum(low, -ends[a][0]), ranges[a][0]),
                         xp.where(mask, xp.minimum(high, ends[a][1]), ranges[a][1]))
            held[a] = xp.where(mask, (low <= -ends[a][0] + tiny[a]) & (high >= ends[a][1] - tiny[a]), held[a])
            solid = take(layer.solid) & match & ~mask
            first, last = take(layer.solid_low) - at[a], take(layer.solid_high) - at[a]
            held[a] = xp.where(solid, (first <= -ends[a][0] + tiny[a]) & (last >= ends[a][1] - tiny[a]), held[a])
            for other, piece, eps, shift, met in layer.members:
                start, end = span(piece, a)
                members.append((mask & take(met), a, start + shift - at[a], end + shift - at[a],
                                medium if eps is None else eps, other == index))
    active = [(normal[a] == 0) & held[a] for a in range(3)]
    hit = layered
    usable = xp.ones(f.shape, dtype=bool)
    lines = []
    for a, cut in enumerate(cuts):
        below, above = ends[a]
        rows = [-below, above]
        if cut is not None:
            usable = usable & take(cut.usable)
            hit = hit | (active[a] & take(cut.beside))
            for face in cut.faces:
                face = take(face)
                keep = stacked[a] | ((normal[a] == 0) & (active[a] | (xp.abs(face) <= tiny[a])))
                rows.append(xp.where(keep, face, -below))
        lines.append(xp.sort(xp.stack(xp.broadcast_arrays(*rows)), axis=0))
    hit = hit & usable & (f > 0) & (f < 1)
    for body in pieces.bodies:
        if contacts is None or type(body.shape) is not Cylinder:
            continue
        contact = contacts.contact(component, body.shape, body.image)
        if contact is not None and contact.wall is not None:
            along = xp.ones(f.shape, dtype=bool)
            for a in range(3):
                if span(body.shape, a) is None:
                    along = along & (normal[a] == 0)
            hit = hit & (layered | ~(along & take(contact.wall)))
    if xp is np and not hit.any():
        return None

    face = take(pieces.face)
    outer = take(support.outer)
    intervals = []
    for body in pieces.bodies:
        low, high, tests = take(body.low), take(body.high), []
        if type(body.shape) in (Box, Cylinder):
            at = list(points[body.index, body.image])
            moved = False
            for a in range(3):
                flat = span(body.shape, a)
                if flat is None:
                    continue
                start, end = flat[0] - at[a], flat[1] - at[a]
                along = (normal[a] == 0) & (active[a] | (xp.abs(start) <= tiny[a]) | (xp.abs(end) <= tiny[a]))
                at[a] = xp.where(along, (flat[0] + flat[1]) / 2, at[a])
                tests.append((a, along, start, end))
                moved = moved | along
            from rfx.geometry.outside_content import _line_interval
            first, last = _line_interval(xp, body.shape, tuple(at), normal, reach)
            excluded = take(body.excluded)
            first = xp.where(excluded, reach, xp.clip(first, -reach, reach))
            last = xp.maximum(first, xp.where(excluded, reach, xp.clip(last, -reach, reach)))
            low, high = xp.where(moved, first, low), xp.where(moved, last, high)
        intervals.append((low, high, body.eps, tests))
    marks = [-reach * xp.ones(f.shape, dtype=f.dtype), reach * xp.ones(f.shape, dtype=f.dtype)]
    marks = xp.sort(xp.stack(marks + [xp.broadcast_to(v, f.shape) for low, high, *_ in intervals
                                      for v in (low, high)]), axis=0)
    lower, upper = marks[:-1], marks[1:]
    middle = lower + (upper - lower) / 2
    from rfx.geometry.outside_content import _portion_weight
    depth = _portion_weight(xp, lower, upper, face, outer)
    if pieces.own is not None:
        gaps = [(take(a), take(b)) for a, b in pieces.own.gaps]
        depth = xp.where(take(pieces.own.thin), _portion_weight(xp, lower, upper, face, outer, gaps=gaps), depth)
    total = xp.sum(depth, axis=0)
    depth = xp.where(total > 0, depth / xp.where(total > 0, total, 1), (lower <= face) & (face < upper))
    base = xp.broadcast_to(take(background), f.shape)

    counts = [line.shape[0] - 1 for line in lines]
    lines = [xp.stack(xp.broadcast_arrays(*line)) for line in lines]
    others = [a for a in range(3) if a != component]
    whole = [xp.maximum(high - low, 0) for low, high in ranges]
    whole = [xp.where(w > 0, w, 1) for w in whole]
    slices = xp.zeros((counts[component],) + f.shape, dtype=f.dtype)
    empty = (xp.zeros(depth.shape, dtype=f.dtype), slices, xp.zeros(f.shape, dtype=f.dtype))
    start = ((empty,) * len(tables), slices, xp.zeros(f.shape, dtype=f.dtype),
             xp.full(depth.shape, xp.inf, dtype=f.dtype), xp.full(depth.shape, -xp.inf, dtype=f.dtype),
             xp.full(f.shape, xp.inf, dtype=f.dtype), xp.full(f.shape, -xp.inf, dtype=f.dtype))

    def step(carry, cell):
        sums, widths, share, least, most, own_least, own_most = carry
        centre, probe, weight = [], [], []
        for a in range(3):
            left, right = lines[a][cell[a]], lines[a][cell[a] + 1]
            middle_a = (left + right) / 2
            centre.append(middle_a)
            probe.append(xp.where(active[a], middle_a, xp.where(middle_a < 0, -tiny[a], tiny[a])))
            within = (middle_a > ranges[a][0]) & (middle_a < ranges[a][1])
            weight.append(xp.where(within, right - left, 0) / whole[a])
        values = xp.broadcast_to(base, middle.shape)
        for low, high, eps, tests in intervals:
            here = (low <= middle) & (middle < high)
            for a, along, first, last in tests:
                here = here & (~along | ((first <= probe[a]) & (probe[a] < last)))
            values = xp.where(here, eps, values)
        own = xp.broadcast_to(xp.asarray(medium, dtype=f.dtype if media is None else None), f.shape)
        mine = xp.ones(f.shape, dtype=f.dtype)
        for mask, a, first, last, eps, itself in members:
            here = mask & (first <= centre[a]) & (centre[a] < last)
            own = xp.where(here, eps, own)
            mine = xp.where(here, float(itself), mine)
        area = weight[0] * weight[1] * weight[2]
        across = weight[others[0]] * weight[others[1]]
        k = cell[component]
        added = []
        for table, (mean, columns, own_mean) in zip(tables, sums):
            line, body = table(values), table(own)
            column = across * (f * body + (1 - f) * (depth * line).sum(axis=0))
            columns = ([*columns[:k], columns[k] + column, *columns[k + 1:]] if xp is np
                       else columns.at[k].add(column))
            added.append((mean + area * line, columns, own_mean + area * body))
        widths = [*widths[:k], weight[component], *widths[k + 1:]] if xp is np else widths.at[k].set(weight[component])
        positive = area > 0
        seen = positive & (depth > 0)
        return (tuple(added), widths, share + area * mine,
                xp.where(seen, xp.minimum(least, values), least), xp.where(seen, xp.maximum(most, values), most),
                xp.where(positive, xp.minimum(own_least, own), own_least),
                xp.where(positive, xp.maximum(own_most, own), own_most))

    cells = np.asarray(list(product(*(range(n) for n in counts))), dtype=np.int32)
    sums, widths, share, least, most, own_least, own_most = _cell_stream(xp, step, start, cells)
    varies = hit & (xp.any(most > least, axis=0) | (own_most > own_least))
    widths = xp.stack(widths) if xp is np else widths
    of = xp if media is None or media.host else jnp
    sums = [(mean, of.stack(columns) if xp is np else columns, own) for mean, columns, own in sums]
    geometry = f, normal, component, depth, widths, varies
    value, tangent = _edge_value(of, geometry, *sums[0]), None
    if len(sums) > 1:
        from rfx.geometry._smoothing_media import material_tangent
        tangent = material_tangent(of, partial(_edge_value, jnp, geometry), *sums)
    return samples, varies, value, tangent, layered, share
