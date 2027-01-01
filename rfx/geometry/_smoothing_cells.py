"""The volume of an edge's support beside its normal line.

The normal line through an edge reads the media along the surface normal. Across the normal the support is a
cell wide, and the flat face of another body can cut it beside the line. This module cuts the support at every
flat face inside it and paints each part in declaration order, so that a medium counts by the volume it fills.
As for a face on the line itself, the parts act side by side across the E component and one after the other
along it. With a medium table the parts are painted with medium codes, and the conductivity is the derivative
of the edge along the table.

Box faces on several axes partition the whole support. An isolated box uses the product of its axial shares.
A curved surface is read as its tangent plane.
Another curved body is read on the line. On traced bounds at most ``MAX_TRACED_CUTS`` faces of one axis may cut
one support; a drawing with more is refused.
"""
from __future__ import annotations

from itertools import product
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from rfx._traced_check import host_callbacks_admitted, traced_check
from rfx.core.jax_utils import is_tracer
from rfx.errors import RfxUnsupported
from rfx.geometry._smoothing_contact import _near
from rfx.geometry._smoothing_stack import ENDLESS, span_or_bounds, support_ends, with_span
from rfx.geometry._smoothing_support import double_number, end_rounding, omitted, ranked, rounding, span
from rfx.geometry.csg import Box, Cylinder, Sphere, declared_bounds
from rfx.model.line_streams import _cell_stream

MAX_TRACED_CUTS = 4
_ON_LINE = 1e-9
_NEAR = 1e-3
_SLIVER = 1e-14


class LineBody(NamedTuple):
    """One shape image on the normal line: its declared place, sample points, medium and interval."""
    index: int
    image: tuple
    shape: Any
    points: tuple
    eps: Any
    medium: Any
    low: Any
    high: Any
    excluded: Any


def _touches(lattice, axis, end, line):
    """Whether a fixed face lies on the samples of an axis by the rule of the contacts."""
    return _near(np, np.asarray(line, dtype=np.float64), double_number(end), lattice.floor(axis))


def _cut_lines(lattice, component, axis, bodies):
    """The positions of an axis whose support holds a flat face, those where it lies off the sample, the largest
    number of faces in one support as far as the drawing tells it before compilation, and which faces can move.

    A traced face within rounding of the end of two supports counts for the first: each end takes one position.
    """
    below, above = support_ends(lattice, component, axis)
    crossed = beside = None
    fixed: list = []
    moving: dict[tuple, list] = {}
    for body in bodies:
        ends = span(body.shape, axis)
        if ends is None:
            continue
        line = lattice._local(axis, lattice._line(axis, component == axis, body.image[axis]))
        for end in ends:
            offset = end - line
            inside = (offset > -below) & (offset < above)
            if is_tracer(inside):
                inside = inside & (jnp.cumsum(inside.ravel()).reshape(inside.shape) == 1)
            off = inside & ((abs(offset) > _ON_LINE * above) if is_tracer(offset) else ~_touches(lattice, axis, end, line))
            crossed = inside if crossed is None else crossed | inside
            beside = off if beside is None else beside | off
            moves = is_tracer(offset) or is_tracer(inside)
            moving.setdefault((body.index, body.image), []).append(moves)
            if not moves:
                near = (offset > -below - _NEAR * above) & (offset < above + _NEAR * above)
                fixed.append(np.where(near, offset, np.inf))
    most = sum(sum(marks) for marks in moving.values())
    if fixed:
        table = np.sort(np.stack(np.broadcast_arrays(*fixed)), axis=0)
        there = np.isfinite(table)
        most += int((there[:1].sum(axis=0) + (there[1:] & (table[1:] > table[:-1])).sum(axis=0)).max(initial=0))
    return crossed, beside, (most, moving)


class _Line(NamedTuple):
    """The marks that cut the supports along one axis, and the faces inside them.

    Where a face can move, faces at one place are marks of their own with no length between them. Lower ends come
    first there and upper ends last, so that a body that touches another one has the slope of the two pushed into
    each other. ``place`` then holds for each body whether its two faces are marks, and which; fixed faces at one
    place share a mark.
    """
    marks: Any
    faces: tuple = ()
    place: Any = None

    def covers(self, xp, cell, probe, key, first, last):
        """Whether the body with these two ends holds the point ``probe`` of a cell."""
        start, stop = first <= probe, last <= probe
        if self.place is not None and key in self.place:
            start, stop = (xp.where(marked, place <= cell, plain)
                           for plain, (marked, place) in zip((start, stop), self.place[key]))
        return start & ~stop


def _enters(xp, body, at, ends):
    """Whether the box around a body that is there reaches into each support, in a compiled call by more than rounding."""
    there = xp.ones((), dtype=bool) if omitted(body.shape) is None else ~omitted(body.shape)
    for point, (below, above), low, high in zip(at, ends, *declared_bounds(body.shape)):
        first, last = (0., 0.) if xp is np else end_rounding(body.shape, point, low, high, below + above)
        there = there & (low - point < above - first) & (high - point > last - below)
    return there


def _cuts(xp, axis, bodies, points, ends, limits, everywhere, at_sample, entered, maxima):
    """The faces of one axis inside each support, of bodies that enter it.

    ``at_sample`` marks the supports that count a face through the sample itself, ``everywhere`` those that count
    any face. The host bounds their count from the fixed positions plus the number of moving faces, and says which
    faces those are: in a compiled call every sample point is traced.
    """
    below, above = ends[axis]
    faces, keys, moves = [], [], []
    most, moving = limits
    for body in bodies:
        flat = span(body.shape, axis)
        if flat is None:
            continue
        at = points[body.index, body.image]
        there = entered[body.index, body.image] & (everywhere | at_sample)
        for end in flat:
            offset = end - at[axis]
            counts = there & (everywhere | (xp.abs(offset) <= _ON_LINE * above))
            faces.append(xp.where(counts & (offset > -below) & (offset < above), offset, above))
        keys.append((body.index, body.image))
        moves += moving[keys[-1]]
    if not faces:
        return _Line(xp.stack(xp.broadcast_arrays(-below, above)))
    faces = xp.broadcast_arrays(*faces)
    limit = min(len(faces), most)
    if any(moves) and any(map(is_tracer, faces)):
        far = jnp.max(jnp.stack(xp.broadcast_arrays(*(xp.abs(points[key][axis]) for key in keys))), axis=0)
        return _moving_cuts(faces, keys, moves, below, above, limit, rounding(far, above), maxima)
    table = _apart(xp, xp.sort(xp.stack(faces), axis=0), above)
    if not is_tracer(table):
        limit = int(xp.max(xp.sum(table < above, axis=0), initial=0))
    cut = tuple(xp.where(face < above, face, -below) for face in table[:limit])
    return _Line(xp.sort(xp.stack(xp.broadcast_arrays(-below, above, *cut)), axis=0), cut)


def _apart(xp, table, above):
    """A sorted table with each place once, padded with ``above``."""
    first = xp.concatenate([xp.ones_like(table[:1], dtype=bool), table[1:] > table[:-1]])
    return xp.sort(xp.where(first & (table < above), table, above), axis=0)


def _moving_cuts(faces, keys, moves, below, above, limit, step, maxima):
    """The marks of an axis on which a face can move, with their numbers; see :class:`_Line`."""
    lower = [n for n, moving in enumerate(moves) if moving and n % 2 == 0]
    fixed = [n for n, moving in enumerate(moves) if not moving]
    listed = lower + fixed + [n for n, moving in enumerate(moves) if moving and n % 2 == 1]
    marks, order, rank = ranked(jnp.stack([faces[n] for n in listed]), step)
    inside = kept = marks < above
    if len(fixed) > 1:
        still = inside & (order >= len(lower)) & (order < len(lower) + len(fixed))
        latest = jax.lax.cummax(jax.lax.stop_gradient(jnp.where(still, marks, -below)), axis=0)
        first = jnp.cumsum(still, axis=0) == 1
        kept = inside & ~(still & ~first & jnp.concatenate([still[:1], marks[1:] <= latest[:-1] + step]))
        marks = jnp.take_along_axis(jnp.where(kept, marks, above), jnp.argsort(~kept, axis=0), axis=0)
    inside, place = (jnp.take_along_axis(v, rank, axis=0) for v in (inside, jnp.cumsum(kept, axis=0)))
    if limit > MAX_TRACED_CUTS and (maxima is not None or host_callbacks_admitted()):
        there = marks < above
        apart = jnp.sum(there[:1], axis=0) + jnp.sum(there[1:] & (marks[1:] > marks[:-1] + step), axis=0)
        most = 2 * MAX_TRACED_CUTS
        crowded = jnp.max(jnp.where(jnp.sum(there, axis=0) > most, jnp.sum(there, axis=0), apart), initial=0)
        if maxima is None:
            _check_faces(crowded)
        else:
            maxima.append(crowded)
        limit = min(limit, most)
    at = {n: k for k, n in enumerate(listed)}
    places = {key: tuple((inside[at[n]], place[at[n]]) for n in (2 * m, 2 * m + 1)) for m, key in enumerate(keys)}
    low, high = (jnp.broadcast_to(v, faces[0].shape)[None] for v in (-below, above))
    return _Line(jnp.concatenate([low, marks[:limit], high]),
                 tuple(jnp.where(m < above, m, -below) for m in marks[:limit]), places)


def _unjudged(xp, contacts, component, axis, bodies, points, entered, tiny, take):
    """The samples on a face in the field arithmetic whose contact, judged in double precision, is not there.

    The line through such a sample does not share the face between its two sides, so its cell must be read.
    """
    found = xp.zeros((), dtype=bool)
    for body in bodies:
        flat = span(body.shape, axis)
        if flat is None:
            continue
        at = points[body.index, body.image]
        contact = None if contacts is None else contacts.contact(component, body.shape, body.image)
        plane = None if contact is None else contact.planes.get(axis)
        there = entered[body.index, body.image]
        for side, end in enumerate(flat):
            held = False if plane is None else take((plane.lower, plane.upper)[side])
            found = found | (there & (xp.abs(end - at[axis]) <= tiny) & ~xp.asarray(held))
    return found


def _check_faces(count):
    traced_check("subpixel smoothing", "flat faces in one cell", _few_faces, count)


def _few_faces(count):
    if count > MAX_TRACED_CUTS:
        raise RfxUnsupported(
            f"subpixel smoothing: {int(count)} flat faces of bodies with traced coordinates cut the cell of one edge "
            f"on one axis, and at most {MAX_TRACED_CUTS} are read. Use a finer mesh there, or concrete coordinates")


def _holds(xp, shape, points, axis, ends, normal, slack):
    """Whether the surface of a body goes on across the whole support on an axis; a curved one as its tangent plane."""
    flat = span(shape, axis)
    if flat is not None:
        below, above = ends[axis]
        return (flat[0] <= points[axis] - below + slack) & (flat[1] >= points[axis] + above - slack)
    if type(shape) is not Cylinder:
        return True
    square = 0.
    for b in range(3):
        if span(shape, b) is None:
            low, high = ends[b]
            offset = points[b] - shape.center[b]
            square = square + xp.maximum(xp.abs(offset - low), xp.abs(offset + high)) ** 2
    return (normal["xyz".index(shape.axis)] == 0) | (square <= shape.radius ** 2)


def _plane_share(xp, distance, spreads):
    """The part of a rectangular cell before a plane at this distance from its centre.

    ``spreads`` are the half widths of the cell projected on the plane's normal, so the part is the distribution
    of a sum of three centred uniforms: the mean of that of the two wider ones over the narrowest.
    """
    from rfx.geometry.outside_content import _depth_cdf
    x, y, z = spreads
    a = xp.maximum(xp.maximum(x, y), z)
    c = xp.minimum(xp.minimum(x, y), z)
    b = xp.maximum(xp.minimum(x, y), xp.minimum(xp.maximum(x, y), z))
    corner = xp.where((a > 0) & (b > 0), 24 * a * b, 1.)
    wide = xp.where(a > 0, a, 1.)

    def primitive(u):
        lower = xp.maximum(u + a + b, 0.) ** 3 / corner
        middle = (u + a) ** 2 / (4 * wide) + b ** 2 / (12 * wide)
        upper = u + xp.maximum(a + b - u, 0.) ** 3 / corner
        return xp.where(u < b - a, lower, xp.where(u > a - b, upper, middle))

    thin = c <= 8 * np.finfo(np.asarray(c).dtype if xp is np else c.dtype).eps ** .5 * a
    width = xp.where(thin, 1., 2 * c)
    ends = primitive(xp.stack([distance - c, distance + c]))
    offset = np.sqrt(.6) * c
    few = _depth_cdf(xp, xp.stack([distance - offset, distance, distance + offset]), a, b)
    few = (5 * few[0] + 8 * few[1] + 5 * few[2]) / 18
    return xp.clip(xp.where(thin, few, (ends[1] - ends[0]) / width), 0., 1.)


class _Samples:
    """The samples whose supports are cut, picked out of a full array, and the way back."""

    def __init__(self, xp, shape, index):
        self.xp, self.shape, self.index = xp, shape, index
        self.places = None if xp is np else jnp.stack([jnp.asarray(i, dtype=jnp.int32) for i in index], axis=-1)

    def take(self, values):
        full = self.xp.broadcast_to(self.xp.asarray(values), self.shape)
        if self.xp is np:
            return full[self.index]
        every = (0, 1, 2)
        return jax.lax.gather(full, self.places, jax.lax.GatherDimensionNumbers((), every, every), (1, 1, 1),
                              mode="clip")

    def put(self, values, mask, new):
        if self.xp is np and not any(isinstance(v, jax.Array) for v in (values, new)):
            result = np.array(np.broadcast_to(values, self.shape))
            result[self.index] = np.where(mask, new, result[self.index])
            return result
        full = jnp.broadcast_to(values, self.shape)
        return full.at[self.index].set(jnp.where(mask, new, full.at[self.index].get(mode="clip")), mode="drop")


class CellReading(NamedTuple):
    """What to write back: the samples, where they change, the edge value and its derivative along every direction
    for each medium table, where the surface is one of several layers and the own share there. ``table`` is the
    medium table that is read."""
    samples: Any
    mask: Any
    edges: list
    layered: Any
    share: Any
    table: int = 0

    def edge(self, values):
        return self.samples.put(values, self.mask, self.edges[self.table][0])

    def tangent(self, direction, values):
        return self.samples.put(values, self.mask, self.edges[self.table][1][direction])

    def fill(self, fraction):
        """The part of the fill that belongs to the piece itself, for its report."""
        return self.samples.put(fraction, self.layered, self.samples.take(fraction) * self.share)


def _box_corner(xp, lattice, component, body):
    """For an isolated box, the axial and transverse shares at its edges and corners."""
    shares = []
    for a in range(3):
        below, above = support_ends(lattice, component, a)
        low, high = span(body.shape, a)
        width = xp.minimum(high - body.points[a], above) - xp.maximum(low - body.points[a], -below)
        shares.append(xp.clip(width / (above + below), 0., 1.))
    x, y, z = (s < 1 for s in shares)
    corner = (x & y) | (x & z) | (y & z)
    if is_tracer(component):
        across = [shares[(a + 1) % 3] * shares[(a + 2) % 3] for a in range(3)]
        return corner, _component(shares, component), _component(across, component)
    return corner, shares[component], shares[(component + 1) % 3] * shares[(component + 2) % 3]


def _round_shows(xp, body, ends, boxes):
    """Whether a Cylinder or a Sphere, not only the box around it, reaches into the support, and beyond ``boxes`` there.

    ``boxes`` are Boxes of the same medium: the part of a rod inside one is no other body.
    """
    shape, apart = body.shape, 0.
    held = [True if omitted(box.shape) is None else ~omitted(box.shape) for box in boxes]
    for a, (below, above) in enumerate(ends):
        slack = 1e-4 * (below + above)
        low, high = span_or_bounds(shape, a)
        low, high = xp.maximum(low - body.points[a], -below), xp.minimum(high - body.points[a], above)
        for n, box in enumerate(boxes):
            first, last = span(box.shape, a)
            held[n] = held[n] & (first - box.points[a] <= low + slack) & (last - box.points[a] >= high - slack)
    for a, (below, above) in enumerate(ends):
        if type(shape) is Sphere or shape.axis != "xyz"[a]:
            centre = shape.center[a] - body.points[a]
            apart = apart + xp.maximum(xp.maximum(centre - above, -below - centre), 0.)**2
    shows = apart < shape.radius**2
    for inside in held:
        shows = shows & ~inside
    return shows


def box_support(xp, lattice, component, bodies, positions, fraction, *, selected=None):
    """The fill, isolated box shortcut and mask of supports to partition at all box faces."""
    if len(bodies) == 1 and type(bodies[0].shape) is Box:
        corner = _box_corner(xp, lattice, component, bodies[0])
        cut, along, across = corner
        return xp.where(cut, along * across, fraction), corner, None
    if not any(body.index in positions and type(body.shape) is Box for body in bodies):
        return fraction, None, None
    ends = [support_ends(lattice, component, a) for a in range(3)]
    own = entered = False
    blocked = np.bool_(False)
    axes = [False] * 3
    boxes = [body for body in bodies if body.index in positions and type(body.shape) is Box]
    for body in bodies:
        if type(body.shape) not in (Box, Cylinder, Sphere):
            return fraction, None, None
        inside, cuts, begins = True, [], True
        if (hidden := omitted(body.shape)) is not None:
            inside = begins = ~hidden
        for a, (below, above) in enumerate(ends):
            low, high = span_or_bounds(body.shape, a)
            left, right = low - body.points[a], high - body.points[a]
            first = last = _ON_LINE * (above + below)
            begins = begins & (left < above - first) & (right > last - below)
            if xp is not np:
                first, last = (xp.maximum(first, end) for end in end_rounding(body.shape, body.points[a], low, high, above + below))
            inside = inside & (left < above - first) & (right > last - below)
            cuts.append((left > first - below) | (right < above - last))
        if body.index in positions:
            member, started = (v if selected is None else v & (selected == body.index) for v in (inside, begins))
            entered = entered | started
        if type(body.shape) is not Box:
            covers = boxes if selected is None and body.index in positions else []
            blocked = blocked | (inside & _round_shows(xp, body, ends, covers))
            continue
        if body.index in positions:
            own = own | (member & (cuts[0] | cuts[1] | cuts[2]))
        axes = [old | (inside & cut) for old, cut in zip(axes, cuts)]
    x, y, z = axes
    partition = own & ((x & y) | (x & z) | (y & z)) & ~blocked
    if all(type(body.shape) is Box for body in bodies if body.index in positions):
        fraction = xp.where(entered, fraction, 0.)
    elif selected is not None:
        for box in boxes:
            fraction = xp.where((selected == box.index) & ~entered, 0., fraction)
    return fraction, None, partition


def shared_volumes(parts):
    """The volume of each Box in cells that all of them reach, where an overlap goes in equal parts to all in it.

    ``parts`` holds the two ends of each Box on each axis in each cell, cut to the cell: (bodies, 3, 2, cells).
    """
    marks = np.sort(np.concatenate([parts[:, :, 0], parts[:, :, 1]]), axis=0)
    middle = (marks[1:] + marks[:-1]) / 2
    inside = [(parts[:, None, a, 0] <= middle[None, :, a]) & (middle[None, :, a] < parts[:, None, a, 1])
              for a in range(3)]
    widths = np.diff(marks, axis=0)
    volumes = np.zeros((len(parts), parts.shape[-1]))
    for i, j, k in product(range(len(middle)), repeat=3):
        taken = inside[0][:, i] & inside[1][:, j] & inside[2][:, k]
        volumes += taken * (widths[i, 0] * widths[j, 1] * widths[k, 2] / np.maximum(taken.sum(axis=0), 1))
    return volumes


def box_content(shape, boxes, ends):
    """The cells that each Box reaches and its volume in them, an overlap in equal parts to all that share it.

    ``boxes`` holds the two faces of each Box on each axis and ``ends`` those of the cells of a grid of this
    ``shape``. Returns for each Box the ascending places in the flat grid and the volumes.
    """
    pattern = np.zeros(shape, dtype=np.int32)
    members: list[tuple[int, ...]] = [()]
    found = []
    for n, box in enumerate(boxes):
        lengths = [np.maximum(np.minimum(high, right) - np.maximum(low, left), 0.)
                   for (low, high), (left, right) in zip(box, ends)]
        index = np.ix_(*(np.flatnonzero(line) for line in lengths))
        x, y, z = (line[i.ravel()] for line, i in zip(lengths, index))
        volume = x[:, None, None] * y[:, None] * z
        found.append((np.ravel_multi_index(np.broadcast_arrays(*index), shape).ravel(), volume.ravel()))
        if volume.size:
            before, place = np.unique(pattern[index], return_inverse=True)
            pattern[index] = len(members) + place.reshape(volume.shape)
            members += [(*members[p], n) for p in before]
    flat = pattern.ravel()
    cells = np.flatnonzero(np.array([len(m) > 1 for m in members])[flat])
    cells = cells[np.argsort(flat[cells], kind="stable")]
    for here in np.split(cells, np.flatnonzero(np.diff(flat[cells])) + 1) if cells.size else ():
        sharing = members[flat[here[0]]]
        there = np.unravel_index(here, shape)
        parts = np.array([[(np.maximum(boxes[n][a][0], ends[a][0][there[a]]),
                            np.minimum(boxes[n][a][1], ends[a][1][there[a]])) for a in range(3)] for n in sharing])
        for n, volume in zip(sharing, shared_volumes(parts)):
            places, volumes = found[n]
            volumes[np.searchsorted(places, here)] = volume
    return found


def box_fill(lattice, component, bodies, positions, boxes, fraction):
    """The fill for the report: what the group's Boxes cover together where they share a cell or end inside it.

    The run divides such a cell at the faces of the Boxes, while ``fraction`` knows only the face nearest to it.
    A cell that a curved body reaches keeps its ``fraction``.
    """
    own = [body for body in bodies if body.index in positions and type(body.shape) is Box]
    if not own or any(map(is_tracer, (boxes, fraction))):
        return fraction
    if any(type(body.shape) not in (Box, Cylinder, Sphere) for body in bodies):
        return fraction
    fraction = np.array(fraction)
    supports = [tuple(np.broadcast_to(np.ravel(side), fraction.shape[a:a + 1])
                      for side in support_ends(lattice, component, a)) for a in range(3)]
    origin = [np.broadcast_to(np.ravel(line), fraction.shape[a:a + 1]) for a, line in enumerate(own[0].points)]
    ends = [(line - below, line + above) for line, (below, above) in zip(origin, supports)]

    def faces(body, a):
        """The two faces of the image that this body stands for, in the coordinates of the first body."""
        low, high = span_or_bounds(body.shape, a)
        if "xyz"[a] not in getattr(lattice.grid, "periodic_axes", ""):
            return low, high
        period = float(lattice.grid.domain[a])
        shift = round(float(np.ravel(body.points[a])[0] - origin[a][0]) / period) * period
        return low - shift, high - shift

    count = np.zeros(fraction.shape, dtype=np.int32)
    covered = np.zeros(fraction.shape)
    for places, volumes in box_content(fraction.shape, [[faces(body, a) for a in range(3)] for body in own], ends):
        count.flat[places] += 1
        covered.flat[places] += volumes
    wanted = count > 1
    if boxes is not None:
        wanted |= np.asarray(boxes)
    for body in bodies:
        if type(body.shape) is not Box:
            reached = [np.flatnonzero((low < right) & (high > left)) for (low, high), (left, right) in zip(
                (faces(body, a) for a in range(3)), ends)]
            wanted[np.ix_(*reached)] = False
    x, y, z = (below + above for below, above in supports)
    return np.where(wanted, covered / (x[:, None, None] * y[:, None] * z), fraction)


def read_cells(xp, lattice, contacts, component, normal, support, fraction, medium, background, pieces, source, readers,
               *, media=None, boxes=None, plan=None):
    """Paint the cut supports of one component; None where no support is cut.

    ``source`` is (declared positions, chosen position, chosen image) of the body that supplies each sample's
    surface, and ``readers`` maps (declared position, image) to its carried-on reading. ``medium``, ``background``
    and the bodies carry permittivities, or codes of the tables ``media``, which are all read on the same cells.
    """
    bodies = pieces.bodies
    if plan is not None and plan.layers is not None:
        layers = plan.layers(readers)
    else:
        layers = [(i, image, reader, layer) for (i, image), reader in readers.items() for layer in reader.layers]

    def read(samples, maxima=None):
        return _read_block(xp, samples, lattice, contacts, component, normal, support, fraction, medium,
                           background, pieces, source, layers, media, limits, boxes, maxima)

    if plan is not None:
        from rfx.geometry._smoothing_fold import _partition
        if not plan.size:
            return None
        limits = plan.limits
        mixed = (fraction > 0.) & (fraction < 1.)
        extra = False if boxes is None else boxes
        for _, _, _, layer in layers:
            extra = extra | (mixed & layer.mask)
        wanted = False
        for a, plane in enumerate(plan.planes):
            if plane is not None:
                wanted = wanted | (plane[component] & (extra | (mixed & (xp.abs(normal[a]) != 1.))))
        return _partition(background, plan.size, wanted, read, plan.maxima)
    lines = [_cut_lines(lattice, component, axis, bodies) for axis in range(3)]
    if all(crossed is None for crossed, *_ in lines):
        return None
    shape = np.broadcast_shapes(*(np.shape(a) for a in (fraction, *normal)))
    inside = (fraction > 0) & (fraction < 1)
    round_source = {body.index for body in bodies if body.index in source[0]
                    and type(body.shape) in (Sphere, Cylinder)}
    if xp is np:
        wanted = np.zeros(shape, dtype=bool)
        curved = np.isin(source[1], [source[0].index(i) for i in round_source])
        for axis, (crossed, beside, _) in enumerate(lines):
            if crossed is not None:
                wanted |= (normal[axis] == 0) & beside
                wanted |= curved & crossed & (normal[axis] != 0) & (abs(normal[axis]) != 1)
        for _, _, _, layer in layers:
            wanted |= layer.mask
        wanted &= inside
        if boxes is not None:
            wanted |= boxes
            if not boxes.any():
                boxes = None
        index = np.nonzero(wanted)
    else:
        planes, size = _sample_planes(lines, shape, boxes is not None or bool(round_source), layers, bodies)
        if is_tracer(planes):
            index = jnp.nonzero(jnp.broadcast_to(planes, shape), size=size, fill_value=shape)
        else:
            index = np.nonzero(np.broadcast_to(planes, shape))
    if not index[0].size:
        return None
    limits = [most for *_, most in lines]
    result = read(_Samples(xp, shape, index))
    return None if result is None else CellReading(*result)


def _sample_planes(lines, shape, all_faces, layers=(), bodies=None):
    """Bound the union by summing plane areas over axes, capped by the grid.

    A traced mask takes one position for each drawn end of ``bodies``, or without them every position of the axis.
    """
    planes, count = np.zeros((1, 1, 1), dtype=bool), 0
    for axis, (crossed, beside, _) in enumerate(lines):
        if crossed is None:
            continue
        wanted = beside
        if all_faces or is_tracer(beside) or any(layer.axis == axis for *_, layer in layers):
            wanted = crossed
        size = np.size(wanted) if is_tracer(wanted) else int(np.sum(wanted))
        if is_tracer(wanted) and bodies is not None:
            size = min(size, sum(2 for body in bodies if span(body.shape, axis) is not None))
        count += size * (shape[0] * shape[1] * shape[2] // shape[axis])
        planes = planes | wanted
    return planes, min(count, int(np.prod(shape)))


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
    f, normal, component, depth, widths, varies, by_column = geometry
    mean = xp.where(varies, mean, 1.)
    own = xp.where(varies, own, 1.)
    outside = xp.sum(depth * mean, axis=0)
    inverse = xp.sum(depth / mean, axis=0)
    content = _SegmentContent(outside, inverse, xp.zeros(f.shape, dtype=bool), None, None)
    diagonal = _kottke_tensor_eps(f, own, outside, *normal, outside_content=content, xp=xp)
    projected = _component(diagonal, component)
    used = columns > 0
    series = xp.sum(xp.where(used, widths / xp.where(used & varies, columns, 1.), 0.), axis=0)
    return xp.where(by_column, 1 / xp.where(series > 0, series, 1.), projected)


def _component(values, axis):
    """One of three components, including a mapped Yee direction."""
    if not is_tracer(axis):
        return values[axis]
    return jnp.where(axis == 0, values[0], jnp.where(axis == 1, values[1], values[2]))


def _columns(counts, component):
    return max(counts) if is_tracer(component) else counts[component]


def _read_block(xp, samples, lattice, contacts, component, normal, support, fraction, medium, background,
                pieces, source, layers, media, limits, boxes, maxima):
    from rfx.geometry.smoothing import _normal_tie
    take, tie = samples.take, _normal_tie(lattice.grid)
    tables = [lambda painted: painted] if media is None else [
        table.__getitem__ for sample in media for table in (sample.eps, *sample.sigma)]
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
    curved = xp.zeros(f.shape, dtype=bool)
    media_of = {body.index: body.medium for body in pieces.bodies}
    own_medium = next((media_of[i] for i in source[0] if i in media_of), None)
    for body in pieces.bodies:
        if body.index not in source[0]:
            continue
        match = _match(samples, source, body.index, body.image)
        if xp is np and not np.any(match):
            continue
        at = points[body.index, body.image]
        if type(body.shape) in (Box, Cylinder, Sphere):
            curved = curved | (match & (type(body.shape) is not Box))
            for a in range(3):
                held[a] = xp.where(match, _holds(xp, body.shape, at, a, ends, normal, tie), held[a])
        for index, image, _, layer in layers:
            if (index, image) != (body.index, body.image):
                continue
            a = layer.axis
            if not layer.members:
                first, last = take(layer.solid_low) - at[a], take(layer.solid_high) - at[a]
                held[a] = xp.where(take(layer.solid) & match,
                                   (first <= -ends[a][0] + tie) & (last >= ends[a][1] - tie), held[a])
                continue
            mask = take(layer.mask) & match
            low, high = take(layer.low) - at[a], take(layer.high) - at[a]
            layered = layered | mask
            stacked[a] = stacked[a] | mask
            ranges[a] = (xp.where(mask, xp.maximum(low, -ends[a][0]), ranges[a][0]),
                         xp.where(mask, xp.minimum(high, ends[a][1]), ranges[a][1]))
            held[a] = xp.where(mask, (low <= -ends[a][0] + tie) & (high >= ends[a][1] - tie), held[a])
            solid = take(layer.solid) & match & ~mask
            first, last = take(layer.solid_low) - at[a], take(layer.solid_high) - at[a]
            held[a] = xp.where(solid, (first <= -ends[a][0] + tie) & (last >= ends[a][1] - tie), held[a])
            for other, piece, eps, shift, met in layer.members:
                start, end = span(piece, a)
                turns = round(shift / float(lattice.grid.domain[a])) if shift else 0
                members.append((mask & take(met), a, start + shift - at[a], end + shift - at[a],
                                medium if eps is None else eps, media_of[other], other == index,
                                (other, tuple(k - turns * (b == a) for b, k in enumerate(image)))))
    active = [(normal[a] == 0) & held[a] for a in range(3)]
    mixed = (f > 0) & (f < 1)
    if boxes is not None:
        boxes = take(boxes)
        mixed |= boxes
        active = [here | boxes for here in active]
        ranges = [(xp.where(boxes, -below, low), xp.where(boxes, above, high))
                  for (low, high), (below, above) in zip(ranges, ends)]
    oblique = [(normal[a] != 0) & (xp.abs(normal[a]) != 1) for a in range(3)]
    whole_surface = curved & ~layered & held[0] & held[1] & held[2] & (oblique[0] | oblique[1] | oblique[2])
    entered = {(b.index, b.image): _enters(xp, b, points[b.index, b.image], ends) for b in pieces.bodies
               if type(b.shape) in (Box, Cylinder)}
    cuts = [_cuts(xp, a, pieces.bodies, points, ends, limits[a], mixed & (active[a] | stacked[a] | whole_surface),
                  mixed & (normal[a] == 0), entered, maxima) for a in range(3)]
    hit = layered
    slanted = xp.zeros(f.shape, dtype=bool)
    lines = [line.marks for line in cuts]
    for a, line in enumerate(cuts):
        below, above = ends[a]
        for face in line.faces:
            hit = hit | (active[a] & (face > -below) & (xp.abs(face) > tiny[a]))
            slanted = slanted | (whole_surface & oblique[a] & (face > -below))
        if line.faces:
            hit = hit | (active[a] & _unjudged(xp, contacts, component, a, pieces.bodies, points, entered, tiny[a], take))
    hit = (hit | slanted) & mixed
    if boxes is not None:
        hit = hit | boxes
    for body in pieces.bodies:
        if contacts is None or type(body.shape) is not Cylinder:
            continue
        contact = contacts.contact(component, body.shape, body.image)
        if contact is not None and contact.wall is not None:
            along = xp.ones(f.shape, dtype=bool)
            for a in range(3):
                if span(body.shape, a) is None:
                    along = along & (normal[a] == 0)
            if (hidden := omitted(body.shape)) is not None:
                along = along & ~hidden
            hit = hit & (layered | ~(along & take(contact.wall)))
    if xp is np and not hit.any():
        return None

    from rfx.geometry.outside_content import _line_interval, _slab_interval
    from rfx.geometry.smoothing import _host_path
    face = take(pieces.face)
    outer = take(support.outer)
    labels = {key: n for n, key in enumerate(dict.fromkeys(body.medium for body in pieces.bodies), 1)}
    intervals = []
    for body in pieces.bodies:
        low, high, tests = take(body.low), take(body.high), []
        if type(body.shape) in (Box, Cylinder):
            at = points[body.index, body.image]
            first, last = -reach, reach
            if type(body.shape) is Cylinder:
                a = "xyz".index(body.shape.axis)
                first, last = _line_interval(xp, with_span(body.shape, a, -ENDLESS, ENDLESS), at, normal, reach)
            moved = False
            for a in range(3):
                flat = span(body.shape, a)
                if flat is None:
                    continue
                start, end = flat[0] - at[a], flat[1] - at[a]
                along = slanted | ((normal[a] == 0) & (active[a] | (xp.abs(start) <= tiny[a])
                                                       | (xp.abs(end) <= tiny[a])))
                left, right = _slab_interval(xp, at[a], normal[a], (flat[0] + flat[1]) / 2, (flat[1] - flat[0]) / 2,
                                             *flat, reach)
                first = xp.where(along, first, xp.maximum(first, left))
                last = xp.where(along, last, xp.minimum(last, right))
                tests.append((a, along, start, end))
                moved = moved | along
            excluded = take(body.excluded)
            first = xp.where(excluded, reach, xp.clip(first, -reach, reach))
            last = xp.maximum(first, xp.where(excluded, reach, xp.clip(last, -reach, reach)))
            low, high = xp.where(moved, first, low), xp.where(moved, last, high)
        label = labels[body.medium]
        if _host_path(body.eps, background):
            label = xp.where(take(background) == body.eps, 0, label)
        intervals.append((low, high, body.eps, label, tests, (body.index, body.image)))
    from rfx.geometry.outside_content import _portion_weight, line_pieces
    rounded = 0. if xp is np else take(pieces.step)
    lower, upper, covers = line_pieces(xp, reach * xp.ones(f.shape, dtype=f.dtype), [entry[:2] for entry in intervals],
                                       rounded)
    depth = _portion_weight(xp, lower, upper, face, outer, step=rounded)
    if pieces.own is not None:
        gaps = [(take(a), take(b)) for a, b in pieces.own.gaps]
        gap_depth = _portion_weight(xp, lower, upper, face, outer, gaps=gaps, step=rounded,
                                    mapped=is_tracer(component))
        depth = xp.where(take(pieces.own.thin), gap_depth, depth)
    total = xp.sum(depth, axis=0)
    depth = xp.where(total > 0, depth / xp.where(total > 0, total, 1), (lower <= face) & (face < upper))
    base = xp.broadcast_to(take(background), f.shape)
    counted = (depth > 0) & (xp.minimum(upper, outer) - xp.maximum(lower, face) > tie)

    counts = [line.shape[0] - 1 for line in lines]
    cells = np.asarray(list(product(*(range(n) for n in counts))), dtype=np.int32)

    def paint(cell, probe):
        """The medium on every part of the normal line beside one point of a cell, and what tells media apart."""
        values = xp.broadcast_to(base, lower.shape)
        kinds = xp.zeros(lower.shape, dtype=xp.int32)
        for here, (_, _, eps, label, tests, key) in zip(covers, intervals):
            for a, along, first, last in tests:
                here = here & (~along | cuts[a].covers(xp, cell[a], probe[a], key, first, last))
            values = xp.where(here, eps, values)
            kinds = xp.where(here, label, kinds)
        return values, kinds

    own_label = labels.get(own_medium, 0)
    if is_tracer(component) and len(source[0]) > 1 and not np.ndim(source[1]):
        own_label = jnp.asarray([labels[media_of[i]] for i in source[0]], dtype=jnp.int32)[source[1]]
    tilted = None
    if np.any(slanted) if xp is np else any(type(body.shape) in (Cylinder, Sphere) for body in pieces.bodies
                                            if body.index in source[0]):
        tilted = _read_tangent_plane(xp, f, normal, component, lines, cells, paint, depth,
                                     xp.maximum(xp.stack([lower, upper]), face), tables, counted, tie)
    others = [] if is_tracer(component) else [a for a in range(3) if a != component]
    whole = [xp.maximum(high - low, 0) for low, high in ranges]
    whole = [xp.where(w > 0, w, 1) for w in whole]
    slices = xp.zeros((_columns(counts, component),) + f.shape, dtype=f.dtype)
    empty = (xp.zeros(depth.shape, dtype=f.dtype), slices, xp.zeros(f.shape, dtype=f.dtype))
    start = ((empty,) * len(tables), slices, xp.zeros(f.shape, dtype=f.dtype),
             xp.full(depth.shape, xp.inf, dtype=f.dtype), xp.full(depth.shape, -xp.inf, dtype=f.dtype),
             xp.full(f.shape, xp.inf, dtype=f.dtype), xp.full(f.shape, -xp.inf, dtype=f.dtype))

    def step(carry, cell):
        sums, widths, share, least, most, own_least, own_most = carry
        centre, probe, weight, wide = [], [], [], True
        for a in range(3):
            left, right = lines[a][cell[a]], lines[a][cell[a] + 1]
            middle_a = (left + right) / 2
            centre.append(middle_a)
            probe.append(xp.where(active[a], middle_a, xp.where(middle_a < 0, -tiny[a], tiny[a])))
            within = (middle_a > ranges[a][0]) & (middle_a < ranges[a][1])
            weight.append(xp.where(within, right - left, 0) / whole[a])
            wide = wide & (right - left > tie)
        values, kinds = paint(cell, probe)
        if boxes is not None:
            painted = base
            for body, (_, _, eps, _, tests, key) in zip(pieces.bodies, intervals):
                if type(body.shape) is Box:
                    here = boxes
                    if (hidden := omitted(body.shape)) is not None:
                        here = here & ~hidden
                    for a, _, first, last in tests:
                        here = here & cuts[a].covers(xp, cell[a], centre[a], key, first, last)
                    painted = xp.where(here, eps, painted)
        own = xp.broadcast_to(xp.asarray(medium, dtype=f.dtype if media is None else None), f.shape)
        held_by = xp.full(f.shape, own_label, dtype=xp.int32)
        mine = xp.ones(f.shape, dtype=f.dtype)
        for mask, a, first, last, eps, kind, itself, key in members:
            here = mask & cuts[a].covers(xp, cell[a], centre[a], key, first, last)
            own = xp.where(here, eps, own)
            held_by = xp.where(here, labels.get(kind, 0), held_by)
            mine = xp.where(here, float(itself), mine)
        area = weight[0] * weight[1] * weight[2]
        if others:
            across = weight[others[0]] * weight[others[1]]
        else:
            across = _component((weight[1] * weight[2], weight[0] * weight[2], weight[0] * weight[1]), component)
        k = cell[component]
        added = []
        for table, (mean, columns, own_mean) in zip(tables, sums):
            line, body = table(values), table(own)
            value = f * body + (1 - f) * (depth * line).sum(axis=0)
            if boxes is not None:
                value = (jnp if is_tracer(value) else xp).where(boxes, table(painted), value)
            column = across * value
            columns = ([*columns[:k], columns[k] + column, *columns[k + 1:]] if xp is np
                       else columns.at[k].add(column))
            added.append((mean + area * line, columns, own_mean + area * body))
        widths = ([*widths[:k], weight[component], *widths[k + 1:]] if xp is np
                  else widths.at[k].set(_component(weight, component)))
        positive = (area > 0) & wide
        seen = positive & counted
        return (tuple(added), widths, share + area * mine,
                xp.where(seen, xp.minimum(least, kinds), least), xp.where(seen, xp.maximum(most, kinds), most),
                xp.where(positive, xp.minimum(own_least, held_by), own_least),
                xp.where(positive, xp.maximum(own_most, held_by), own_most))

    sums, widths, share, least, most, own_least, own_most = _cell_stream(xp, step, start, cells,
                                                                         **_padding(lines, component))
    by_column = _component(normal, component) == 0
    other_owner = xp.maximum(own_most, own_label) > xp.minimum(own_least, own_label)
    varies = hit & (xp.any(most > least, axis=0) | other_owner)
    if boxes is not None:
        varies = varies | boxes
        by_column = by_column | boxes
    widths = xp.stack(widths) if xp is np else widths
    from rfx.geometry._smoothing_media import material_tangent, sampled_tangent
    line = f, normal, component, depth, widths, varies, by_column
    if tilted is not None:
        plane, masses, differs = tilted
        varies = xp.where(slanted, hit & differs, varies)
    edges, first = [], 0
    for sample in (None,) if media is None else media:
        of = xp if sample is None or sample.host else jnp
        rows = slice(first, first + (1 if sample is None else 1 + len(sample.sigma)))
        first = rows.stop
        readings: list[tuple[Any, Any, list]] = [
            (_edge_value, line, [(mean, of.stack(columns) if xp is np else columns, own)
                                 for mean, columns, own in sums[rows]])]
        if tilted is not None:
            readings.append((_plane_value, plane, [(mass, table(medium))
                                                   for mass, table in zip(masses[rows], tables[rows])]))
        value, slopes = None, []
        for law, geometry, (primal, *along) in readings:
            read = law(of, geometry, *primal)
            if of is np:
                fixed, held = _with_empty_cells(geometry, "constant"), _with_empty_cells(primal, "edge")
                slope = [sampled_tangent(law, fixed, held, _with_empty_cells(change, "edge"), np.zeros(f.shape), varies)
                         for change in along]
            else:
                slope = [material_tangent(of, law, geometry, primal, change) for change in along]
            slopes = slope if value is None else [of.where(slanted, new, old) for new, old in zip(slope, slopes)]
            value = read if value is None else of.where(slanted, read, value)
        edges.append((value, slopes))
    return samples, varies, edges, layered, share


def _with_empty_cells(values, mode):
    """Every array of the samples' pieces or cells with rounded numbers of them; a new one has no weight."""
    from rfx.geometry._smoothing_media import rounded_count

    def longer(array):
        if np.ndim(array) < 2:
            return array
        return np.pad(array, [(0, rounded_count(n, 4) - n) for n in array.shape[:-1]] + [(0, 0)], mode=mode)
    return jax.tree.map(longer, values)


def _padding(lines, component):
    """How the shared calculation streams its cells: many places are reserved for faces, and few are filled."""
    if not is_tracer(component):
        return {}
    if max(line.shape[0] for line in lines) <= MAX_TRACED_CUTS + 2:
        return {"blocked": True}
    return {"filled": jnp.stack([jnp.max(jnp.sum(line[1:-1] < line[-1], axis=0), initial=0) for line in lines])}


def _read_tangent_plane(xp, f, normal, component, lines, cells, paint, depth, portions, tables, counted, tie):
    """The content beside an oblique tangent plane, whose outer side is cut by flat faces of other bodies.

    Each cut cell weighs with its exact share of the support in each portion of the outer side; a share too
    small to be divided by in single precision is left out. Returns what :func:`_plane_value` needs, the
    content per table, and where the content is of more than one medium; what is thinner than ``tie`` is rounding.
    """
    counts = [line.shape[0] - 1 for line in lines]
    extent = [line[-1] - line[0] for line in lines]
    dtype = f.dtype
    empty = xp.zeros((_columns(counts, component),) + depth.shape, dtype=dtype)
    start = (empty, (empty,) * len(tables),
             xp.full(depth.shape, xp.inf, dtype=dtype), xp.full(depth.shape, -xp.inf, dtype=dtype))

    def step(carry, cell):
        volume, masses, least, most = carry
        centre = [(lines[a][cell[a]] + lines[a][cell[a] + 1]) / 2 for a in range(3)]
        width = [lines[a][cell[a] + 1] - lines[a][cell[a]] for a in range(3)]
        along = sum(n * c for n, c in zip(normal, centre))
        spreads = tuple(xp.abs(n) * w / 2 for n, w in zip(normal, width))
        low, high = _plane_share(xp, portions - along, spreads)
        part = xp.maximum(high - low, 0.) * (width[0] / extent[0]) * (width[1] / extent[1]) * (width[2] / extent[2])
        part = xp.where(part > _SLIVER, part, 0.)
        values, kinds = paint(cell, centre)
        k = cell[component]

        def add(slices, new):
            return [*slices[:k], slices[k] + new, *slices[k + 1:]] if xp is np else slices.at[k].add(new)
        seen = (part > 0) & counted & (width[0] > tie) & (width[1] > tie) & (width[2] > tie)
        return (add(volume, part), tuple(add(mass, part * table(values)) for mass, table in zip(masses, tables)),
                xp.where(seen, xp.minimum(least, kinds), least), xp.where(seen, xp.maximum(most, kinds), most))

    volume, masses, least, most = _cell_stream(xp, step, start, cells, **_padding(lines, component))
    if xp is np:
        volume = np.stack(volume)
        masses = [(np if all(isinstance(part, np.ndarray) for part in mass) else jnp).stack(mass) for mass in masses]
    total = xp.sum(volume, axis=0)
    weight = depth * volume / xp.where(total > 0, total, 1.)
    held = xp.sum(weight, axis=(0, 1))
    weight = weight / xp.where(held > 0, held, 1.)
    varies = (xp.max(most, axis=0) > xp.min(least, axis=0)) & (held > 0)
    return (f, _component(normal, component) ** 2, volume, weight), masses, varies


def _plane_value(xp, geometry, mass, own):
    """The edge permittivity beside a tangent plane, from content that is linear in the medium table.

    A volume on a curved surface is no layer: a cut that separates no media changes nothing.
    """
    f, square, volume, weight = geometry
    filled = volume > 0
    mean = xp.where(filled, mass, 1.) / xp.where(filled, volume, 1.)
    across = xp.sum(weight, axis=1)
    thick = across > _SLIVER
    slab = xp.where(thick, xp.sum(weight * mean, axis=1), 1.) / xp.where(thick, across, 1.)
    normal_inverse = f / own + (1 - f) * xp.sum(weight / mean, axis=(0, 1))
    side_inverse = xp.sum(across / (f * own + (1 - f) * slab), axis=0)
    inverse = square * normal_inverse + (1 - square) * side_inverse
    return 1 / xp.where(inverse > 0, inverse, 1.)
