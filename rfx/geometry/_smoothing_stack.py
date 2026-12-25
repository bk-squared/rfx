"""A side face shared by pieces that lie end to end.

A body cut into two media, or into two pieces of one medium that are not joined, has one side face. An edge at
the cut sees both pieces, but the nearest declared face may be the cut itself, which is no surface of the solid.
Where the partners' cross-sections agree within the edge's own support, the piece is read as carried on through
them: the edge takes the common side face, and its own side is layered along the cut axis.
"""
from __future__ import annotations

from copy import copy
from dataclasses import dataclass, replace
from typing import Any, NamedTuple

import numpy as np

from rfx._internal._periodic import _largest_cell
from rfx.core.jax_utils import is_tracer
from rfx.geometry._smoothing_contact import Contact
from rfx.geometry._smoothing_support import normal_support
from rfx.geometry.csg import Box, Cylinder

_ENDLESS = 1e6


class Partner(NamedTuple):
    """Another piece, moved by ``shift`` to lie next to this one: of the same medium, and of the same solid."""
    index: int
    shape: Any
    eps: Any
    shift: tuple
    same: bool
    joined: bool


class _Ends(NamedTuple):
    """The ends of the carried-on piece, in the place of a contact plane."""
    low: Any
    high: Any
    point: Any
    lower: bool = False
    upper: bool = False

    def distance(self, xp, raw, delta, half):
        return xp.maximum(self.low - self.point, self.point - self.high)


@dataclass
class Layered:
    """The samples of one piece that see a partner, and the pieces that make up their own side.

    ``solid`` marks the samples that see a cut inside the medium group itself, with that solid's ends.
    """
    axis: int
    mask: Any
    low: Any
    high: Any
    members: list
    solid: Any
    solid_low: Any
    solid_high: Any


def span(shape, axis):
    """The interval of a body with planar ends on an axis, else None."""
    if type(shape) is Box:
        return shape.corner_lo[axis], shape.corner_hi[axis]
    if type(shape) is Cylinder and shape.axis == "xyz"[axis]:
        return shape.center[axis] - shape.height / 2, shape.center[axis] + shape.height / 2
    return None


def with_span(shape, axis, low, high):
    """The same body between two other planar ends."""
    def put(values, value):
        return tuple(value if a == axis else v for a, v in enumerate(values))
    if type(shape) is Box:
        return replace(shape, corner_lo=put(shape.corner_lo, low), corner_hi=put(shape.corner_hi, high))
    return replace(shape, center=put(shape.center, (low + high) / 2), height=high - low)


def support_ends(lattice, component, axis):
    """How far an edge's support reaches below and above its sample on an axis."""
    minus, plus = lattice.widths_at(component, axis)
    return minus / 2, plus / 2


def _agrees(xp, shape, partner, b, tie, left, right):
    """The same for two Boxes on one transverse axis, between the ends of the support."""
    low, high = (xp.clip(v, left, right) for v in span(shape, b))
    first, last = (xp.clip(v + partner.shift[b], left, right) for v in span(partner.shape, b))
    if partner.same:
        return (first <= low + tie) & (last >= high - tie)
    return (abs(first - low) <= tie) & (abs(last - high) <= tie)


def _sections(xp, shape, partner, axis, tie, support):
    """Where the partner's cross-section agrees with the piece's, or holds it for one medium.

    ``support(b)`` gives the ends of the support on a transverse axis. Returns the truth on each of the two axes.
    """
    others = [b for b in range(3) if b != axis]
    if type(shape) is Cylinder:
        gap = sum((shape.center[b] - partner.shape.center[b] - partner.shift[b]) ** 2 for b in others)
        larger = partner.shape.radius - shape.radius
        ends = (gap <= tie ** 2) & (larger >= -tie)
        return (ends, True) if partner.same else (ends & (larger <= tie), True)
    return tuple(_agrees(xp, shape, partner, b, tie, *support(b)) for b in others)


class Stacks:
    """The pieces that lie end to end, found on concrete bounds; a traced bound keeps its pair."""

    def __init__(self, grid, groups, lattice):
        from rfx.geometry.smoothing import _normal_tie, medium_key
        self.grid, self.groups, self.lattice = grid, groups, lattice
        self.found: dict = {}
        entries = groups.declared
        flat = [i for i, (shape, _) in enumerate(entries) if type(shape) in (Box, Cylinder)]
        self.tie = _normal_tie(grid) if len(flat) > 1 else None
        if self.tie is None:
            return
        self.reach = _largest_cell(grid)
        for i, j, shift in _touching(grid, [entries[i][0] for i in flat], self.reach):
            i, j = flat[i], flat[j]
            shape, eps = entries[i]
            other, medium = entries[j]
            if i in groups.images or type(shape) is not type(other):
                continue
            solids = groups.declaration_groups
            partner = Partner(j, other, medium, shift, medium_key(eps) == medium_key(medium),
                              solids[i] == solids[j])
            for axis in range(3):
                if span(shape, axis) is None or span(other, axis) is None:
                    continue
                for component in (None, 0, 1, 2) if partner.joined else range(3):
                    if self._meets(component, axis, shape, partner):
                        self.found.setdefault((component, i), {}).setdefault(axis, []).append(partner)
        for (_, i), axes in self.found.items():
            for axis in [a for a, met in axes.items() if not any(self._lengthens(a, entries[i][0], p) for p in met)]:
                del axes[axis]

    def on(self, lattice):
        """The same pairs read on another region's lattice."""
        other = copy(self)
        other.lattice = lattice
        return other

    def _meets(self, component, axis, shape, partner):
        """Whether some support holds the cut, the partner and, for another medium, a side face.

        Each axis is judged on its own numbers; an axis with a traced one may meet.
        """
        from rfx.geometry.smoothing import _host_path, _shape_parameters
        lattice = self.lattice
        lines = [lattice.lines[int(component == a)][a] for a in range(3)]

        def known(a, *numbers):
            return _host_path(*numbers, self.tie, lines[a], *lattice.widths[a])

        def support(a):
            minus, plus = lattice.widths[a]
            line = np.asarray(lines[a], dtype=float)
            if "xyz"[a] in self.grid.periodic_axes:
                period = float(self.grid.domain[a])
                line = np.concatenate([line + k * period for k in (-2, -1, 0, 1, 2)])
                minus, plus = (np.tile(w, 5) if np.ndim(w) else w for w in (minus, plus))
            return line - (plus if component == a else minus) / 2, line + plus / 2

        if known(axis, *span(shape, axis), *span(partner.shape, axis)):
            left, right = support(axis)
            first, last = (v + partner.shift[axis] for v in span(partner.shape, axis))
            middle, half = (left + right) / 2, max(self.reach / 2, np.max(right - left) / 2)
            seam = np.logical_or(*(abs(v - middle) <= half for v in span(shape, axis)))
            if not np.any(seam & (first < middle + half) & (last > middle - half)):
                return False
        others = [b for b in range(3) if b != axis]
        if type(shape) is Cylinder:
            return not all(known(b, *_shape_parameters(shape), *_shape_parameters(partner.shape)) for b in others) or \
                bool(np.any(_sections(np, shape, partner, axis, self.tie, support)[0]))
        inside, side = [], []
        for b in others:
            if not known(b, *span(shape, b), *span(partner.shape, b)):
                inside.append(True)
                side.append(True)
                continue
            left, right = support(b)
            low, high = span(shape, b)
            held = _agrees(np, shape, partner, b, self.tie, left, right) & (low < right) & (high > left)
            inside.append(np.any(held))
            side.append(np.any(held & (((left < low) & (low < right)) | ((left < high) & (high < right)))))
        if partner.joined:
            return bool(inside[0] and inside[1])
        return bool(side[0] and inside[1] or side[1] and inside[0])

    def _lengthens(self, axis, shape, partner):
        """Whether the partner reaches beyond the piece on an axis; true where a number is traced."""
        from rfx.geometry.smoothing import _host_path
        (start, end), found = span(shape, axis), span(partner.shape, axis)
        if not _host_path(start, end, *found):
            return True
        return found[0] + partner.shift[axis] < start or found[1] + partner.shift[axis] > end

    def reader(self, xp, component, index, coords, cell, contact_fn, normal_fn, *, solid=False):
        """The contact lookup of a piece, widened to its partners where it has any; ``solid`` to its own medium's."""
        partners = {axis: kept for axis, found in self.found.get((component, index), {}).items()
                    if (kept := [p for p in found if p.joined or not solid])}
        if not partners:
            return contact_fn, {}
        readers: dict = {}

        def lookup(shape, image):
            contact = None if contact_fn is None else contact_fn(shape, image)
            readers[image] = _CarriedOn(self, xp, component, index, shape, image, coords, partners, cell, contact,
                                        normal_fn)
            return readers[image]
        return lookup, readers


class Solids(NamedTuple):
    """The pieces of one medium group read as the solid they form, for one component; ``found`` keeps the readers."""
    stacks: Stacks
    key: Any
    component: Any
    positions: list
    found: dict

    def distance(self, xp, sdf, n, coords, cell, contact_fn, normal_fn):
        """``sdf(lookup)`` with the contact lookup of the group's n-th piece."""
        index = self.positions[n]
        lookup, carried = self.stacks.reader(xp, self.component, index, coords, cell, contact_fn, normal_fn, solid=True)
        result = sdf(lookup)
        self.found.update(((index, image), reader) for image, reader in carried.items())
        return result


class _CarriedOn:
    """Stands for the contact of one shape image; its result covers the partners."""

    def __init__(self, stacks, xp, component, index, shape, image, coords, partners, cell, contact, normal_fn):
        self.stacks, self.xp, self.component, self.index = stacks, xp, component, index
        self.shape, self.partners = shape, partners
        self.points = tuple(p + k * float(stacks.grid.domain[a]) if k else p
                            for a, (p, k) in enumerate(zip(coords, image)))
        self.cell, self.contact, self.normal_fn = cell, contact, normal_fn
        self.layers: list = []
        self.sides: list = []

    def _support(self, axis):
        below, above = support_ends(self.stacks.lattice, self.component, axis)
        return self.points[axis] - below, self.points[axis] + above

    def _solid(self, axis, low, high, planes, wall):
        """Distance and normal of the piece with its two ends on an axis moved."""
        from rfx.geometry.smoothing import _get_sdf_fn
        xp, points = self.xp, self.points
        moved = Contact({**planes, axis: _Ends(low, high, points[axis])}, wall)
        distance = _get_sdf_fn(self.shape)(*points, self.shape, xp=xp, contact=moved)
        normal = list(self.normal_fn(*points, self.shape, xp=xp, contact=moved))
        normal[axis] = xp.abs(normal[axis]) * xp.where(points[axis] - high >= low - points[axis], 1., -1.)
        return distance, normal

    def _reach(self, axis, partners, sections, low, high):
        """The ends of the piece carried on through its partners, and which of them it meets."""
        xp, tie = self.xp, self.stacks.tie
        touching = [False] * len(partners)
        for _ in partners:
            for n, (p, (one, two)) in enumerate(zip(partners, sections)):
                first, last = (v + p.shift[axis] for v in span(p.shape, axis))
                met = one & two & (first <= high + tie) & (last >= low - tie)
                touching[n] = met
                low = xp.where(met, xp.minimum(low, first), low)
                high = xp.where(met, xp.maximum(high, last), high)
        return low, high, touching

    def apply(self, sample):
        xp = self.xp
        distance, normal = sample(None) if self.contact is None else self.contact.apply(sample)
        taken = False
        points = self.points
        for axis, partners in self.partners.items():
            left, right = self._support(axis)
            start, end = span(self.shape, axis)
            seen = (start < right) & (end > left) & ~xp.asarray(taken)
            sections = [_sections(xp, self.shape, p, axis, self.stacks.tie, self._support) for p in partners]
            planes = {} if self.contact is None else dict(self.contact.planes)
            own_ends = planes.pop(axis, None)
            wall = None if self.contact is None else self.contact.wall
            solid, solid_low, solid_high = xp.asarray(False), start, end
            joined = [n for n, p in enumerate(partners) if p.joined]
            if joined:
                solid_low, solid_high, _ = self._reach(axis, [partners[n] for n in joined],
                                                       [sections[n] for n in joined], start, end)
                solid = seen & (((solid_low < start) & (start > left)) | ((solid_high > end) & (end < right)))
                s, n = self._solid(axis, solid_low, solid_high, planes, wall)
                distance = xp.where(solid, s, distance)
                normal = tuple(xp.where(solid, new, old) for new, old in zip(n, normal))
            low, high, touching = self._reach(axis, partners, sections, start, end)
            near = seen & ((low < solid_low) | (high > solid_high))
            s, n = self._solid(axis, low, high, planes, wall)
            fill = normal_support(xp, self.cell, n).fill(xp, s)
            beside = [b for b in range(3) if b != axis]
            mask = near & ((n[beside[0]] != 0) | (n[beside[1]] != 0)) & (fill > 0) & (fill < 1)
            offset, half = points[axis] - (start + end) / 2, (end - start) / 2
            depth = xp.abs(offset) - half
            if own_ends is not None:
                depth = own_ends.distance(xp, depth, offset, half)
            upward = offset >= 0
            if joined:
                depth = xp.where(solid, xp.maximum(solid_low - points[axis], points[axis] - solid_high), depth)
                upward = xp.where(solid, points[axis] - solid_high >= solid_low - points[axis], upward)
            across = near & (fill >= 1) & ((normal[beside[0]] != 0) | (normal[beside[1]] != 0))
            across = across & (((solid_low > left) & (solid_low < right)) | ((solid_high > left) & (solid_high < right)))
            taken = taken | mask | across | solid
            distance = xp.where(mask, s, xp.where(across, depth, distance))
            normal = tuple(xp.where(mask, new, xp.where(across, float(a == axis) * xp.where(upward, 1., -1.), old))
                           for a, (new, old) in enumerate(zip(n, normal)))
            members = [(self.index, self.shape, None, 0., True)]
            members += [(p.index, p.shape, p.eps, p.shift[axis], met) for p, met in zip(partners, touching)]
            self.layers.append(Layered(axis, mask, low, high, sorted(members, key=lambda m: m[0]),
                                       solid, solid_low, solid_high))
            self.sides.append(Contact(planes, wall))
        return distance, normal

    def line(self, points, normal, reach, found):
        """The interval of the solid on each line, where the piece is carried on; ``found`` is the piece's own."""
        from rfx.geometry.outside_content import _line_interval, _planar_line, _slab_interval
        xp = self.xp
        low, high, planar = found
        for layer, contact in zip(self.layers, self.sides):
            a = layer.axis
            endless = with_span(self.shape, a, -_ENDLESS, _ENDLESS)
            first, last = _line_interval(xp, endless, points, normal, reach, contact)
            flat = _planar_line(xp, endless, points, normal, reach, first, last, contact)
            for where, bottom, top in ((layer.solid, layer.solid_low, layer.solid_high),
                                       (layer.mask, layer.low, layer.high)):
                if xp is np and not np.any(where):
                    continue
                start, end = _slab_interval(xp, points[a], normal[a], (bottom + top) / 2, (top - bottom) / 2,
                                            bottom, top, reach)
                low = xp.where(where, xp.maximum(first, start), low)
                high = xp.where(where, xp.minimum(last, end), high)
                if planar is not None:
                    planar = xp.where(where, flat, planar)
        return low, high, planar


def _touching(grid, shapes, reach):
    """Pairs of bodies within a cell of each other, with the periods that bring the second to the first."""
    from rfx.geometry.csg import declared_bounds
    bounds = np.empty((len(shapes), 2, 3))
    for n, shape in enumerate(shapes):
        found = declared_bounds(shape)
        for side in range(2):
            for a in range(3):
                value = found[side][a]
                bounds[n, side, a] = (-np.inf, np.inf)[side] if is_tracer(value) else value
    reach = np.inf if reach is None else reach
    steps = []
    for a in range(3):
        if "xyz"[a] in getattr(grid, "periodic_axes", ""):
            period = float(grid.domain[a])
            steps.append([k * period for k in (-2, -1, 0, 1, 2)])
        else:
            steps.append([0.])
    for x in steps[0]:
        for y in steps[1]:
            for z in steps[2]:
                shift = np.asarray([x, y, z])
                meets = np.all((bounds[:, None, 0] <= bounds[None, :, 1] + shift + reach)
                               & (bounds[None, :, 0] + shift <= bounds[:, None, 1] + reach), axis=2)
                for i, j in zip(*np.nonzero(meets)):
                    if i != j:
                        yield int(i), int(j), (x, y, z)
