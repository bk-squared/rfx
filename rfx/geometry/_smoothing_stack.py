"""A side face shared by pieces that lie end to end.

A body cut into two media, or into two pieces of one medium that are not joined, has one side face. An edge at
the cut sees both pieces, but the nearest declared face may be the cut itself, which is no surface of the solid.
Where the partners' cross-sections agree within the edge's own support, the piece is read as carried on through
them: the edge takes the common side face, and its own side is layered along the cut axis. A piece is not carried
on into an earlier one where another body was painted over that one in between.
"""
from __future__ import annotations

from contextlib import nullcontext
from copy import copy
from dataclasses import dataclass, replace
from functools import partial, reduce
from itertools import combinations, product
from operator import or_
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from rfx._internal._periodic import cell_bound
from rfx.core.jax_utils import is_tracer
from rfx.geometry._smoothing_contact import Contact
from rfx.geometry._smoothing_support import CellSupport, _cutting_face, double_number, normal_support, omitted, span
from rfx.geometry.csg import Box, Cylinder, Sphere
from rfx.model.line_streams import _cell_stream

ENDLESS = 1e6

_WRITTEN_OUT = 3


class Partner(NamedTuple):
    """Another piece, moved by ``shift`` to lie next to this one: of the same medium, and of the same solid."""
    index: int
    shape: Any
    eps: Any
    shift: tuple
    same: bool
    joined: bool
    own_error: Any
    error: Any
    chosen: Any = None

    @property
    def declared(self):
        """Its place among the declarations; ``chosen`` where the program picks the partner."""
        return self.index if self.chosen is None else self.chosen

    def tolerance(self, axis, side):
        return self.own_error[side][axis] + self.error[side][axis]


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


def _slack(xp, *places):
    """The rounding of a length formed from these places, with room for the few steps that form it."""
    size = sum(xp.abs(xp.asarray(place, dtype=float)) for place in places)
    return 8 * float(np.finfo(size.dtype).eps) * size


def _agrees(xp, shape, partner, b, left, right):
    """The same for two Boxes on one transverse axis, between the ends of the support."""
    low, high = (xp.clip(v, left, right) for v in span(shape, b))
    first, last = (xp.clip(v + partner.shift[b], left, right) for v in span(partner.shape, b))
    lower, upper = (partner.tolerance(b, side) for side in range(2))
    if partner.same:
        return (first <= low + lower) & (last >= high - upper)
    return (abs(first - low) <= lower) & (abs(last - high) <= upper)


def _apart(shape, partner, b):
    """Whether known ends show that the two bodies share no more than rounding on an axis: they have no common section.

    One without thickness there has a section in the face of another, so a thickness has to be known too.
    """
    from rfx.geometry.smoothing import _host_path
    low, high = span_or_bounds(shape, b)
    first, last = span_or_bounds(partner.shape, b)
    thick, other = (_host_path(*ends) and ends[0] < ends[1] for ends in ((low, high), (first, last)))
    if not thick and (partner.same or not other):
        return False
    ends = ((low, last, partner.own_error[0][b], partner.error[1][b], partner.shift[b]),
            (first, high, partner.error[0][b], partner.own_error[1][b], -partner.shift[b]))
    return any(_host_path(*side) and side[0] >= side[1] + side[4] - (side[2] + side[3]) for side in ends)


def _sections(xp, shape, partner, axis, support):
    """Where the partner's cross-section agrees with the piece's, or holds it for one medium.

    ``support(b)`` gives the ends of the support on a transverse axis. Returns the truth on each of the two axes.
    """
    others = [b for b in range(3) if b != axis]
    if type(shape) is Cylinder:
        aligned = [abs(shape.center[b] - partner.shape.center[b] - partner.shift[b]) <= partner.tolerance(b, 0)
                   for b in others]
        tie = xp.minimum(*(partner.tolerance(b, 0) for b in others))
        larger = partner.shape.radius - shape.radius
        ends = aligned[0] & aligned[1] & (larger >= -tie)
        return (ends, True) if partner.same else (ends & (larger <= tie), True)
    return tuple(_agrees(xp, shape, partner, b, *support(b)) for b in others)


def _held(xp, shape, axis, moves, section, disk):
    """Where a Box, a rod or a ball holds a whole section, and half its chord there if it is round along ``axis``.

    ``moves`` shifts the body and ``section`` gives the two ends of the section, both by axis. ``disk`` is the centre
    and the radius of a round section.
    """
    def root(value):
        return xp.where(value > 0, xp.sqrt(xp.where(value > 0, value, 1.)), 0.)

    held: Any = True
    curved = [b for b in range(3) if span(shape, b) is None]
    for b in moves:
        if b not in curved:
            low, high = (v + moves[b] for v in span_or_bounds(shape, b))
            start, end = section[b]
            slack = _slack(xp, start, end)
            held = held & (low <= start + slack) & (high >= end - slack)
    across = [b for b in moves if b in curved]
    if not across:
        return held, None
    centre = {b: shape.center[b] + moves[b] for b in across}
    far = sum(xp.maximum(abs(section[b][0] - centre[b]), abs(section[b][1] - centre[b])) ** 2 for b in across)
    if disk is not None and len(across) == 2:
        far = xp.minimum(far, (root(sum((disk[0][b] - centre[b]) ** 2 for b in across)) + disk[1]) ** 2)
    slack = _slack(xp, *(v for b in across for v in (*section[b], centre[b])))
    held = held & (root(far) <= shape.radius + slack)
    return held, root(shape.radius ** 2 - far) if axis in curved else None


def _cuts(xp, own, other, left, right, half):
    """Whether some support holds an end of the piece that the partner covers."""
    (start, end), (first, last) = own, other
    middle = (left + right) / 2
    seam = (abs(start - middle) <= half) | (abs(end - middle) <= half)
    return xp.any(seam & (first < middle + half) & (last > middle - half))


def _beside(xp, shape, partner, b, left, right):
    """Whether some support holds both on a transverse axis, and whether one holds a side face there too."""
    low, high = span(shape, b)
    held = _agrees(xp, shape, partner, b, left, right) & (low < right) & (high > left)
    return xp.any(held), xp.any(held & (((left < low) & (low < right)) | ((left < high) & (high < right))))


def _judge(shape, partner, cut, sides):
    if type(shape) is Cylinder:
        return cut & sides
    (inside, side), (other_inside, other_side) = sides
    if partner.joined:
        return cut & inside & other_inside
    return cut & ((side & other_inside) | (other_side & inside))


class _PairTests:
    """The tests of all pairs with traced numbers, written into the program once for pairs of one form.

    What the host knows about a pair stands beside it and is kept.
    """

    def __init__(self, support, half):
        self.support, self.half = support, half
        self.rows: list = []
        self.places: dict = {}
        self.table: Any = None

    def add(self, pair, shape, partner, known):
        """The place of a pair; ``known(a)`` tells whether the host decides an axis."""
        if pair in self.places:
            return self.places[pair]
        axes = [a for a in range(3) if span(shape, a) is not None]
        fixed, cut = np.zeros(3, bool), np.zeros((3, 2), bool)
        sides = np.zeros((3, 2, 2), bool)
        for a in axes:
            fixed[a] = known(a, *span(shape, a), *span(partner.shape, a))
            for own in range(2) if fixed[a] else ():
                left, right = self.support(shape, a, own)
                shifted = [v + partner.shift[a] for v in span(partner.shape, a)]
                cut[a, own] = _cuts(np, span(shape, a), shifted, left, right, self.half(left, right))
                if type(shape) is Box:
                    sides[a, own] = _beside(np, shape, partner, a, left, right)
        numbers = {a: (span(shape, a), span(partner.shape, a)) for a in axes}
        round_ = tuple((tuple(s.center), s.radius) for s in (shape, partner.shape)) if type(shape) is Cylinder else ()
        errors = [tuple(map(tuple, error)) for error in (partner.own_error, partner.error)]
        form = (type(shape), getattr(shape, "axis", None), partner.same, partner.joined,
                tuple(whole_periods(self.support.grid, a, *span_or_bounds(shape, a), self.support.reach)
                      for a in range(3)))
        self.places[pair] = len(self.rows)
        self.rows.append((form, shape, partner, (numbers, round_, tuple(partner.shift), *errors, fixed, cut, sides)))
        return self.places[pair]

    def _one(self, shape, partner, row):
        """Whether one pair meets, by axis and by component; the last column is the solid's, on the nodes."""
        numbers, round_, shift, own_error, error, fixed, cut, sides = row
        own: Any
        other: Any
        if type(shape) is Box:
            own, other = (Box(tuple(numbers[a][n][0] for a in range(3)), tuple(numbers[a][n][1] for a in range(3)))
                          for n in range(2))
        else:
            own, other = (Cylinder(tuple(centre), radius, 1., shape.axis) for centre, radius in round_)
        partner = partner._replace(shape=other, shift=shift, own_error=own_error, error=error)
        cuts, beside = {}, {}
        for a, (ends, others) in numbers.items():
            for at in range(2):
                left, right = self.support(shape, a, at)
                found = _cuts(jnp, ends, [v + shift[a] for v in others], left, right, self.half(left, right))
                cuts[a, at] = jnp.where(fixed[a], cut[a, at], found)
                if type(shape) is Box:
                    beside[a, at] = [jnp.where(fixed[a], sides[a, at, n], v)
                                     for n, v in enumerate(_beside(jnp, own, partner, a, left, right))]
        table = []
        for axis in range(3):
            others = [b for b in range(3) if b != axis]
            for component in range(4):
                if axis not in numbers:
                    table.append(jnp.asarray(False))
                    continue
                across = (_sections(jnp, own, partner, axis, None)[0] if type(shape) is Cylinder
                          else [beside[b, int(component == b)] for b in others])
                table.append(_judge(shape, partner, cuts[axis, int(component == axis)], across))
        return jnp.stack(table).reshape(3, 4)

    def met(self, places, axis, component):
        if self.table is None:
            forms: dict = {}
            for place, (form, *_) in enumerate(self.rows):
                forms.setdefault(form, []).append(place)
            found = []
            for own in forms.values():
                rows = jax.tree.map(lambda *v: jax.lax.stop_gradient(jnp.stack(list(map(jnp.asarray, v)))),
                                    *(self.rows[place][3] for place in own))
                found.append(jax.vmap(partial(self._one, *self.rows[own[0]][1:3]))(rows))
            order = np.argsort(np.concatenate(list(forms.values())))
            self.table = jnp.concatenate(found)[order]
        return self.table[np.asarray(places), axis, 3 if component is None else component]


class _Support:
    """The ends of the supports on an axis, repeated over the periods a body needs."""

    def __init__(self, grid, lattice, reach):
        self.grid, self.lattice, self.reach = grid, lattice, reach

    def __call__(self, shape, a, own):
        line = np.asarray(self.lattice.lines[own][a], dtype=float)
        minus, plus = (np.broadcast_to(np.ravel(w), line.shape) for w in self.lattice.widths[a])
        low, high = span_or_bounds(shape, a)
        periods = whole_periods(self.grid, a, low, high, self.reach)
        line = np.concatenate([line + p for p in periods])
        minus, plus = (np.tile(w, len(periods)) for w in (minus, plus))
        return line - (plus if own else minus) / 2, line + plus / 2

    def half(self, left, right):
        return max(self.reach / 2, np.max(right - left) / 2)


def _precedences(tried, tests, component):
    """For each pair of axes ``(a, b)``, whether ``a`` is met first; a traced truth where the program decides.

    ``tried`` maps an axis to its candidates in the order of the pairs: ``(rank, met)``, where ``met`` is True or the
    place of a traced pair in ``tests``. An axis stands where its first real partner puts it.
    """
    never = 1 + max((rank for candidates in tried.values() for rank, _ in candidates), default=0)
    first = {a: candidates[0][0] for a, candidates in tried.items()}
    last = {a: next((rank for rank, met in candidates if met is True), never) for a, candidates in tried.items()}

    def rank_of(a):
        asked = [entry for entry in tried[a] if entry[0] < last[a]]
        if not asked:
            return last[a]
        ranks, places = map(np.asarray, zip(*asked))
        return jnp.min(jnp.where(tests.met(places, a, component), ranks, last[a]))

    result: dict = {}
    ranks: dict = {}
    for a, b in combinations(sorted(tried), 2):
        if last[a] < first[b] or last[b] < first[a]:
            result[a, b] = last[a] < first[b]
            continue
        for axis in (a, b):
            if axis not in ranks:
                ranks[axis] = rank_of(axis)
        result[a, b] = ranks[a] < ranks[b]
    return result


def _joined_only(met, used):
    kept = [n for n, p in enumerate(met) if p.joined]
    return [met[n] for n in kept], None if used is None else [used[n] for n in kept]


class Stacks:
    """The pieces that lie end to end, found on concrete bounds; a traced bound keeps its pair.

    Two bounds are one where they differ by no more than the rounding of the numbers they are held in, so that
    a gap that is drawn stays a gap.
    """

    def __init__(self, grid, groups, lattice, nominal_h_max=None):
        from rfx.geometry.smoothing import medium_key
        self.grid, self.groups, self.lattice = grid, groups, lattice
        self.found: dict = {}
        self.first: dict = {}
        tried: dict = {}
        entries = groups.declared
        flat = [i for i, (shape, _) in enumerate(entries) if type(shape) in (Box, Cylinder)]
        if len(flat) < 2:
            return
        self.reach = cell_bound(grid, nominal_h_max)
        self.support = _Support(grid, lattice, self.reach)
        tests = _PairTests(self.support, self.support.half)
        solids = groups.declaration_groups
        runs = np.cumsum([0] + [a != b for a, b in zip(solids, solids[1:])])
        for pair, (i, j, shift) in enumerate(_touching(grid, [entries[i][0] for i in flat], self.reach)):
            i, j = flat[i], flat[j]
            shape, eps = entries[i]
            other, medium = entries[j]
            if i in groups.images or type(shape) is not type(other):
                continue
            if type(shape) is Cylinder and omitted(shape) is not None and runs[i] == runs[j]:
                continue
            partner = Partner(j, other, medium, shift, medium_key(eps) == medium_key(medium),
                              solids[i] == solids[j], groups.rounding[i], groups.rounding[j])
            for axis in range(3):
                if span(shape, axis) is None or span(other, axis) is None:
                    continue
                for component in (None, 0, 1, 2) if partner.joined else range(3):
                    met = self._meets(component, axis, shape, partner, tests, pair)
                    if met is False:
                        continue
                    self.found.setdefault((component, i), {}).setdefault(axis, []).append(partner)
                    tried.setdefault((component, i), {}).setdefault(axis, []).append((3 * pair + axis, met))
        self.between = self._painted_between(entries)
        for (_, i), axes in self.found.items():
            for axis in [a for a, met in axes.items() if not any(self._lengthens(a, entries[i][0], p) for p in met)]:
                del axes[axis]
        for key, axes in self.found.items():
            self.first[key] = _precedences({a: tried[key][a] for a in axes}, tests, key[0])

    def _painted_between(self, entries):
        """For each piece and earlier partner the bodies of another medium painted after the partner and before it.

        Each comes with the truth that it lies between them, which is traced where the program picks the pieces.
        A body is kept where the bounds of the two can meet; a traced or missing bound can meet any.
        """
        from rfx.geometry.csg import declared_bounds
        from rfx.geometry.smoothing import medium_key
        pairs = {(i, p.index) for (_, i), axes in self.found.items() for met in axes.values() for p in met
                 if p.index < i - 1}
        if not pairs:
            return {}
        low, high = np.full((len(entries), 3), -np.inf), np.full((len(entries), 3), np.inf)
        for n, (shape, _) in enumerate(entries):
            bounds = declared_bounds(shape)
            for a in range(3) if bounds is not None else ():
                if "xyz"[a] not in getattr(self.grid, "periodic_axes", ""):
                    low[n, a], high[n, a] = (side if is_tracer(bound[a]) else bound[a]
                                             for side, bound in zip((-np.inf, np.inf), bounds))
        media = [medium_key(eps) for _, eps in entries]
        found = {}
        for i, j in pairs:
            meets = np.all((low[j + 1:i] <= high[j] + self.reach) & (low[j] - self.reach <= high[j + 1:i]), axis=1)
            found[i, j] = [(k, True) for k in (j + 1 + np.flatnonzero(meets)).tolist() if media[k] != media[j]]
        return found

    def on(self, lattice):
        """The same pairs read on another region's lattice."""
        other = copy(self)
        other.lattice = lattice
        return other

    def _meets(self, component, axis, shape, partner, tests, pair):
        """Whether some support holds the cut, the partner and, for another medium, a side face.

        Each axis is judged on its own numbers, and ends that are known can keep the two bodies apart across the axis.
        Where only an axis with a traced number can still decide, the result is the pair's place in ``tests``, which
        judge it in the program.
        """
        from rfx.geometry.smoothing import _host_path, _shape_parameters
        lattice = self.lattice

        def known(a, *numbers):
            return _host_path(*numbers, lattice.lines[int(component == a)][a], *lattice.widths[a])

        def support(a):
            return self.support(shape, a, int(component == a))

        others = [b for b in range(3) if b != axis]
        if any(_apart(shape, partner, b) for b in others):
            return False
        sides: Any
        host = [known(axis, *span(shape, axis), *span(partner.shape, axis))]
        cut = True
        if host[0]:
            left, right = support(axis)
            cut = bool(_cuts(np, span(shape, axis), [v + partner.shift[axis] for v in span(partner.shape, axis)],
                             left, right, self.support.half(left, right)))
        if type(shape) is Cylinder:
            host.append(all(known(b, *_shape_parameters(shape), *_shape_parameters(partner.shape)) for b in others))
            sides = bool(np.any(_sections(np, shape, partner, axis, support)[0])) if host[1] else True
        else:
            host += [known(b, *span(shape, b), *span(partner.shape, b)) for b in others]
            sides = [tuple(map(bool, _beside(np, shape, partner, b, *support(b)))) if concrete else (True, True)
                     for b, concrete in zip(others, host[1:])]
        if not _judge(shape, partner, cut, sides):
            return False
        return True if all(host) else tests.add(pair, shape, partner, known)

    def _lengthens(self, axis, shape, partner):
        """Whether the partner reaches beyond the piece on an axis; true where a number is traced."""
        from rfx.geometry.smoothing import _host_path
        (start, end), found = span(shape, axis), span(partner.shape, axis)
        if not _host_path(start, end, *found):
            return True
        return found[0] + partner.shift[axis] < start or found[1] + partner.shift[axis] > end

    def reader(self, xp, component, index, coords, cell, contact_fn, normal_fn, *, solid=False):
        """The contact lookup of a piece, widened to its partners where it has any; ``solid`` to its own medium's."""
        if is_tracer(component):
            partners, first = self._for_any_component(component, index)
        else:
            partners = [(axis, met, None) for axis, met in self.found.get((component, index), {}).items()]
            first = self.first.get((component, index), {})
        if solid:
            partners = [(axis, *_joined_only(met, used)) for axis, met, used in partners]
        partners = [entry for entry in partners if entry[1]]
        if not partners:
            return contact_fn, {}
        readers: dict = {}

        def lookup(shape, image):
            contact = None if contact_fn is None else contact_fn(shape, image)
            readers[image] = _CarriedOn(self, xp, component, index, shape, image, coords, partners, first, cell,
                                        contact, normal_fn)
            return readers[image]
        return lookup, readers

    def _for_any_component(self, component, index):
        """Axes, partners and the order of the axes for a component chosen at run time."""
        rows = [self.found.get((c, index), {}) for c in range(3)]
        entries = []
        for axis in range(3):
            met = {(p.index, p.shift): p for own in rows for p in own.get(axis, ())}
            if not met:
                continue
            used = []
            for key in sorted(met):
                present = [any((p.index, p.shift) == key for p in own.get(axis, ())) for own in rows]
                used.append(True if all(present) else jnp.asarray(present)[component])
            entries.append((axis, [met[key] for key in sorted(met)], None if all(u is True for u in used) else used))
        first: dict = {}
        for pair in combinations([axis for axis, _, _ in entries], 2):
            known = [self.first.get((c, index), {}).get(pair) for c in range(3)]
            said = [value for value in known if value is not None]
            if all(value is True for value in said) or all(value is False for value in said):
                first[pair] = bool(said) and said[0]
            else:
                first[pair] = jnp.stack([jnp.asarray(value is not None and value) for value in known])[component]
        return entries, first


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

    def __init__(self, stacks, xp, component, index, shape, image, coords, partners, first, cell, contact,
                 normal_fn):
        self.stacks, self.xp, self.component, self.index = stacks, xp, component, index
        self.shape, self.partners, self.first, self.image = shape, partners, first, image
        self.points = tuple(p + k * float(stacks.grid.domain[a]) if k else p
                            for a, (p, k) in enumerate(zip(coords, image)))
        self.cell, self.contact, self.normal_fn = cell, contact, normal_fn
        self.layers: list = []
        self.sides: list = []
        self.taken: Any = False

    def _support(self, axis):
        below, above = support_ends(self.stacks.lattice, self.component, axis)
        return self.points[axis] - below, self.points[axis] + above

    def _covers(self, axis, partner, sections):
        """Where on an axis other bodies painted since cover an earlier partner's whole section in the edge's support.

        Each row holds the two ends of the covered part and where it is one. ``sections`` holds the bodies of the
        same run with where their sections agree: they are layered with the piece and cover nothing. A body other
        than a Box, a Cylinder or a Sphere counts by its bounds.
        """
        from rfx.geometry.csg import declared_bounds
        xp, stacks = self.xp, self.stacks
        rows: list = []
        others = [b for b in range(3) if b != axis]
        section = {b: tuple(xp.clip(v + partner.shift[b], *self._support(b)) for v in span_or_bounds(partner.shape, b))
                   for b in others}
        disk = None
        if type(partner.shape) is Cylinder:
            disk = {b: partner.shape.center[b] + partner.shift[b] for b in others}, partner.shape.radius
        for k, applies in stacks.between.get((self.index, partner.index), ()):
            shape = stacks.groups.declared[k][0]
            free: Any = applies
            for other, agrees in sections:
                index = other.declared
                if is_tracer(index) or index == k:
                    free = free & ~(agrees & (index == k))
            if (hidden := omitted(shape)) is not None:
                free = free & ~hidden
            if type(shape) not in (Box, Cylinder, Sphere):
                if (bounds := declared_bounds(shape)) is None:
                    continue
                shape = Box(*bounds)
            moves = []
            for a in range(3):
                low, high = span_or_bounds(shape, a)
                held = self.image[a] * float(stacks.grid.domain[a]) if self.image[a] else 0.
                moves.append([held - turn for turn in whole_periods(stacks.grid, a, low, high, stacks.reach)])
            flat: Any = False
            for one, two in product(*(moves[b] for b in others)):
                holds, half = _held(xp, shape, axis, dict(zip(others, (one, two))), section, disk)
                if half is None:
                    flat = flat | holds
                else:
                    rows.extend((shape.center[axis] - half + move, shape.center[axis] + half + move, free & holds)
                                for move in moves[axis])
            if (ends := span(shape, axis)) is not None:
                rows.extend((*((v + move if move else v) for v in ends), free & flat) for move in moves[axis])
        return rows

    def _solid(self, axis, low, high, planes, wall):
        """Distance and normal of the piece with its two ends on an axis moved."""
        from rfx.geometry.smoothing import _get_sdf_fn, _normal_tie
        xp, points = self.xp, self.points
        moved = Contact({**planes, axis: _Ends(low, high, points[axis])}, wall)
        distance = _get_sdf_fn(self.shape)(*points, self.shape, xp=xp, contact=moved)
        normal = list(self.normal_fn(*points, self.shape, xp=xp, contact=moved))
        normal[axis] = xp.abs(normal[axis]) * xp.where(points[axis] - high >= low - points[axis], 1., -1.)
        if isinstance(self.cell, CellSupport):
            return _cutting_face(xp, with_span(self.shape, axis, low, high), points, self.cell,
                                 distance, normal, xp.asarray(False), _normal_tie(self.stacks.grid))
        return distance, normal

    def _by_place(self, axis, partners, used):
        """The partners with where their sections agree with the piece's.

        Periodic images of one body that differ across the axis only have the same ends, so they count as one that
        agrees where any of them does. Those that another body can cover stay apart: each is covered in its own place.
        ``used`` tells of each partner whether the component chosen at run time has it.
        """
        flags: dict = {}

        def agrees(b, partner):
            key = b, partner.index, partner.shift[b]
            if key not in flags:
                flags[key] = _agrees(self.xp, self.shape, partner, b, *self._support(b))
            return flags[key]

        found: dict = {}
        for n, partner in enumerate(partners):
            if type(self.shape) is Cylinder:
                one, two = _sections(self.xp, self.shape, partner, axis, self._support)
            else:
                one, two = (agrees(b, partner) for b in range(3) if b != axis)
            both = one & two if used is None else one & two & used[n]
            covered = self.stacks.between.get((self.index, partner.index))
            key = partner.index, partner.shift if covered else partner.shift[axis]
            found[key] = (found[key][0], found[key][1] | both) if key in found else (partner, both)
        return list(found.values())

    def _reach(self, axis, sections, covers, low, high):
        """The ends of the piece carried on through its partners, and which of them it meets.

        A partner that another body covers is carried on up to that body only. Each step names the end before it once,
        however many bodies cover the partner: XLA asks of every end whether it can be negative and walks all steps
        before it, twice over where a step names the end before it twice. A compiled call loops over more than
        ``_WRITTEN_OUT`` partners instead of writing out n passes.
        """
        xp = self.xp
        slack = _slack(xp, *self._support(axis))
        lower, upper = (side[axis] for side in self.stacks.groups.rounding[self.index])

        def advance(state, _):
            low, high, lower, upper, _ = state
            touching = []
            for (p, agrees), covered in zip(sections, covers):
                first, last = (v + p.shift[axis] for v in span(p.shape, axis))
                left_open, right_open = xp.asarray(False), xp.asarray(False)
                for start, end, where in covered:
                    below, above = where & (start < low - slack), where & (end > high + slack)
                    ends_before, begins_after = end < low - slack, start > high + slack
                    first = xp.maximum(first, xp.where(below & ends_before, end, -xp.inf))
                    last = xp.minimum(last, xp.where(above & begins_after, start, xp.inf))
                    left_open, right_open = left_open | below & ~ends_before, right_open | above & ~begins_after
                if covered:
                    first = xp.maximum(first, xp.where(left_open, low, -xp.inf))
                    last = xp.minimum(last, xp.where(right_open, high, xp.inf))
                left, right = (side[axis] for side in p.error)
                met = agrees & (first <= high + (upper + left)) & (last >= low - (lower + right))
                if (hidden := omitted(p.shape)) is not None:
                    met = met & ~hidden
                touching.append(met)
                lower = xp.where(met & (first < low), left, lower)
                upper = xp.where(met & (last > high), right, upper)
                low = xp.minimum(low, xp.where(met, first, xp.inf))
                high = xp.maximum(high, xp.where(met, last, -xp.inf))
            return low, high, lower, upper, touching

        state = advance((low, high, lower, upper, []), 0)
        state = _cell_stream(xp, advance, state, np.arange(1, len(sections), dtype=np.int32),
                             scan=len(sections) > 1 and (omitted(self.shape) is not None
                                                         or xp is not np and len(sections) > _WRITTEN_OUT))
        return state[0], state[1], state[4]

    def _on_axis(self, axis, partners, used, distance, normal):
        """What the piece reads if its partners on this axis claim the sample.

        The claim, the distance and the normal, where the piece leaves its cell to a partner because it ends where
        the cell does, the layer and its side.
        """
        xp = self.xp
        sections = self._by_place(axis, partners, used)
        planes = {} if self.contact is None else dict(self.contact.planes)
        own_ends = planes.pop(axis, None)
        wall = None if self.contact is None else self.contact.wall
        start, end = span(self.shape, axis)
        solid = is_tracer(self.component) and all(p.joined for p, _ in sections)

        def carried(state):
            return self._carried(axis, sections, planes, own_ends, wall, solid, *state)

        def alone(state):
            never = xp.asarray(False)
            return never, *state, never, (never, start, end, [] if solid else [never] * len(sections), never, start, end)
        met = reduce(or_, (xp.any(agrees) for _, agrees in sections))
        claim, distance, normal, gone, layer = _where_met(met, carried, alone, (distance, tuple(normal)))
        mask, low, high, touching, *ends = layer
        members = [] if solid else [(self.index, self.shape, None, 0., True)]
        members += [(p.index, p.shape, p.eps, p.shift[axis], one) for (p, _), one in zip(sections, touching)]
        layer = Layered(axis, mask, low, high, sorted(members, key=lambda m: m[0]), *ends)
        return claim, distance, normal, gone, layer, Contact(planes, wall)

    def _carried(self, axis, sections, planes, own_ends, wall, only_solid, distance, normal):
        """The reading with the piece carried on through its partners on one axis, and what its layer holds.

        With ``only_solid`` all partners are of the piece's own solid, so no other medium is layered with it.
        """
        from rfx.geometry.smoothing import _normal_tie
        xp, tie, points = self.xp, _normal_tie(self.stacks.grid), self.points
        left, right = self._support(axis)
        start, end = span(self.shape, axis)
        above, below = start >= right - tie, end <= left + tie
        seen = ~above & ~below
        covers = [self._covers(axis, p, sections) for p, _ in sections]
        solid, solid_low, solid_high = xp.asarray(False), start, end
        joined = [n for n, (p, _) in enumerate(sections) if p.joined]
        if joined:
            solid_low, solid_high, _ = self._reach(axis, [sections[n] for n in joined],
                                                   [covers[n] for n in joined], start, end)
            solid = seen & (((solid_low < start) & (start > left + tie)) | ((solid_high > end) & (end < right - tie)))
            s, n = self._solid(axis, solid_low, solid_high, planes, wall)
            distance = xp.where(solid, s, distance)
            normal = tuple(xp.where(solid, new, old) for new, old in zip(n, normal))
            if only_solid:
                gone = (above & (solid_low < start)) | (below & (solid_high > end))
                return solid, distance, normal, gone, (xp.asarray(False), solid_low, solid_high, [], solid,
                                                       solid_low, solid_high)
        low, high, touching = self._reach(axis, sections, covers, start, end)
        gone = (above & (low < start)) | (below & (high > end))
        near = seen & (((low < solid_low) & (solid_low > left + tie)) | ((high > solid_high) & (solid_high < right - tie)))
        s, n = self._solid(axis, low, high, planes, wall)
        support = normal_support(xp, self.cell, n)
        fill = support.fill(xp, s)
        slack = _slack(xp, *points) / support.length
        beside = [b for b in range(3) if b != axis]
        mask = near & ((n[beside[0]] != 0) | (n[beside[1]] != 0)) & (fill > slack) & (fill < 1 - slack)
        offset, half = points[axis] - (start + end) / 2, (end - start) / 2
        depth = xp.abs(offset) - half
        if own_ends is not None:
            depth = own_ends.distance(xp, depth, offset, half)
        upward = offset >= 0
        if joined:
            depth = xp.where(solid, xp.maximum(solid_low - points[axis], points[axis] - solid_high), depth)
            upward = xp.where(solid, points[axis] - solid_high >= solid_low - points[axis], upward)
        across = near & (fill >= 1 - slack) & ((normal[beside[0]] != 0) | (normal[beside[1]] != 0))
        distance = xp.where(mask, s, xp.where(across, depth, distance))
        normal = tuple(xp.where(mask, new, xp.where(across, float(a == axis) * xp.where(upward, 1., -1.), old))
                       for a, (new, old) in enumerate(zip(n, normal)))
        return mask | across | solid, distance, normal, gone, (mask, low, high, touching, solid, solid_low, solid_high)

    def _claimed_before(self, axis, claims):
        """Whether an axis that this component meets earlier claims the sample."""
        taken: Any = False
        for other, claim in claims.items():
            if other == axis:
                continue
            first = self.first[other, axis] if other < axis else self.first[axis, other]
            if not is_tracer(first):
                if bool(first) == (other < axis):
                    taken = taken | claim
            else:
                taken = taken | (claim & (first if other < axis else ~first))
        return taken

    def apply(self, sample):
        """The reading of the first axis that claims the sample, in the order in which its component meets them.

        Where none does, a piece that ends where the cell does leaves the cell to the partner in it.
        """
        from rfx.geometry.smoothing import _normal_tie
        xp, tie = self.xp, _normal_tie(self.stacks.grid)
        distance, normal = sample(None) if self.contact is None else self.contact.apply(sample)
        read = {axis: self._on_axis(axis, partners, used, distance, normal) for axis, partners, used in self.partners}
        claims = {axis: found[0] for axis, found in read.items()}
        for _, _, _, gone, *_ in read.values():
            distance = xp.where(gone, xp.maximum(distance, 0.) + 2 * tie, distance)
        for axis, (claim, s, n, _, layer, side) in read.items():
            taken = self._claimed_before(axis, claims)
            if taken is not False:
                claim = claim & ~taken
                layer = replace(layer, mask=layer.mask & ~taken, solid=layer.solid & ~taken)
            distance = xp.where(claim, s, distance)
            normal = tuple(xp.where(claim, new, old) for new, old in zip(n, normal))
            self.layers.append(layer)
            self.sides.append(side)
            self.taken = self.taken | claim
        return distance, normal

    def line(self, points, normal, reach, found):
        """The interval of the solid on each line, where the piece is carried on; ``found`` is the piece's own."""
        from rfx.geometry.outside_content import _line_interval, _planar_line, _slab_interval
        xp = self.xp
        for layer, contact in zip(self.layers, self.sides):
            a = layer.axis
            parts = [(layer.solid, layer.solid_low, layer.solid_high)]
            if layer.members:
                parts.append((layer.mask, layer.low, layer.high))

            def carried(found, a=a, contact=contact, parts=parts):
                low, high, planar = found
                endless = with_span(self.shape, a, -ENDLESS, ENDLESS)
                first, last = _line_interval(xp, endless, points, normal, reach, contact)
                flat = _planar_line(xp, endless, points, normal, reach, first, last, contact)
                for where, bottom, top in parts:
                    if xp is np and not np.any(where):
                        continue
                    start, end = _slab_interval(xp, points[a], normal[a], (bottom + top) / 2, (top - bottom) / 2,
                                                bottom, top, reach)
                    low = xp.where(where, xp.maximum(first, start), low)
                    high = xp.where(where, xp.minimum(last, end), high)
                    if planar is not None:
                        planar = xp.where(where, flat, planar)
                return low, high, planar
            found = _where_met(reduce(or_, (xp.any(where) for where, _, _ in parts)), carried, lambda found: found, found)
        return found


def _where_met(met, carried, alone, state):
    """``carried(state)`` where any sample meets a partner, else ``alone(state)``, which has the same values there.

    A compiled call keeps the two apart: written out, XLA copies a reading into all that uses it, and a drawing with
    many images or neighbours then takes far more memory and time to compile than to run.
    """
    if not is_tracer(met):
        return carried(state) if met else alone(state)
    wanted = jax.eval_shape(carried, state)

    def shaped(function):
        return lambda state: jax.tree.map(lambda value, like: jnp.broadcast_to(jnp.asarray(value, like.dtype), like.shape),
                                          function(state), wanted)
    return jax.lax.cond(met, shaped(carried), shaped(alone), state)


def bound_rounding(shape, *, exact=False):
    """Rounding of each end before concrete coordinates are promoted to Python floats.

    A body whose ends were moved keeps the rounding of the numbers it was drawn with. A traced number also counts
    the rounding of the field arithmetic that forms the end. ``exact`` leaves that out, for ends formed in double:
    it is then what the same numbers give untraced, whichever of them are traced.
    """
    def error(x):
        dtype = np.dtype(getattr(x, "dtype", float))
        if not np.issubdtype(dtype, np.floating):
            return 0.
        if is_tracer(x):
            if not exact:
                return abs(x) * float(np.finfo(dtype).eps)
            x = double_number(x)
            return jnp.where(x == 0, 0., jnp.ldexp(float(np.finfo(dtype).eps) / 2, jnp.frexp(x)[1] - 1))
        return abs(float(np.spacing(dtype.type(float(x))))) / 2

    def number(x):
        return x if is_tracer(x) and not exact else double_number(x)

    def ends(a):
        cap = type(shape) is Cylinder and shape.axis == "xyz"[a]
        center, size = shape.center[a], shape.height if cap else shape.radius
        scale = .5 if cap else 1.
        inputs = error(center) + scale * error(size)
        center, radius = number(center), scale * number(size)
        return inputs + error(center - radius), inputs + error(center + radius)

    def larger(found, drawn):
        if exact and is_tracer(found):
            return drawn
        return (jnp.maximum if is_tracer(found) or is_tracer(drawn) else max)(found, drawn)

    with jax.enable_x64() if exact else nullcontext():
        if type(shape) is Box:
            found = tuple(tuple(map(error, corner)) for corner in (shape.corner_lo, shape.corner_hi))
        elif type(shape) in (Cylinder, Sphere):
            found = tuple(zip(*(ends(a) for a in range(3))))
        else:
            return ((0.,) * 3,) * 2
        kept = getattr(shape, "_end_rounding", None)
        return found if kept is None else tuple(tuple(map(larger, *sides)) for sides in zip(found, kept[exact]))


def keep_end_rounding(new, drawn, places=None):
    """``new``, ``drawn`` with other ends; they are no more exact than those of ``drawn``, and a traced one in double
    precision is as exact as they are.

    ``places`` are both bodies in double precision: a Box face that was moved is as exact as its new place.
    """
    if type(drawn) not in (Box, Cylinder):
        return new
    single, double = (bound_rounding(drawn, exact=exact) for exact in (False, True))
    if places is not None and type(drawn) is Box:
        with jax.enable_x64():
            now, before = ([[double_number(x) for x in corner] for corner in (body.corner_lo, body.corner_hi)]
                           for body in places)
            moved = [[a != b for a, b in zip(*sides)] for sides in zip(now, before)]
            fresh = bound_rounding(Box(*map(tuple, now)), exact=True)
            double = _where_moved(moved, fresh, double)
        single = _where_moved(moved, ((0.,) * 3,) * 2, single)
    object.__setattr__(new, "_end_rounding", (single, double))
    return new


def _where_moved(moved, new, old):
    return tuple(tuple(jnp.where(m, a, b) if is_tracer(m) else a if m else b for m, a, b in zip(*sides))
                 for sides in zip(moved, new, old))


def span_or_bounds(shape, axis):
    """The ends of a Box or a Cylinder on an axis, curved ones too."""
    from rfx.geometry.csg import declared_bounds
    low, high = declared_bounds(shape)
    return low[axis], high[axis]


def whole_periods(grid, axis, low, high, reach):
    """The shifts that bring the base cell to every part of an interval; (0,) on an axis that does not repeat.

    An interval that covers a period is needed over the base cell only. A traced one lies within two periods of it.
    """
    if "xyz"[axis] not in getattr(grid, "periodic_axes", ""):
        return (0.,)
    period = float(grid.domain[axis])
    if is_tracer(low) or is_tracer(high):
        return tuple(k * period for k in (-2, -1, 0, 1, 2))
    if high - low >= period * (1 - 1e-9):
        low, high = max(low, -reach), min(high, period + reach)
    return tuple(k * period for k in range(int(np.floor(low / period)) - 1, int(np.ceil(high / period)) + 1))


def _touching(grid, shapes, reach):
    """Pairs of bodies within a cell of each other, with the periods that bring the second to the first."""
    count = len(shapes)
    bounds = np.empty((count, 2, 3))
    for n, shape in enumerate(shapes):
        for a in range(3):
            for side, value in enumerate(span_or_bounds(shape, a)):
                bounds[n, side, a] = (-np.inf, np.inf)[side] if is_tracer(value) else value
    low, high = bounds[:, 0], bounds[:, 1]
    first, last = np.zeros((2, 3, count, count), dtype=int)
    possible = ~np.eye(count, dtype=bool)
    periods = np.zeros(3)
    for a in range(3):
        if "xyz"[a] not in getattr(grid, "periodic_axes", ""):
            near = low[:, None, a] <= high[None, :, a] + reach
            possible &= near & near.T
            continue
        period = periods[a] = float(grid.domain[a])
        margin = min(reach, period)
        known = np.isfinite(low[:, a]) & np.isfinite(high[:, a])
        covers = known & (high[:, a] - low[:, a] >= period * (1 - 1e-9))
        tol = 8 * np.finfo(np.float32).eps * period
        lower = np.maximum(low[:, a], np.where(known, -np.inf, -period - tol))
        upper = np.minimum(high[:, a], np.where(known, np.inf, 2 * period + tol))
        lo = np.where(covers, np.maximum(lower, -margin), lower)
        hi = np.where(covers, np.minimum(upper, period + margin), upper)
        centre = np.round(((lo + hi)[:, None] - (lower + upper)[None, :]) / (2 * period))
        first[a] = np.where(covers[None, :], centre, np.ceil((lo[:, None] - margin - upper[None, :]) / period))
        last[a] = np.where(covers[None, :], centre, np.floor((hi[:, None] + margin - lower[None, :]) / period))
        possible &= first[a] <= last[a]
    for i, j in zip(*np.nonzero(possible)):
        ranges = [range(first[a, i, j], last[a, i, j] + 1) for a in range(3)]
        for steps in product(*ranges):
            yield int(i), int(j), tuple(map(float, periods * steps))
