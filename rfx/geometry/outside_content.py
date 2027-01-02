"""The outside part of a smoothed sample's normal support.

A smoothed sample's cell, seen along the normal of its face, is the
sample's own medium up to the face and, beyond it, whatever the other
declared shapes put on that line. This module gives that outside part:
each Box, Sphere and Cylinder (and each periodic image) is intersected
exactly with the normal line, the pieces are painted in declaration order
and merged by medium identity, and a segment of the line (a Yee cell, a
node cell, a triplet edge or dual face) gets its mean permittivity, mean
inverse permittivity, the one-medium select and its medium bounds.
For a Yee sample it also gives the sample's own material on the line: the
merged runs of its own group's bodies, the fill they leave in the support
and the gaps between them, so that a planar body with both faces inside the
support is averaged with its own length and the media on both sides.
``rfx.geometry.smoothing`` (Yee samples), ``rfx.geometry.node_tensor``
(node xi) and ``rfx.geometry.triplet_tensor`` (planar triplets) read it.
"""

from __future__ import annotations

from typing import Any, NamedTuple

import jax
import numpy as np

from rfx.core.jax_utils import is_tracer
from rfx.geometry._smoothing_support import omitted, ranked, root, rounding
from rfx.model.line_streams import _merge_stream, _own_stream


_MEMBERSHIP_INSIDE = 1.
_MEMBERSHIP_OUTSIDE = 0.


class _LinePieces(NamedTuple):
    lo: Any
    hi: Any
    eps: Any
    face: Any
    own: Any = None
    sides: Any = None
    bodies: Any = ()
    reach: Any = None
    step: Any = 0.


class _OwnRuns(NamedTuple):
    """The own group's material on a sample's normal support.

    ``thin`` marks samples where one merged run of planar own bodies has
    both ends strictly inside the support; ``fill`` is the length of all
    own runs inside the support over its length; ``gaps`` are the support's
    portions outside every own run, as (start, end) pairs.
    """
    thin: Any
    fill: Any
    gaps: Any


class _SegmentContent(NamedTuple):
    eps: Any
    inv: Any
    single: Any
    eps_min: Any
    eps_max: Any


class _SidePaint(NamedTuple):
    """Unmerged intervals shared by every support of the current slab."""
    low: Any
    high: Any
    covers: list
    background: Any
    intervals: list
    widths: tuple
    axes: dict
    second: tuple
    step: Any = 0.


def _slab_interval(xp, p, n, center, half, low, high, reach, plane=None):
    """The interval of p + t*n between two parallel planes of one axis."""
    moving = n != 0
    left, right = low - p, high - p
    inside = xp.abs(p - center) - half <= 0
    if plane is not None:
        left = plane.offset(xp, left, 0)
        right = plane.offset(xp, right, 1)
        inside = inside | plane.lower | plane.upper
    a = xp.where(moving, left, 0) / xp.where(moving, n, 1)
    b = xp.where(moving, right, 0) / xp.where(moving, n, 1)
    return (xp.where(moving, xp.minimum(a, b), xp.where(inside, -reach, reach)),
            xp.where(moving, xp.maximum(a, b), xp.where(inside, reach, -reach)))


def _axial_interval(xp, shape, points, normal, reach, contact=None):
    """A Cylinder's interval between its two end caps, clipped to the window."""
    a = 'xyz'.index(shape.axis)
    center, half = shape.center[a], shape.height / 2.0
    lo, hi = _slab_interval(xp, points[a], normal[a], center, half,
                            center - half, center + half, reach,
                            None if contact is None else contact.planes.get(a))
    return xp.maximum(lo, -reach), xp.minimum(hi, reach)


def _line_interval(xp, shape, points, normal, reach, contact=None):
    """Exact solid intersection with p + t*n, clipped to a finite window.

    Parallel face tests reuse the SDF's contact decision. Away from contact
    they retain its centre/half-size arithmetic on the shifted coordinates.
    Unused divisions and square roots have finite primal and AD operands.
    A compiled call knows only up to rounding whether a line that touches a round side meets it. Such a line gets an
    empty interval at the point of contact, and one that misses by little more has its ends there in reverse order.
    So no end jumps along the line where two copies of the calculation disagree.
    """
    from rfx.geometry.csg import Box, Cylinder

    lo, hi = -reach, reach

    if isinstance(shape, Box):
        low, high = xp.array(shape.corner_lo), xp.array(shape.corner_hi)
        center, half = (low + high) / 2.0, (high - low) / 2.0
        for a in range(3):
            left, right = _slab_interval(xp, points[a], normal[a], center[a], half[a],
                                         low[a], high[a], reach,
                                         None if contact is None else contact.planes.get(a))
            lo, hi = xp.maximum(lo, left), xp.minimum(hi, right)
    else:
        axes = list(range(3))
        if isinstance(shape, Cylinder):
            axes.remove('xyz'.index(shape.axis))
            lo, hi = _axial_interval(xp, shape, points, normal, reach, contact)
        delta = [points[a] - shape.center[a] for a in axes]
        ns = [normal[a] for a in axes]
        aa = sum(n * n for n in ns)
        bb = sum(p * n for p, n in zip(delta, ns))
        rr = sum(p * p for p in delta)
        cc = rr - shape.radius ** 2
        discriminant = bb * bb - aa * cc
        moving = aa > 0
        slack = 0. if xp is np else 2 * rounding(bb * bb, aa * rr, aa * shape.radius ** 2)
        half = xp.where(discriminant > slack, root(xp, discriminant), 0)
        if xp is not np:
            half = xp.where(discriminant < -slack, -root(xp, -discriminant), half)
        left = xp.where(moving, -bb - half, 0) / xp.where(moving, aa, 1)
        right = xp.where(moving, -bb + half, 0) / xp.where(moving, aa, 1)
        radial = root(xp, rr) - shape.radius
        inside = radial <= 0
        if contact is not None and contact.wall is not None:
            inside = inside | contact.wall
        left = xp.where(moving, left, xp.where(inside, -reach, reach))
        right = xp.where(moving, right, xp.where(inside, reach, -reach))
        valid = ~moving | (discriminant >= -4 * slack)
        lo = xp.maximum(lo, xp.where(valid, left, reach))
        hi = xp.minimum(hi, xp.where(valid, right, -reach))
    return lo, hi


def _outside_images(grid, shape, h_max):
    """Images in reach of the outside support, including the SDF images."""
    from itertools import product
    from rfx._internal._periodic import _fill_image_range, host_cells

    def images(a):
        padding = h_max if h_max is not None else max(float(grid.domain[b]) for b in range(3))
        return _fill_image_range(grid, shape, a, padding=.5 * float(np.max(host_cells(grid, a))) + padding)

    return product(*(images(a) if 'xyz'[a] in grid.periodic_axes else (0,) for a in range(3)))


def _outside_pieces(xp, groups, current, coords, distance, normal, support,
                    background, masks, grid, *, normal_source, normal_image,
                    nominal_h_max=None, own_fill=False,
                    contacts=None, component=None, readers=None, selected=None, candidates=()):
    """Paint and merge the normal line once, in original declaration order.

    Shapes are filtered only with concrete declared bounds and widths.
    Medium identities, rather than equal traced values, decide merging.
    The finite window contains every non-bulk Yee/node/triplet support.
    With ``own_fill`` the result also carries the current group's own runs
    (:func:`_own_runs`) over the support [-inner, outer] and every body on
    the line, for :mod:`rfx.geometry._smoothing_cells`. ``readers`` maps
    (declared position, image) to a piece carried on through its partners.
    For mapped singleton groups, ``selected`` is the declaration supplying
    the surface and ``readers`` holds its stack by image.
    """
    import math
    from rfx.geometry.csg import Box, Sphere, Cylinder, declared_bounds

    widths = tuple(grid.cells(a) for a in range(3))
    concrete_widths = _host_path(*widths)
    h_max = max(float(np.max(w)) for w in widths) if concrete_widths else nominal_h_max
    reach = (h_max if concrete_widths else
             xp.maximum(xp.maximum(xp.max(widths[0]), xp.max(widths[1])), xp.max(widths[2])))
    target_bounds = [declared_bounds(s) for s in groups[current][1]]

    def candidate(shape):
        bounds = declared_bounds(shape)
        if not concrete_widths or bounds is None:
            return True
        for target in target_bounds:
            if target is None or not _host_path(*jax.tree.leaves((target, bounds))):
                return True
            if not all(math.isfinite(float(v)) for v in jax.tree.leaves((target, bounds))):
                return True
            overlaps = True
            for a, name in enumerate('xyz'):
                alo, ahi = float(target[0][a]), float(target[1][a])
                blo, bhi = float(bounds[0][a]), float(bounds[1][a])
                if name in grid.periodic_axes:
                    period = float(grid.domain[a])
                    overlaps &= math.ceil((alo - 3 * h_max - bhi) / period) <= math.floor((ahi + 3 * h_max - blo) / period)
                else:
                    overlaps &= alo - 3 * h_max <= bhi and blo - 3 * h_max <= ahi
            if overlaps:
                return True
        return False

    supported = [s for s in groups[current][1] if _has_sdf(s)]
    entries = getattr(groups, 'declared', tuple((s, eps) for eps, group in groups.values() for s in group))
    declaration_groups = getattr(groups, 'declaration_groups', None)
    images = getattr(groups, 'images', ())
    intervals: list = []
    bodies: list = []
    own_lines = []
    axes = {}
    face = -distance
    keys: dict = {}
    source_count = 0
    chosen: dict = {}
    for declared_index, (shape, eps) in enumerate(entries):
        if declaration_groups is not None:
            member = declaration_groups[declared_index] == current and _has_sdf(shape)
            own = member and declared_index not in images
            source_index = source_count if own else -1
            source_count += int(own)
        else:
            source_index = next((i for i, s in enumerate(supported) if s is shape), -1)
            member = source_index >= 0
        if not candidate(shape):
            continue
        key = medium_key(eps)
        code = keys.setdefault(key, len(keys) + 1)
        if not isinstance(shape, (Box, Sphere, Cylinder)):
            only = {current: (_MEMBERSHIP_INSIDE, [shape])}
            point = _bulk_outside(
                xp, only, current, coords, distance, normal, support.outer, _MEMBERSHIP_OUTSIDE, masks, grid,
                normal_source=xp.where(normal_source == source_index, 0, -1),
                normal_image=normal_image)
            intervals.append((xp.where(point != 0, -reach, reach), reach, eps, code, {}))
            bodies.append(LineBody(declared_index, (0, 0, 0), shape, coords, eps, key, *intervals[-1][:2], False))
            continue
        for image in _outside_images(grid, shape, h_max):
            shifted = tuple(p + k * float(grid.domain[a]) if k else p
                            for a, (p, k) in enumerate(zip(coords, image)))
            contact = None if contacts is None else contacts.contact(component, shape, image)
            own_line = own_fill and (member if selected is None else declared_index in candidates)
            carried = (readers or {}).get((declared_index, image))

            def interval(hit):
                lo, hi = _line_interval(xp, shape, shifted, normal, reach, hit)
                planar = _planar_line(xp, shape, shifted, normal, reach, lo, hi, hit) if own_line else None
                return lo, hi, planar

            lo, hi, planar = interval(None) if contact is None else contact.apply(interval)
            if carried is not None:
                lo, hi, planar = carried.line(shifted, normal, reach, (lo, hi, planar))
            hidden = omitted(shape)
            if hidden is not None:
                lo, hi = xp.where(hidden, reach, lo), xp.where(hidden, -reach, hi)
            if selected is not None and own_line:
                pick = selected == declared_index
                line = (lo, hi, planar)
                if image in chosen:
                    line = tuple(xp.where(pick, v, prev) for v, prev in zip(line, chosen[image]))
                chosen[image] = line
                source_index = declared_index
            elif own_line:
                own_lines.append((lo, hi, planar))
            excluded = normal_source == source_index
            for k, source in zip(image, normal_image):
                excluded = excluded & (k == source)
            if selected is None:
                source_end = excluded & (hi >= lo) & (hi < reach) & (hi > -reach)
                face = xp.where(source_end, hi, face)
            if hidden is not None:
                excluded = excluded | hidden
            lo = xp.where(excluded, reach, xp.clip(lo, -reach, reach))
            hi = xp.where(excluded, reach, xp.clip(hi, -reach, reach))
            hi = xp.maximum(lo, hi)
            sides = {}
            if contact is not None and not (source_index == 0 and len(supported) == 1
                                            and not grid.periodic_axes and (selected is None or len(entries) == 1)):
                blocked, wall = _stationary_faces(xp, shape, shifted, normal, contact)
                for a, (lower, upper) in blocked.items():
                    hit = (lower | upper) & (hi > lo)
                    if xp is np and not hit.any():
                        continue
                    if isinstance(a, tuple):
                        a = (*a, len(intervals))
                        axes[a] = wall
                    else:
                        axes[a] = None
                    sides[a] = (lower, upper)
            intervals.append((lo, hi, eps, code, sides))
            if own_fill:
                bodies.append(LineBody(declared_index, image, shape, shifted, eps, key, lo, hi, excluded))
    for image, line in chosen.items():
        if readers and image in readers:
            reader = readers[image]
            line = reader.line(reader.points, normal, reach, line)
        own_lines.append(line)
        lo, hi, _ = line
        source_end = (hi >= lo) & (hi < reach) & (hi > -reach)
        for k, source in zip(image, normal_image):
            source_end = source_end & (k == source)
        face = xp.where(source_end, hi, face)
    broadcast = xp.broadcast_arrays(distance, background, *coords, *normal)[0]
    step = 0. if xp is np else rounding(reach, *coords)
    low, high, covers = line_pieces(xp, xp.full_like(broadcast, reach), [entry[:2] for entry in intervals], step)
    paint = None
    if axes:
        widths = tuple(contacts.widths_at(component, a) for a in range(3))
        x, y, z = (n == 0 for n in normal)
        second = (False, x & y, (x | y) & z)
        paint = _SidePaint(low, high, covers, background, intervals, widths, axes, second, step)
    merged = _paint_line(xp, low, high, covers, background, intervals)
    own = _own_runs(xp, own_lines, support, reach, broadcast.shape) if own_lines else None
    lo, hi, eps = merged
    return _LinePieces(lo, hi, eps, face, own, paint, bodies if own_fill else (), reach, step)


def line_pieces(xp, reach, spans, step):
    """The pieces that the ends of the ``spans`` cut a line into, and which of them each span covers.

    On a traced line two bodies that touch leave a piece of no length between their ends. It counts as the place
    where they overlap, so that a face that moves there has the slope of the bodies pushed into each other. ``step``
    is the rounding of an end on such a line.
    """
    ends = [xp.broadcast_to(end, reach.shape) for span in spans for end in span]
    if not any(map(is_tracer, (reach, *ends))):
        marks = xp.sort(xp.stack([-reach, reach, *ends]), axis=0)
        low, high = marks[:-1], marks[1:]
        middle = low + (high - low) / 2
        return low, high, [(lo <= middle) & (middle < hi) for lo, hi in spans]
    count = len(spans)
    marks, _, rank = ranked(xp.stack([-reach, *ends[::2], *ends[1::2], reach]), step)
    piece = xp.arange(2 * count + 1).reshape((-1,) + (1,) * reach.ndim)
    return marks[:-1], marks[1:], [(rank[n] <= piece) & (piece < rank[n + count]) & (lo < hi)
                                   for n, (lo, hi) in enumerate(spans, 1)]


def _paint_line(xp, low, high, covers, background, intervals, signed=None, axes=None):
    """Paint a reference line, choosing the axial side of a signed edge."""
    values = xp.broadcast_to(background, low.shape)
    codes = xp.zeros(low.shape, dtype=xp.int32)
    for inside, (_, _, eps, code, sides) in zip(covers, intervals):
        for a, blocked in sides.items():
            if signed is not None and isinstance(a, tuple):
                positive = axes[a][signed[0]] * signed[1] > 0
                inside = inside & ~xp.where(positive, blocked[1], blocked[0])
            else:
                inside = inside & ~blocked[int(signed is not None and signed == (a, 1))]
        merge_code = code
        if _host_path(eps, background):
            merge_code = xp.where(background == eps, 0, code)
        values = xp.where(inside, eps, values)
        codes = xp.where(inside, merge_code, codes)
    return _merge_stream(xp, low, high, values, codes)


def _stationary_faces(xp, shape, points, normal, contact):
    """Orient a common tangent toward its first positive radial coordinate.

    Opposing generators then exclude opposite sides of the same plane.
    """
    sides = {}
    wall = None
    for a, plane in contact.planes.items():
        if _host_path(plane.lower, plane.upper) and not (np.any(plane.lower) or np.any(plane.upper)):
            continue
        parallel = normal[a] == 0
        sides[a] = (parallel & plane.lower, parallel & plane.upper)
    if contact.wall is not None:
        b, c = (a for a in range(3) if a != 'xyz'.index(shape.axis))
        parallel = (normal[b] == 0) & (normal[c] == 0) & contact.wall
        wall = tuple((p - shape.center[a]) / shape.radius if a in (b, c) else 0.
                     for a, p in enumerate(points))
        for a, other in ((b, c), (c, b)):
            aligned = parallel & (wall[other] == 0)
            sides[a] = (aligned & (wall[a] < 0), aligned & (wall[a] > 0))
        oblique = parallel & (wall[b] != 0) & (wall[c] != 0)
        reverse = wall[b] < 0
        sides[b, c] = (oblique & reverse, oblique & ~reverse)
        wall = tuple(xp.where(reverse, -n, n) for n in wall)
    return sides, wall


def _planar_line(xp, shape, points, normal, reach, lo, hi, contact=None):
    """Whether a body's interval on this line lies between parallel planes.

    A Box's does only for a normal with one nonzero component. A Cylinder's
    does only where both ends are its end caps, not its curved side. A Sphere's never does: a chord is not a
    laminate, so a thin Sphere keeps the one-face fill.
    """
    from rfx.geometry.csg import Box, Cylinder
    if isinstance(shape, Box):
        return sum((n != 0).astype(xp.int32) for n in normal) == 1
    if isinstance(shape, Cylinder):
        cap_lo, cap_hi = _axial_interval(xp, shape, points, normal, reach, contact)
        return (lo == cap_lo) & (hi == cap_hi)
    return False


def _own_runs(xp, lines, support, reach, shape):
    """Merge the own group's intervals into runs over the support.

    Intervals that overlap or abut form one run; an empty interval (lo >= hi)
    takes no part. A run is planar when every interval in it is planar
    (:func:`_planar_line`). A sample is thin where some planar run has both
    ends strictly inside the support (-inner, outer): the one-face fill
    then misses the run's far face. The fill counts every
    own run inside the support; the gaps are the rest of the support.
    """
    far = 2 * reach
    lo = xp.stack([xp.broadcast_to(a, shape) for a, _, _ in lines])
    hi = xp.stack([xp.broadcast_to(b, shape) for _, b, _ in lines])
    flat = xp.stack([xp.broadcast_to(xp.asarray(p), shape) for _, _, p in lines])
    valid = lo < hi
    lo, hi = xp.where(valid, lo, far), xp.where(valid, hi, far)
    order = xp.argsort(lo, axis=0)
    lo, hi, flat = (xp.take_along_axis(a, order, axis=0) for a in (lo, hi, flat))
    thin, inside, gaps = _own_stream(xp, lo, hi, flat, support.outer, shape, start=-support.inner)
    return _OwnRuns(thin, inside / support.length, gaps)


def _depth_cdf(xp, depth, alpha, beta):
    """CDF of two centred uniforms, including uniform and point limits."""
    a, b = xp.maximum(alpha, beta), xp.minimum(alpha, beta)
    both = b > 0
    u = xp.clip(depth, -a - b, a + b)
    left = xp.where(both, (u + a + b) ** 2, 0) / xp.where(both, 8 * a * b, 1)
    right = 1 - xp.where(both, (a + b - u) ** 2, 0) / xp.where(both, 8 * a * b, 1)
    middle = xp.where(a > 0, u + a, 0) / xp.where(a > 0, 2 * a, 1)
    trapezoid = xp.where(u < -a + b, left, xp.where(u > a - b, right, middle))
    uniform = xp.clip(middle, 0, 1)
    return xp.where(a > 0, xp.where(both, trapezoid, uniform), (depth > 0).astype(u.dtype))


class _Generator(NamedTuple):
    """One tangent plane on a cylinder generator, including oblique radii."""
    normal: tuple
    widths: tuple

    def inside(self, xp, signed, face):
        mid = shift = 0.
        spans = []
        for a, (n, (minus, plus)) in enumerate(zip(self.normal, self.widths)):
            if signed is not None and signed[0] == a:
                shift = n * (plus if signed[1] > 0 else -minus) / 2
                mid = mid + shift
                spans.append(xp.zeros_like(n))
            else:
                mid = mid + n * (plus - minus) / 4
                spans.append(xp.abs(n) * (plus + minus) / 4)
        first = xp.maximum(spans[0], spans[1])
        second = xp.maximum(xp.minimum(spans[0], spans[1]), spans[2])
        fraction = _depth_cdf(xp, -mid, first, second)
        if signed is not None and not face:
            fraction = xp.where(shift != 0, xp.asarray(shift < 0, dtype=fraction.dtype), fraction)
        return fraction


def _select(xp, mask, yes, no):
    return _SegmentContent(*(xp.where(mask, a, b) for a, b in zip(yes, no)))


def _portion_weight(xp, low, high, face, end, start=None, cdf=None, gaps=None, step=0., *,
                    mapped=False):
    """Measure a painted run or a contact on the same consumed portion.

    A run that ends where the portion does takes the portion's end: the own face, painted last, moves over it.
    ``step`` is the rounding of an end in a compiled call. ``mapped`` batches short gap lists, only to bound the
    interval-by-gap temporary.
    """
    def cut(lo, hi, start, end):
        lo = xp.where(lo > start + step, lo, start)
        hi = xp.where(hi < end - step, hi, end)
        return lo, xp.where(hi > lo, hi, lo)

    if gaps is not None:
        if mapped and len(gaps) <= 3:
            def share(a, b):
                lo, hi = cut(low, high, a, b)
                return hi - lo
            starts, ends = (xp.stack(xp.broadcast_arrays(*row)) for row in zip(*gaps))
            return sum(jax.vmap(share)(starts, ends))
        return sum(hi - lo for lo, hi in (cut(low, high, a, b) for a, b in gaps))
    start = face if start is None else xp.maximum(face, start)
    lo, hi = cut(low, high, start, xp.maximum(start, end))
    return hi - lo if cdf is None else cdf(hi) - cdf(lo)


def _support_content(xp, pieces, face, end, *, start=None, cdf=None, signed=None,
                     own=None, mixture=None):
    """Integrate each painted side, then read it on the requested support.

    A signed edge and its dual face choose their axial side. Transverse
    sides act in parallel. For a crossing E edge the two parallel mixtures
    (including the source fill) act in series along that edge.
    """
    mapped = mixture is not None and isinstance(mixture[2], jax.core.Tracer)

    def integrate(line):
        if mapped and own is not None:
            return _segment_content(xp, line, face, end, own=own)
        result = _segment_content(xp, line, face, end, start=start, cdf=cdf)
        if own is not None:
            gaps = _segment_content(xp, line, face, end, gaps=own.gaps)
            result = _select(xp, own.thin, gaps, result)
        return result

    paint = pieces.sides
    if paint is None:
        return integrate(pieces), {}
    if signed is not None and (signed[0] in paint.axes or
                               any(isinstance(k, tuple) and signed[0] in k[:2] for k in paint.axes)):
        line = _paint_line(xp, paint.low, paint.high, paint.covers, paint.background,
                           paint.intervals, signed, paint.axes)
        lo, hi, eps = line
        pieces = _LinePieces(lo, hi, eps, face, step=paint.step)
    ordinary = integrate(pieces)
    depth = _portion_weight(xp, paint.low, paint.high, face, end, start, cdf, step=paint.step)
    if own is not None:
        gaps = _portion_weight(xp, paint.low, paint.high, face, end, gaps=own.gaps, step=paint.step,
                               mapped=mapped)
        depth = xp.where(own.thin, gaps, depth)
    total = xp.sum(depth, axis=0)
    right = (paint.low <= face) & (paint.high > face)
    depth = xp.where(total > 0, depth / xp.where(total > 0, total, 1), right)
    return _transverse_content(xp, paint, depth, ordinary, signed, cdf is not None, mixture)


def _side_cuts(xp, paint, signed, face, positive):
    """Area to the minus side of each plane in one transverse half.

    With transverse coordinates u,v in axis order, fix the sign of v.
    Every stationary plane then cuts the same ordered coordinate u/abs(v)
    at one threshold. Its cumulative area is the threshold on [0, 1].
    Opposite generators share a cut, intersecting generators retain their
    individual cuts. A signed edge or face fixes its own axial side.
    """
    cuts = {}
    mapped = isinstance(positive, jax.core.Tracer)
    negative = 1. - positive if mapped else float(not positive)
    fraction = negative
    for a, (minus, plus) in enumerate(paint.widths):
        if a not in paint.axes and not any(isinstance(k, tuple) and k[1] == a for k in paint.axes):
            continue
        weight = minus / (minus + plus)
        if signed is not None and signed[0] == a:
            weight = float(signed[1] < 0)
        second = paint.second[a]
        cuts[a] = xp.where(second, negative, weight)
        half = xp.where(positive, 1 - weight, weight) if mapped else (1 - weight) if positive else weight
        fraction = xp.where(second, half, fraction)
    for a, radial in paint.axes.items():
        if radial is not None:
            _, c, _ = a
            widths = list(paint.widths)
            minus, plus = widths[c]
            if signed is None or signed[0] != c:
                widths[c] = ((xp.where(positive, 0., minus), xp.where(positive, plus, 0.)) if mapped
                             else (0., plus) if positive else (minus, 0.))
            cuts[a] = _Generator(radial, tuple(widths)).inside(xp, signed, face)
    return cuts, fraction


def _paint_half(xp, paint, cuts, fraction, depth, targets):
    """Paint from last declaration to first, keeping only unpainted area.

    In each half a Box or cylinder covers a prefix or suffix of the
    ordered area. The remaining interval is therefore always contiguous.
    Keep the area mean on each longitudinal interval. Only the plane
    visibility and the minus-side projections can be integrated here.
    """
    left, right = xp.asarray(0.), xp.asarray(1.)
    mean = 0.
    below = dict.fromkeys(targets, 0.)
    visible: dict = {}
    for inside, (_, _, eps, _, sides) in zip(reversed(paint.covers), reversed(paint.intervals)):
        start, stop = left, right
        for a, (lower, upper) in sides.items():
            start = xp.where(lower, xp.maximum(start, cuts[a]), start)
            stop = xp.where(upper, xp.minimum(stop, cuts[a]), stop)
        width = xp.where(inside, xp.maximum(stop - start, 0.), 0.)
        active = width > 0
        prefix = start == left
        left = xp.where(active & prefix, stop, left)
        right = xp.where(active & ~prefix, start, right)
        mean = mean + width * eps
        mass = fraction * xp.sum(depth * width, axis=0)
        for a, (lower, upper) in sides.items():
            visible[a] = visible.get(a, 0.) + xp.where(lower | upper, mass, 0.)
        for a in targets:
            part = xp.clip(cuts[a] - start, 0., width)
            below[a] = below[a] + fraction * xp.sum(depth * part, axis=0) * eps
    mean = mean + (right - left) * paint.background
    for a in targets:
        part = xp.clip(cuts[a] - left, 0., right - left)
        below[a] = below[a] + fraction * xp.sum(depth * part, axis=0) * paint.background
    return fraction * mean, below, visible


def _transverse_content(xp, paint, depth, ordinary, signed, face, mixture):
    """Average across each interval before integrating its inverse along the normal."""
    targets = []
    mapped = mixture is not None and isinstance(mixture[2], jax.core.Tracer)
    if mixture is not None:
        component = mixture[2]
        targets = [a for a, radial in paint.axes.items()
                   if mapped or component is None or component == a or (radial is not None and component in a[:2])]
    mean = 0.
    below = dict.fromkeys(targets, 0.)
    weights = dict.fromkeys(targets, 0.)
    visible = dict.fromkeys(paint.axes, 0.)
    if mapped:
        def side(positive):
            cuts, fraction = _side_cuts(xp, paint, signed, face, positive)
            part, partial, hits = _paint_half(xp, paint, cuts, fraction, depth, targets)
            return (part, tuple(partial.values()), tuple(fraction * cuts[a] for a in targets),
                    tuple(hits[a] for a in targets))

        halves = jax.lax.map(side, xp.asarray([False, True]))
        mean, shares, areas, hits = jax.tree.map(lambda v: v[0] + v[1], halves)
        below, weights, visible = (dict(zip(targets, values)) for values in (shares, areas, hits))
    else:
        for positive in (False, True):
            cuts, fraction = _side_cuts(xp, paint, signed, face, positive)
            if xp is np and not np.any(fraction):
                continue
            part, partial, hits = _paint_half(xp, paint, cuts, fraction, depth, targets)
            mean = mean + part
            for a in targets:
                below[a] = below[a] + partial[a]
                weights[a] = weights[a] + fraction * cuts[a]
            for a in hits:
                visible[a] = visible[a] + hits[a]
    hit = False
    for a in visible:
        if signed is None or signed[0] != a:
            hit = hit | (visible[a] > 0)
    transverse = _weighted_content(xp, mean, depth, ordinary.eps)
    content = _select(xp, hit, transverse, ordinary)
    if not targets:
        return content, {}
    return content, _series_content(xp, paint, content.eps, weights, below, visible, mixture)


def _series_content(xp, paint, mean, weights, below, visible, mixture):
    """Project each plane separately and weight overlapping projections by visible area."""
    f, eps, component = mixture
    series: dict = {}

    def project(w, part, seen):
        crossing = (seen > 0) & (w > 0) & (w < 1)
        low = xp.where(crossing, part, 1.) / xp.where(crossing, w, 1.)
        high = xp.where(crossing, mean - part, 1.) / xp.where(crossing, 1 - w, 1.)
        low, high = (f * eps + (1 - f) * v for v in (low, high))
        inv = w / low + (1 - w) / high
        return crossing, low, high, inv

    mapped = isinstance(component, jax.core.Tracer)
    if mapped:
        def stack(values):
            return xp.stack(xp.broadcast_arrays(*(values[a] for a in weights)))
        projected_rows = jax.vmap(project)(stack(weights), stack(below), stack(visible))
    for i, (a, w) in enumerate(weights.items()):
        if mapped:
            crossing, low, high, inv = (row[i] for row in projected_rows)
        else:
            crossing, low, high, inv = project(w, below[a], visible[a])
        radial = paint.axes[a]
        directions = [(a, 1.)] if radial is None else [(b, radial[b]) for b in a[:2]]
        for b, n in directions:
            if not mapped and component is not None and b != component:
                continue
            projected = inv
            if radial is not None:
                parallel = 1 / (w * low + (1 - w) * high)
                projected = parallel + n * n * (inv - parallel)
            area = xp.where(crossing, visible[a], 0.)
            if mapped and b not in series:
                series[b] = (area, projected)
                continue
            old_area, old = series.get(b, (0., projected))
            total = area + old_area
            fraction = area / xp.where(total > 0, total, 1.)
            value = xp.where(old_area > 0, old + fraction * (projected - old), projected)
            series[b] = (total, value)
    return {b: (area > 0, value) for b, (area, value) in series.items()}


def _segment_content(xp, pieces, face, end, *, start=None, cdf=None, gaps=None, own=None):
    """Return (<eps>, <1/eps>, single, eps_min, eps_max) on a portion.

    CDF weights integrate a dual face; otherwise depth is uniform. ``gaps``
    replaces the portion [face, end] by a union of (start, end) portions,
    weighted by length. A zero-weight portion takes the right-hand medium
    at the source face. A single merged piece returns its original operand
    without a sum.

    Portions outside the finite window may be requested only for bulk nodes whose results are discarded.
    """
    weight = _portion_weight(xp, pieces.lo, pieces.hi, face, end, start, cdf, gaps, pieces.step)
    if own is not None:
        gap_weight = _portion_weight(xp, pieces.lo, pieces.hi, face, end, gaps=own.gaps, step=pieces.step, mapped=True)
        weight = xp.where(own.thin, gap_weight, weight)
    right = (pieces.lo <= face) & (pieces.hi > face)
    fallback = xp.sum(xp.where(right, pieces.eps, 0), axis=0)
    fallback = xp.where(xp.any(right, axis=0), fallback, pieces.eps[-1])
    return _weighted_content(xp, pieces.eps, weight, fallback)


def _weighted_content(xp, eps, weight, fallback):
    """Integrate both longitudinal moments of the resolved interval permittivities."""
    positive = weight > 0
    total = xp.sum(weight, axis=0)
    single = xp.sum(positive, axis=0) <= 1
    operand = xp.where(total > 0, xp.sum(xp.where(positive, eps, 0), axis=0), fallback)
    mean = xp.where(total > 0, xp.sum(weight * eps, axis=0), 0) / xp.where(total > 0, total, 1)
    inv = xp.where(total > 0, xp.sum(weight / eps, axis=0), 0) / xp.where(total > 0, total, 1)
    mean = xp.where(single, operand, mean)
    inv = xp.where(single, 1 / operand, inv)
    minimum = xp.min(xp.where(positive, eps, xp.inf), axis=0)
    maximum = xp.max(xp.where(positive, eps, -xp.inf), axis=0)
    return _SegmentContent(mean, inv, single,
                           xp.where(total > 0, minimum, fallback),
                           xp.where(total > 0, maximum, fallback))


from rfx.geometry._smoothing_cells import LineBody  # noqa: E402
from rfx.geometry.smoothing import _bulk_outside, _has_sdf, _host_path, medium_key  # noqa: E402
