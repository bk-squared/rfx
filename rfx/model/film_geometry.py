"""Assembly-wide DC film geometry, shared by solve and diagnostic readers."""
import math
from dataclasses import replace
from functools import cache
from itertools import permutations, product

import jax
import jax.numpy as jnp
import numpy as np

from rfx.core.jax_utils import is_tracer
from rfx.geometry.csg import Box, _grid_coords
from rfx.geometry.rasterize_grid import _sheet_drawn_bounds
from rfx.materials.thin_conductor import sheet_bounds


def prepare_film_footprints(conductors, grid):
    """Return solved masks before any material fold or area verdict.

    Structural admission remains per declaration. Area admission is deferred
    until the fold so that it judges the separated, solved footprint.
    """
    from rfx.model.thin_conductors import (
        FilmFootprint, admit_dc_film, dc_film_plane, dc_footprint_areas,
        separate_film_footprints,
    )
    count = sum(not tc.is_pec and tc.surface_impedance_f0 is None for tc in conductors)
    if count == 0 or count == 1 and (not getattr(grid, 'periodic_axes', '')
                                     or any(is_tracer(v) for v in _grid_coords(grid))):
        return {}
    films, geometry = [], {}
    with jax.ensure_compile_time_eval():
        for i, tc in enumerate(conductors):
            if tc.is_pec or tc.surface_impedance_f0 is not None:
                continue
            film = admit_dc_film(tc.shape, grid, snap='declared', emit=False, judge_area=False)
            geometry[i] = film
            normal, plane = dc_film_plane(tc.shape, grid)
            lo, hi = sheet_bounds(tc.shape)
            sizes = tuple(grid.cells(a) for a in range(3))
            traced = any(is_tracer(v) for v in jax.tree_util.tree_leaves((lo, hi, sizes)))
            drawn = _sheet_drawn_bounds(lo, hi, normal, sizes, grid=grid,
                                       xp=jnp if traced else np)
            films.append(FilmFootprint(film.mask, normal, plane, drawn, i, isinstance(tc.shape, Box)))
        separated = separate_film_footprints(films, grid)
        if count == 1 and np.array_equal(separated[0].mask, films[0].mask):
            return {}
        for film in separated:
            original = geometry[film.order]
            if original.realized_area is None:
                continue
            if any(is_tracer(v) for v in jax.tree_util.tree_leaves(
                    (film.mask, tuple(grid.cells(a) for a in range(3))))):
                geometry[film.order] = replace(original, mask=film.mask, share=film.share)
                continue
            realized, declared = dc_footprint_areas(conductors[film.order].shape, grid, film.mask, film.normal)
            geometry[film.order] = replace(original, mask=film.mask, share=film.share,
                                           realized_area=realized, declared_area=declared)
    return geometry


def check_film_area(shape, grid, film, *, snap, emit=True, ohms=None):
    from rfx.model.thin_conductors import _check_dc_area, admit_dc_film
    if film.realized_area is not None:
        if hasattr(grid, "_axis_store") and any(grid.is_traced(a) for a in range(3)):
            from rfx._traced_inputs import nominal_geometry_grid
            grid = nominal_geometry_grid(grid)
        _check_dc_area(shape, grid, film.normal, film.realized_area,
                       film.declared_area, snap=snap, emit=emit, ohms=ohms, mask=film.mask)
    else:
        admit_dc_film(shape, grid, snap=snap, emit=emit, ohms=ohms)


def diagnostic_film_footprints(sim, grid):
    """Continue exactly as assembly does; retain per-declaration refusals."""
    from rfx.geometry.smoothing import continued_conductor_shape
    from rfx.model.thin_conductors import DCFilmAdmissionError
    conductors = [replace(tc, shape=continued_conductor_shape(
        sim, grid, tc.shape, entry=tc)) for tc in sim._thin_conductors]
    try:
        return conductors, prepare_film_footprints(conductors, grid)
    except DCFilmAdmissionError:
        return conductors, {}


def _pieces_on_line(held, bounds, tol, middle, length):
    """The parts ``(lo, hi, cells)`` of one line that a film with no straight outline covers.

    It is shorter on most lines than its ``bounds``. Its end lies between the middle of the last cell it holds there
    and that of the next one, so a part ends at the latter, or at the bound before it. Bounds of a whole period are
    no ends.
    """
    n = len(held)
    if length is not None and held.all():
        return [(*bounds, np.arange(n))]
    if length is not None and bounds[1] - bounds[0] >= length - tol:
        bounds = -np.inf, np.inf
    starts = np.flatnonzero(held & ~(np.roll(held, 1) if length is not None else np.append(False, held[:-1])))
    pieces = []
    for first in starts:
        cells = [int(first)]
        while (length is not None or cells[-1] + 1 < n) and held[(cells[-1] + 1) % n]:
            cells.append(cells[-1] + 1)
        sides = []
        for cell, beyond, bound, inner in ((cells[0], first - 1, 0, max), (cells[-1], cells[-1] + 1, 1, min)):
            turns = 0. if length is None or np.isinf(bounds[0]) else (
                np.floor((middle(cell) - bounds[0]) / length) * length)
            sides.append(inner(middle(beyond), bounds[bound] + turns) if bounds[0] + turns <= middle(cell)
                         <= bounds[1] + turns else middle(beyond))
        pieces.append((*sides, np.array(cells) % n))
    return pieces


def _joined(pieces, length):
    """Connected stretches ``[lo, hi, tol, pieces]`` of a line, from pieces ``(lo, hi, tol, ...)``.

    On an axis of period ``length`` a stretch starts inside the period, and one that closes on itself has no ends.
    """
    def join(left, right, shift=0.):
        return [left[0], max(left[1], right[1] + shift), max(left[2], right[2]), left[3] + right[3]]

    intervals = []
    for number, (lo, hi, tol, *_) in enumerate(pieces):
        shift = 0. if length is None else np.floor(lo / length) * length
        intervals.append([lo - shift, hi - shift, tol, [number]])
    stretches: list[list] = []
    for item in sorted(intervals, key=lambda v: v[0]):
        if stretches and item[0] - stretches[-1][1] <= max(item[2], stretches[-1][2]):
            stretches[-1] = join(stretches[-1], item)
        else:
            stretches.append(item)
    if length is None:
        return stretches
    while len(stretches) > 1 and stretches[0][0] + length - stretches[-1][1] <= max(stretches[0][2], stretches[-1][2]):
        first = stretches.pop(0)
        stretches[-1] = join(stretches[-1], first, length)
    if len(stretches) == 1 and stretches[0][1] - stretches[0][0] >= length - stretches[0][2]:
        stretches[0][:2] = -np.inf, np.inf
    return stretches


def cells_lost_beside_gaps(held, films, axis, nodes, widths, length):
    """The cells ``[film, cell]`` of one line that its films give up so that every drawn gap keeps an empty cell.

    ``held`` marks the cells each film holds. The least covered cell goes first, so the result does not depend on
    where the line starts.
    """
    n = held.shape[1]
    lost = np.zeros_like(held)
    centres = nodes + widths / 2

    def middle(cell):
        turn, k = divmod(int(cell), n)
        return centres[k] + turn * length if length is not None else (
            centres[k] if turn == 0 else np.inf * turn)

    pieces = []
    for number in np.flatnonzero(held.any(axis=1)):
        lo, hi, tol = map(float, films[number].drawn[axis][:3])
        for part in ([(lo, hi, np.flatnonzero(held[number]))] if films[number].rectangular
                     else _pieces_on_line(held[number], (lo, hi), tol, middle, length)):
            pieces.append((*part[:2], tol, number, part[2]))

    def cover(lo, hi, cell):
        turn, k = divmod(cell, n)
        start = nodes[k] + turn * (length or 0.)
        return round(max(0., min(start + widths[k], hi) - max(start, lo)) / widths[k], 12)

    sides = []
    turns = np.zeros(1, dtype=int) if length is None else np.arange(-1, 3)
    for lo, hi, _, members in _joined(pieces, length):
        if np.isinf(hi):
            return lost
        cells = np.unique(np.concatenate([pieces[m][4] for m in members]))
        at = centres[cells] + turns[:, None] * (length or 0.)
        cells = cells + n * turns[np.argmin(np.maximum(np.maximum(lo - at, at - hi), 0.), axis=0)]
        sides.append((lo, hi, members, sorted(cells.tolist())))

    def rank(side, cell):
        lo, hi, members, _ = side
        return cover(lo, hi, cell), -min(films[pieces[m][3]].order for m in members if cell % n in pieces[m][4])

    while True:
        sides = [side for side in sides if side[3]]
        pairs = list(zip(sides, sides[1:], [0] * len(sides)))
        if length is not None and sides:
            pairs.append((sides[-1], sides[0], n))
        losers = []
        for left, right, turn in pairs:
            last, first = left[3][-1], right[3][0]
            if first + turn - last <= 1:
                losers.append(min((*rank(left, last), 1, last, left), (*rank(right, first), 0, first, right),
                                  key=lambda v: v[:3]))
        if not losers:
            return lost
        _, _, _, cell, side = min(losers, key=lambda v: v[:4])
        side[3].remove(cell)
        for m in side[2]:
            if cell % n in pieces[m][4]:
                lost[pieces[m][3], cell % n] = True


def cell_shares(held, films, axes, nodes, widths, lengths):
    """The part of its load ``[film, i, j]`` that each film of one plane puts on a cell it holds.

    A ``Box`` narrower than a cell holds one whose middle it does not cover, so several that meet end to end inside a
    cell may all hold it. Those load the cell once, each by the area it covers there. Where more than one box ends or
    begins on a line, the drawing does not say which of them continue each other: the cell takes the largest load that
    a pairing of them gives. So where the boxes of a film hold the same cells as the film, they never load one less
    than it does, nor more than they do one by one; only a film that reaches round a period into the cell where it
    begins can load that cell more in one piece. Every other film loads its cells once. A 2-D model has no height, so
    boxes above each other in it are films on top of each other.
    """
    shares = held.astype(float)
    drawn = [m for m, film in enumerate(films) if film.rectangular]
    if len(drawn) < 2:
        return shares
    around = tuple(length is not None and len(x) == 1 for x, length in zip(nodes, lengths))
    ends, lines, periods = zip(*(
        _whole_axis([tuple(map(float, films[m].drawn[a][:2])) for m in drawn], x, d, length)
        for a, x, d, length in zip(axes, nodes, widths, lengths)))

    @cache
    def extents(boxes, t):
        return _extents_on_lines([ends[t][n] for n in boxes], lines[t], periods[t])

    def covered(extent, t, k):
        """The stretches of cell ``k`` along tangent ``t`` that a box covers, in parts of the cell."""
        start, end = lines[t][k:k + 2]
        return tuple(((max(lo, start) - start)/(end - start), (min(hi, end) - start)/(end - start))
                     for lo, hi in extent if min(hi, end) > max(lo, start))

    reach = [[[covered(extents((n,), t)[0], t, k) for k in range(len(nodes[t]))] for t in (0, 1)]
             for n in range(len(drawn))]
    ends_inside = np.zeros(held.shape[1:], dtype=bool)
    for m, rows in zip(drawn, reach):
        x, y = (np.array([row != ((0., 1.),) for row in part]) for part in rows)
        ends_inside |= held[m] & (x[:, None] | y[None, :])
    known = {}
    for i, j in np.argwhere(ends_inside & (held[drawn].sum(axis=0) > 1)).tolist():
        there = tuple(n for n, (x, y) in enumerate(reach) if x[i] and y[j])
        boxes = [(n, *both, covered(both[0], 0, i), covered(both[1], 1, j))
                 for n, *both in zip(there, extents(there, 0), extents(there, 1))]
        boxes = [box for box in boxes if box[3] and box[4]]
        cell = tuple((bool(held[drawn[n], i, j]), x, y) for n, _, _, x, y in boxes)
        alike = tuple(tuple((a[1] == b[1], a[2] == b[2]) for b in boxes) for a in boxes)
        size = float(widths[0][i]), float(widths[1][j])
        if (cell, alike, size) not in known:
            known[cell, alike, size] = _shares_of_one_cell(cell, alike, size, around)
        shares[[drawn[box[0]] for box in boxes], i, j] = known[cell, alike, size]
    return shares


def _whole_axis(ends, nodes, widths, length):
    """The ends of the boxes, the cell faces and the period of one axis as whole numbers of one small length.

    Every coordinate is a fraction over a power of two, so this is exact, and so are the sums, differences and
    remainders that decide which ends meet. A period of one cell is read from the middle of the widest stretch in
    which no box ends, so that its face lies near none of them. Without a period what reaches past a wall ends there;
    the last face lies one width behind the high wall.
    """
    nodes = np.asarray(nodes, dtype=float)
    if length is None:
        ends = np.clip(ends, nodes[0], nodes[-1]).tolist()
    values = [*nodes.tolist(), float(nodes[-1] + widths[-1]) if length is None else float(length),
              *(v for pair in ends for v in pair)]
    ratios = [v.as_integer_ratio() for v in values]
    unit = 2*max(d for _, d in ratios)
    whole = [n*(unit//d) for n, d in ratios]
    count = len(nodes) + 1
    faces, flat = whole[:count], whole[count:]
    pairs = list(zip(flat[::2], flat[1::2]))
    if length is None:
        return pairs, faces, None
    period = faces.pop()
    if len(faces) == 1:
        at = sorted(v % period for v in flat)
        free = [after - v for v, after in zip(at, [*at[1:], at[0] + period])]
        faces = [at[free.index(max(free))] + max(free)//2]
    return pairs, [*faces, faces[0] + period], period


def _extents_on_lines(ends, faces, period):
    """What each box ``(lo, hi)`` covers between the cell faces of one axis, one period long at most.

    All in the whole numbers of ``_whole_axis``. Ends and faces at most 1e-12 of the axis apart are one position:
    that is what adding a period or moving a drawing changes in a coordinate. All that lie there get one number, the
    face or else the middle between them. An axis of one cell without a period is the one a 2-D model leaves out:
    every box covers it.
    """
    if period is None and len(faces) == 2:
        return [(tuple(faces),)]*len(ends)
    first, last = faces[0], faces[-1 if period else -2]
    points = [*faces, *(v if period is None else first + (v - first) % period for pair in ends for v in pair)]
    order = sorted(range(len(points)), key=points.__getitem__)
    number, begin = points[:], 0
    for k, n in enumerate(order, 1):
        if k == len(order) or (points[order[k]] - points[n])*10**12 > last - first:
            one = order[begin:k]
            for m in one:
                number[m] = next((points[f] for f in one if f < len(faces)), (points[one[0]] + points[n])//2)
            begin = k
    extents: list[tuple] = []
    for (lo, hi), begin, end in zip(ends, number[len(faces)::2], number[len(faces) + 1::2]):
        if (hi - lo)*10**12 <= last - first:
            extents.append(())
        elif period is None:
            extents.append(((begin, end),))
        elif (hi - lo - period)*10**12 >= -period:
            extents.append(((first, last),))
        else:
            begin, end = first if begin == last else begin, last if end == first else end
            extents.append(((begin, end),) if begin < end else ((first, end), (begin, last)))
    return extents


def _shares_of_one_cell(cell, alike, size, around, most=4096):
    """Shares of boxes ``(holds the cell, stretches in x, stretches in y)`` of one cell, in parts of its ``size``.

    ``alike[m][k][t]``: boxes ``m`` and ``k`` reach over the same stretch along ``t``. ``around[t]``: the cell is
    the whole period along ``t``, so its two sides are one line. Ends that meet have the same number. Along every
    part of a line as many boxes as possible that end there are paired with boxes that begin there, alike in all
    parts where the same boxes do. Of the pairings with the largest load those that join most like boxes count, by
    their mean. Where there are more than ``most`` pairings, every box loads the cell once.
    """
    areas = [[(x, y) for x in xs for y in ys] for _, xs, ys in cell]
    holders = [m for m, box in enumerate(cell) if box[0]]
    alone = np.array([float(box[0]) for box in cell])

    def stretches(t, boxes):
        """The stretches between every two neighbouring ends of the boxes."""
        ends = sorted({end for m in boxes for area in areas[m] for end in area[t]})
        return list(zip(ends, ends[1:]))

    def reaching(line, t, side, lo, hi):
        """The boxes with an area whose ``side`` along ``t`` is that line between ``lo`` and ``hi``."""
        return [m for m, boxes in enumerate(areas) if any(
            area[t][side] == line and area[1 - t][0] <= lo and hi <= area[1 - t][1] for area in boxes)]

    choices: list = []
    number = 1
    for t in (0, 1):
        for line in sorted({area[t][1] for boxes in areas for area in boxes}):
            again = 0. if around[t] and line == 1. else line
            places: dict = {}
            for lo, hi in stretches(1 - t, range(len(cell))):
                end, begin = reaching(line, t, 1, lo, hi), reaching(again, t, 0, lo, hi)
                through = set(end) & set(begin)
                place = tuple(tuple(m for m in side if m not in through) for side in (end, begin))
                places[place] = places.get(place, 0) + (hi - lo)*size[1 - t]
            for (end, begin), length in places.items():
                if not end or not begin:
                    continue
                few, many = sorted((end, begin), key=len)
                number *= math.perm(len(many), len(few))
                if number > most:
                    return alone
                choices.append([[((few[k], b, t) if few is end else (b, few[k], t), length)
                                 for k, b in enumerate(partners)] for partners in permutations(many, len(few))])
    if not choices:
        return alone

    @cache
    def loads(group):
        """How often a group loads the cell: once for each connected area of each depth, at most once for a holder."""
        lines = [stretches(t, group) for t in (0, 1)]
        covers = np.array([[[any(x[0] <= at[0] < x[1] and y[0] <= up[0] < y[1] for x, y in areas[m])
                             for up in lines[1]] for at in lines[0]] for m in group], dtype=int)
        depth = covers.sum(axis=0)
        closed = [len(x) if on and (x[0][0], x[-1][1]) == (0., 1.) else 0 for on, x in zip(around, lines)]
        return min(sum(_connected_areas(depth >= level, closed) for level in range(1, int(depth.max()) + 1)),
                   sum(cell[m][0] for m in group))

    best, found = (-1, -1), dict[tuple, tuple]()
    for pairing in product(*choices):
        joints: dict = {}
        for pair, length in (joint for place in pairing for joint in place):
            joints[pair] = joints.get(pair, 0) + length
        groups = _groups(len(cell), sorted(joints))
        rank = sum(map(loads, groups)), sum(alike[a][b][1 - t] for place in pairing for (a, b, t), _ in place)
        if rank > best:
            best, found = rank, {}
        if rank == best:
            key = tuple(sorted(joints.items()))
            found[key] = groups, found.get(key, (groups, 0))[1] + 1
    if best[0] >= len(holders):
        return alone
    shares = np.zeros(len(cell))
    for key, (groups, times) in found.items():
        area = _areas_of_holders(cell, areas, key, alike)
        for group in groups:
            rest, layers = sorted((m for m in group if cell[m][0]), key=area.__getitem__), loads(group)
            while layers and area[rest[-1]] * layers >= sum(area[m] for m in rest):
                shares[rest.pop()] += times
                layers -= 1
            shares[rest] += [times * area[m] * layers / sum(area[k] for k in rest) for m in rest]
    return shares / sum(times for _, times in found.values())


def _groups(count, pairs):
    """The groups in which pairs join ``count`` boxes."""
    groups = [{m} for m in range(count)]
    for a, b, _ in pairs:
        one, other = (next(group for group in groups if m in group) for m in (a, b))
        if one is not other:
            groups.remove(other)
            one |= other
    return [tuple(sorted(group)) for group in groups]


def _areas_of_holders(cell, areas, joints, alike):
    """The area of each holder of the cell with the areas of the boxes that continue it.

    A box that does not hold the cell gives its area to the boxes it joins, in proportion to the length of each joint,
    and these pass it on until it reaches holders. It goes along joints of like boxes where these lead to a holder.
    One box after the other is taken out and its joints handed to its neighbours. That only adds and divides positive
    numbers, so no area is lost where joints of very different length meet.
    """
    held = np.array([bool(box[0]) for box in cell])
    part = np.diag(held.astype(float))
    for only_like in (True, False) if not held.all() else ():
        joined = np.zeros((len(cell), len(cell)))
        for (a, b, t), length in joints:
            if alike[a][b][1 - t] or not only_like:
                joined[[a, b], [b, a]] += length
        reached = held.copy()
        for _ in cell:
            reached |= joined[reached].any(axis=0)
        left = np.flatnonzero(reached & ~held)
        for n, box in enumerate(left):
            after = left[n + 1:]
            joined[box] /= joined[box].sum()
            joined[after] += joined[after, box][:, None] * joined[box]
            joined[after, box] = joined[after, after] = 0.
        for box in left[::-1]:
            part[box] = joined[box] @ part
        held = reached
    return np.array([sum((x[1] - x[0]) * (y[1] - y[0]) for x, y in boxes) for boxes in areas]) @ part


def _connected_areas(covered, closed):
    """The number of areas of a small mask that touch along an edge. ``closed`` holds the length of an axis that
    closes on itself, else 0."""
    left = set(map(tuple, np.argwhere(covered).tolist()))
    count = 0
    while left:
        area = [left.pop()]
        for i, j in area:
            beside = {tuple(k % n if n else k for k, n in zip(at, closed))
                      for at in ((i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1))} & left
            left -= beside
            area += beside
        count += 1
    return count


def refuse_traced_film_pairs(films, grid):
    """Refuse nearby pairs by name, retaining the check under mesh tracing."""
    from rfx._traced_check import traced_check
    from rfx.model.thin_conductors import DCFilmAdmissionError
    from rfx.geometry.rasterize_grid import _local_cell
    coords = _grid_coords(grid)
    for i, a in enumerate(films):
        for b in films[i + 1:]:
            if a.normal != b.normal:
                continue
            if not is_tracer(a.plane) and not is_tracer(b.plane) and a.plane != b.plane:
                continue
            tangents = tuple(t for t in range(3) if t != a.normal)
            bounds = tuple((*a.drawn[t][:2], *b.drawn[t][:2]) for t in tangents)
            periods = tuple(float(grid.domain[t]) if 'xyz'[t] in getattr(grid, 'periodic_axes', '')
                            else None for t in tangents)

            def check(planes, intervals, nodes, widths, *, orders=(a.order, b.order), periods=periods):
                if int(planes[0]) != int(planes[1]):
                    return
                for (alo, ahi, blo, bhi), x, d, length in zip(intervals, nodes, widths, periods):
                    near = False
                    for shift in ((0., length, -length) if length is not None else (0.,)):
                        gap = max(blo + shift - ahi, alo - bhi - shift)
                        local = max(_local_cell(np.asarray(x), np.asarray(d), edge)
                                    for edge in (alo, ahi, blo + shift, bhi + shift))
                        near |= gap <= local
                    if not near:
                        return
                raise DCFilmAdmissionError(
                    f'thin_conductor[{orders[0]}] and thin_conductor[{orders[1]}]: '
                    'DC films on one plane within one local cell require concrete '
                    'coordinates for drawn-gap separation. Use a concrete mesh and bounds.',
                    code='dc_film_traced_pair')

            traced_check('DC film drawn gap', 'nearby films', check,
                         (a.plane, b.plane), bounds, tuple(coords[t] for t in tangents),
                         tuple(grid.cells(t) for t in tangents), ordered=True)
