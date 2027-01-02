"""Area of the stairs a mesh makes of a metal face, over the area of the face as drawn."""
from __future__ import annotations

import itertools

import numpy as np

from rfx.geometry.coverage import lines_to_the_wall
from rfx.geometry.cross_section import cross_section_2d
from rfx.geometry.csg import Box, Cylinder, OrientedBox, PolylineWire, Sphere, _grid_coords
from rfx.geometry.mesh_import import MeshShape
from rfx.geometry.rasterize_grid import (
    centres_from_nonuniform_grid, centres_from_uniform_grid, volume_domain_faces)
from rfx.model.mesh_stairs import MeshLines

DRAWN_NORMALS = (Box, Cylinder, OrientedBox, PolylineWire, Sphere, MeshShape)
SAME, INSIDE, GRAZED, LEVEL, BAND, BESIDE = 1e-9, 1e-5, 1e-4, 1e-5, 5e-3, 1e-3
"""Lengths in cells: a face at one depth with another; how deep a metal centre on a surface is moved; how deep a line
passes a body that it only grazes; how far apart along a line two faces are met together, and how far apart across it
the lines beside it lie; more than the band in which the rasteriser rounds a centre to one side of a face; and how far
from the first face on a line one that is met on a line beside it counts."""
AROUND = [(np.cos(turn), np.sin(turn)) for turn in np.radians(3.2 + np.arange(7) * 360 / 7)]
"""Where the lines beside a line lie: away from edges along the cells and their diagonals, and no two of them opposite
each other, so that a straight edge through the line passes through one of them at most."""


def states_normals(shape):
    """Whether the drawn normals of the shape are known: the shapes above themselves, a mesh only where it is closed."""
    return type(shape) in DRAWN_NORMALS and (type(shape) is not MeshShape or shape._is_watertight)


def along_the_mesh(shape):
    """Whether the shape is closed and every face of it is a face of the mesh's cells."""
    if type(shape) is Box:
        return True
    if type(shape) is MeshShape:
        triangles = np.asarray(shape._mesh.triangles)
        return shape._is_watertight and np.all(np.any(np.ptp(triangles, axis=1) == 0., axis=1))
    if type(shape) is not OrientedBox:
        return False
    rotation = np.abs(np.asarray(shape.rotation))
    return np.allclose(rotation, np.rint(rotation), rtol=0., atol=OrientedBox.orthogonality_tolerance)


def _slabs(at, along, half):
    """Where a line enters and leaves the slabs ``|at + t along| < half``, one column for each."""
    with np.errstate(divide="ignore", invalid="ignore"):
        ends = np.stack([(-half - at) / along, (half - at) / along])
    still = along == 0.
    inside = np.abs(at) <= half
    return (np.where(still, np.where(inside, -np.inf, np.inf), ends.min(axis=0)),
            np.where(still, np.where(inside, np.inf, -np.inf), ends.max(axis=0)))


def _ball(at, along, radius):
    """Where a line enters and leaves a ball around the origin, or a round rod for offsets across its axis."""
    square, half = (along**2).sum(axis=1), (at * along).sum(axis=1)
    beyond = (at**2).sum(axis=1) - radius**2
    root = half**2 - square * beyond
    with np.errstate(divide="ignore", invalid="ignore"):
        leave = (np.sqrt(np.maximum(root, 0.)) - half) / square
        enter = (-np.sqrt(np.maximum(root, 0.)) - half) / square
    still, misses = square == 0., root < 0.
    return (np.where(still, np.where(beyond <= 0., -np.inf, np.inf), np.where(misses, np.inf, enter)),
            np.where(still, np.where(beyond <= 0., np.inf, -np.inf), np.where(misses, -np.inf, leave)))


def _convex_parts(shape):
    """The shape as convex bodies: their bounds, for points and steps where each line enters behind each of their
    faces and where it leaves the body, their faces taken back by ``less``, and for points how far they lie beyond each
    face, below zero behind it, with the outward normals of the faces."""
    def away(at, radius):
        length = np.sqrt((at**2).sum(axis=1))
        return length - radius, at / np.where(length > 0., length, 1.)[:, None]

    def rod(start, end, radius, open_ended=False):
        axis, middle = end - start, (start + end) / 2
        length = np.sqrt(axis @ axis)
        axis = axis / length

        def enter(points, steps, less):
            at = points - middle
            up, rise = at @ axis, steps @ axis
            in_end, out_end = _slabs(up, rise, length / 2 - less)
            in_side, out_side = _ball(at - up[:, None] * axis, steps - rise[:, None] * axis, radius - less)
            if open_ended:
                in_side, in_end = np.where(in_side < in_end, np.inf, in_side), np.full(len(points), -np.inf)
            return np.stack([in_side, in_end], axis=1), np.minimum(out_end, out_side)

        def faces(points):
            at = points - middle
            up = at @ axis
            beyond, out = away(at - up[:, None] * axis, radius)
            return (np.stack([beyond, np.abs(up) - length / 2], axis=1),
                    np.stack([out, np.where(up < 0., -1., 1.)[:, None] * axis], axis=1))
        spread = radius * np.sqrt(np.maximum(1. - axis**2, 0.))
        return np.minimum(start, end) - spread, np.maximum(start, end) + spread, enter, faces

    def ball(centre, radius):
        def enter(points, steps, less):
            first, last = _ball(points - centre, steps, radius - less)
            return first[:, None], last

        def faces(points):
            beyond, out = away(points - centre, radius)
            return beyond[:, None], out[:, None]
        return centre - radius, centre + radius, enter, faces

    if type(shape) in (Box, OrientedBox):
        lo, hi = (np.asarray(c, dtype=np.float64) for c in shape.bounding_box())
        centre, half, turn = (lo + hi) / 2, (hi - lo) / 2, np.eye(3)
        if type(shape) is OrientedBox:
            centre, turn = (np.asarray(v, dtype=np.float64) for v in (shape.center, shape.rotation))
            half = np.asarray(shape.size, dtype=np.float64) / 2

        def enter(points, steps, less):
            first, last = _slabs((points - centre) @ turn, steps @ turn, half - np.reshape(less, (-1, 1)))
            return first, last.min(axis=1)

        def faces(points):
            at = (points - centre) @ turn
            return np.abs(at) - half, np.where(at < 0., -1., 1.)[..., None] * turn.T
        return [(lo, hi, enter, faces)]
    if type(shape) is PolylineWire:
        ends, radius = np.asarray(shape.points, dtype=np.float64), float(shape.radius)
        return ([ball(end, radius) for end in ends]
                + [rod(a, b, radius, open_ended=True) for a, b in zip(ends[:-1], ends[1:])
                   if ((b - a)**2).sum() > 1e-30])
    centre, radius = np.asarray(shape.center, dtype=np.float64), float(shape.radius)
    if type(shape) is Sphere:
        return [ball(centre, radius)]
    half = np.eye(3)["xyz".index(shape.axis)] * float(shape.height) / 2
    return [rod(centre - half, centre + half, radius)]


def _one_period(shape, grid):
    """A Box that covers a whole period, as one with few images; any other shape unchanged."""
    if type(shape) is not Box:
        return shape
    lo, hi = list(shape.corner_lo), list(shape.corner_hi)
    for a, axis in enumerate("xyz"):
        period = float(grid.domain[a]) if axis in getattr(grid, "periodic_axes", "") else 0.
        if period and float(hi[a]) - float(lo[a]) >= period:
            lo[a], hi[a] = -period, 2 * period
    return Box((lo[0], lo[1], lo[2]), (hi[0], hi[1], hi[2]))


def _images(lo, hi, grid):
    """The shifts that bring the points of the domain to every periodic image of a body that reaches it."""
    periods = [float(length) if axis in getattr(grid, "periodic_axes", "") else 0.
               for axis, length in zip("xyz", grid.domain)]
    for shift in itertools.product(*(
            np.arange(np.floor(lo[a] / period) - 1, np.ceil(hi[a] / period) + 1) if period else (0.,)
            for a, period in enumerate(periods))):
        yield np.array([k * period for k, period in zip(shift, periods)])


def _around(bodies, grid, points, steps, margin):
    """Each image of a body that comes near some of the lines: its shift, its two readers and those lines."""
    ahead = np.maximum(points, points + steps) + margin[:, None]
    behind = np.minimum(points, points + steps) - margin[:, None]
    for low, high, enter, faces in bodies:
        for shift in _images(low, high, grid):
            near = np.nonzero(np.all((ahead + shift > low) & (behind + shift < high), axis=1))[0]
            if near.size:
                yield shift, enter, faces, near


def _depth(bodies, grid, points, margin, cell):
    """The distance to the metal's surface, below zero inside, and the way to lie ``INSIDE`` below each face there."""
    flat = np.array([1., 1., 0.]) if getattr(grid, "is_2d", False) else np.ones(3)
    least, weight, way, read = np.full(len(points), np.inf), np.zeros(len(points)), np.zeros((len(points), 3)), []
    for shift, _, faces, near in _around(bodies, grid, points, 0., margin):
        beyond, normals = faces(points[near] + shift)
        deepest = beyond.max(axis=1)
        distance = np.where(deepest > 0., np.sqrt((np.maximum(beyond, 0.)**2).sum(axis=1)), deepest)
        least[near] = np.minimum(least[near], distance)
        read.append((near, distance, beyond, normals * flat))
    for near, distance, beyond, normals in read:
        square = (normals**2).sum(axis=2)
        inward = -np.maximum(beyond + INSIDE * cell[near, None], 0.) * (square > SAME) / np.maximum(square, SAME)
        counts = np.maximum(1. - (distance - least[near]) / (LEVEL * cell[near]), 0.)
        weight[near] += counts
        way[near] += counts[:, None] * (inward[..., None] * normals).sum(axis=1)
    return least, way / np.maximum(weight, 1.)[:, None]


def _pushed_in(bodies, grid, points, cell, wide):
    """How far the metal centres that rounding left on or just outside a surface are moved to lie inside it."""
    moved = np.zeros_like(points)
    for _ in range(8):
        depth, way = _depth(bodies, grid, points + moved, BAND * wide, cell)
        beside = (depth > (SAME - INSIDE) * cell) & (depth < BAND * wide)
        if not beside.any():
            break
        moved = moved + np.where(beside[:, None], way, 0.)
    return moved


def drawn_normals(shapes, axis, grid, facets, metal):
    """|n_x|, |n_y| and |n_z| of the drawn surface behind each marked facet of the stairs normal to ``axis``.

    ``shapes`` draw all metal of the model. ``facets`` marks the faces between a metal cell and one outside, ``metal``
    the metal cells; the facet of index i lies between the cells i - 1 and i. A cell is metal where its centre is, so
    the line from the centre outside to the metal one meets the drawn metal, and the normal of the face that it meets
    first is that of the facet. From outside only the surface of all metal together can be met: how the metal is put
    together from its shapes, their order and faces buried in it change nothing. Of faces met together the one that
    faces the line most is taken. A body that the line only grazes before it ends in another one does not count, nor
    one that it only touches, unless it meets no other. A metal centre that lies on a surface up to rounding is moved
    into the metal first, with its line. Where faces of several bodies are met together, a line meets the edge of a
    triangle, or the rounding of a file puts its start into metal, only the faces that the lines beside it meet first
    count: the others are buried. A line beside it that meets several faces together too counts only where all of them
    do, and one that starts in metal never does. Where none of them meets the face near its own place, as with a line
    in the surface of buried metal, they decide alone.

    None where all faces lie along the mesh. A facet has the normal of the mesh where no surface is found.
    """
    shapes = [shape for shape in shapes if states_normals(shape)]
    meshes = [shape for shape in shapes if type(shape) is MeshShape]
    shapes = [cross_section_2d(shape, grid) for shape in shapes if type(shape) is not MeshShape]
    if all(map(along_the_mesh, shapes)) and all(map(along_the_mesh, meshes)):
        return None
    bodies = [body for shape in shapes for body in _convex_parts(_one_period(shape, grid))]
    sizes = [np.asarray(grid.cells(a), dtype=np.float64) for a in "xyz"]
    centres = [np.asarray(line, dtype=np.float64) for line in (
        centres_from_nonuniform_grid(grid) if hasattr(grid, "dx_arr") else centres_from_uniform_grid(grid))[:3]]
    faces = volume_domain_faces(grid)
    if faces is not None:
        centres = [np.asarray(line, dtype=np.float64) for line in lines_to_the_wall(centres, sizes, faces)]
    flat = np.array([1., 1., 0.]) if getattr(grid, "is_2d", False) else np.ones(3)
    if meshes and not flat[2]:
        centres[2] = np.asarray(_grid_coords(grid)[2], dtype=np.float64)
    line, size = centres[axis], sizes[axis]
    seam = "xyz"[axis] in getattr(grid, "periodic_axes", "")
    before = np.append(line[-1] - size.sum() if seam else line[0] - size[0], line[:-1])
    index = np.nonzero(facets)
    held = np.stack([line[i] for line, i in zip(centres, index)], axis=1)
    widths = np.stack([size[i] for size, i in zip(sizes, index)], axis=1)
    cell, wide = widths.min(axis=1), widths.max(axis=1)
    ahead = np.asarray(metal)[index]
    held[:, axis] = np.where(ahead, line[index[axis]], before[index[axis]])
    steps = np.zeros_like(held)
    steps[:, axis] = np.where(ahead, 1., -1.) * (line - before)[index[axis]]
    limits = dict(level=LEVEL, same=SAME)
    solids, holds = None, np.zeros(len(held), dtype=bool)
    if meshes and len(held) and flat[axis]:
        images = [(mesh, shift) for mesh in meshes for shift in _images(*mesh.bounding_box(), grid)]
        cells = [np.where(ahead, i, i - 1) if a == axis else i for a, i in enumerate(index)]
        solids = MeshLines(images, axis, centres, sizes, flat, cells, held, steps, cell)
        holds = solids.homes(near=0., **limits)
    across = [a for a in range(3) if a != axis and flat[a]]

    def read(rows, aside, beyond, apart, near):
        """The first face on the lines of these facets, moved aside by parts of their cells."""
        away = aside * widths[rows]
        slack = 2 * np.abs(aside).max() * wide[rows] / cell[rows]
        passes, starts, along = ([], [], False) if solids is None else solids.entries(
            rows, away, grazed=GRAZED, beyond=beyond, band=BAND, slack=slack, near=near, **limits)
        first, part, several, covered = _first_faces(
            bodies, (holds[rows], passes, starts, beyond, slack), grid, axis, held[rows] + away, steps[rows],
            cell[rows], wide[rows], flat, apart)
        return first, part, several | along, covered

    first, parts, several, covered = read(np.arange(len(held)), np.zeros(3), LEVEL, LEVEL, 4 * LEVEL)
    rows = np.nonzero(several if solids is None else several | covered | np.isinf(first))[0]
    if not len(rows):
        return parts
    beside, reach = [], 1. + BESIDE * cell[rows] / np.abs(steps[rows, axis])
    for way in AROUND if len(across) == 2 else ((1.,), (-1.,)):
        aside = np.zeros(3)
        aside[across] = LEVEL * np.array(way)
        begin, part, unclear, covered = read(rows, aside, BESIDE, SAME, SAME)
        with np.errstate(invalid="ignore"):
            off = np.abs(begin - first[rows]) * np.abs(steps[rows, axis])
            close = ~covered & ((off <= BESIDE * cell[rows]) | (off * part[:, axis] <= 2 * LEVEL * wide[rows]))
        beside.append((part, np.stack([close & ~unclear, close, ~covered & (begin <= reach) & ~unclear])))
    kind = np.argmax(np.any([counts for _, counts in beside], axis=0), axis=0)
    facing, spread = np.full(len(rows), -1.), np.full(len(rows), np.inf)
    for part, counts in beside:
        level, area = np.abs(part[:, axis] - facing) <= LEVEL, part.sum(axis=1)
        better = counts[kind, np.arange(len(rows))] & np.where(level, area < spread, part[:, axis] > facing)
        facing[better], spread[better], parts[rows[better]] = part[better, axis], area[better], part[better]
    return parts


def _on_the_line(enter, faces, points, steps, cell, flat, axis, beyond, slack):
    """Where the lines enter the faces of a convex body, and which of them count in the first and in the second pass.

    The lines are those of an imported solid that holds the metal centre: they are not moved, and what counts is the
    rule of ``MeshLines.entries``. A line that lies in the surface of the body counts in the second pass; the last
    result marks it.
    """
    into, leave = enter(points, steps, -SAME * cell)
    begin, length = into.max(axis=1), np.abs(steps[:, axis]) / cell

    def facing(at, face=None):
        away, normals = faces(points + np.where(np.isfinite(at), at, 0.)[:, None] * steps)
        normals = np.take_along_axis(np.abs(normals * flat), (
            away.argmax(axis=1) if face is None else face)[:, None, None], axis=1)[:, 0]
        size = np.sqrt((normals**2).sum(axis=1))
        return normals[:, axis] / np.where(size > 0., size, 1.)

    front, back = facing(begin, into.argmax(axis=1)), facing(leave)
    with np.errstate(invalid="ignore"):
        meets = (begin <= leave) & (leave > 0.) & (
            (begin <= 1. + beyond / length) | ((begin - 1.) * length * front <= slack)) & (
            (begin >= -BAND / length) | (-begin * length * front <= slack))
        through = (leave >= 1.) | ((leave - begin) * length * np.minimum(front, back) >= 2 * GRAZED)
        behind, end = enter(points, steps, 100 * SAME * cell)
        within = behind.max(axis=1) <= end
    return into, meets & through & within, meets, meets & ~within


def _first_faces(bodies, entries, grid, axis, held, steps, cell, wide, flat, apart):
    """Where each line meets metal first, the normal there and whether faces of several bodies are met together.

    ``apart``: how far apart, in cells, two faces are met together; farther where the plane of the second one passes
    through the point where the first is met, since rounding moves such a face far along the line. A metal centre that a
    mesh holds stays in place. On a line that meets a mesh too, faces a rounding before the centre outside keep their
    order. ``covered`` tells the lines that start in metal and meet nothing else before they leave it.
    """
    holds, passes, starts, beyond, slack = entries
    moved = np.where(np.reshape(holds, (-1, 1)), 0., _pushed_in(bodies, grid, held, cell, wide))
    start = held + moved - steps
    inside = _depth(bodies, grid, start, BAND * wide, cell)[0] <= 0.
    start = np.where(inside[:, None], held - steps, start)
    steps = held + moved - start

    met, clip = [], np.where(holds, -np.inf, 0.)
    for near, *_ in passes:
        clip[near] = -np.inf
    first, together = np.full(len(held), np.inf), apart * cell / np.abs(steps).max(axis=1)
    several, length, last = np.zeros(len(held), dtype=bool), np.abs(steps[:, axis]) / cell, np.full(len(held), -np.inf)
    for near, leave in starts:
        last[near] = np.maximum(last[near], leave)
    for shift, enter, faces, near in _around(bodies, grid, start, steps, BAND * wide):
        into, leave = enter(start[near] + shift, steps[near], 0.)
        at = into.max(axis=1)
        early = np.nonzero((at <= leave) & (leave > 0.) & (at < -BAND / length[near]))[0]
        near, into, at, leave = near[early], into[early], at[early], leave[early]
        out = faces(start[near] + shift + np.maximum(at, -1e9)[:, None] * steps[near])[1]
        out = np.abs(np.take_along_axis(out, into.argmax(axis=1)[:, None, None], axis=1)[:, 0, axis])
        early = -at * length[near] * out > slack[near]
        np.maximum.at(last, near[early], leave[early])
    for turn, (less, depths) in enumerate(((0., ((INSIDE / 2, 1.), (GRAZED, 0.))), (-INSIDE, ((-INSIDE, 1.),)))):
        rest = np.nonzero(np.isinf(first))[0]
        if passes:
            near, begin, normals, others = passes[turn]
            use = np.isinf(first[near])
            near, begin, normals, others = near[use], begin[use], normals[use], others[use]
            first[near] = begin
            met.append((near, begin, np.ones((len(near), 1), dtype=bool), normals[:, None], others))
        for shift, enter, faces, near in _around(bodies, grid, start[rest], steps[rest], BAND * wide[rest]):
            near = rest[near]
            into = enter(start[near] + shift, steps[near], less * cell[near])[0]
            hit = np.zeros(len(near), dtype=bool)
            for depth, least in depths:
                deep, end = enter(start[near] + shift, steps[near], depth * cell[near])
                hit |= (deep.max(axis=1) <= np.minimum(end, 1.)) & (end >= least)
            own = np.nonzero(holds[near])[0]
            if len(own):
                into[own], *counts, along = _on_the_line(enter, faces, start[near[own]] + shift, steps[near[own]],
                                                         cell[near[own]], flat, axis, beyond, slack[near[own]])
                hit[own] = counts[turn]
                several[near[own]] |= along
            if not hit.any():
                continue
            near, into, at = near[hit], into[hit], into[hit].max(axis=1)
            begin = np.maximum(at, clip[near])
            first[near] = np.minimum(first[near], begin)
            met.append((near, begin, into >= (at - together[near])[:, None],
                        np.abs(faces(start[near] + shift + at[:, None] * steps[near])[1] * flat), False))
    facing, spread = np.full(len(held), -1.), np.full(len(held), np.inf)
    parts = np.tile(np.eye(3)[axis], (len(held), 1))
    for near, begin, shown, outward, others in met:
        length = np.sqrt((outward**2).sum(axis=2))
        shown = shown & (length > SAME)
        outward = outward / np.where(shown, length, 1.)[..., None]
        behind = (begin - first[near]) * np.abs(steps[near]).max(axis=1)
        later = begin > first[near] + together[near]
        through = behind[:, None] * outward[..., axis] <= 10 * SAME * cell[near, None]
        several[near] |= later & np.any(shown & through, axis=1)
        shown = shown & ~later[:, None]
        before = facing[near] >= 0.
        several[near] |= shown.any(axis=1) & others
        for face in range(shown.shape[1]):
            part, area = outward[:, face], outward[:, face].sum(axis=1)
            several[near] |= before & shown[:, face] & np.any(np.abs(part - parts[near]) > LEVEL, axis=1)
            level = np.abs(part[:, axis] - facing[near]) <= LEVEL
            better = shown[:, face] & np.where(level, area < spread[near], part[:, axis] > facing[near])
            which = near[better]
            facing[which], spread[which], parts[which] = part[better, axis], area[better], part[better]
    return first, parts, several, last >= first


def stair_area(shapes, axis, grid, facets, metal):
    """|n_x| + |n_y| + |n_z| of the drawn surface behind each facet of the stairs normal to ``axis``, and 1 elsewhere.

    The magnetic pressure on the metal balances: over the facets normal to one axis, the integral of H squared is that
    over the drawn face times the normal's part along the axis, however the field crowds at the corners. All facets
    together so lose the sum of the three parts times what the drawn face loses. The grid keeps this balance where the
    cells across a stair are equal; on unequal cells the loss also depends on the direction of the current.

    None where all faces lie along the mesh.
    """
    read = drawn_normals(shapes, axis, grid, facets, metal)
    if read is None:
        return None
    area = np.ones(facets.shape)
    area[np.nonzero(facets)] = np.maximum(read.sum(axis=1), 1.)
    return area
