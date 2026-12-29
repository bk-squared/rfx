"""Averaged dielectrics that the size reports give no size, or no volume, and the reason.

The fill of a body is formed from the bodies of its medium alone. A later body of another medium takes the
place of what it covers, so the fill is then more than the run holds of the first one. A Box keeps its size where
part of its section stays a cell clear of later bodies on every axis, as in a board with holes. Metal is not taken off.
"""
from __future__ import annotations

import numpy as np

from rfx.geometry.csg import Box, declared_bounds
from rfx.model.realization_fill import EXACT_BOX_REACH, _images, _within, solved_ends

AVERAGED = "smoothed fill; union owner partition"
NEAR_CURVED = "not judged: a Box and a curved body lie close together under the full tensor"
REPLACED = "not judged: later bodies of another material can replace a part of it, their bounds overlap: "
REPLACED_BESIDE = ("not judged: this body is solved together with others of equal eps_r, and the bounds of a later "
                   "body of another material overlap those of one of them")
SHARED = "not judged: a shape object of this model is drawn more than once, give each body an object of its own"
NO_REFERENCE = "not judged: no reference"
_CONTACT = 1e-6


def _bounds(shape):
    """The Box around a body, or None where its extent is unknown."""
    from rfx.core.jax_utils import is_tracer
    known = declared_bounds(shape)
    if known is None or any(is_tracer(v) for v in (*known[0], *known[1])):
        return None
    (a, b, c), (d, e, f) = known
    return Box((float(a), float(b), float(c)), (float(d), float(e), float(f)))


def _covered(spans, others):
    """Whether the ``others`` leave nothing free of a rectangle, all given as one (low, high) for each axis."""
    lines = [np.unique([low, high, *(end for other in others for end in np.clip(other[a], low, high))])
             for a, (low, high) in enumerate(spans)]
    free = np.ones(tuple(len(line) - 1 for line in lines), dtype=bool)
    for other in others:
        free[np.ix_(*((line[:-1] >= low) & (line[1:] <= high) for line, (low, high) in zip(lines, other)))] = False
    return not free.any()


def _overlap(first, second, slack):
    return all(min(b, d) - max(a, c) > slack for (a, b), (c, d) in zip(first, second))


def replaced(grid, media, plane=()):
    """For each body that later bodies of another medium overlap: their numbers, and whether its size is lost.

    ``media`` holds (number, shape, key of the medium) in the order of drawing.
    """
    from rfx._internal._periodic import _largest_cell
    cell = float(_largest_cell(grid))
    slack = _CONTACT * cell
    whole = [(0., 1.) if a in plane else solved_ends(grid, a) for a in range(3)]
    boxes = [_bounds(shape) for _, shape, _ in media]
    images = [[((-np.inf, np.inf),) * 3] if box is None else _images(grid, box, plane) for box in boxes]
    found = {}
    for n, (number, shape, key) in enumerate(media):
        later = [m for m in range(n + 1, len(media)) if media[m][2] != key]
        by: set[int] = set()
        lost = type(shape) is not Box
        for image in images[n]:
            mine = [(max(span[0], wall[0]), min(span[1], wall[1])) for span, wall in zip(image, whole)]
            over = [(m, other) for m in later for other in images[m] if _overlap(mine, other, slack)]
            by.update(media[m][0] for m, _ in over)
            for a in range(3) if over and not lost else ():
                b, c = (k for k in range(3) if k != a)
                lost = _covered((mine[b], mine[c]), [
                    tuple((other[k][0] - cell, other[k][1] + cell) for k in (b, c)) for _, other in over])
                if lost:
                    break
        if by:
            found[number] = tuple(sorted(by)), lost
    return found


def close_to_curved(grid, media):
    """The bodies under the full tensor that lie where a Box and a curved body share their nodes."""
    square = np.array([type(shape) is Box for _, shape, _ in media], dtype=bool)
    shapes = [shape for _, shape, _ in media]
    mixed = _within(grid, shapes, shapes, EXACT_BOX_REACH) & (square[:, None] != square)
    return {number for (number, _, _), near in zip(media, mixed.any(axis=1)) if near}
