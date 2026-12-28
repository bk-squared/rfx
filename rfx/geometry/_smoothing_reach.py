"""Which pieces of one medium can meet at all, from the numbers that no trace moves.

A traced drawing decides its joints while it runs, so every end that a joint could move becomes a traced number, and all
that is read from it is compiled. Most pieces lie apart whatever the traced numbers are. Their ends stay as drawn here.
"""
from __future__ import annotations

import numpy as np

from rfx._internal._periodic import drawn_tol
from rfx.core.jax_utils import is_tracer
from rfx.geometry.csg import Cylinder, declared_bounds


def _plain(value):
    return np.nan if is_tracer(value) else float(value)


def _error(shape, exact, rounding):
    """More than the rounding of any end of the piece, where a traced number counts as large as the plain ones.

    ``exact`` is the piece in double precision. The rounding that a moved piece keeps from its drawing can be traced:
    then it may be that of the coarsest numbers, those of 16 bits.
    """
    from rfx.geometry.smoothing import _shape_parameters
    size = np.nanmax(np.abs([_plain(v) for v in _shape_parameters(exact)] + [0.]))
    kinds = [np.dtype(getattr(v, "dtype", float)) for v in _shape_parameters(shape)]
    share = max(4 * float(_epsilon(kind)) for kind in kinds)
    given = [_plain(v) for side in rounding for v in side]
    if np.isnan(given).any() and getattr(shape, "_end_rounding", None) is not None:
        share = max(share, 2.**-7)
    return 2 * np.nanmax(given + [0.]) + share * size


def _epsilon(kind):
    import jax.numpy as jnp
    return jnp.finfo(kind).eps if jnp.issubdtype(kind, jnp.floating) else 0.


def _between(shape):
    """The least and the greatest value of the two ends of a piece on each axis; a traced end lies on its side of a
    plain one opposite."""
    lo, hi = (np.array([_plain(v) for v in side]) for side in declared_bounds(shape))
    low, high = np.isnan(lo), np.isnan(hi)
    least = np.where(low, -np.inf, lo), np.where(high, np.where(low, -np.inf, lo), hi)
    most = np.where(low, np.where(high, np.inf, hi), lo), np.where(high, np.inf, hi)
    return np.stack(least), np.stack(most)


def can_join(grid, shapes, exact, rounding, real):
    """For each piece and axis whether a joint or a period may move its ends, and whether another piece may hold it.

    ``exact`` are the pieces in double precision, ``rounding`` that of their ends, and ``real`` marks those that are no
    mirror images: only these are carried on, also through an image. An end that was carried on has the rounding of the
    piece that gives it, so the largest one of the medium holds for all. A yes is always safe, for the traced rule then
    decides.
    """
    least, most = (np.stack(v) for v in zip(*map(_between, exact)))
    slack = 2 * max(_error(*piece) for piece in zip(shapes, exact, rounding))
    kind = np.array(["xyz".index(s.axis) if type(s) is Cylinder else -1 for s in shapes])
    through = np.asarray(real)[None, :] & ~np.eye(len(shapes), dtype=bool)
    moves = np.zeros((len(shapes), 3), dtype=bool)
    period = [float(grid.domain[a]) if "xyz"[a] in getattr(grid, "periodic_axes", "") else 0. for a in range(3)]
    for a, length in enumerate(period):
        if length:
            low, high = least[:, 0, a], most[:, 1, a]
            stays = (high - low < length - 2 * drawn_tol(length)) & (low + high >= 0) & (low + high < 2 * length)
            moves[:, a] = (~stays | (least != most)[:, :, a].any(axis=1)) & ((kind < 0) | (kind == a))

    def within(a):
        """[outer, inner]: whether the outer piece may hold the inner one on this axis."""
        return bool(period[a]) | ((least[:, None, 0, a] <= most[None, :, 0, a] + slack)
                                  & (least[None, :, 1, a] <= most[:, None, 1, a] + slack))

    while True:
        before = least.copy(), most.copy(), moves.copy()
        for a in range(3):
            flat = (kind < 0) | (kind == a)
            b, c = (d for d in range(3) if d != a)
            meets = through & flat[:, None] & flat[None, :] & within(b) & within(c)
            if period[a]:
                moves[:, a] |= meets.any(axis=0)
                continue
            starts, ends = least[:, None, 0, a], most[:, None, 1, a]
            meets &= (starts <= most[None, :, 1, a] + slack) & (ends >= least[None, :, 0, a] - slack)
            below, above = meets & (starts < most[None, :, 0, a]), meets & (ends > least[None, :, 1, a])
            moves[:, a] |= (below | above).any(axis=0)
            least[:, 0, a] = np.where(below, starts, least[None, :, 0, a]).min(axis=0)
            most[:, 1, a] = np.where(above, ends, most[None, :, 1, a]).max(axis=0)
        if all(np.array_equal(old, new) for old, new in zip(before, (least, most, moves))):
            return moves, (through & within(0) & within(1) & within(2)).any(axis=0)
