"""What follows from the way a port, a wave or a sheet points, and what is solved along one axis.

A launch reads its planes and its signs from :class:`Direction`, and a reader of a box takes its nodes and cells from
:class:`AxisExtent`. Neither derives them from the letters of a direction, the name of a face or the end of a stored
array, so a scene that is turned, mirrored or moved by part of a period keeps its answer.
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np

from rfx._internal._grid_metric import node_tie_tol


class Direction(NamedTuple):
    """Axis index and sign of travel."""

    axis: int
    sign: int

    @classmethod
    def parse(cls, name: str) -> "Direction":
        """Read ``"+x"`` .. ``"-z"``."""
        if len(name) != 2 or name[0] not in "+-" or name[1] not in "xyz":
            raise ValueError(f"direction must be a sign and an axis such as '+x' or '-y', got {name!r}")
        return cls("xyz".index(name[1]), 1 if name[0] == "+" else -1)

    @classmethod
    def from_coax_face(cls, face: str) -> "Direction":
        """The way a coaxial port launches: into the box, away from its ``"bottom"`` or ``"top"`` face."""
        if face not in ("bottom", "top"):
            raise ValueError(f"face must be 'top' or 'bottom', got {face!r}")
        return cls(2, 1 if face == "bottom" else -1)

    @property
    def tangents(self) -> tuple[int, int]:
        """The two transverse axes in the order every mode template is stored in."""
        first, second = (a for a in range(3) if a != self.axis)
        return first, second

    @property
    def handedness(self) -> int:
        """+1 where first tangent x second tangent is the positive axis, -1 where it is the negative one (y)."""
        first, second = self.tangents
        return 1 if (second - first) % 3 == 1 else -1

    def ahead(self, start: float, stop: float) -> float:
        """Distance from ``start`` to ``stop`` along the travel, negative where ``stop`` lies behind."""
        return self.sign * (stop - start)

    def launch_planes(self, node: int) -> tuple[int, int]:
        """``(E node, H cell)`` of a one-way launch at ``node``.

        The electric sheet stands on the node itself and the magnetic one in the half cell behind it. The H samples of
        an incident table are taken there, so the pair cancels the wave behind the port only on these two planes.
        """
        return node, node - 1 if self.sign > 0 else node


def line_coordinate(nodes, index: int, count: int, period: float) -> float:
    """Coordinate of node ``index`` of a periodic line that stores ``count`` nodes, in the period the index names."""
    return float(nodes[index % count]) + (index // count) * float(period)


def circular_run(occupied, count: int):
    """The covered indices of a periodic line, in order along the body: past ``count`` where one gap is left inside."""
    occupied = np.asarray(occupied, dtype=int)
    gaps = np.flatnonzero(np.diff(occupied) > 1)
    if gaps.size != 1 or occupied[0] != 0 or occupied[-1] != count - 1:
        return occupied
    start = int(gaps[0]) + 1
    return np.append(occupied[start:], occupied[:start] + count)


def drawn_run(occupied, nodes, low: float, high: float, period: float) -> tuple[int, int, int]:
    """``(first, last, image)`` of the nodes a drawing from ``low`` to ``high`` covers on a periodic axis.

    ``occupied`` are the stored covered nodes. ``first`` is a stored index, ``last`` runs on past the stored line where
    the drawing crosses the seam, and ``image`` counts the periods from the stored line to the drawing. A drawing at
    least one period long covers the line once, from its first node to the image of that node. Where a covered node lies
    outside the drawing, as at a film that fills whole cells, the run is the covered one nearest to the drawing.
    """
    count, tol = len(nodes), 1e-9 * float(period)
    occupied = np.asarray(occupied, dtype=int)
    if high - low >= period - tol and occupied.size == count:
        return 0, count, 0
    cell = float(np.min(np.diff(np.append(nodes, nodes[0] + period))))
    tie = max(tol, float(node_tie_tol(max(abs(low), abs(high)), cell)))
    images = range(int(np.floor((low - tie) / period)), int(np.floor((high + tie) / period)) + 1)
    run = np.concatenate([occupied + m * count for m in images])
    at = np.concatenate([np.asarray(nodes, dtype=float)[occupied] + m * period for m in images])
    run = run[(at >= low - tie) & (at <= high + tie)]
    if not np.array_equal(np.unique(run % count), occupied):
        run = circular_run(occupied, count)
        middle = 0.5 * (line_coordinate(nodes, run[0], count, period) + line_coordinate(nodes, run[-1], count, period))
        return int(run[0]), int(run[-1]), round((0.5 * (low + high) - middle) / period)
    image = int(run.min()) // count
    return int(run.min()) - image * count, int(run.max()) - image * count, image


class AxisExtent(NamedTuple):
    """The solved part of one axis: ``count`` nodes from stored index ``first``.

    ``periodic``: the node after the last one is the first one again. ``single``: the one cell of a 2-D run, or of a
    period one cell long, whose two end planes are the same node.
    """

    first: int
    count: int
    periodic: bool
    single: bool

    @classmethod
    def of(cls, grid, axis: int) -> "AxisExtent":
        """Read the axis from a realized uniform or graded grid."""
        name, stored = "xyz"[axis], int(grid.shape[axis])
        low = int(getattr(grid, f"pad_{name}_lo", 0))
        high = int(getattr(grid, f"pad_{name}_hi", 0))
        return cls(low, stored - low - high, name in (getattr(grid, "periodic_axes", "") or ""), stored == 1)

    def nodes(self, low: int, high: int) -> range:
        """The solved nodes of a drawn span whose two end nodes both belong to it, each node once.

        On a periodic axis the range may run past the last stored index; :func:`box_index` wraps it.
        """
        if self.periodic:
            return range(low, low + min(high - low + 1, self.count))
        return range(max(low, self.first), min(high, self.first + self.count - 1) + 1)

    def cells(self, low: int, high: int) -> tuple[int, int]:
        """Half-open cell window between two drawn planes. The single cell is always inside."""
        low, high = min(low, high), max(low, high)
        return (self.first, self.first + 1) if self.single else (low, high)


def solved_nodes(grid, low, high) -> tuple[range, ...]:
    """:meth:`AxisExtent.nodes` of a box, axis by axis."""
    return tuple(AxisExtent.of(grid, a).nodes(low[a], high[a]) for a in range(3))


def box_pieces(ranges, shape) -> tuple[tuple[int, ...], ...]:
    """The box as ``(i0, i1, j0, j1, k0, k1)`` bounds inside the stored array, one for each side of a crossed seam."""
    parts = []
    for r, n in zip(ranges, shape):
        parts.append([(r.start, r.stop)] if r.stop <= n else [(r.start, n), (0, r.stop - n)])
    return tuple((*x, *y, *z) for x in parts[0] for y in parts[1] for z in parts[2])


def box_index(ranges, shape):
    """Index of the box for a read or an ``.at`` write: slices, or wrapped indices where it crosses a seam."""
    if all(r.stop <= n for r, n in zip(ranges, shape)):
        return tuple(slice(r.start, r.stop) for r in ranges)
    return np.ix_(*(np.arange(r.start, r.stop) % n for r, n in zip(ranges, shape)))
