"""The averaging cell of a smoothed sample: its widths, and how far it reaches on each side.

An edge or a node of the grid stands for the volume halfway to its neighbours. Across the edge that is half
the cell below it and half the cell above it, so on a graded axis the sample is not the centre of its volume.
"""
from __future__ import annotations

from typing import Any, NamedTuple


class CellSupport(NamedTuple):
    """Widths of an averaging cell per axis, and per axis its reach (below, above) from the sample."""
    widths: tuple
    halves: tuple


class NormalSupport(NamedTuple):
    """The same cell seen along an outward normal: its length, and its reach into and out of the body."""
    length: Any
    inner: Any
    outer: Any

    def fill(self, xp, distance):
        """The part of the cell behind a plane at this signed distance from the sample."""
        half = self.length / 2
        centred = 0.5 - distance / self.length
        if self.inner is self.outer:
            return xp.clip(centred, 0.0, 1.0)
        shifted = (self.inner - distance) / self.length
        return xp.clip(xp.where((self.inner == half) & (self.outer == half), centred, shifted), 0.0, 1.0)


def node_support(lengths):
    """The dual cell of a node, from the (preceding, following) primal widths on each axis."""
    return CellSupport(tuple((minus + plus) / 2 for minus, plus in lengths),
                       tuple((minus / 2, plus / 2) for minus, plus in lengths))


def edge_supports(lengths):
    """The cell of each E edge: primal width along the component, dual widths across it."""
    dual = node_support(lengths)
    return {name: CellSupport(
        tuple(lengths[a][1] if a == component else dual.widths[a] for a in range(3)),
        tuple((lengths[a][1] / 2,) * 2 if a == component else dual.halves[a] for a in range(3)))
        for component, name in enumerate(('ex', 'ey', 'ez'))}


def normal_support(xp, cell, normal):
    """Project an averaging cell on a unit normal; a scalar is the width of a cube centred on its sample.

    Along one axis the reach is the cell's own; for an oblique normal the centre of the cell is projected.
    """
    if not isinstance(cell, CellSupport):
        half = cell / 2
        return NormalSupport(cell, half, half)
    square = sum((n * d) ** 2 for n, d in zip(normal, cell.widths))
    positive = square > 0
    widest = xp.maximum(xp.maximum(cell.widths[0], cell.widths[1]), cell.widths[2])
    length = xp.where(positive, xp.sqrt(xp.where(positive, square, 1.0)), widest)
    shift = sum(n * (above - below) / 2 for n, (below, above) in zip(normal, cell.halves))
    inner, outer = length / 2 - shift, length / 2 + shift
    for n, (below, above) in zip(normal, cell.halves):
        inner = xp.where(n == 1, below, xp.where(n == -1, above, inner))
        outer = xp.where(n == 1, above, xp.where(n == -1, below, outer))
    return NormalSupport(length, inner, outer)
