"""How far past its last metal node the free edge of a conductor sheet is solved.

The rule, its checked range and its cases are described in :mod:`rfx.mesh_edges`.
"""
from __future__ import annotations

import math
from itertools import product
from typing import NamedTuple

EDGE_OFFSET = 0.35
EDGE_RULE_TEXT = "1/4*sqrt(h_t^2 + h_n^2)"
EQUAL_CELLS_TOL = 1e-2
CHECKED_CELL_RATIOS = (0.05, 4.0)
CHECKED_FILM_OHMS = 35.0
CHECKED_FILM_CELLS = 30.0


def edge_offset_rule(across: float, normal: float) -> float:
    """The offset of a sheet's free edge, as a fraction of the cell across it.

    ``across`` is the cell across the edge in the plane of the sheet and
    ``normal`` the cell normal to the sheet, in one unit. The solved edge
    lies ``1/4 * sqrt(across**2 + normal**2)`` past the last metal node.
    """
    return 0.25 * math.hypot(across, normal) / across


class EdgeOffset(NamedTuple):
    """How far past its last metal node one free edge is solved.

    ``cells`` counts the cell just outside the edge. ``basis`` is ``"rule"``,
    ``"estimate"`` (the rule where not all of its conditions hold),
    ``"fixed"`` (``EDGE_OFFSET``, because the rule does not apply),
    ``"either"`` (the rule or ``EDGE_OFFSET``, because what decides between
    them is traced) or ``"covered"`` (a film axis reported by the cells it
    covers, 0), and ``reason`` says why it is not the rule. ``normal_ratio``
    is the cell normal to the sheet over the cell across the edge. ``other``
    is the second value of an ``"either"``; :func:`settled_offsets` puts the
    one that fits the drawing in ``cells``.
    """

    cells: float
    basis: str
    reason: str = ""
    normal_ratio: float | None = None
    other: float | None = None

    def __str__(self) -> str:
        if self.basis == "rule":
            return (f"{self.cells:.3f} cell by the rule {EDGE_RULE_TEXT}, "
                    f"h_n/h_t = {self.normal_ratio:.3g}")
        if self.basis == "estimate":
            return (f"{self.cells:.3f} cell, an estimate by the rule "
                    f"{EDGE_RULE_TEXT} with the cell just outside the edge: {self.reason}")
        if self.other is not None:
            low, high = sorted((self.cells, self.other))
            return (f"{low:.3f} or {high:.3f} cell, whichever fits the drawn "
                    f"size better: {self.reason}")
        if self.basis == "covered":
            return f"at the end of the cells it covers, so nodes belong on its edges: {self.reason}"
        return (f"{self.cells:.2f} cell, because the rule {EDGE_RULE_TEXT} "
                f"does not apply: {self.reason}")


def judged_edge_offset(inside, outside, below, above, *, blocked: str = "",
                       doubt: str = "") -> EdgeOffset:
    """Which offset one free edge has, from the cells beside it.

    Parameters
    ----------
    inside, outside : pair of float or None
        The two cells on the metal side of the last metal node and the two
        past it, nearest first, in metres. None where the grid has no cell.
    below, above : float or None
        The two cells normal to the sheet, in metres.
    blocked : str
        Why the rule does not apply although the cells allow it, for example
        a dielectric face at the edge.
    doubt : str
        Why the result is an estimate although the cells are equal.
    """
    def spread(cells):
        return max(cells) / min(cells)

    if blocked:
        return EdgeOffset(EDGE_OFFSET, "fixed", blocked)
    if outside[0] is None or below is None or above is None:
        return EdgeOffset(EDGE_OFFSET, "fixed",
                          "the sheet has no cell on one of its sides")
    equal = 1.0 + EQUAL_CELLS_TOL
    if spread((below, above)) > equal:
        return EdgeOffset(
            EDGE_OFFSET, "fixed",
            f"the cells above and below the sheet differ by a ratio of "
            f"{spread((below, above)):.4g}, and no single offset holds there, because it "
            "depends on the substrate, the mode and the frequency. Use equal "
            "cells above and below the trace")
    normal = 0.5 * (below + above)
    ratio = normal / outside[0]
    cells = edge_offset_rule(outside[0], normal)
    beside = (*inside, *outside)
    if not doubt:
        if None in beside:
            doubt = "the domain ends within two cells of the edge"
        elif spread(beside) > equal:
            doubt = "the cells change near the edge"
        elif not CHECKED_CELL_RATIOS[0] <= ratio <= CHECKED_CELL_RATIOS[1]:
            doubt = (f"h_n/h_t = {ratio:.3g} is outside the checked "
                     f"{CHECKED_CELL_RATIOS[0]:g} to {CHECKED_CELL_RATIOS[1]:g}")
    return EdgeOffset(cells, "estimate" if doubt else "rule", doubt, ratio)


def settled_offsets(offsets, outside, missing) -> tuple:
    """The offsets of one sheet axis with each ``"either"`` settled by the drawing.

    Parameters
    ----------
    offsets : sequence of EdgeOffset or None
        One per end, None where the end is not free.
    outside : sequence of float
        The cell just outside each end, in metres.
    missing : float
        The drawn size less the covered size, in metres. The offsets whose
        sum lies closest to it are returned; the rule stays where both fit
        equally.
    """
    choices = [(o,) if o is None or o.other is None else (o, o._replace(cells=o.other, other=o.cells))
               for o in offsets]
    return min(product(*choices), key=lambda chosen: abs(
        sum(o.cells * cell for o, cell in zip(chosen, outside) if o is not None) - missing))


def edge_offsets_text(offset_lo, offset_hi) -> str:
    """One phrase for the free ends of one sheet axis, "" when none is judged."""
    if offset_lo is None and offset_hi is None:
        return ""
    if offset_lo is None or offset_hi is None:
        end, offset = ("upper", offset_hi) if offset_lo is None else ("lower", offset_lo)
        return f"free {end} edge {offset}"
    if str(offset_lo) == str(offset_hi):
        return f"each free edge {offset_lo}"
    return f"lower edge {offset_lo}; upper edge {offset_hi}"
