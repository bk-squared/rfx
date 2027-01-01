"""The realized cells, materials and metal beside a sheet's free edges.

:func:`rfx.mesh_edges.judged_edge_offset` holds the edge rule and its
conditions. This module reads from the realized model what those conditions
ask for: two cells on each side of the edge, the cells normal to the sheet,
a material that changes along the sheet, and metal volumes at the edge.
"""
from __future__ import annotations

import numpy as np

from rfx.backend import backend_class
from rfx.core.jax_utils import is_tracer
from rfx.mesh_edges import EDGE_OFFSET, EDGE_RULE_TEXT, EdgeOffset, judged_edge_offset

DIELECTRIC_FACE = ("the sheet ends on a dielectric face. This offset is that of a thin sheet lying in a face, "
                   "not of a wall that ends on one")
THICK_METAL = "the metal is one cell thick or thicker at the edge"
ONE_CELL_GAP = "the gap beside the edge is one cell wide"
CLOSED_GAP = "the gap beside the edge is one cell wide and the rule would close it"
ONE_CELL_METAL = "the metal is one cell wide"
TRACED_MATERIAL = (f"the material beside the edge is traced, so it is not known whether "
                   f"the sheet ends on a dielectric face, where the rule {EDGE_RULE_TEXT} "
                   f"gives way to {EDGE_OFFSET:g} cell")


def _host_block(array, picks):
    """Read only the cells asked for, as float64 on the host."""
    if not isinstance(array, np.ndarray) and all(
            backend_class(device.platform).name == "cpu" for device in array.devices()):
        array = np.asarray(array)
    window = tuple(slice(min(pick), max(pick) + 1) for pick in picks)
    block = np.asarray(array[window], dtype=np.float64)
    return block[np.ix_(*(np.asarray(pick) - min(pick) for pick in picks))]


class SheetSurroundings:
    """What lies beside the sheets of one realized model.

    ``nodes`` are the three node lines in metres, ``shape`` the grid shape,
    ``periodic`` the axes that wrap and ``domain`` their periods.
    ``materials`` and ``metal`` are the realized cell materials and the PEC
    volume cells, or None when the caller has none. ``unseen`` says that they
    exist but cannot be read yet. Then, and with a traced material, an edge
    where the rule applies may as well end on a dielectric face, and its
    offset is an ``"either"``.
    """

    def __init__(self, nodes, shape, periodic, domain, *, materials=None, metal=None, unseen=False):
        self.shape = tuple(int(n) for n in shape)
        self.periodic = tuple(bool(p) for p in periodic)
        self.metal = metal
        self.materials = materials
        from rfx.model.volume_medium import magnetic_volumes
        self.volumes = (getattr(materials, "eps_r", None), getattr(materials, "sigma", None),
                        *magnetic_volumes(materials))
        self.unseen = unseen or is_tracer(metal) or any(map(is_tracer, self.volumes))
        self.cells = []
        for a, n in enumerate(self.shape):
            line = np.asarray(nodes[a], dtype=np.float64)[:n]
            widths = np.diff(line)
            if self.periodic[a] and n > 1:
                widths = np.append(widths, line[0] + float(domain[a]) - line[-1])
            self.cells.append(widths)

    @classmethod
    def of(cls, conductors, nodes, domain):
        """Read a realized conductor product and its node lines."""
        grid = conductors.grid
        periodic = tuple(name in getattr(grid, "periodic_axes", "") for name in "xyz")
        return cls(nodes, grid.shape, periodic, domain,
                   materials=getattr(conductors, "materials", None),
                   metal=getattr(conductors, "pec_cells", None))

    def _index(self, axis, cell):
        count = len(self.cells[axis])
        if self.periodic[axis] and count:
            return cell % count
        return cell if 0 <= cell < count else None

    def cell(self, axis, cell):
        """The width of one cell in metres, or None outside the grid."""
        index = self._index(axis, cell)
        return None if index is None else float(self.cells[axis][index])

    def _block(self, axis, cells, normal, plane, rows):
        across = 3 - axis - normal
        rows = np.asarray(rows, dtype=bool)
        both = np.flatnonzero(rows[:-1] & rows[1:])
        picks = [None] * 3
        picks[across] = list(both if both.size else np.flatnonzero(rows))
        picks[axis] = [i for i in (self._index(axis, c) for c in cells) if i is not None]
        picks[normal] = [i for i in (self._index(normal, c) for c in (plane - 1, plane))
                         if i is not None]
        return picks if all(picks) else None

    def _blocked(self, axis, node, normal, plane, rows):
        near = self._block(axis, (node - 1, node), normal, plane, rows)
        if self.metal is not None and near is not None and not is_tracer(self.metal):
            if np.any(_host_block(self.metal, near)):
                return THICK_METAL
        picks = self._block(axis, range(node - 2, node + 2), normal, plane, rows)
        for array in self.volumes:
            if array is None or picks is None or np.ndim(array) != 3 or is_tracer(array):
                continue
            block = _host_block(array, picks)
            first = np.take(block, [0], axis=axis)
            if np.any(np.abs(block - first) > 1e-6 * np.maximum(np.abs(block), np.abs(first))):
                return DIELECTRIC_FACE
        return ""

    def edge(self, axis, node, side, normal, plane, rows, *, width=2, one_cell_gap=False):
        """The offset of the free edge whose last metal node is ``node``.

        ``side`` is +1 at the upper end and -1 at the lower one, ``plane``
        the node plane of the sheet, ``rows`` its nodes along the edge and
        ``width`` its cells across. Two edges that face each other across one
        cell cannot both lie half a cell or more past their nodes, so there
        the rule is not used.
        """
        out, into = ((node, node + 1), (node - 1, node - 2))
        if side < 0:
            out, into = into, out
        outside = [self.cell(axis, c) for c in out]
        inside = [self.cell(axis, c) for c in into]
        doubt = ONE_CELL_GAP if one_cell_gap else ONE_CELL_METAL if width < 2 else ""
        offset = judged_edge_offset(
            inside, outside, self.cell(normal, plane - 1), self.cell(normal, plane),
            blocked=self._blocked(axis, node, normal, plane, rows), doubt=doubt)
        if offset.basis != "fixed" and offset.cells >= 0.5 and (one_cell_gap or outside[1] is None):
            return EdgeOffset(EDGE_OFFSET, "fixed", CLOSED_GAP)
        if self.unseen and offset.basis != "fixed":
            return offset._replace(basis="either", reason=TRACED_MATERIAL, other=EDGE_OFFSET)
        return offset
