"""Limit the ordinary uniform Yee curl after the per-edge SC clamp.

The curl energy of a field is a sum over cells: cubes, or z faces of a plane TE
grid. The ordinary step is stable while that sum stays below the value of the
empty lattice for every field. A cut cell can exceed it alone at any edge or
corner of a body, where the cells around it make up for it. Only a cell whose
whole neighbourhood exceeds it, as in a gap narrower than a cell, is limited.
The ordinary step is 0.99 of the empty lattice's largest, which leaves 2 % of
the squared curl; the test uses 1 % of it.
"""

from itertools import product

import numpy as np

_ROOM = 1.01


class _Block:
    """Curl, sites and cell shares of the cells within ``reach`` of one cell."""

    def __init__(self, plane, reach):
        axes, normals = ((0, 1), (2,)) if plane else ((0, 1, 2), (0, 1, 2))
        unit = np.eye(3, dtype=int)
        span = range(-reach, reach + 1)
        self.limit = 8. if plane else 12.
        self.cells = np.array([c for c in product(span, repeat=3) if not (plane and c[2])])
        faces, edges, face_share, edge_share = {}, {}, [], []
        for cell in self.cells:
            sides = [(n, tuple(cell + s * unit[n])) for n in normals for s in ((0,) if plane else (0, 1))]
            rims = [(a, tuple(cell + i * unit[u] + j * unit[v])) for a in axes
                    for u, v in [[b for b in range(3) if b != a]]
                    for i in (0, 1) for j in ((0,) if plane else (0, 1)) if not (plane and u == 2)]
            face_share.append([faces.setdefault(s, len(faces)) for s in sides])
            edge_share.append([edges.setdefault(e, len(edges)) for e in rims])
        self.faces, self.edges = list(faces), list(edges)
        self.face_share = np.zeros((len(self.cells), len(faces)))
        self.edge_share = np.zeros((len(self.cells), len(edges)))
        for row, (f, e) in enumerate(zip(face_share, edge_share)):
            self.face_share[row, f] = 1. if plane else .5
            self.edge_share[row, e] = .5 if plane else .25
        self.curl = np.zeros((len(faces), len(edges)))
        for (n, at), row in faces.items():
            u, v = (n + 1) % 3, (n + 2) % 3
            for axis, shift, sign in ((u, None, 1), (u, v, -1), (v, None, -1), (v, u, 1)):
                site = np.array(at) if shift is None else at + unit[shift]
                self.curl[row, edges[axis, tuple(site)]] = sign

    def norm(self, points, lengths, areas, periodic, weights):
        """Largest squared curl of a unit field on each block of weighted cells."""
        length = _read(lengths, points, self.edges, periodic)
        area = _read(areas, points, self.faces, periodic)
        row = np.sqrt(_ratio(weights @ self.face_share, area))
        col = np.sqrt(_ratio(length, weights @ self.edge_share))
        sites, back = np.unique(np.round(np.hstack((row, col)), 12), axis=0, return_inverse=True)
        value = np.empty(len(sites))
        for start in range(0, len(sites), 256):
            part = sites[start:start + 256]
            curl = part[:, :len(self.faces), None] * self.curl * part[:, None, len(self.faces):]
            value[start:start + 256] = np.linalg.eigvalsh(curl @ curl.transpose(0, 2, 1))[:, -1]
        return value[back.ravel()]


def _ratio(top, bottom):
    return np.where(bottom > 0, top / np.where(bottom > 0, bottom, 1.), 0.)


def _sites(points, offset, shape, periodic):
    """Wrap seam copies to the same physical site and omit exterior sites."""
    coords = points + offset
    valid = np.all(periodic | ((coords >= 0) & (coords < shape)), axis=-1)
    return tuple(np.moveaxis(coords % shape, -1, 0)), valid


def _read(arrays, points, sites, periodic):
    columns = []
    for axis, offset in sites:
        idx, valid = _sites(points, offset, np.array(arrays[axis].shape), periodic)
        columns.append(np.where(valid, arrays[axis][idx], 0.))
    return np.stack(columns, axis=1)


def _cut_cells(areas, plane):
    """Return the cells that hold a cut face; one cell lies below each low end."""
    shape = np.array(areas[0].shape)
    cells = np.zeros(shape + 1, dtype=bool)
    for normal, area in enumerate(areas):
        if plane and normal != 2:
            continue
        for side in ((0,) if plane else (0, 1)):
            start = np.ones(3, dtype=int)
            start[normal] -= side
            cells[tuple(slice(i, i + n) for i, n in zip(start, shape))] |= (area > 0) & (area < 1)
    return cells


def _cell_limits(lengths, areas, periodic, plane):
    """Return the cells to limit, their edges and the factor of each cell."""
    shape = np.array(areas[0].shape)
    one = _Block(plane, 0)
    points = np.argwhere(_cut_cells(areas, plane)) - 1
    points = np.unique(np.where(periodic, points % shape, points), axis=0)
    if not len(points):
        return
    value = one.norm(points, lengths, areas, periodic, np.ones((len(points), 1)))
    high = value > _ROOM * one.limit
    if not high.any():
        return
    points, factor = points[high], one.limit / value[high]
    for reach in (1, 2):
        limited = _loose_cells(_Block(plane, reach), points, lengths, areas, periodic)
        if not limited.any():
            return
    keep = limited[tuple((points + 1).T)]
    yield points[keep], one.edges, factor[keep]


def _loose_cells(block, points, lengths, areas, periodic):
    """Mark the cells of every block whose curl can exceed the empty lattice's.

    The blocks share each point's cell among the blocks that hold it off their
    rim, where its own neighbours are present. A cell below the limit alone
    enters with at most the weight of the block's centre; the rest of it stands
    alone. So the blocks and those rests add up to the lattice.
    """
    shape = np.array(areas[0].shape)
    around = points[:, None, :] + block.cells
    around = np.where(periodic, around % shape, around)
    inside = np.all((around >= -1) & (around < shape), axis=-1)
    at = tuple(np.moveaxis(np.clip(around + 1, 0, shape), -1, 0))
    alone = np.ones(shape + 1, dtype=bool)
    alone[tuple((points + 1).T)] = False
    rim = np.abs(block.cells).max(axis=1) == np.abs(block.cells).max()
    held = inside & (alone[at] | ~rim)
    cover = np.zeros(shape + 1)
    np.add.at(cover, at, held.astype(float))
    share = np.where(held, 1 / np.maximum(cover[at], 1.), 0.)
    centre = share[:, len(block.cells) // 2, None]
    weights = np.where(alone[at], np.minimum(share, centre), share)
    loose = block.norm(points, lengths, areas, periodic, weights) > _ROOM * block.limit
    marked = np.zeros(shape + 1, dtype=bool)
    marked[tuple(a[loose][held[loose]] for a in at)] = True
    return marked


def _thin_wall_limits(lengths, areas, periodic):
    """Bound the two z edges of each cut x or y face of a plane TM grid."""
    for normal in (0, 1):
        area = areas[normal]
        points = np.argwhere((area > 0) & (area < 1))
        if not len(points):
            continue
        edges = [(2, (0, 0, 0)), (2, tuple(int(a == 1 - normal) for a in range(3)))]
        total = _read(lengths, points, edges, periodic).sum(axis=1)
        limit = 2 * area[tuple(points.T)]
        high = total > limit
        if high.any():
            yield points[high], edges, limit[high] / total[high]


def limit_cut_cells(lengths, areas, grid):
    """Shorten SC edge copies in place by the tightest incident limit once."""
    periodic = np.array([a in getattr(grid, 'periodic_axes', '') for a in 'xyz'])
    plane = bool(getattr(grid, 'is_2d', False))
    changes = list(_cell_limits(lengths, areas, periodic, plane))
    if plane:
        changes += _thin_wall_limits(lengths, areas, periodic)
    shape = np.array(areas[0].shape)
    factors = [np.ones_like(length) for length in lengths]
    for points, edges, ratio in changes:
        for axis, offset in edges:
            idx, valid = _sites(points, offset, shape, periodic)
            np.minimum.at(factors[axis], idx, np.where(valid, ratio, 1.))
    for length, factor in zip(lengths, factors):
        length *= factor
