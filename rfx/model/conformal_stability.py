"""Limit the ordinary uniform Yee curl after the per-edge SC clamp."""

from itertools import product

import numpy as np


def _cube():
    """Return edge origins, face origins and the oriented 6 by 12 curl."""
    edges = [(axis, offset) for axis in range(3)
             for offset in product((0, 1), repeat=3) if offset[axis] == 0]
    faces = []
    curl = np.zeros((6, 12))
    for normal in range(3):
        u, v = (normal + 1) % 3, (normal + 2) % 3
        for side in (0, 1):
            row = len(faces)
            offset = [0, 0, 0]
            offset[normal] = side
            faces.append((normal, tuple(offset)))
            for col, (axis, start) in enumerate(edges):
                if start[normal] != side:
                    continue
                if axis == u:
                    curl[row, col] = 1 - 2 * start[v]
                elif axis == v:
                    curl[row, col] = 2 * start[u] - 1
    return edges, faces, curl


_EDGES, _FACES, _CURL = _cube()


def _indices(points, offset, shape, periodic):
    """Wrap seam copies to the same physical site and omit exterior sites."""
    coords = points + offset
    valid = np.all(periodic | ((coords >= 0) & (coords < shape)), axis=1)
    return tuple((coords % shape).T), valid


def _cube_limits(lengths, areas, periodic):
    """Each face occurs twice and each edge four times, giving factor two.

    The squared curl norm in a full cube is six. Decreasing any edge
    decreases the face Gram matrix in positive semidefinite order.
    """
    shape = np.array(areas[0].shape)
    cubes = np.zeros(shape + 1, dtype=bool)
    for normal, area in enumerate(areas):
        cut = (area > 0) & (area < 1)
        for side in (0, 1):
            start = np.ones(3, dtype=int)
            start[normal] -= side
            cubes[tuple(slice(i, i + n) for i, n in zip(start, shape))] |= cut

    indices = np.flatnonzero(cubes)
    for begin in range(0, len(indices), 4096):
        batch = indices[begin:begin + 4096]
        points = np.stack(np.unravel_index(batch, cubes.shape), axis=1) - 1
        def gather(arrays, sites):
            columns = []
            for axis, offset in sites:
                idx, valid = _indices(points, offset, shape, periodic)
                columns.append(np.where(valid, arrays[axis][idx], 0.))
            return np.stack(columns, axis=1)

        length = gather(lengths, _EDGES)
        area = gather(areas, _FACES)
        scale = np.sqrt(np.where(area > 0, area, 1.))
        curl = _CURL * np.sqrt(length)[:, None, :] / scale[:, :, None]
        bound = 2 * np.linalg.eigvalsh(curl @ curl.transpose(0, 2, 1))[:, -1]
        high = bound > 12 + 1e-12
        if high.any():
            yield points[high], _EDGES, 12 / bound[high]


def _plane_limits(lengths, areas, periodic):
    """Bound the four TE edges or the two TM edges of each cut face."""
    shape = np.array(areas[0].shape)
    for normal, area in enumerate(areas):
        points = np.argwhere((area > 0) & (area < 1))
        if not len(points):
            continue
        axes = (0, 1) if normal == 2 else (2,)
        edges = []
        total = np.zeros(len(points))
        for axis in axes:
            for side in (0, 1):
                offset = [0, 0, 0]
                offset[3 - normal - axis] = side
                edges.append((axis, tuple(offset)))
                idx, valid = _indices(points, offset, shape, periodic)
                total += np.where(valid, lengths[axis][idx], 0.)
        limit = len(edges) * area[tuple(points.T)]
        high = total > limit
        if high.any():
            yield points[high], edges, limit[high] / total[high]


def limit_cut_cells(lengths, areas, grid):
    """Shorten SC edge copies in place by the tightest incident limit once."""
    periodic = np.array([a in getattr(grid, 'periodic_axes', '') for a in 'xyz'])
    limits = _plane_limits if getattr(grid, 'is_2d', False) else _cube_limits
    changes = list(limits(lengths, areas, periodic))
    if not changes:
        return
    shape = np.array(areas[0].shape)
    for axis, length in enumerate(lengths):
        factors = np.ones_like(length)
        for points, edges, ratio in changes:
            for component, offset in edges:
                if component == axis:
                    idx, valid = _indices(points, offset, shape, periodic)
                    np.minimum.at(factors, idx, np.where(valid, ratio, 1.))
        length *= factors
