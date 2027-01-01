"""Cells a drawn body spans on one axis, counted by the precision of its corners."""
import math

import numpy as np


def _local_cell(profile, lo, hi, fallback):
    """Coarsest cell a body spans on one axis.

    ``profile`` is a per-cell size array whose cumulative sum gives node
    positions from the padded array's origin; ``lo``/``hi`` are the body's
    physical bounds. Returns ``fallback`` when there is no profile or the
    span selects no cell, so callers keep their previous behaviour on a
    uniform axis. A body face within the summed nodes' rounding of a node
    (1e-9 of the column, at least 1e-12 m) is on that node, so a
    node-aligned body does not count the cell beyond its face.
    """
    if profile is None:
        return fallback
    d = np.asarray(profile)
    edges = np.concatenate([[0.0], np.cumsum(d, dtype=float)])
    tol = max(1e-12, 1e-9 * float(edges[-1]))
    inside = (edges[1:] > min(lo, hi) + tol) & (edges[:-1] < max(lo, hi) - tol)
    if not inside.any():
        return fallback
    return d[inside].max()


def _resolution_cells(lo, hi, cell):
    """Snap a span to a whole cell count only within the rounding of its inputs."""
    if cell <= 0:
        return float("inf")
    span = abs(float(hi) - float(lo))
    count = span / float(cell)
    if not math.isfinite(count):
        return count
    nearest = round(count)
    endpoints = float(np.spacing(abs(lo))) + float(np.spacing(abs(hi)))
    tolerance = endpoints + nearest * float(np.spacing(cell))
    return nearest if abs(span - nearest * float(cell)) <= tolerance else count


def _realized_cell_samples(self, cache):
    """Primal-cell centres and widths of the grid the run builds, built once."""
    if not cache:
        from rfx.geometry.rasterize_grid import (
            cell_sizes_from_nonuniform_grid, cell_sizes_from_uniform_grid,
            centres_from_nonuniform_grid, centres_from_uniform_grid,
        )
        grid = self._build_realized_grid()
        graded = hasattr(grid, "dx_arr")
        cache.append(((centres_from_nonuniform_grid(grid) if graded
                       else centres_from_uniform_grid(grid)),
                      (cell_sizes_from_nonuniform_grid(grid) if graded
                       else cell_sizes_from_uniform_grid(grid))))
    return cache[0]
