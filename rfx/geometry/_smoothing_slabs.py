"""Host work windows for the Yee and node smoothers on the original grid."""
from functools import partial
from itertools import count

import jax
import numpy as np


def slab_width(shape):
    """Budget 32K samples for line intervals, polygon clips and triplet solves."""
    _, ny, nz = shape
    return max(1, 32768 // (ny * nz))


def _transverse(grid, shapes, lines):
    """Skip distant background only for closed analytic primitives.

    Edge and dual-face supports reach at most sqrt(1.5) maximum cells.
    Three cells cover the Box scope (1.25 times that reach) plus the
    forward neighbour. Periodic axes retain the entire image domain.
    """
    from rfx.geometry.csg import Box, Cylinder, Sphere

    if (not shapes or getattr(grid, 'is_2d', False)
            or any(type(s) not in (Box, Cylinder, Sphere) for s, _ in shapes)):
        return slice(None), slice(None)
    bounds = np.asarray([s.bounding_box() for s, _ in shapes], dtype=float)
    margin = 3 * max(float(np.max(grid.cells(a))) for a in range(3))
    cuts = []
    for a in (1, 2):
        line = np.asarray(lines[a]).ravel()
        lo, hi = bounds[:, 0, a].min(), bounds[:, 1, a].max()
        inside = np.flatnonzero((line >= lo - margin) & (line <= hi + margin))
        if 'xyz'[a] in grid.periodic_axes or not inside.size:
            cuts.append(slice(None))
        else:
            cuts.append(slice(inside[0], inside[-1] + 1))
    return tuple(cuts)


def cut(tree, region):
    """Slice the spatial dimensions, retaining singleton broadcast axes."""
    def select(a):
        if np.ndim(a) == 0:
            return a
        return a[tuple(slice(None) if n == 1 else s for n, s in zip(a.shape, region))]
    return jax.tree.map(select, tree)


class Slabs:
    """Record runs of equal fill and owner, then replay one reduction at a time.

    Summing slab totals would change NumPy's reduction order. Only the owned
    part is recorded, even when the node kernel requests a right halo.
    Each slab repeats the same capture sequence. Its call positions distinguish
    material groups that reuse the same shapes and overwrite earlier reports.
    """

    def __init__(self, grid, shapes, lines, width):
        from rfx.model.realization_integrals import quantities
        self.grid = grid
        self.width = width
        self.transverse = _transverse(grid, shapes, lines)
        self.owners = quantities(grid).get('owners', {})
        self.records = {}

    def __iter__(self):
        nx = self.grid.shape[0]
        for start in range(0, nx, self.width):
            stop = min(nx, start + self.width)
            region = (slice(start, stop), *self.transverse)
            yield region, partial(self._record, region, count())

    def _record(self, region, positions, grid, shapes, fraction, owner, component, **options):
        position = next(positions)
        if owner is None or not any(id(s) in self.owners for s in (*shapes, *(options.get('drawn') or ()))):
            return
        n = region[0].stop - region[0].start
        f = np.asarray(fraction[:n]).ravel()
        o = np.where(f != 0, owner[:n].ravel(), 0)
        change = (f[1:] != f[:-1]) | (o[1:] != o[:-1])
        starts = np.r_[0, np.flatnonzero(change) + 1]
        *_, runs = self.records.setdefault(position, (shapes, component, options, []))
        runs.append((region, np.diff(starts, append=f.size), f[starts], o[starts]))

    def finish(self):
        from rfx.model.realization_integrals import capture
        for shapes, component, options, runs in self.records.values():
            fraction = np.zeros(self.grid.shape, dtype=runs[0][2].dtype)
            owner = np.zeros(self.grid.shape, dtype=np.int32)
            for region, sizes, fills, ids in runs:
                shape = fraction[region].shape
                fraction[region] = np.repeat(fills, sizes).reshape(shape)
                owner[region] = np.repeat(ids, sizes).reshape(shape)
            capture(self.grid, shapes, fraction, owner, component, **options)
            del fraction, owner
