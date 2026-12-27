"""Exact averages of the permeability where Boxes of different permeability share a cell."""
from itertools import product
from typing import NamedTuple

import jax.numpy as jnp
import numpy as np

from rfx._internal._grid_metric import node_tie_tol
from rfx._internal._periodic import _sdf_image_ranges, drawn_tol
from rfx.core.jax_utils import is_tracer
from rfx.geometry._smoothing_solid import solver_pairs
from rfx.geometry.csg import _grid_coords
from rfx.geometry.smoothing import medium_key


class _Axis(NamedTuple):
    """The ends of the cells along an axis; the last node of a wall axis stands on the wall and has no cell."""
    planes: np.ndarray
    length: float
    periodic: bool
    traced: bool
    nodes: int


class _Body(NamedTuple):
    number: int
    low: np.ndarray
    high: np.ndarray


class MagneticCut(NamedTuple):
    """Cells of two permeabilities.

    ``number`` counts the different permeabilities of the drawing, in the order of their ``medium_key``. ``mixed`` are
    those that share a cell and ``around`` those that hold a part of an averaged support. ``means`` has the averaged
    supports of each H component and their means, ``None`` where the mesh is traced.
    """
    number: dict
    mixed: frozenset
    around: frozenset
    means: tuple | None


def _axes(grid):
    """The mesh on the host. A traced axis counts as one cell, so that a face inside it is a cut."""
    if hasattr(grid, "_axis_exact"):
        grid = grid._replace(**{name: grid._axis_exact(a) for a, name in enumerate(("dx_arr", "dy_arr", "dz"))
                                if grid._axis_exact(a) is not None and is_tracer(getattr(grid, name))})
    axes = []
    for a, nodes in enumerate(_grid_coords(grid)):
        length, periodic, traced = float(grid.domain[a]), "xyz"[a] in grid.periodic_axes, is_tracer(nodes)
        if traced:
            planes = np.array([0., length])
        else:
            planes = np.asarray(nodes, dtype=float)
            if periodic:
                planes = np.append(planes, length)
            elif len(planes) == 1:
                planes = np.append(planes, planes + np.asarray(grid.cells(a), dtype=float))
        axes.append(_Axis(planes, length, periodic, traced, len(nodes)))
    return axes


def _on_planes(faces, axis):
    """The mesh plane for a face that the cell sampler, or the band of a closed period, sees on it."""
    nearest = np.abs(faces[..., None] - axis.planes).argmin(axis=-1)
    widths = np.diff(axis.planes)
    plane = axis.planes[nearest]
    band = node_tie_tol(plane, widths[np.minimum(nearest, len(widths) - 1)])
    return np.where(np.abs(faces - plane) <= np.maximum(band, drawn_tol(axis.length)), plane, faces)


def _bodies(grid, axes, pairs):
    """Every Box at each period that reaches the domain."""
    numbers, bounds = [], []
    lengths = [axis.length for axis in axes]
    for shape, number in solver_pairs(grid, pairs):
        for shift in product(*_sdf_image_ranges(grid, shape)):
            numbers.append(int(number))
            bounds.append(np.asarray(shape.bounding_box(), dtype=float) - np.multiply(shift, lengths))
    faces = np.stack(bounds)
    for a, axis in enumerate(axes):
        if a == 2 and getattr(grid, "is_2d", False):
            faces[:, 0, a], faces[:, 1, a] = -np.inf, np.inf
        else:
            faces[..., a] = _on_planes(faces[..., a], axis)
    return [_Body(number, low, high) for number, (low, high) in zip(numbers, faces)]


def _support(axis, centred):
    """The two ends of each cell along an axis, or of each interval between neighbouring cell centres."""
    left, right = axis.planes[:-1], axis.planes[1:]
    if not centred:
        return left, right
    centre = (left + right) / 2
    if axis.periodic:
        return np.append(centre[-1] - axis.length, centre[:-1]), centre
    if axis.nodes == 1:
        return left, right
    return np.append(left[0], centre), np.append(centre, right[-1])


def _classify(lines, bodies):
    """Only supports crossing a face need a partition."""
    size = tuple(len(x) for x, _ in lines)
    owner = np.zeros(size, np.int32)
    cut = np.zeros(size, bool)
    for body in bodies:
        region = tuple(slice(right.searchsorted(lo, 'right'), left.searchsorted(hi, 'left'))
                       for (left, right), lo, hi in zip(lines, body.low, body.high))
        cut[region] |= owner[region] != body.number
        full = tuple(slice(left.searchsorted(lo), right.searchsorted(hi, 'right'))
                     for (left, right), lo, hi in zip(lines, body.low, body.high))
        cut[full] = False
        owner[full] = body.number
    return owner, cut


def _parts(left, right, faces):
    """Partition each support at the exact Box faces."""
    extra = np.clip(np.asarray(sorted(faces)), left[:, None], right[:, None])
    edges = np.sort(np.concatenate((left[:, None], extra, right[:, None]), axis=1), axis=1)
    widths = np.diff(edges, axis=1)
    mid = (edges[:, 1:] + edges[:, :-1]) / 2
    valid = widths > 0
    count = valid.sum(axis=1)
    take = np.arange(count.max()) < count[:, None]
    compressed = np.zeros(take.shape)
    compressed[take] = widths[valid]
    centers = np.zeros(take.shape)
    centers[take] = mid[valid]
    return centers, compressed / (right - left)[:, None]


def _groups(lines, bodies, flat, shape):
    """Batch cuts meeting the same bounding boxes, preserving paint order."""
    indices = np.unravel_index(flat, shape)
    bounds = [(lo[i], hi[i]) for (lo, hi), i in zip(lines, indices)]
    hits = np.ones((len(flat), len(bodies)), bool)
    for j, b in enumerate(bodies):
        for a, (lo, hi) in enumerate(bounds):
            hits[:, j] &= (lo < b.high[a]) & (hi > b.low[a])
    packed = np.packbits(hits, axis=1)
    key = packed.view(f'V{packed.shape[1]}').ravel()
    order = key.argsort()
    changes = np.flatnonzero(key[order[1:]] != key[order[:-1]]) + 1
    for group in np.split(order, changes):
        yield flat[group], [bodies[j] for j in np.flatnonzero(hits[group[0]])]


def _weights(lines, index, active, axes, media):
    """Areas indexed by last painter in each slice, independent of all material values."""
    bounds = [(lo[i], hi[i]) for (lo, hi), i in zip(lines, index)]
    boxes, weights = {}, []
    for k, a in enumerate(axes):
        lo, hi = bounds[a]
        faces = {x for b in active for x in (b.low[a], b.high[a]) if lo.min() < x < hi.max()}
        mid, weight = _parts(lo, hi, faces)
        view = (len(lo),) + tuple(-1 if j == k else 1 for j in range(3))
        boxes[a] = mid.reshape(view)
        weights.append(weight)
    axial, first, second = weights

    def area(mask):
        if first.shape[1] == second.shape[1] == 1:
            return mask[:, :, 0, 0]
        return np.einsum("nijk,nj,nk->ni", mask, first, second)

    totals = np.zeros((*axial.shape, media))
    painted = None
    for b in reversed(active):
        hit = True
        for a in axes:
            hit = hit & (boxes[a] >= b.low[a]) & (boxes[a] < b.high[a])
        totals[..., b.number] += area(hit if painted is None else hit & ~painted)
        painted = hit if painted is None else painted | hit
    totals[..., 0] += area(np.logical_not(painted))
    return axial, totals


def _batches(lines, bodies, flat, shape, step=16384):
    """The supports that some body reaches, at most ``step`` at once, with those bodies."""
    for group, active in _groups(lines, bodies, flat, shape) if flat.size else ():
        for start in range(0, group.size if active else 0, step):
            part = group[start:start + step]
            yield part, active, np.unravel_index(part, shape)


def _means(axes, lines, bodies, flat, shape, order, values):
    """For each batch of supports: arithmetic means across the first axis of ``order`` in series along it.

    A permeability whose share of the support is not above that of a slab as thin as the band of a closed period is
    not there. The share is a volume, so it does not depend on how the bodies are divided.
    """
    for part, active, indices in _batches(lines, bodies, flat, shape):
        axial, area = _weights(lines, indices, active, order, len(values))
        least = sum(drawn_tol(axis.length) / (right - left)[i] for axis, (left, right), i in zip(axes, lines, indices))
        held = np.einsum("ni,nim->nm", axial, area) > least[:, None]
        area = np.where(held[:, None], area, 0.)
        filled = area.sum(axis=-1)
        axial = np.where(filled > 0, axial, 0.)
        across = np.where(filled > 0, (area * values).sum(axis=-1), 1.) / np.where(filled > 0, filled, 1.)
        mean = axial.sum(axis=-1) / (axial / across).sum(axis=-1)
        yield part, active, indices, held, np.clip(mean, np.where(held, values, np.inf).min(axis=-1),
                                                   np.where(held, values, -np.inf).max(axis=-1))


def _seen(lines, active, indices, held):
    """Whether the cell sampler takes the centre of each cell for a permeability that the cell holds."""
    centre = [(left[i] + right[i]) / 2 for (left, right), i in zip(lines, indices)]
    painter = np.zeros(len(held), np.int32)
    for body in active:
        painter[np.all([(x >= lo) & (x < hi) for x, lo, hi in zip(centre, body.low, body.high)], axis=0)] = body.number
    return held[np.arange(len(held)), painter]


def _beside(cells, c, size):
    """The H supports that hold a part of one of ``cells``."""
    if size > cells.shape[c]:
        cells = np.concatenate((cells, np.zeros_like(cells.take([0], axis=c))), axis=c)
    return cells | np.roll(cells, 1, axis=c)


def magnetic_cut(grid, pairs):
    """Average the concrete permeabilities of Boxes over the H supports beside each cell that holds two of them.

    ``None`` without such a cell. Bodies of one permeability are one medium, however they are drawn, and a traced
    permeability is one of its own. A cell whose centre lies in a layer too thin to count takes the value around it.
    """
    number: dict = {medium_key(1.): 0}
    values = [1.]
    for _, value in pairs:
        if number.setdefault(medium_key(value), len(number)) == len(values):
            values.append(1. if is_tracer(value) else float(value))
    mu = np.asarray(values)
    axes = _axes(grid)
    bodies = _bodies(grid, axes, [(shape, number[medium_key(value)]) for shape, value in pairs])
    lines = [_support(axis, False) for axis in axes]
    _, cut = _classify(lines, bodies)
    mixed = np.zeros(len(mu), dtype=bool)
    concrete = not any(is_tracer(value) for _, value in pairs) and not any(axis.traced for axis in axes)
    for part, active, indices, held, _ in _means(axes, lines, bodies, np.flatnonzero(cut), cut.shape, (0, 1, 2), mu):
        several = held.sum(axis=1) > 1
        cut.reshape(-1)[part] = several | (concrete & ~_seen(lines, active, indices, held))
        mixed |= held[several].any(axis=0)
    if not cut.any():
        return None
    mixed = frozenset(np.flatnonzero(mixed).tolist())
    if any(axis.traced for axis in axes):
        return MagneticCut(number, mixed, mixed, None)
    around, means = np.zeros(len(mu), dtype=bool), []
    for c in range(3):
        lines = [_support(axis, a == c) for a, axis in enumerate(axes)]
        beside = _beside(cut, c, len(lines[c][0]))
        mean = np.ones(beside.shape)
        for part, _, _, held, value in _means(axes, lines, bodies, np.flatnonzero(beside), beside.shape,
                                              (c, (c + 1) % 3, (c + 2) % 3), mu):
            mean.reshape(-1)[part] = value
            around |= held.any(axis=0)
        means.append((beside, mean))
    return MagneticCut(number, mixed, frozenset(np.flatnonzero(around).tolist()), tuple(means))


def smoothed_mu(cut, cells, dtype):
    """The three permeabilities ``cells`` that the cell values give, with the means of a :class:`MagneticCut`."""
    out = []
    for (beside, mean), cell in zip(cut.means, cells):
        pads = tuple((0, n - m) for n, m in zip(cell.shape, beside.shape))
        mean = np.pad(mean, pads, mode="edge").astype(np.promote_types(np.float32, dtype))
        out.append(jnp.where(np.pad(beside, pads, mode="edge"), mean, cell).astype(dtype))
    return tuple(out)
