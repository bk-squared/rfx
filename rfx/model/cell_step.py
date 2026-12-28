"""Which step each cell of a smoothed model allows: the parts of its E edges and H faces, and its own eigenvalue."""

from __future__ import annotations

from functools import reduce

import numpy as np

C0 = 299792458.0
ROOT_TOLERANCE = 1e-6


def edge_shares(xp, eps, needs, widths, grid, periodic):
    """Permittivity of every live E edge over the mean ``needs`` of the cells around it, ``inf`` on a clamped edge."""
    from rfx.boundaries.pec import resolve_wall_faces
    from rfx.core.drives import mode_field_axes
    from rfx.core.yee import edge_mean_components
    from rfx.geometry.rasterize_grid import unpadded_high_walls

    pec, _ = resolve_wall_faces(grid, periodic)
    means = edge_mean_components(needs, periodic, high_wall=unpadded_high_walls(grid),
                                 cell_sizes=(*widths, None)[:3], array_module=xp)
    shares = {}
    for c in mode_field_axes(getattr(grid, "mode", "3d"))[0]:
        rows = eps[c] / means[c]
        for a, letter in enumerate("xyz"):
            if a != c and grid.shape[a] > 1 and not periodic[a]:
                rows = xp.moveaxis(rows, a, 0)
                dead = xp.full_like(rows[:1], xp.inf)
                rows = xp.concatenate((dead if f"{letter}_lo" in pec else rows[:1], rows[1:-1],
                                       dead if f"{letter}_hi" in pec else rows[-1:]))
                rows = xp.moveaxis(rows, 0, a)
        shares[c] = rows
    return shares


def face_shares(xp, faces, cells, widths, grid, periodic, *, halves=False):
    """The inverse permeability that each cell takes from its low and its high H face along every axis.

    A face splits its own between its two cells in the ratio of theirs, ``cells``. The parts add up to the magnetic
    energy whatever the ratio, so a step that suits every cell suits the model. In a drawing of whole cells each
    part is the cell's own. ``halves`` gives both cells of a cut face the value of the face instead, which certifies
    every model without a permeability or permittivity below 1. A clamped face takes no part.
    """
    from rfx.boundaries.pec import resolve_wall_faces
    from rfx.core.drives import mode_field_axes

    pec, _ = resolve_wall_faces(grid, periodic)
    widths, own, shares = (*widths, None)[:3], 1. / cells, {}
    for a in mode_field_axes(getattr(grid, "mode", "3d"))[1]:
        size, along = grid.shape[a], [1] * 3
        along[a] = size
        here = xp.ones(along) if widths[a] is None else widths[a].reshape(along)
        behind = xp.roll(here, 1, axis=a)
        mean = (here * own + behind * xp.roll(own, 1, axis=a)) / (here + behind)
        if size > 1 and not periodic[a]:
            rows, cell = xp.moveaxis(mean, a, 0), xp.moveaxis(own, a, 0)
            mean = xp.moveaxis(xp.concatenate((cell[:1], rows[1:-1], cell[-2:-1])), 0, a)
        part = xp.moveaxis(1. / (faces[a] * mean), a, 0)
        if size > 1 and not periodic[a]:
            lit = [float(f"{'xyz'[a]}_{side}" not in pec) for side in ("lo", "hi")]
            part = xp.concatenate((lit[0] * part[:1], part[1:-1], lit[1] * part[-1:]))
        low, high = (xp.moveaxis(v, 0, a) for v in (part, xp.roll(part, -1, axis=0)))
        pair = own * low, own * high
        if halves:
            face = 1. / faces[a]
            pair = tuple(xp.where((v == 0) | (abs(v - 1.) < 1e-5), own * v, f)
                         for v, f in ((low, face), (high, xp.roll(face, -1, axis=a))))
        shares[a] = pair
    return shares


def cell_permeability(xp, shares, rates):
    """The permeability of a cell that needs no longer step than its H ``shares``.

    A derivative along one axis acts on the two other components, so ``rates``, the curl budget per axis, weigh the
    larger of those two. The weights are of order one: a compiled quotient of two budgets of 1e23 can overflow.
    """
    worst, total = {a: xp.maximum(*pair) for a, pair in shares.items()}, sum(rates)
    need = 0.
    for a, rate in enumerate(rates):
        need = need + rate / total * reduce(xp.maximum, [v for b, v in worst.items() if b != a] or list(worst.values()))
    return 1. / need


def _cell_growth(where, ratio, shares, sizes, grid):
    """The largest eigenvalue of curl curl over ``ratio`` and ``shares`` in each cell of ``where``, in 1/m^2."""
    axes = sorted(shares)
    nodes = [(where[:, a], (where[:, a] + 1) % grid.shape[a]) for a in range(3)]
    slope = [np.zeros(len(where)) if grid.shape[a] == 1 else 1. / sizes[a][where[:, a]] for a in range(3)]
    curl, tiny = np.zeros((len(where), 2 * len(axes), 12)), np.finfo(np.float32).tiny
    for row, b in enumerate(axes):
        for side, end in np.ndindex(2, 2):
            weight = np.sqrt(shares[b][side][tuple(where.T)])
            for c, a in (((b + 2) % 3, (b + 1) % 3), ((b + 1) % 3, (b + 2) % 3)):
                if c not in ratio:
                    continue
                at = [nodes[t][0] for t in range(3)]
                at[b], at[a] = nodes[b][side], nodes[a][end]
                column = 4 * c + (2 * side + end if b < a else 2 * end + side)
                curl[:, 2 * row + side, column] = ((1 if (a - b) % 3 == 1 else -1) * (2 * end - 1) * weight
                                                   * slope[a] / np.sqrt(np.maximum(ratio[c][tuple(at)], tiny)))
    return np.linalg.eigvalsh(curl @ curl.transpose(0, 2, 1))[:, -1]


def refined_product(eps, mu, shares, local, sizes, step, grid, periodic):
    """Judge the cells beside an edge that fails :func:`rfx.model.pole_stability._products` by the eigenvalue of the cell itself.

    A quarter of a cell's volume belongs to each of its twelve edges and a half to each of its six faces, so the
    energies of the model are sums over its cells, and no eigenvalue of the model exceeds the largest of a cell.
    The simple rule pairs the smallest permittivity around a cell with its smallest permeability, also where their
    fields do not act on each other: normal E and normal H of a layer. Returns permittivity times permeability of
    an equal uniform cell, ``inf`` where the simple rule passes.
    """
    needs = local if mu is None else local / mu
    ratio, wanted = edge_shares(np, eps, needs, sizes, grid, periodic), np.zeros(grid.shape, dtype=bool)
    for c, values in ratio.items():
        low = values * (1. + ROOT_TOLERANCE) < float(step)**2
        for a in range(3):
            low = low if a == c else low | np.roll(low, -1, axis=a)
        wanted |= low
    for a in range(3):
        if grid.shape[a] > 1 and not periodic[a]:
            np.moveaxis(wanted, a, 0)[-1] = False
    product = np.full(grid.shape, np.inf)
    cells = np.argwhere(wanted)
    for start in range(0, len(cells), 20000):
        where = cells[start:start + 20000]
        at = tuple(where.T)
        product[at] = local[at] * needs[at] / (.5 * C0**2 * _cell_growth(where, ratio, shares, sizes, grid))
    return product
