"""Refine uncertain pole patterns using only data from the same cell."""

from typing import NamedTuple

import numpy as np


class Hosts(NamedTuple):
    selected: object
    eps: object
    sigma: object
    mu: object
    x0: int
    nx: int
    maps: tuple = ()


def passive_cover(eps, mu, low, high, poles, debye, dt, bound):
    """Strict sufficient condition at z=-1 for passive centered ADE terms."""
    if not (np.isfinite(high) and high >= low):
        return False
    row = np.asarray([[eps, low, mu, bound]], dtype=np.float64)
    return bool(_covered(row, poles, (), debye, dt)[0])


def _covered(rows, poles, corners, debye, dt):
    """``passive_cover`` for each row (eps, sigma, mu, curl bound, then damping and strength of each mapped pole)."""
    if (not (np.isfinite(dt) and dt > 0 and np.all(np.isfinite(debye)))
            or any(de < 0 or tau <= 0 for de, tau in debye)):
        return np.zeros(len(rows), dtype=bool)
    eps, sigma, mu, bound = rows[:, :4].T
    good = np.all(np.isfinite(rows[:, :4]), axis=1) & (eps > 0) & (mu > 0) & (bound >= 0) & (sigma >= 0)
    load = dt**2 * bound / np.where(good, mu, 1.)
    columns = {int(index): 4 + 2 * k for k, (index, _) in enumerate(corners)}
    for index, (omega, damping, strength) in enumerate(poles):
        if index in columns:
            damping, strength = rows[:, columns[index]:columns[index] + 2].T
        gap = 4. - (omega * dt)**2
        finite = np.isfinite(omega) & np.isfinite(damping) & np.isfinite(strength)
        good &= finite & ((strength == 0) | ((gap > 0) & (damping >= 0) & (strength > 0)))
        load = load + (strength * dt**2 / gap if gap > 0 else 0.)
    return good & (load < (1. - 2.**-16) * eps)


def _near(width, n, wrap):
    d = np.atleast_1d(np.asarray(width, dtype=np.float64))
    if d.size == n - 1 and not wrap:
        d = np.append(d, d[-1])
    if d.size != n:
        raise ValueError("pole stability: occupied axes and cell sizes do not align")
    left, right = np.roll(d, 1), np.roll(d, -1)
    if not wrap:
        left[0], right[-1] = d[0], d[-1]
    return np.minimum(np.minimum(left, right), d)


def actual_rows(blocks, widths, periodic, constant, poles, corners, readers, member, debye, dt):
    """Enumerate distinct realized rows that ``passive_cover`` leaves open, in bounded tiles, never an extrema product."""
    from rfx.model.pole_stability import C0

    for index, block in enumerate(blocks):
        mask = np.asarray(block.selected, dtype=bool)
        shape = mask.shape
        extent = (int(block.nx), *shape[1:])
        near = tuple(_near(w, extent[a], periodic[a]) for a, w in enumerate(widths))
        columns = tuple(np.broadcast_to(np.asarray(v), shape)
                        for pair in block.maps for v in pair[:2])
        if not readers:
            material = tuple(np.broadcast_to(np.asarray(v), shape)
                             for v in (block.eps, block.sigma, block.mu))
        for start in range(0, mask.size, 8192):
            stop = min(start + 8192, mask.size)
            active = np.flatnonzero(mask.flat[start:stop])
            if not active.size:
                continue
            xyz = np.unravel_index(start + active, shape)
            if readers:
                values = [np.asarray(a)[active] for a in readers[index](start, stop, member)]
            else:
                values = [a[xyz] for a in material]
            metric = np.zeros(active.size, np.float64)
            if near:
                for axis, widths_a in enumerate(near):
                    indices = xyz[axis] + (int(block.x0) if axis == 0 else 0)
                    metric += C0**2 / widths_a[indices]**2
            else:
                metric.fill(constant)
            table = np.column_stack([*values, metric, *(a[xyz] for a in columns)])
            rows, first, counts = np.unique(table, axis=0, return_index=True, return_counts=True)
            open_rows = ~_covered(rows, poles, corners, debye, dt)
            rows, first, counts = rows[open_rows], first[open_rows], counts[open_rows]
            for row, at, size in zip(rows, first, counts):
                eps, sigma, mu, local = row[:4]
                selected = poles.copy()
                positions = []
                for k, (pole_index, _) in enumerate(corners):
                    selected[int(pole_index), 1:] = row[4 + 2*k:6 + 2*k]
                    centres = block.maps[k][2]
                    pos = tuple(np.asarray(c)[i[at]] for c, i in zip(centres, xyz))
                    positions.append((pole_index, pos))
                yield eps, sigma, mu, local, int(size), selected, tuple(positions)


def loaded_cells(materials):
    """The cells as a loaded edge reads them, or nothing without a stamp."""
    from rfx.core.yee import cell_totals
    if getattr(materials, "eps_r_lumped", None) is None and getattr(materials, "sigma_lumped", None) is None:
        return ()
    return (materials._replace(eps_r=cell_totals(materials, "eps_r"), sigma=cell_totals(materials, "sigma"),
                               eps_r_lumped=None, sigma_lumped=None),)


def _concrete(value):
    """The concrete value under an eager trace (jvp, grad), else the value."""
    from rfx.core.jax_utils import is_tracer
    from rfx.materials.relative_strength import RelativeStrength

    if isinstance(value, RelativeStrength):
        return RelativeStrength(value.reference, _concrete(value.value)).si
    if not is_tracer(value):
        return value
    concrete = value.to_concrete_value()
    return value if concrete is None else concrete


def _is_abstract(value):
    from rfx.core.jax_utils import is_tracer
    return is_tracer(_concrete(value))


def passive_debye(record):
    """Concrete Debye poles with delta_eps >= 0, tau > 0 and a concrete sigma_low >= 0."""
    values = [_concrete(record.sigma_low)] + [_concrete(v) for p in record.debye for v in p]
    if any(_is_abstract(v) for v in values):
        return False
    sigma, *flat = (float(v) for v in values)
    return sigma >= 0 and all(de >= 0 and tau > 0 for de, tau in zip(flat[::2], flat[1::2]))
