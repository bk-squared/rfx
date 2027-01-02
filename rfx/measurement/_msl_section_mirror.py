"""The whole section of a strip that a magnetic wall halves."""

from dataclasses import replace
from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np


def mirror_indices(half, count):
    """Half-section nodes and cells at the whole section's, and the sign of an odd component on cells.

    The wall holds the first or the last node. Of ``count`` stored cells the last lies beyond the last node,
    and so it does in the whole section.
    """
    middle = count - 1
    away = np.abs(np.arange(2 * count - 1) - middle)
    cells = np.r_[np.arange(middle)[::-1], np.arange(middle), middle]
    sign = np.r_[-np.ones(middle), np.ones(middle), 0.]
    if half == 'lo':
        return away, cells, sign
    return middle - away, np.r_[middle - 1 - cells[:-1], middle], np.r_[-sign[:-1], 0.]


def _whole_absorber(section, nodes, cells):
    """The profiles over the whole width, stored as those of its lower face."""
    axis, count = section.span['width_axis'], section.eps.shape[1]

    def spread(family, index):
        lo, hi = (getattr(family, f'{axis}_{side}') for side in ('lo', 'hi'))
        whole = {}
        for key, still in (('b', 0.), ('c', 0.), ('kappa', 1.)):
            values = np.full(count, still)
            for side, face in (('lo', lo), ('hi', hi)):
                depth = int(getattr(section.grid, f'pad_{axis}_{side}'))
                if depth:
                    part = slice(0, depth) if side == 'lo' else slice(-depth, None)
                    values[part] = np.asarray(getattr(face, key), dtype=float)[part]
            whole[key] = values[index]
        return family._replace(**{f'{axis}_lo': lo._replace(**whole)})

    magnetic = np.where(np.arange(len(cells)) == len(cells) - 1, count - 1, cells)
    return spread(section.parameters, nodes)._replace(magnetic=spread(section.parameters.magnetic, magnetic))


def whole_section(section):
    """Unfold the operands about the wall. The port already states the whole strip's width and impedance."""
    half = section.span['half']
    if half is None:
        return section
    count = section.eps.shape[1]
    nodes, cells, _ = mirror_indices(half, count)
    electric, magnetic = (nodes, cells, nodes), (cells, nodes, cells)

    def unfold(value, places):
        library = np if isinstance(value, np.ndarray) else jnp
        return library.stack([value[c][index] for c, index in enumerate(places)])

    axis, middle, span = section.span['width_axis'], count - 1, dict(section.span)
    reach = span['w_hi'] if half == 'lo' else middle - span['w_lo']
    span.update(half=None, w_centre=middle, w_substrate=middle, w_lo=middle - reach, w_hi=middle + reach)
    width = section.widths[0][cells]
    differences = section.differences
    if differences:
        (dual, dual_z), (primal, primal_z) = differences
        dual = dual[nodes]
        dual[middle] = width[middle]
        differences = (dual, dual_z), (primal[cells], primal_z)
    grid = SimpleNamespace(**{f'pad_{axis}_lo': len(nodes), f'pad_{axis}_hi': 0,
                              'pad_z_lo': section.grid.pad_z_lo, 'pad_z_hi': section.grid.pad_z_hi})
    return replace(section, span=span, grid=grid, widths=(width, section.widths[1]), differences=differences,
                   parameters=_whole_absorber(section, nodes, cells), pec=unfold(section.pec, electric),
                   conductor_edges=unfold(section.conductor_edges, electric), eps=unfold(section.eps, electric),
                   sigma=unfold(section.sigma, electric), mu=unfold(section.mu, magnetic),
                   ratios=(unfold(section.ratios[0], electric), unfold(section.ratios[1], magnetic)), half=half)


def whole_fields(half, fields):
    """Unfold ``(e_width, e_z, h_width, h_z)`` over the last two axes: tangential H is odd about the wall."""
    if half is None:
        return fields
    nodes, cells, sign = mirror_indices(half, fields[0].shape[-2])
    ew, ez, hw, hz = fields
    odd = sign[:, None]
    return ew[..., cells, :] * odd, ez[..., nodes, :], hw[..., nodes, :], hz[..., cells, :] * odd
