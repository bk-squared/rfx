"""Hand a cut edge of a very lossy body from the complex-permittivity law back to its cells.

The law of :mod:`rfx.geometry._lossy_edges` is the closer one up to a loss tangent near 10 and
the farther one above it, on every mesh tried. Its share falls from 1 at a loss tangent of 6.4
to 0 at 12.8, where the lossless smoothed permittivity and the mean conductivity of the four
cells around the edge remain. The loss tangent is taken at the frequency of the law. Between
the two the reciprocals of the complex permittivities are mixed. The energy that an edge stores
and loses at a given electric flux is then linear in the share. Mixing the conductivities
instead would pass through a loss larger than that of either rule.
"""

from contextlib import nullcontext

import jax
import jax.numpy as jnp

from rfx.core.jax_utils import is_tracer
from rfx.core.yee import edge_mean_components, permittivity_without_lumped, volume_cells
from rfx.geometry._lossy_edges import loss_factor_per_sigma
from rfx.geometry._smoothing_media import medium_keys
from rfx.geometry.rasterize_grid import unpadded_high_walls
from rfx.model.materials import electric_cell_sizes

LAW_ALONE = 6.4


def share_of(tangent):
    """Smootherstep in log2 of the loss tangent, from 1 at 6.4 to 0 at 12.8."""
    t = jnp.minimum(jnp.log2(jnp.maximum(tangent, LAW_ALONE) / LAW_ALONE), 1.0)
    return 1.0 - t**3 * (t * (6.0 * t - 15.0) + 10.0)


def _over_edges(grid, cells, periodic):
    return edge_mean_components(cells, periodic, high_wall=unpadded_high_walls(grid),
                                cell_sizes=electric_cell_sizes(grid))


def cell_conductivity(grid, materials, periodic):
    """Mean conductivity of the four cells around every edge, without lumped loads and films."""
    return _over_edges(grid, volume_cells(materials, "sigma"), periodic)


def faded(share, law, cell, freq):
    """``(eps, sigma)`` of every edge: the law's at share 1 and the cells' at share 0, to the last bit."""
    z = loss_factor_per_sigma(freq)

    def reciprocal(eps, sigma):
        size = eps**2 + (sigma * z) ** 2
        return eps / size, sigma * z / size

    def one(w, eps, sigma, cell_eps, cell_sigma):
        cell_eps, cell_sigma = cell_eps.astype(eps.dtype), cell_sigma.astype(sigma.dtype)
        a, b = (w * x + (1.0 - w) * y for x, y in zip(reciprocal(eps, sigma), reciprocal(cell_eps, cell_sigma)))
        size = a**2 + b**2
        mixed = (a / size).astype(eps.dtype), (b / size / z).astype(sigma.dtype)
        return tuple(jnp.where(w == 1, x, jnp.where(w == 0, y, m))
                     for x, y, m in zip((eps, sigma), (cell_eps, cell_sigma), mixed))

    return tuple(zip(*(one(*edge) for edge in zip(share, *law, *cell, strict=True))))


def law_share(build, pairs, sigmas, edges, grid, materials, freq, periodic, *, traced_build):
    """The law's share on every edge, or None where no medium is lossy enough to need one.

    An edge follows the most lossy medium that it holds, or that the four cells around it hold.
    ``build`` and ``edges`` are the edge rule and the result of :func:`lossy_edges`. The fill
    of an edge beside a curved face can be slightly negative and counts as well.
    """
    z = loss_factor_per_sigma(freq)
    keys = medium_keys(pairs, sigmas)
    lossy = {k: s * z / e for (_, e), s, k in zip(pairs, sigmas, keys, strict=True)
             if is_tracer(s) or s != 0}
    strong = {k: t for k, t in lossy.items() if is_tracer(t) or t > LAW_ALONE}
    if not strong:
        return None
    on_host = any(map(is_tracer, sigmas)) and not traced_build
    held_eps = _over_edges(grid, jnp.where(volume_cells(materials, "sigma") > 0,
                                           permittivity_without_lumped(materials), 0.0), periodic)
    tangent = [jnp.where(e > 0, z * s / jnp.where(e > 0, e, 1.0), 0.0)
               for s, e in zip(cell_conductivity(grid, materials, periodic), held_eps, strict=True)]
    for key, value in strong.items():
        if len(lossy) == 1:
            fill = edges.sigma
        else:
            with jax.ensure_compile_time_eval() if on_host else nullcontext():
                fill = build(pairs, tuple(float(k == key) for k in keys), keys).sigma
        tangent = [jnp.maximum(t, jnp.where(jnp.abs(f) > 1e-7, value, 0.0))
                   for t, f in zip(tangent, fill, strict=True)]
    return tuple(share_of(t) for t in tangent)
