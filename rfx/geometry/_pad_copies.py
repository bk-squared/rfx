"""Materials copied into the absorber pads, on NumPy or JAX arrays."""

from typing import Any

import numpy as np

from rfx.core.jax_utils import with_values


def extend_pads(xp, arrays, resonant: Any, order: Any, *, statics, pads):
    """The copies of :func:`rfx.geometry.rasterize_grid.extend_cpml_pad_materials`, axis by axis."""
    plx, phx, ply, phy, plz, phz = pads
    carried_masks = len(arrays) > statics
    poleish = held = resonant

    def _vacuum(where):
        e, s, m, *kerr = (a[where] for a in arrays[:statics])
        empty = (e == 1.0) & (s == 0.0) & (m == 1.0)
        return empty & (kerr[0] == 0.0) if kerr else empty

    def _relaxing(where):
        poles = arrays[statics][where]
        for mask in arrays[statics + 1:]:
            poles = poles | mask[where]
        return poles if held is None else poles & ~held[where]

    if carried_masks and order is None:
        everywhere = np.s_[:, :, :]
        order = (~_vacuum(everywhere) | _relaxing(everywhere)).astype(xp.int32)

    def _fill(arrays, sources, src, dst):
        nonlocal held
        blocked = None if held is None else held[src] | held[dst]
        if held is not None:
            held = with_values(xp, held, dst, blocked)
        return [with_values(xp, a, dst, src if i < statics or blocked is None else xp.where(blocked, a[dst], src))
                for i, (a, src) in enumerate(zip(arrays, sources))]

    def _extend_lo(arrays, poleish, pad_lo, lo_src, lo_dst):
        nonlocal order
        if pad_lo <= 0:
            return arrays, poleish
        arrays = _fill(arrays, [a[lo_src] for a in arrays], lo_src, lo_dst)
        if carried_masks:
            order = with_values(xp, order, lo_dst, order[lo_src])
        if poleish is not None:
            poleish = with_values(xp, poleish, lo_dst, poleish[lo_src])
        return arrays, poleish

    def _extend_hi(arrays, poleish, n, pad_lo, pad_hi,
                   outer_sl, inner_sl, dst_sl):
        nonlocal order
        if pad_hi <= 0:
            return arrays, poleish
        sources = [a[outer_sl] for a in arrays]
        if n - pad_lo - pad_hi >= 2:
            free = True if poleish is None else ~poleish[inner_sl]
            use_inner = _vacuum(outer_sl) & ~_vacuum(inner_sl) & free
            taken = use_inner
            if carried_masks:
                inner = _relaxing(inner_sl)
                later = order[inner_sl] > order[outer_sl]
                taken = inner & later if held is None else inner & later & ~held[outer_sl]
                use_inner = xp.where(inner, taken, use_inner & ~_relaxing(outer_sl))
                later = later if held is None else later & ~held[inner_sl]
                order = with_values(xp, order, outer_sl, xp.where(later, order[inner_sl], order[outer_sl]))
            sources = [xp.where(use_inner if i < statics else taken, a[inner_sl], src)
                       for i, (a, src) in enumerate(zip(arrays, sources))]
            arrays = [with_values(xp, a, outer_sl, src) for a, src in zip(arrays, sources)]
            if poleish is not None:
                poleish = with_values(xp, poleish, outer_sl, poleish[outer_sl] & ~use_inner)
        arrays = _fill(arrays, sources, outer_sl, dst_sl)
        if carried_masks:
            order = with_values(xp, order, dst_sl, order[outer_sl])
        if poleish is not None:
            poleish = with_values(xp, poleish, dst_sl, poleish[outer_sl])
        return arrays, poleish


    arrays, poleish = _extend_lo(
        arrays, poleish, plx, np.s_[plx:plx + 1, :, :], np.s_[:plx, :, :])
    nx = arrays[0].shape[0]
    arrays, poleish = _extend_hi(
        arrays, poleish, nx, plx, phx,
        np.s_[nx - phx - 1:nx - phx, :, :],
        np.s_[nx - phx - 2:nx - phx - 1, :, :],
        np.s_[nx - phx:nx, :, :],
    )


    arrays, poleish = _extend_lo(
        arrays, poleish, ply, np.s_[:, ply:ply + 1, :], np.s_[:, :ply, :])
    ny = arrays[0].shape[1]
    arrays, poleish = _extend_hi(
        arrays, poleish, ny, ply, phy,
        np.s_[:, ny - phy - 1:ny - phy, :],
        np.s_[:, ny - phy - 2:ny - phy - 1, :],
        np.s_[:, ny - phy:ny, :],
    )


    arrays, poleish = _extend_lo(
        arrays, poleish, plz, np.s_[:, :, plz:plz + 1], np.s_[:, :, :plz])
    nz = arrays[0].shape[2]
    arrays, poleish = _extend_hi(
        arrays, poleish, nz, plz, phz,
        np.s_[:, :, nz - phz - 1:nz - phz],
        np.s_[:, :, nz - phz - 2:nz - phz - 1],
        np.s_[:, :, nz - phz:nz],
    )

    return tuple(arrays)
