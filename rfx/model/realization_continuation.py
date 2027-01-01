"""Host-only ownership metadata following the absorber's material selection.

``continued`` names the absorber faces behind which a body owns any cell, for
readers that rebuild the layers. ``seen_continued`` names those where it owns a
cell that no metal fills inside the walls, for the check of a half-space.
``metal_planes`` holds the metal cells of each last absorber plane there.
"""
import numpy as np


def retain_continuation(sim, grid, geometry_masks, eps_r, sigma, mu_r, pole_mask, chi3=None, carried=(), metal=None):
    from rfx.core.jax_utils import is_tracer
    pads = [(getattr(grid, f"pad_{a}_lo"), getattr(grid, f"pad_{a}_hi")) for a in "xyz"]
    masks = dict(geometry_masks or ())
    if not masks or not any(lo or hi for lo, hi in pads):
        return
    if any(is_tracer(a) for a in (eps_r, sigma, mu_r, pole_mask, chi3, *carried, *masks.values())):
        return
    owner = np.full(grid.shape, -1, dtype=np.int32)
    for index, entry in enumerate(sim._geometry):
        if id(entry) in masks:
            np.copyto(owner, index, where=np.asarray(masks[id(entry)]))
    vacuum = (np.asarray(eps_r) == 1) & (np.asarray(sigma) == 0) & (np.asarray(mu_r) == 1)
    if chi3 is not None:
        vacuum &= np.asarray(chi3) == 0
    pole = np.zeros(grid.shape, dtype=bool) if pole_mask is None else np.array(pole_mask, dtype=bool, copy=True)
    held, order = pole.copy(), owner.copy()
    relaxing = np.zeros(grid.shape, dtype=bool)
    for mask in carried:
        relaxing |= np.asarray(mask)
    relaxing &= ~pole

    def fill(src, dst):
        relaxing[dst] = np.where(held[src] | held[dst], relaxing[dst], relaxing[src])
        order[dst], held[dst] = order[src], held[src] | held[dst]
        for array in (owner, vacuum, pole):
            array[dst] = array[src]

    for axis, (lo, hi) in enumerate(pads):
        def slab(start, end):
            region = [slice(None)] * 3
            region[axis] = slice(start, end)
            return tuple(region)

        if lo:
            fill(slab(lo, lo + 1), slab(0, lo))
        if hi:
            n = grid.shape[axis]
            outer, inner = slab(n-hi-1, n-hi), slab(n-hi-2, n-hi-1)
            if n-lo-hi >= 2:
                cut = vacuum[outer] & vacuum[inner] & ~relaxing[inner] & (owner[outer] < 0)
                owner[outer] = np.where(cut, owner[inner], owner[outer])
                later = order[inner] > order[outer]
                use_inner = vacuum[outer] & ~vacuum[inner] & ~pole[inner] & ~relaxing[outer]
                use_inner = np.where(relaxing[inner], later & ~held[outer], use_inner)
                order[outer] = np.where(later & ~held[inner], order[inner], order[outer])
                for array in (owner, vacuum, relaxing, pole):
                    array[outer] = np.where(use_inner, array[inner], array[outer])
            fill(outer, slab(n-hi, n))
    inner = [slice(lo, n - hi - 1) if n - lo - hi > 1 and "xyz"[a] not in getattr(grid, "periodic_axes", "")
             else slice(None) for a, (n, (lo, hi)) in enumerate(zip(grid.shape, pads))]
    continued, metal_planes = {}, {}
    seen: dict = {}
    metal = None if metal is None or is_tracer(metal) else np.asarray(metal)
    for axis, (lo, hi) in enumerate(pads):
        for side, depth in enumerate((lo, hi)):
            if depth:
                region = [slice(None)] * 3
                region[axis] = slice(-depth, None) if side else slice(0, depth)
                for index in np.unique(owner[tuple(region)]):
                    if index >= 0:
                        continued.setdefault(int(index), []).append(2*axis+side)
                last = list(inner)
                last[axis] = -1 if side else 0
                plane = owner[tuple(last)]
                if metal is not None:
                    metal_planes[axis, "hi" if side else "lo"] = np.array(metal[tuple(last)])
                    plane = plane[~metal[tuple(last)]]
                for index in np.unique(plane):
                    if index >= 0:
                        seen.setdefault(int(index), []).append(2*axis+side)
    from rfx.model.realization_integrals import quantities
    quantities(grid, create=True).update(continued=continued, seen_continued=seen, metal_planes=metal_planes)
