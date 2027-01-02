"""Host coordinate rules for a declared periodic axis, of equal or unequal cells."""
from __future__ import annotations

import math

from rfx._internal._grid_metric import node_tie_tol
from rfx._traced_check import traced_check


def interval_coordinates(grid, axis, start, end):
    """Keep interval endpoints unwrapped; refuse an unsupported seam crossing."""
    if "xyz"[axis] not in getattr(grid, "periodic_axes", ""):
        return start, end
    from rfx.core.jax_utils import is_tracer
    traced = is_tracer(start) or is_tracer(end)
    def validate(start, end):
        if traced:
            start, end = float(start), float(end)
        return _checked_interval(grid, axis, start, end)
    result = traced_check("periodic geometry", "interval seam", validate,
                          start, end, ordered=True)
    return (start, end) if traced else result


def _checked_interval(grid, axis, start, end):
    length = float(grid.domain[axis])
    tol = 8 * math.ulp(length)
    lo, hi = sorted((float(start), float(end)))
    if not math.isfinite(lo + hi) or lo < -tol or hi > length + tol:
        raise ValueError(
            f"periodic axis {'xyz'[axis]!r}: interval [{start}, {end}] m "
            f"crosses the seam of period L={length} m; split the interval "
            "into declarations inside [0, L].")
    return tuple(0.0 if -tol <= x < 0 else length if length < x <= length + tol
                 else x for x in (start, end))


def plane_coordinate(grid, axis, coordinate):
    """Identify the seam plane before a nearest-plane distance check."""
    if "xyz"[axis] not in getattr(grid, "periodic_axes", ""):
        return coordinate
    grid.index_of(axis, coordinate)
    length, last = float(grid.domain[axis]), float(grid.cells(axis)[-1])
    tie = 0. if grid.is_constant(axis) else node_tie_tol(coordinate, last)
    return coordinate - length if coordinate > length - last / 2 + tie else coordinate


def interval_indices(grid, start, end):
    """Two corner indices; constant axes are planes, nonzero spans are intervals."""
    if hasattr(grid, "interval_to_indices"):
        return grid.interval_to_indices(start, end)
    from rfx.nonuniform import position_to_index
    if not getattr(grid, "periodic_axes", ""):
        return position_to_index(grid, start), position_to_index(grid, end)
    from rfx.model.graded_grid import unwrapped_index
    corners = [list(start), list(end)]
    spans = {a: interval_coordinates(grid, a, start[a], end[a])
             for a in range(3) if "xyz"[a] in grid.periodic_axes and start[a] != end[a]}
    indices = [list(position_to_index(grid, point)) for point in corners]
    for axis, span in spans.items():
        for result, value in zip(indices, span):
            result[axis] = unwrapped_index(grid, axis, value)
    return tuple(tuple(result) for result in indices)


def periodic_shape(grid, shape):
    """Identify Box planes and validate directed filaments; fills may cross."""
    if not getattr(grid, "periodic_axes", ""):
        return shape
    from dataclasses import replace
    from rfx.geometry.csg import Box
    from rfx.core.jax_utils import is_tracer
    if isinstance(shape, Box):
        lo, hi = list(shape.corner_lo), list(shape.corner_hi)
        for a in range(3):
            if not (is_tracer(lo[a]) or is_tracer(hi[a])) and lo[a] == hi[a]:
                lo[a] = hi[a] = plane_coordinate(grid, a, lo[a])
        return replace(shape, corner_lo=tuple(lo), corner_hi=tuple(hi))
    points = getattr(shape, "points", None)
    if points is not None and float(shape.radius) < min(first_cell(grid, a) for a in range(3)) / 2:
        for p, q in zip(points, points[1:]):
            for a in range(3):
                if p[a] == q[a]:
                    plane_coordinate(grid, a, p[a])
                else:
                    interval_coordinates(grid, a, p[a], q[a])
        return shape
    return shape


def first_cell(grid, axis):
    """The first cell of an axis; of an unequal period the smallest, which does not depend on where the period starts."""
    cells = grid.cells(axis)
    return float(min(cells) if "xyz"[axis] in getattr(grid, "periodic_axes", "") else cells[0])


def host_cells(grid, axis):
    """Cell widths of an axis, from the host copy where there is one: under jit the solver's store is a tracer."""
    exact = grid._axis_exact(axis) if hasattr(grid, "_axis_exact") else None
    return grid.cells(axis) if exact is None else exact


def _largest_cell(grid):
    """The largest cell over all axes. A traced axis counts with twice its nominal cells, else with its declared length.

    None where neither is known.
    """
    import numpy as np
    from rfx.core.jax_utils import is_tracer
    from rfx.model.graded_admission import nominal_cells
    if not hasattr(grid, "cells"):
        return None
    largest = []
    for axis in range(3):
        widths = host_cells(grid, axis)
        if is_tracer(widths):
            nominal = nominal_cells(grid, axis, padded=True)
            widths = (2 * nominal if nominal is not None else
                      None if grid.domain is None else grid.domain[axis])
            if widths is None or is_tracer(widths) or not np.all(np.asarray(widths) > 0):
                return None
        largest.append(float(np.max(widths)))
    return max(largest)


def cell_bound(grid, nominal_h_max=None):
    """A length that no cell passes, for telling which bodies can meet; infinite where nothing tells one."""
    from rfx.core.jax_utils import is_tracer
    largest = _largest_cell(grid)
    if largest is None and nominal_h_max is not None:
        return 2. * float(nominal_h_max)
    if largest is None:
        domain = getattr(grid, "domain", None)
        return float("inf") if domain is None or any(map(is_tracer, domain)) else float(max(domain))
    return largest


def _seam_reach(grid):
    """Three of the largest cells: beyond any point outside the cell that smoothing and conformal readers sample."""
    largest = _largest_cell(grid)
    return None if largest is None else 3 * largest


def drawn_tol(length):
    """Metre band of a drawn end on an axis of ``length``: 2.4e-7 of it, four roundings of a float32 at its far end."""
    return 2.**-22 * length


def seamless(grid, shapes):
    """Extend each Box and axial Cylinder that spans a whole period past both ends of the cell.

    The images of such a body meet face to face, and a face inside the union is no surface.
    The nearest-face rule would still take its normal there and miss the body's real faces.
    A traced Box is carried on only where its bounds are ones that ``_fill_image_range`` admits.
    """
    from dataclasses import replace
    from rfx.core.jax_utils import is_tracer
    from rfx.geometry.csg import Box, Cylinder
    from rfx.model.realization_integrals import quantities
    reach = _seam_reach(grid) if getattr(grid, "periodic_axes", "") else None
    if reach is None:
        return list(shapes)

    def spans(axis, start, end, extent=None):
        if "xyz"[axis] not in grid.periodic_axes or is_tracer(grid.domain[axis]):
            return None
        length = float(grid.domain[axis])
        margin = length + 2 * reach
        if is_tracer(start) or is_tracer(end):
            import jax.numpy as jnp
            tol, middle = drawn_tol(length), (start + end) / 2
            whole = ((end - start >= length - tol) & (start >= -length - tol) & (end <= 2 * length + tol)
                     & (middle >= -tol) & (middle <= length + tol))
            return jnp.where(whole, jnp.minimum(start, -margin), start), jnp.where(whole, jnp.maximum(end, length + margin), end)
        start, end = float(start), float(end)
        extent = end - start if extent is None else float(extent)
        return None if extent < length - drawn_tol(length) else (
            min(start, -margin), max(end, length + margin))

    def extended(shape):
        if type(shape) is Box:
            lo, hi = list(shape.corner_lo), list(shape.corner_hi)
            for axis in range(3):
                ends = spans(axis, lo[axis], hi[axis])
                if ends is not None:
                    lo[axis], hi[axis] = ends
            changed = any(new is not old for new, old in zip((*lo, *hi), (*shape.corner_lo, *shape.corner_hi)))
            return replace(shape, corner_lo=(lo[0], lo[1], lo[2]), corner_hi=(hi[0], hi[1], hi[2])) if changed else shape
        if type(shape) is Cylinder and not is_tracer(shape.height):
            axis = "xyz".index(shape.axis)
            centre, half = shape.center[axis], float(shape.height) / 2
            if is_tracer(centre) and not is_tracer(grid.domain[axis]):
                length = float(grid.domain[axis])
                centre = length / 2 if float(shape.height) >= length - drawn_tol(length) else centre
            centre = centre if is_tracer(centre) else float(centre)
            ends = spans(axis, centre - half, centre + half, shape.height)
            if ends is not None:
                centres = list(shape.center)
                centres[axis] = (ends[0] + ends[1]) / 2
                return replace(shape, center=(centres[0], centres[1], centres[2]), height=ends[1] - ends[0])
        return shape

    result = [extended(shape) for shape in shapes]
    store = quantities(grid)
    owners = store.get("owners", {})
    for old, new in zip(shapes, result):
        if new is not old and id(old) in owners:
            owners[id(new)] = owners[id(old)]
            store.setdefault("seamless", []).append(new)
    return result


def joined_rods(grid, shapes):
    """``(body to realize, whether pieces joined)`` per shape: an axial Cylinder gives the rod it belongs to.

    Pieces of one axis and radius that meet end to end, also through a period, share an end face inside the
    metal, which is no surface. Each pair that touches is judged by itself, and a rod is a chain of such pairs, so
    neither the order of declaration nor a further piece elsewhere decides what joins. Ends, axes and radii are
    compared within :func:`drawn_tol`, so a drawn gap below it closes. A shape that joins no other stays as
    ``seamless`` returns it.
    """
    from dataclasses import replace
    from rfx.core.jax_utils import is_tracer
    from rfx.geometry.csg import Cylinder
    result = [(seamless(grid, [s])[0] if isinstance(s, Cylinder) else s, False) for s in shapes]
    rods = []
    periodic = getattr(grid, "periodic_axes", "")
    for index, shape in enumerate(shapes):
        if type(shape) is Cylinder and not any(map(is_tracer, (*shape.center, shape.radius, shape.height))):
            centre, radius, height = [float(v) for v in shape.center], float(shape.radius), float(shape.height)
            axis = "xyz".index(shape.axis)
            if height > 0 and radius > 0:
                rods.append((axis, centre, radius, centre[axis] - height / 2, centre[axis] + height / 2, index))

    def coaxial(p, q):
        def apart(a):
            d, length = abs(p[1][a] - q[1][a]), float(grid.domain[a])
            d = abs(d - round(d / length) * length) if "xyz"[a] in periodic else d
            return d > drawn_tol(length)
        return p[0] == q[0] and all(
            abs(p[2] - q[2]) <= drawn_tol(grid.domain[a]) and not apart(a) for a in range(3) if a != p[0])

    def touching(p, q):
        """The periods that move ``q`` so that it meets ``p``, or None."""
        if not coaxial(p, q):
            return None
        axis, length = p[0], float(grid.domain[p[0]])
        tol = drawn_tol(length)
        first = math.ceil((p[3] - q[4] - tol) / length) if "xyz"[axis] in periodic else 0
        return first if q[3] + first * length - p[4] <= tol and p[3] - q[4] - first * length <= tol else None

    rods.sort(key=lambda r: (r[0], r[3], r[4], r[2], r[1]))
    while rods:
        chain, reached = [(rods.pop(0), 0)], 0
        while reached < len(chain):
            piece, moved = chain[reached]
            reached += 1
            for other in list(rods):
                periods = touching(piece, other)
                if periods is not None:
                    rods.remove(other)
                    chain.append((other, moved + periods))
        if len(chain) == 1:
            continue
        axis = chain[0][0][0]
        length = float(grid.domain[axis])
        lo = min(p[3] + n * length for p, n in chain)
        hi = max(p[4] + n * length for p, n in chain)
        for piece, _ in chain:
            centres = list(shapes[piece[5]].center)
            centres[axis] = (lo + hi) / 2
            rod = replace(shapes[piece[5]], center=tuple(centres), height=hi - lo)
            result[piece[5]] = (seamless(grid, [rod])[0], True)
    return result


def _fill_image_range(grid, shape, axis, *, closed_footprint=False, padding=0.):
    """Static image indices whose declared bounds meet the base period.

    An unpadded concrete zero-width closed footprint on a multiple of the period represents one rim at node 0.
    Of a body with one cross-section along the axis, an image that covers the cell and every reader's reach
    beyond it stands for all.
    Of a traced one all three images do, so its bounds may lie outside [-L, 2L].
    """
    from rfx.core.jax_utils import is_tracer
    from rfx.geometry.csg import Box, Cylinder, declared_bounds
    bounds = declared_bounds(shape)
    if bounds is None:
        return (-1, 0, 1)
    lo, hi = bounds[0][axis], bounds[1][axis]
    length = float(grid.domain[axis])
    if is_tracer(lo) or is_tracer(hi):
        import numpy as np
        reach = _seam_reach(grid)
        covers = None if reach is None else (length + 2 * reach) * (1 - 2.**-20)

        def validate(a, b):
            if covers is not None and a <= -covers and b >= length + covers:
                return
            if isinstance(shape, Box) and a == b:
                raise ValueError(
                    f"periodic axis {'xyz'[axis]!r}: a zero-thickness Box is a "
                    f"plane and needs a concrete coordinate; bounds [{a}, {b}] m, L={length} m")
            dtypes = [np.asarray(x).dtype for x in (a, b)]
            eps = max((float(np.finfo(d).eps) for d in dtypes if np.issubdtype(d, np.inexact)), default=0.)
            tol = 8 * eps * length
            if not np.isfinite(a + b) or a < -length - tol or b > 2 * length + tol:
                raise ValueError(
                    f"periodic axis {'xyz'[axis]!r}: fill bounds [{a}, {b}] m "
                    f"must lie inside [-L, 2L] for traced bounds; L={length} m")
            middle = 0.5 * (float(a) + float(b))
            if middle < -tol or middle > length + tol:
                raise ValueError(
                    f"periodic axis {'xyz'[axis]!r}: traced fill bounds [{a}, {b}] m "
                    f"have their midpoint m={middle} m outside [0, L]; L={length} m. "
                    "Shift the shape by a whole period so its midpoint lies in [0, L]. "
                    "This also refuses some declarations that read correctly, for "
                    "example [-9.77, 0.1] mm with L = 10 mm; the same shift admits them.")
        traced_check("periodic geometry", "fill bounds", validate, lo, hi, ordered=True)
        return (-1, 0, 1)
    if not closed_footprint and (type(shape) is Box or type(shape) is Cylinder and shape.axis == "xyz"[axis]):
        reach = _seam_reach(grid)
        if reach is not None:
            reach = max(reach, padding)
            first, last = math.ceil((float(lo) + reach) / length), math.floor((float(hi) - reach) / length) - 1
            if first <= last:
                return (min(max(0, first), last),)
    lo, hi = float(lo) - padding, float(hi) + padding
    if closed_footprint:
        def period_quotient(x):
            q = float(x) / length
            nearest = round(q)
            return nearest if abs(q - nearest) <= 8 * math.ulp(max(1., abs(q))) else q
        first = math.floor(period_quotient(lo))
        return range(first, max(math.ceil(period_quotient(hi)), first + 1))
    return range(math.floor(float(lo) / length),
                 math.floor(float(hi) / length) + 1)


def periodic_mask(grid, shape, coords, *, sample=None, axes=None,
                  closed_footprint=False, axis_samplers=None):
    """Union a fill's images using its existing coordinate sampler.

    Separable axis masks are folded before their Cartesian product is built,
    retaining a thin Box's nearest sample on the complete image lattice.
    On unequal cells the lattice reaches one image further on both sides, so
    that the cells beside the seam are known to the thin rule.
    Composites retain that convention for each child. Other containment
    samplers stream and fold one image axis at a time.
    No array has the product of two image counts. Non-periodic calls retain
    their original sampler and coordinates.

    ``axis_samplers`` = three callables, one per axis, each mapping that axis's
    coordinate line to a 1-D mask, for a ``sample`` that is their outer
    product (a Box). The union over the image lattice of an outer product is
    the outer product of the per-axis unions, so the images are folded one
    axis at a time: the cost is the SUM of the image counts, not their
    product. A Box declared 2 m wide on two periodic axes of 0.75 mm took
    1602 s through the nested fold below (2667 x 2667 whole-grid samples).
    """
    from rfx.core.jax_utils import is_tracer
    import jax.numpy as jnp
    import numpy as np
    components = getattr(shape, '_mask_components', None) if sample is None else None
    separable = getattr(shape, '_axis_masks_on_coords', None) if sample is None else None
    if sample is None:
        sample = getattr(shape, 'mask_on_coords', None)
        if sample is None:
            raise NotImplementedError(
                f"periodic fill for {type(shape).__name__} requires "
                "mask_on_coords(x, y, z); implement that coordinate sampler "
                "instead of only mask(grid).")
    periodic = getattr(grid, 'periodic_axes', '')
    if not periodic:
        return sample(*coords)
    if components is not None:
        result = jnp.zeros(tuple(len(c) for c in coords), dtype=bool)
        for part in components(first_cell(grid, 0)):
            result = result | periodic_mask(
                grid, periodic_shape(grid, part), coords, axes=axes,
                closed_footprint=closed_footprint)
        return result
    images = []
    for a, line in enumerate(coords):
        if 'xyz'[a] in periodic and (axes is None or a in axes):
            ks = _fill_image_range(grid, shape, a, closed_footprint=closed_footprint)
        else:
            ks = (0,)
        images.append(ks)
    if axis_samplers is not None:
        masks = []
        for a, (line, ks) in enumerate(zip(coords, images)):
            folded = None
            for k in ks:
                part = axis_samplers[a](
                    line + k * float(grid.domain[a]) if k else line)
                folded = part if folded is None else folded | part
            masks.append(folded)
        return (masks[0][:, None, None] & masks[1][None, :, None]
                & masks[2][None, None, :])
    if separable is not None:
        expanded = []
        for a, (line, ks) in enumerate(zip(coords, images)):
            xp = jnp if is_tracer(line) else np
            if 'xyz'[a] in periodic and len(line) == grid.shape[a] and not grid.is_constant(a):
                images[a] = ks = range(min(ks) - 1, max(ks) + 2)
            expanded.append(xp.concatenate([line if k == 0 else line + k * float(grid.domain[a])
                                            for k in ks]))
        masks = [m.reshape(len(ks), len(line)).any(axis=0)
                 for m, ks, line in zip(separable(*expanded), images, coords)]
        return jnp.asarray(masks[0][:, None, None] & masks[1][None, :, None]
                           & masks[2][None, None, :])

    def fold(axis, lines):
        if axis == 3:
            return sample(*lines)
        result = None
        for k in images[axis]:
            shifted = list(lines)
            if k:
                shifted[axis] = coords[axis] + k * float(grid.domain[axis])
            part = fold(axis + 1, shifted)
            result = part if result is None else result | part
        return result
    return fold(0, coords)


def _sdf_image_ranges(grid, shape, *, padding=None):
    """Images within a reader's reach of the base period.

    By default, pad every periodic axis by the largest cell over all axes:
    conformal edges reach a full cell, and smoothing samples half a cell
    along a normal that can point along a coarser transverse axis. Uniform
    2-D grids expose a singleton collapsed-axis cell of the same width, so
    including it leaves the maximum over the physical axes unchanged.
    Readers with a wider support may supply their own ``padding``.
    """
    periodic = getattr(grid, 'periodic_axes', '')
    if padding is None and periodic:
        padding = _largest_cell(grid)
        if padding is None:
            padding = max(float(grid.domain[a]) for a in range(3))
    return [_fill_image_range(grid, shape, a, padding=padding)
            if 'xyz'[a] in periodic else (0,) for a in range(3)]


def periodic_sdf(grid, shape, coords, sdf_fn, *, xp, normal_fn=None,
                 return_image=False, exclude_image=None, exclude_where=False,
                 contact_fn=None):
    """Minimum signed distance over fill images, with the winning normal.

    Images are reduced one axis at a time; only base-grid arrays are held.
    Conformal edges reach one full cell outside a body's bounds. The largest
    cell over all axes pads every periodic axis, including on graded grids;
    halo nodes are wrapped copies of physical nodes. This also covers the
    half-cell normal transition sampled by smoothing, even when the normal
    points along a coarser transverse axis.
    The non-periodic call is exactly the original SDF/normal evaluation.
    Optionally retain the winning image's coordinate-shift indices. Outside
    media lookup can exclude that image at selected samples before folding.
    Pass the recursive step explicitly so a closure cycle cannot retain the slab's contact cache.
    """
    images = _sdf_image_ranges(grid, shape)

    def fold(recurse, axis, values, image):
        if axis == 3:
            contact = None if contact_fn is None else contact_fn(shape, image)

            def sample(hit):
                kwargs = {} if hit is None else {'contact': hit}
                distance = sdf_fn(*values, shape, xp=xp, **kwargs)
                normal = None if normal_fn is None else normal_fn(*values, shape, xp=xp, **kwargs)
                return distance, normal

            distance, normal = sample(None) if contact is None else contact.apply(sample)
            if exclude_image is not None:
                excluded = exclude_where
                for k, source in zip(image, exclude_image):
                    excluded = excluded & (k == source)
                distance = xp.where(excluded, xp.inf, distance)
            return distance, normal, image
        best = normal = winner = None
        for k in images[axis]:
            shifted = list(values)
            if k:
                shifted[axis] = coords[axis] + k * float(grid.domain[axis])
            distance, candidate, candidate_image = recurse(recurse, axis + 1, shifted, image + (k,))
            if best is None:
                best, normal, winner = distance, candidate, candidate_image
            else:
                if return_image:
                    assert winner is not None
                    winner = tuple(xp.where(distance < best, k, old)
                                   for k, old in zip(candidate_image, winner))
                if normal_fn is not None:
                    normal = tuple(xp.where(distance < best, n, old)
                                   for n, old in zip(candidate, normal))
                best = xp.minimum(best, distance)
        return best, normal, winner
    distance, normal, image = fold(fold, 0, coords, ())
    if return_image:
        return (distance, image) if normal_fn is None else (distance, normal, image)
    return distance if normal_fn is None else (distance, normal)
