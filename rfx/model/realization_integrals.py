"""Reduce the fill fractions and open areas already formed by the solver.

Equal-material unions are partitioned by their minimum signed-distance owner.
Exact Box supports use their dual subintervals in place of the preliminary node fill.
"""
from typing import Any
from weakref import ReferenceType

import numpy as np


_stores: dict[int, tuple[ReferenceType, dict[str, Any]]] = {}


def quantities(grid, *, create=False):
    import weakref
    owner = getattr(grid, "dx_arr", grid)
    key = id(owner)
    found = _stores.get(key)
    if found is not None and found[0]() is owner:
        return found[1]
    if not create:
        return {}
    store: dict[str, Any] = {}
    _stores[key] = weakref.ref(owner, lambda ref: _stores.pop(key, None)), store
    return store


def begin(sim, grid, *, shapes=(), conformal_shapes=(), smoothing=None, conformal=None):
    from rfx.geometry.cross_section import section_entries
    store = quantities(grid, create=True)
    if conformal is not None:
        store["conformal"] = conformal
    if smoothing is not None:
        store["smoothing"] = (2 if smoothing == "full_tensor" else 3 if smoothing == "kottke_pec"
                              else int(bool(smoothing)))
    if shapes and store.get("smoothing") == 2:
        from rfx.core.jax_utils import is_tracer
        from rfx.geometry.box_content import is_exact_box
        boxes = [shape for shape, _ in shapes]
        if (not grid.periodic_axes and not getattr(grid, "is_2d", False)
                and all(is_exact_box(s) for s in boxes)
                and not any(is_tracer(x) for s in boxes for x in (*s.corner_lo, *s.corner_hi))):
            store["exact_boxes"] = {id(s) for s in boxes if _separate_box(s, boxes)}
    owners = {id(entry.shape): i for i, entry in enumerate(section_entries(sim, grid))}
    store.setdefault("owners", {}).update({id(shape): owners[id(shape)]
        for shape in (*[s for s, _ in shapes], *conformal_shapes) if id(shape) in owners})


def _weights(grid, component, *, face=False):
    """Clip the primal/dual integration cells to the physical domain."""
    x, y, z = _axis_weights(grid, component, face=face)
    return x * y * z


def _separate_box(shape, group):
    """Overlapping or touching members need a union verdict."""
    from rfx.geometry.csg import Box
    return all(isinstance(other, Box) and any(
        shape.corner_hi[a] < other.corner_lo[a] or other.corner_hi[a] < shape.corner_lo[a]
        for a in range(3)) for other in group if other is not shape)


def _box_dual_extents(grid, shape):
    """Integrate exact Box content over the physical halves of the node supports."""
    from rfx.geometry.cell_table.nodes import _axis_node_positions
    extents = []
    for a, axis in enumerate("xyz"):
        d = np.asarray(grid.cells(a), dtype=float)
        lo = getattr(grid, f"pad_{axis}_lo")
        end = len(d) - 1 - getattr(grid, f"pad_{axis}_hi")
        nodes = _axis_node_positions(d, lo)[lo:end + 1]
        left = nodes - np.r_[0., d[lo:end]] / 2
        right = nodes + np.r_[d[lo:end], 0.] / 2
        inside = np.minimum(right, shape.corner_hi[a]) - np.maximum(left, shape.corner_lo[a])
        extents.append(float(np.sum(np.maximum(inside, 0.))))
    return tuple(extents)


def _line_extents(fraction, axis_weights):
    """Per-axis fill integral, averaged over the transverse samples that reach full fill.

    Along each axis, every line with a fully filled sample inside the domain is
    an interior line of the shape; its integral of f is weighted by the
    transverse cell area of the line.
    """
    f = np.asarray(fraction, dtype=float)
    extents: list[float | None] = []
    for a, w in enumerate(axis_weights):
        b, c = (axis_weights[k] for k in range(3) if k != a)
        across = b * c
        interior = np.any((f >= 1.) & (w > 0), axis=a, keepdims=True) & (across > 0)
        area = np.where(interior, across, 0.)
        total = float(np.sum(area))
        extents.append(float(np.sum(np.sum(f * w, axis=a, keepdims=True) * area)) / total
                       if total > 0 else None)
    return tuple(extents)


def _axis_weights(grid, component, *, face=False):
    result = []
    for a, axis in enumerate("xyz"):
        d = np.asarray(grid.cells(a), dtype=float)
        lo, hi = getattr(grid, f"pad_{axis}_lo"), getattr(grid, f"pad_{axis}_hi")
        periodic = axis in getattr(grid, "periodic_axes", "")
        end = len(d) - hi - (not periodic)
        w = np.zeros_like(d)
        w[lo:end] = d[lo:end]
        dual = (a != component) if not face else a == component
        if dual:
            from rfx._internal._grid_metric import dual_spacings_from_cells
            w = dual_spacings_from_cells(np.r_[w[-1] if periodic else 0., w])[1:]
        if face and a == component:
            w = (w > 0).astype(float)
        result.append(w.reshape(tuple(len(w) if b == a else 1 for b in range(3))))
    return result


def host_owner(sdf, index=0, owner=None, union=None):
    """Partition concrete samples without adding device operands or tracing."""
    from rfx.core.jax_utils import is_tracer
    if is_tracer(sdf) or is_tracer(union):
        return None
    if union is None:
        return np.zeros(np.shape(sdf), dtype=np.int32)
    if owner is not None:
        np.copyto(owner, index, where=np.asarray(sdf) < np.asarray(union))
    return owner


def capture(grid, shapes, fraction, owner, component, *, face=False, group=None, volume=True, extents=True):
    """Reduce one fill to the volumes and sizes of the bodies in it.

    ``group`` names the bodies whose union is judged together, where a call reports one of them. ``volume`` and
    ``extents`` choose what the call sets.
    """
    from rfx.core.jax_utils import is_tracer
    from rfx.geometry.csg import Box
    store = quantities(grid)
    if owner is None or not store or is_tracer(fraction) or any(is_tracer(grid.cells(a)) for a in range(3)):
        return
    ids = store.get("owners", {})
    if not any(id(s) in ids for s in shapes):
        return
    group = tuple(ids[id(s)] for s in (shapes if group is None else group) if id(s) in ids)
    for key in group:
        store.setdefault("groups", {})[key] = group
    axis_weights = _axis_weights(grid, component, face=face)
    weights = axis_weights[0] * axis_weights[1] * axis_weights[2]
    values = np.asarray(fraction) * weights
    reference = None
    if face:
        from rfx.model.realization_reference_area import drawn_open_fractions
        reference = drawn_open_fractions(grid, shapes, component)
    for index, shape in enumerate(shapes):
        if id(shape) not in ids:
            continue
        selected = np.asarray(owner) == index
        total = float(np.sum(np.where(selected, values, 0.)))
        key = ids[id(shape)]
        if not face and isinstance(shape, Box):
            if component == 3 and id(shape) in store.get("exact_boxes", ()):
                sizes = _box_dual_extents(grid, shape)
                total = float(np.prod(sizes))
            elif len(shapes) == 1 or (not grid.periodic_axes and _separate_box(shape, shapes)):
                sizes = _line_extents(np.where(selected, fraction, 0.), axis_weights)
            else:
                sizes = None
            if extents and sizes is not None:
                store.setdefault("extents", {}).setdefault(key, {})[component] = sizes
        if not volume:
            continue
        store.setdefault("open" if face else "filled", {}).setdefault(key, {})[component] = total
        if face and reference is not None:
            store.setdefault("drawn_open", {}).setdefault(key, {})[component] = float(
                np.sum(np.where(selected, reference * weights, 0.)))
            deviation = float(np.max(np.where(selected & (weights > 0),
                np.abs(np.asarray(fraction)-reference), 0.)))
            store.setdefault("owner_deviation", {})[key] = max(
                store.get("owner_deviation", {}).get(key, 0.), deviation)
        if not face:
            occupied = selected & (np.asarray(fraction) > 0)
            faces = store.setdefault("smoothed_continued", {}).setdefault(key, {})
            for a, axis in enumerate("xyz"):
                for side, word in enumerate(("lo", "hi")):
                    depth = getattr(grid, f"pad_{axis}_{word}")
                    if depth:
                        region = [slice(None)] * 3
                        region[a] = slice(-depth, None) if side else slice(0, depth)
                        if occupied[tuple(region)].any():
                            faces[2*a+side] = True


def read_rows(rows, grid, sim):
    from dataclasses import replace
    from rfx.geometry.composite import entry_labels
    geometry = getattr(sim, "_geometry", ())
    labels = entry_labels(sim)
    store = quantities(grid) or {}
    result = []
    for row in rows:
        if row.label.startswith("geometry["):
            index = labels.index(row.label)
            if row.family == "material" and "continued" in store:
                row = replace(row, continued_faces=tuple(
                    f"{'xyz'[face//2]}-{'hi' if face%2 else 'lo'}"
                    for face in store["continued"].get(index, ())))
            volume = store.get("filled", {}).get(index)
            area = store.get("open", {}).get(index)
            group = store.get("groups", {}).get(index, (index,))
            if volume:
                filled = volume.get(3, float(np.mean(list(volume.values()))))
                drawn = _drawn_volume(geometry[index].shape) if index < len(geometry) else None
                row = replace(row, filled_volume_m3=filled, declared_volume_m3=drawn,
                              volume_equivalent_length_m=float(np.cbrt(filled)),
                              volume_miss_percent=None if not drawn else 100*(float(np.cbrt(filled/drawn))-1),
                              model="smoothed fill; union owner partition")
                reference = (_drawn_union_volume([geometry[k].shape for k in group])
                             if all(k < len(geometry) for k in group) else None)
                if reference is not None and reference > 0:
                    total = sum(values.get(3, float(np.mean(list(values.values()))))
                                for k in group if (values := store.get("filled", {}).get(k)))
                    row = replace(row, integral_comparison=("filled volume", reference, total, 3))
                else:
                    row = replace(row, status="not judged: no reference")
                extents = store.get("extents", {}).get(index, {})
                samplings = [extents[3]] if 3 in extents else [extents[c] for c in range(3) if c in extents]
                if (row.family == "material" and samplings
                        and all(s[a] is not None for s in samplings for a in range(3))):
                    row = replace(row, filled_extents_m=tuple(
                        float(np.mean([s[a] for s in samplings])) for a in range(3)))
                row = replace(row, continued_faces=tuple(
                    f"{'xyz'[face//2]}-{'hi' if face%2 else 'lo'}" for face in
                    sorted(store.get("smoothed_continued", {}).get(index, ()))))
            if area:
                row = replace(row, open_area_m2=tuple(area.get(a, 0.) for a in range(3)),
                              model="conformal open faces; union owner partition")
                drawn = store.get("drawn_open", {}).get(index)
                declared = sum((drawn or {}).values())
                if declared > 0:
                    realized = sum(area.values())
                    cell = float(np.mean([a.cell_size_m for a in row.axes]))
                    row = replace(row, declared_area_m2=declared, realized_area_m2=realized,
                        declared_area_equivalent_length_m=float(np.sqrt(declared)),
                        area_equivalent_length_m=float(np.sqrt(realized)),
                        area_miss_percent=100*(float(np.sqrt(realized/declared))-1),
                        area_miss_cells=(float(np.sqrt(realized))-float(np.sqrt(declared)))/cell,
                        max_owner_deviation=store["owner_deviation"][index])
                    group_declared = sum(sum(store["drawn_open"][k].values()) for k in group)
                    group_realized = sum(sum(store["open"][k].values()) for k in group)
                    row = replace(row, integral_comparison=(
                        "summed open area", group_declared, group_realized, 2))
                else:
                    row = replace(row, status="not judged: no reference")
        result.append(row)
    return tuple(result)


def _drawn_volume(shape):
    from rfx.geometry.csg import Box, Sphere, Cylinder
    if isinstance(shape, Box):
        return float(np.prod(np.asarray(shape.corner_hi)-np.asarray(shape.corner_lo)))
    if isinstance(shape, Sphere):
        return float(4*np.pi*shape.radius**3/3)
    if isinstance(shape, Cylinder):
        return float(np.pi*shape.radius**2*shape.height)
    return None


def _drawn_union_volume(shapes):
    """Closed-form union of Boxes, or disjoint analytic primitive volumes."""
    from rfx.geometry.csg import Box
    if all(isinstance(s, Box) for s in shapes):
        nodes = [np.unique([edge[a] for s in shapes for edge in (s.corner_lo, s.corner_hi)])
                 for a in range(3)]
        centres = np.meshgrid(*[(n[:-1]+n[1:])/2 for n in nodes], indexing="ij", sparse=True)
        occupied = np.zeros(tuple(len(n)-1 for n in nodes), dtype=bool)
        for s in shapes:
            occupied |= ((centres[0] >= s.corner_lo[0]) & (centres[0] < s.corner_hi[0]) &
                         (centres[1] >= s.corner_lo[1]) & (centres[1] < s.corner_hi[1]) &
                         (centres[2] >= s.corner_lo[2]) & (centres[2] < s.corner_hi[2]))
        weights = np.diff(nodes[0])[:, None, None]*np.diff(nodes[1])[None, :, None]*np.diff(nodes[2])[None, None, :]
        return float(np.sum(weights*occupied))
    volumes = [_drawn_volume(s) for s in shapes]
    if any(v is None for v in volumes):
        return None
    for i, first in enumerate(shapes):
        lo, hi = first.bounding_box()
        for second in shapes[i+1:]:
            other_lo, other_hi = second.bounding_box()
            if all(min(hi[a], other_hi[a]) > max(lo[a], other_lo[a]) for a in range(3)):
                return None
    return sum(volumes)
