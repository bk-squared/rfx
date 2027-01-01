"""Keep the volumes and open areas that a run solves for each drawn body, and put them into its size rows.

The fill of averaged dielectrics is divided in :mod:`rfx.model.realization_fill`. An open area belongs to the
conductor nearest to it.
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


def recording(grid):
    """Whether the fills of this grid's bodies are read for a report."""
    return bool(quantities(grid))


def begin(sim, grid, *, shapes=(), conformal_shapes=(), smoothing=None, conformal=None):
    from rfx.geometry.composite import added_object, drawn_entry
    from rfx.geometry.cross_section import section_entries
    store = quantities(grid, create=True)
    if conformal is not None:
        store["conformal"] = conformal
    if smoothing is not None:
        store["smoothing"] = (2 if smoothing == "full_tensor" else 3 if smoothing == "kottke_pec"
                              else int(bool(smoothing)))
    if shapes:
        from rfx.geometry.box_content import is_exact_box
        store["curved"] = [shape for shape, _ in shapes if not is_exact_box(shape)]
    entries = section_entries(sim, grid)
    drawn = {id(entry.shape): i for i, entry in enumerate(entries)}
    store.setdefault("owners", {}).update({id(shape): drawn[id(shape)]
        for shape in (*[s for s, _ in shapes], *conformal_shapes) if id(shape) in drawn})
    if shapes:
        added = {id(drawn_entry(entry)): added_object(entry) for entry in sim._geometry}
        store["shared"] = len(set(map(id, added.values()))) < len(added)
        numbers = [store["owners"].get(id(shape), -1) for shape, _ in shapes]
        store["media"] = [(n, shape, _medium(sim, entries[n].material_name if n >= 0 else None, eps))
                          for n, (shape, eps) in zip(numbers, shapes, strict=True)]


def _medium(sim, name, eps):
    """What two bodies must share for the later one to leave the size of the earlier one alone."""
    from rfx.geometry.smoothing import medium_key
    if name is None:
        return (medium_key(eps),)
    held = sim._resolve_material(name)
    return (medium_key(eps), medium_key(held.sigma), medium_key(held.mu_r), medium_key(held.chi3),
            name if held.debye_poles or held.lorentz_poles else None)


def _face_weights(grid, component):
    """The area of each cell face inside the domain."""
    from rfx._internal._grid_metric import dual_spacings_from_cells
    result = np.ones((1, 1, 1))
    for a, axis in enumerate("xyz"):
        d = np.asarray(grid.cells(a), dtype=float)
        lo, hi = getattr(grid, f"pad_{axis}_lo"), getattr(grid, f"pad_{axis}_hi")
        periodic = axis in getattr(grid, "periodic_axes", "")
        w = np.zeros_like(d)
        inside = slice(lo, len(d) - hi - (not periodic))
        w[inside] = d[inside]
        if a == component:
            w = (dual_spacings_from_cells(np.r_[w[-1] if periodic else 0., w])[1:] > 0).astype(float)
        result = result * w.reshape(tuple(len(w) if b == a else 1 for b in range(3)))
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


def capture(grid, shapes, fraction, owner, component, *, face=False, drawn=None):
    """Reduce one fill, or one table of open ``face`` shares, to the bodies in it.

    ``drawn`` holds the declared bodies where the solver joined them into ``shapes``.
    """
    from rfx.core.jax_utils import is_tracer
    store = quantities(grid)
    if owner is None or not store or is_tracer(fraction) or any(is_tracer(grid.cells(a)) for a in range(3)):
        return
    ids = store.get("owners", {})
    if not any(id(s) in ids for s in (shapes if drawn is None else drawn)):
        return
    if not face:
        from rfx.model.realization_fill import record_fill
        record_fill(store, grid, shapes, fraction, owner, component, drawn)
        return
    from rfx.model.realization_reference_area import drawn_open_fractions
    group = tuple(ids[id(s)] for s in shapes if id(s) in ids)
    for key in group:
        store.setdefault("groups", {})[key] = group
    weights = _face_weights(grid, component)
    values = np.asarray(fraction) * weights
    reference = drawn_open_fractions(grid, shapes, component)
    for index, shape in enumerate(shapes):
        if id(shape) not in ids:
            continue
        selected = np.asarray(owner) == index
        key = ids[id(shape)]
        store.setdefault("open", {}).setdefault(key, {})[component] = float(np.sum(np.where(selected, values, 0.)))
        if reference is not None:
            store.setdefault("drawn_open", {}).setdefault(key, {})[component] = float(
                np.sum(np.where(selected, reference * weights, 0.)))
            deviation = float(np.max(np.where(selected & (weights > 0),
                np.abs(np.asarray(fraction)-reference), 0.)))
            store.setdefault("owner_deviation", {})[key] = max(
                store.get("owner_deviation", {}).get(key, 0.), deviation)


def read_rows(rows, grid, sim):
    from dataclasses import replace
    from rfx.geometry.composite import entry_labels
    from rfx.model.realization_withheld import (
        AVERAGED, NEAR_CURVED, NO_REFERENCE, REPLACED, REPLACED_BESIDE, SHARED, close_to_curved, replaced)
    geometry = [entry.shape for entry in getattr(sim, "_geometry", ())]
    depth = None
    if getattr(grid, "is_2d", False):
        from rfx.geometry.cross_section import section_entries
        geometry = [entry.shape for entry in section_entries(sim, grid)]
        depth = float(grid.cells(2)[0])
    geometry = [_in_domain(shape, grid) for shape in geometry]
    labels = entry_labels(sim)
    store = quantities(grid) or {}
    media = store.get("media", ())
    mixed = close_to_curved(grid, media) if store.get("smoothing") == 2 else ()
    over = replaced(grid, media, (2,) if depth is not None else ())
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
            by, lost = over.get(index, ((), False))
            if row.family == "material" and store.get("shared"):
                row = replace(row, status=SHARED, model=AVERAGED)
            elif volume and (index in mixed or lost):
                row = replace(row, status=NEAR_CURVED if index in mixed else
                              REPLACED + _names(labels, by), model=AVERAGED)
            elif volume:
                filled = _node_or_mean(volume)
                own = store.get("drawn", {}).get(index)
                drawn = (_node_or_mean(own) if own else
                         _drawn_volume(geometry[index], depth) if index < len(geometry) else None)
                row = replace(row, model=AVERAGED)
                if not by:
                    row = replace(row, filled_volume_m3=filled, declared_volume_m3=drawn,
                                  volume_equivalent_length_m=float(np.cbrt(filled)),
                                  volume_miss_percent=None if not drawn else 100*(float(np.cbrt(filled/drawn))-1))
                extents = store.get("extents", {}).get(index, {})
                samplings = [extents[3]] if 3 in extents else [extents[c] for c in range(3) if c in extents]
                if (row.family == "material" and samplings
                        and all(s[a] is not None for s in samplings for a in range(3))):
                    row = replace(row, filled_extents_m=tuple(
                        float(np.mean([s[a] for s in samplings])) for a in range(3)))
                shares = [store.get("drawn", {}).get(k) for k in group]
                reference = (sum(_node_or_mean(share) for share in shares) if all(shares) else
                             _drawn_union_volume([geometry[k] for k in group], depth)
                             if all(k < len(geometry) for k in group) else None)
                if any(k in over for k in group):
                    if row.filled_extents_m is None:
                        row = replace(row, status=REPLACED + _names(labels, by) if by else REPLACED_BESIDE)
                elif reference is not None and reference > 0:
                    total = sum(_node_or_mean(values) for k in group if (values := store.get("filled", {}).get(k)))
                    row = replace(row, integral_comparison=(
                        ("filled volume", reference, total, 3) if depth is None else
                        ("filled section area", reference / depth, total / depth, 2)))
                else:
                    row = replace(row, status=NO_REFERENCE)
                faces = sorted(store.get("smoothed_continued", {}).get(index, ()))
                mat = sim._resolve_material(sim._geometry[index].material_name) if faces and index < len(geometry) else None
                if mat is None or not (mat.debye_poles or mat.lorentz_poles):
                    row = replace(row, continued_faces=tuple(
                        f"{'xyz'[face//2]}-{'hi' if face%2 else 'lo'}" for face in faces))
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


def _names(labels, numbers):
    return ", ".join(labels[k] for k in numbers if k >= 0) or "another body"


def _node_or_mean(values):
    """The node sample of a volume where a run has one, else the mean of its three components."""
    return values.get(3, float(np.mean(list(values.values()))))


def _in_domain(shape, grid):
    """The part of a rod between the ends of the domain; None for another curved body that a wall cuts.

    A Box is returned as drawn: its content inside the domain is formed with the fill.
    """
    from dataclasses import replace
    from rfx.geometry.csg import Cylinder, Sphere
    if type(shape) not in (Cylinder, Sphere):
        return shape
    low, high = shape.bounding_box()
    center, height = list(shape.center), None
    for a, axis in enumerate("xyz"):
        if a == 2 and getattr(grid, "is_2d", False):
            continue
        length, slack = float(grid.domain[a]), 1e-9 * float(np.max(np.asarray(grid.cells(a), dtype=float)))
        below, above, periodic = float(low[a]), float(high[a]), axis in getattr(grid, "periodic_axes", "")
        if above - below <= length + slack and (periodic or (below >= -slack and above <= length + slack)):
            continue
        if type(shape) is Sphere or shape.axis != axis:
            return None
        below, above = (below, below + length) if periodic else (max(below, 0.), min(above, length))
        center[a], height = (below + above) / 2, above - below
    return shape if height is None else replace(shape, center=tuple(center), height=height)


def _drawn_volume(shape, depth=None):
    """The volume of a drawn body, or None; a two-dimensional model holds a layer of this ``depth`` of its section."""
    from rfx.geometry.csg import Box, Sphere, Cylinder
    if depth is not None:
        if isinstance(shape, Box):
            return float(np.prod(np.asarray(shape.corner_hi)[:2]-np.asarray(shape.corner_lo)[:2])) * depth
        if isinstance(shape, Cylinder) and shape.axis == "z":
            return float(np.pi*shape.radius**2) * depth
        return None
    if isinstance(shape, Box):
        return float(np.prod(np.asarray(shape.corner_hi)-np.asarray(shape.corner_lo)))
    if isinstance(shape, Sphere):
        return float(4*np.pi*shape.radius**3/3)
    if isinstance(shape, Cylinder):
        return float(np.pi*shape.radius**2*shape.height)
    return None


def _drawn_union_volume(shapes, depth=None):
    """Closed-form union of Boxes, or disjoint analytic primitive volumes."""
    from rfx.geometry.csg import Box
    if depth is None and all(isinstance(s, Box) for s in shapes):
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
    volumes = [_drawn_volume(s, depth) for s in shapes]
    if any(v is None for v in volumes):
        return None
    for i, first in enumerate(shapes):
        lo, hi = first.bounding_box()
        for second in shapes[i+1:]:
            other_lo, other_hi = second.bounding_box()
            if all(min(hi[a], other_hi[a]) > max(lo[a], other_lo[a]) for a in range(3)):
                return None
    return sum(volumes)
