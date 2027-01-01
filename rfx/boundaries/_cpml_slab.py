"""Slab operands and ordered write-back for the single-device CPML update."""

from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp

from rfx.backend import backend_class
from rfx.core.yee import h_neighbor

ALL_FACES = tuple(f"{axis}_{side}" for axis in "xyz" for side in ("lo", "hi"))


class CPMLGridMetadata(NamedTuple):
    """Global static geometry; array operands belong to the shard inputs."""
    cpml_layers: int
    dt: float
    shape: tuple
    cpml_axes: str
    periodic_axes: str
    boundary_depths: tuple
    pad_x_lo: int
    pad_x_hi: int
    pad_y_lo: int
    pad_y_hi: int
    pad_z_lo: int
    pad_z_hi: int
    face_widths: tuple

    def boundary_cell(self, axis, side):
        return self.face_widths[2 * "xyz".index(axis) + (side == "hi")]


def cpml_grid_metadata(grid):
    """Keep global extents/depths without closing over unused mesh arrays.

    Distributed H supplies cached local component means, so h_components
    never reads grid widths. CPMLAxisParams supplies profile/face operands
    through the loop arguments. The legacy profile uses static face widths.
    """
    from rfx.boundaries.depths import grid_face_depths
    return CPMLGridMetadata(
        grid.cpml_layers, float(grid.dt), tuple(grid.shape),
        getattr(grid, "cpml_axes", "xyz"), getattr(grid, "periodic_axes", ""),
        grid_face_depths(grid),
        *(getattr(grid, f"pad_{axis}_{side}", None) for axis in "xyz" for side in ("lo", "hi")),
        tuple(grid.boundary_cell(axis, side) for axis in "xyz" for side in ("lo", "hi")))


def selected_faces(axes, faces):
    faces = frozenset(faces)
    unknown = faces.difference(ALL_FACES)
    if unknown:
        raise ValueError(f"unknown CPML faces: {sorted(unknown)}")
    return frozenset(face for face in faces if face[0] in axes)


def slab_neighbor(arr, axis, depth, lo, forward, boundary=None, *,
                  h_neighbor=h_neighbor, frame=None):
    """Neighbor operand restricted to one face, including its terminal image.

    Match the whole-array forward zero extension or backward H neighbor,
    while slicing before constructing the difference. Boundary images depend
    on the explicit curl boundary; they do not select the active CPML faces.
    """
    size = arr.shape[axis]
    frame_lo, frame_hi = (0, size) if frame is None else frame
    framed = (frame_lo, frame_hi) != (0, size)
    start, stop = ((frame_lo, frame_lo + depth) if lo
                   else (frame_hi - depth, frame_hi))

    def take(begin, end):
        sl = [slice(None)] * 3
        sl[axis] = slice(begin, end)
        return arr[tuple(sl)]

    if forward:
        terminal_hi = stop == frame_hi and (not framed or not lo)
        part = take(start + 1, stop if terminal_hi else stop + 1)
        if terminal_hi:
            pads = [(0, 0)] * 3
            pads[axis] = (0, 1)
            part = jnp.pad(part, pads)
        return part

    if framed:
        view = take(frame_lo, size) if lo else take(0, frame_hi)
        return slab_neighbor(view, axis, depth, lo, False, boundary,
                             h_neighbor=h_neighbor)

    view = arr if (frame_lo, frame_hi) == (0, size) else take(frame_lo, frame_hi)
    frame_size = frame_hi - frame_lo
    if frame_size == 1 and depth == 1:
        return h_neighbor(view, axis, boundary=boundary)

    terminal_lo = start == frame_lo and (not framed or lo)
    part = take(start if terminal_lo else start - 1, stop - 1)

    def terminal(index):
        if frame_size == 1:
            return h_neighbor(view, axis, boundary=boundary)
        at = [slice(None)] * 3
        at[axis] = index
        edge = h_neighbor(view, axis, boundary=boundary, index=tuple(at))
        return jnp.expand_dims(edge, axis)

    if terminal_lo:
        part = jnp.concatenate((terminal(0), part), axis=axis)
    if stop == frame_hi and (not framed or not lo):
        sl = [slice(None)] * 3
        sl[axis] = slice(None, -1)
        part = jnp.concatenate((part[tuple(sl)], terminal(frame_size - 1)), axis=axis)
    return part


def face_windows(shape, depths, frame, periodic, grid):
    """Field/psi windows: only faces declared CPML are windowed.

    A face whose realized pad is zero (PEC, PMC, periodic, 2-D z) gets depth 0
    on every frame. Full frames keep the axis depth on CPML faces; framed faces
    use their realized depth. Psi retains the single-device axis depth; rows
    outside a face's window must not be read or written. A high-pad frame
    (``HighPadFrame``: the array holds pad cells past ``hi``) differs from
    the allocated axis only by that pad, so it keeps the full frame's depth
    and whole psi, with the high window ending at ``hi``.
    """
    high_pad = getattr(frame, "high_pad", False)
    frame = tuple((frame or {}).get(axis, (0, size)) for axis, size in zip("xyz", shape))
    windows, psi_windows, face_depths = {}, {}, {}
    from rfx.boundaries.axes import absorbing_face_depths
    realized = absorbing_face_depths(grid)
    for axis, (size, depth, (lo, hi)) in enumerate(zip(shape, depths, frame)):
        full = (lo, hi) == (0, size)
        padded = high_pad and lo == 0 and hi < size
        if periodic[axis] and not full:
            raise ValueError(f"periodic {'xyz'[axis]} axis requires a full CPML frame")
        for side in ("lo", "hi"):
            face = f"{'xyz'[axis]}_{side}"
            d = min(depth, realized[face])
            if (full or padded) and d:
                d = depth
            sl = [slice(None)] * 3
            psi_sl = [slice(None)] * 3
            if padded and d == depth:
                sl[axis] = slice(0, depth) if side == "lo" else slice(hi - depth, hi)
            elif full and d == depth:
                sl[axis] = slice(None, depth) if side == "lo" else slice(-depth, None)
            else:
                sl[axis] = slice(lo, lo + d) if side == "lo" else slice(hi - d, hi)
                psi_sl[axis] = slice(0, d) if side == "lo" else slice(depth - d, depth)
            windows[face] = tuple(sl)
            psi_windows[face] = tuple(psi_sl)
            face_depths[face] = d
    return frame, windows, psi_windows, face_depths


def owned_psi(new, old, owner):
    """``new`` on the shard that owns the face, ``old`` elsewhere.

    Select once, before the field update reads the value. Reading the unselected
    value there makes XLA compute psi a second time with no order against the E
    update, and on a GPU it then copies the whole tangential E at every step.
    """
    return new if owner is None else jnp.where(owner, new, old)


def store_psi(old, new, window, owner):
    """Select only the active psi rows, leaving identity padding untouched."""
    new = new.astype(old.dtype)
    full = all(sl == slice(None) for sl in window)
    if owner is not None:
        new = jnp.where(owner, new, old if full else old[window])
    if full:
        return new
    starts = tuple(sl.indices(size)[0] for sl, size in zip(window, old.shape))
    return jax.lax.dynamic_update_slice(old, new, starts)


def writeback_form():
    """Choose the write-back with a Python value when the caller is traced."""
    return backend_class().cpml_writeback


@partial(jax.custom_jvp, nondiff_argnums=(0, 1))
def _apply_ordered_slab(windows, separate, field, values, owners):
    """Add the slabs one after another.

    ``separate`` keeps the compiler from merging neighbouring updates: from jaxlib 0.11.2 on it copies the whole
    field between two merged ones (https://github.com/openxla/xla/issues/50977). The derivative rule calls the plain
    form, because in a gradient the separation costs time and saves none on the admitted versions.
    """
    for window, value, owner in zip(windows, values, owners):
        sl = tuple(slice(start, stop) for start, stop in window)
        starts = tuple(window.indices(size)[0] for window, size in zip(sl, field.shape))
        updated = (field[sl] + value).astype(field.dtype)
        if owner is not None:
            updated = jnp.where(owner, updated, field[sl])
        field = jax.lax.dynamic_update_slice(field, updated, starts)
        if separate:
            field = jax.lax.optimization_barrier(field)
    return field


@_apply_ordered_slab.defjvp
def _apply_ordered_slab_jvp(windows, separate, primals, tangents):
    field, values, owners = primals
    d_field, d_values, _ = tangents
    out = _apply_ordered_slab(windows, False, field, values, owners)
    d_out = d_field
    for window, d_value, owner in zip(windows, d_values, owners):
        sl = tuple(slice(start, stop) for start, stop in window)
        d_term = d_value.astype(field.dtype)
        if owner is not None:
            d_term = jnp.where(owner, d_term, 0)
        d_out = d_out.at[sl].add(d_term)
    return out, d_out


def apply_ordered(field, terms):
    """Add slab corrections in production order, including overlap rounding."""
    if writeback_form() == "padded":
        for term in terms:
            sl, value = term[:2]
            owner = term[2] if len(term) == 3 else None
            pads = []
            mask = True
            for axis, (window, size) in enumerate(zip(sl, field.shape)):
                start, stop, _ = window.indices(size)
                pads.append((start, size - stop))
                if start != 0 or stop != size:
                    assert mask is True, "a CPML slab restricts exactly one axis"
                    shape = [1, 1, 1]
                    shape[axis] = size
                    index = jnp.arange(size).reshape(shape)
                    mask = (index >= start) & (index < stop)
            correction = jnp.pad(value, pads)
            if owner is not None:
                mask = mask & owner
            field = jnp.where(mask, (field + correction).astype(field.dtype), field)
        return field
    terms = tuple(terms)
    windows = tuple(tuple(window.indices(size)[:2]
                          for window, size in zip(term[0], field.shape))
                    for term in terms)
    values = tuple(term[1] for term in terms)
    owners = tuple(term[2] if len(term) == 3 else None for term in terms)
    return _apply_ordered_slab(windows, True, field, values, owners)
