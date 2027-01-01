"""Static physical rows and per-face ownership for wall writes.

The x-slab frame bounds a distributed shard's physical rows; a
:class:`HighPadFrame` bounds the physical rows of an array allocated with a
high pad on any axis (``rfx.stepping.vector_pad``).
"""

import jax
import jax.numpy as jnp

from rfx.stepping.scan import _optimization_barrier


class HighPadFrame(dict):
    """``{axis: (0, n_phys)}`` of an array allocated with cells beyond ``n_phys``.

    The cells past ``n_phys`` are padding, not domain: the wall is at row
    ``n_phys - 1`` and an absorber face keeps its allocated depth there.
    """

    high_pad = True


jax.tree_util.register_pytree_node(
    HighPadFrame, lambda f: ((), tuple(sorted(f.items()))), lambda rows, _: HighPadFrame(rows))


def write_plane(field, axis, row, value, when):
    """``field`` with ``value`` on one plane where ``when`` holds, and its own values otherwise.

    The plane is read and written at one index operand, which XLA writes in place.
    With constant indices the compiled GPU kernel reads the field that it writes
    and rebuilds the whole field for one plane, once per write and step.
    """
    at = _optimization_barrier(jnp.int32(row % field.shape[axis]))
    old = jax.lax.dynamic_slice_in_dim(field, at, 1, axis)
    new = value if jnp.ndim(value) == 0 else jnp.expand_dims(value, axis)
    return jax.lax.dynamic_update_slice_in_dim(field, jnp.where(when, new, old).astype(field.dtype), at, axis)


def needs_face_frame(shape, faces, frame, owned):
    """Whether any axis's physical rows differ from the array, or a face is not owned.

    Only a :class:`HighPadFrame` may bound y or z; a slab frame bounds x alone.
    """
    if frame is not None:
        bounded = [letter for axis, letter in enumerate("xyz")
                   if tuple(frame.get(letter, (0, shape[axis]))) != (0, shape[axis])]
        if not getattr(frame, "high_pad", False) and set(bounded) - {"x"}:
            raise ValueError("Only x may have a non-default face frame")
        if bounded:
            return True
    return owned is not None and any(owned.get(face, True) is not True for face in faces)


def apply_framed_faces(state, faces, frame, owned, normal_ghost_faces=()):
    """Select only the named electric face's row (and each high normal ghost row)."""
    prefix = "e"
    fields = {prefix + c: getattr(state, prefix + c) for c in "xyz"}
    for axis, letter in enumerate("xyz"):
        lo, hi = (0, state.ex.shape[axis]) if frame is None else frame.get(
            letter, (0, state.ex.shape[axis]))
        for side, row in (("lo", lo), ("hi", hi - 1)):
            face = f"{letter}_{side}"
            if face not in faces:
                continue
            owner = True if owned is None else owned.get(face, True)
            if owner is False:
                continue
            edge = [slice(None)] * 3
            edge[axis] = row
            edge = tuple(edge)
            for component in "xyz":
                if component == letter and face != "z_hi":
                    continue
                key = prefix + component
                if owner is True:
                    fields[key] = fields[key].at[edge].set(0.0)
                else:
                    fields[key] = write_plane(fields[key], axis, row, 0.0, owner)
    for face in (normal_ghost_faces if getattr(frame, "high_pad", False) else ()):
        letter, side = face.split("_")
        if side != "hi":
            continue
        axis = "xyz".index(letter)
        hi = state.ex.shape[axis] if frame is None else frame.get(letter, (0, state.ex.shape[axis]))[1]
        edge = [slice(None)] * 3
        edge[axis] = hi - 1
        fields[prefix + letter] = fields[prefix + letter].at[tuple(edge)].set(0.0)
    return state._replace(**fields)
