"""Whole-grid boolean masks kept as the index box that holds them."""

from __future__ import annotations

import weakref

import numpy as np

from rfx.boundaries._plane_mask import _axis_index, _check_mask_out, _dense_masks, _integer_index, _PlaneArray


class CellMask(_PlaneArray):
    """Immutable occupancy of a 3-D grid, stored inside its occupied index box.

    A filled box stores its index range alone. Reductions, plane reads and
    ``nonzero`` use the stored part; every other operation reads the whole mask
    as a new array, so the mask behaves as the read-only array it stands for.
    """

    __slots__ = ("shape", "origin", "crop", "_whole")

    def __init__(self, shape, origin, crop):
        crop = np.asarray(crop, dtype=bool)
        if crop.size and crop.all():
            crop = np.broadcast_to(np.True_, crop.shape)
        else:
            crop = np.array(crop, order="C")
            crop.flags.writeable = False
        nx, ny, nz = (int(n) for n in shape)
        self.shape = (nx, ny, nz)
        self.origin = tuple(int(o) for o in origin)
        self.crop = crop
        self._whole = None

    def __reduce__(self):
        return type(self), (self.shape, self.origin, np.array(self.crop))

    @classmethod
    def of(cls, mask):
        """Keep a dense 3-D boolean array by its occupied box."""
        array = np.asarray(mask, dtype=bool)
        found, part = [], array
        for axis in range(3):
            line = (part.reshape(part.shape[0], -1).any(axis=1) if axis == 0
                    else part.any(axis=tuple(a for a in range(3) if a != axis)))
            hits = np.flatnonzero(line)
            if not hits.size:
                return cls(array.shape, (0, 0, 0), np.empty((0, 0, 0), dtype=bool))
            found.append(int(hits[0]))
            part = part[(slice(None),) * axis + (slice(int(hits[0]), int(hits[-1]) + 1),)]
        return cls(array.shape, found, part)

    @property
    def _region(self):
        return tuple(slice(o, o + n) for o, n in zip(self.origin, self.crop.shape))

    @property
    def nbytes(self):
        return self.size

    def __array__(self, dtype=None, copy=None):
        if self.crop.shape == self.shape and self.crop.flags.c_contiguous and dtype in (None, bool, np.dtype(bool)) and not copy:
            return self.crop
        result = np.zeros(self.shape, dtype=bool if dtype is None else dtype)
        result[self._region] = self.crop
        return result

    def whole(self):
        """The read-only whole-grid array, the same one as long as a caller holds it."""
        array = None if self._whole is None else self._whole()
        if array is None:
            array = np.asarray(self)
            array.flags.writeable = False
            self._whole = weakref.ref(array)
        return array

    def nonzero(self):
        return tuple(index + o for index, o in zip(np.nonzero(self.crop), self.origin))

    def occupied_ranges(self):
        return tuple((o, o + n - 1) for o, n in zip(self.origin, self.crop.shape)) if self.crop.size else ()

    def any(self, axis=None, out=None, keepdims=False, *, where=True):
        if axis is None and out is None and not keepdims and where is True:
            return np.bool_(self.crop.size > 0)
        return super().any(axis=axis, out=out, keepdims=keepdims, where=where)

    def sum(self, axis=None, dtype=None, out=None, keepdims=False, initial=0, where=True):
        _check_mask_out(out)
        if out is not None or keepdims or initial != 0 or where is not True:
            return np.asarray(self).sum(axis=axis, dtype=dtype, out=out,
                                        keepdims=keepdims, initial=initial, where=where)
        return self.crop.sum(dtype=dtype) if axis is None else self._reduce("sum", axis, dtype)

    def _reduce(self, name, axis, dtype=None):
        axes = tuple(range(3)) if axis is None else tuple(
            _axis_index(a) for a in (axis if isinstance(axis, tuple) else (axis,)))
        options = {"dtype": dtype} if name == "sum" else {}
        if (not axes or len(set(axes)) != len(axes)
                or name == "all" and any(self.crop.shape[a] != self.shape[a] for a in axes)):
            return getattr(np.asarray(self), name)(axis=axis, **options)
        part = getattr(self.crop, name)(axis=axes, **options)
        kept = tuple(a for a in range(3) if a not in axes)
        if not kept:
            return part
        result = np.zeros(tuple(self.shape[a] for a in kept), dtype=part.dtype)
        result[tuple(self._region[a] for a in kept)] = part
        return result

    def __getitem__(self, index):
        indices = index if isinstance(index, tuple) else (index,)
        whole = [isinstance(i, slice) and i == slice(None) for i in indices]
        if (len(indices) > 3 or all(whole)
                or not all(w or _integer_index(i) for w, i in zip(whole, indices))):
            return np.asarray(self)[_dense_masks(index)]
        indices += (slice(None),) * (3 - len(indices))
        local: list[int | slice] = []
        inside, kept = True, []
        for a, i in enumerate(indices):
            if not _integer_index(i):
                local.append(slice(None))
                kept.append(a)
                continue
            if not -self.shape[a] <= i < self.shape[a]:
                raise IndexError(f"index {i} is out of bounds for axis {a} with size {self.shape[a]}")
            at = int(i) % self.shape[a] - self.origin[a]
            inside = inside and 0 <= at < self.crop.shape[a]
            local.append(at)
        if not kept:
            return np.bool_(inside and self.crop[tuple(local)])
        result = np.zeros(tuple(self.shape[a] for a in kept), dtype=bool)
        if inside:
            result[tuple(self._region[a] for a in kept)] = self.crop[tuple(local)]
        return result


def kept_mask(mask):
    """Keep a concrete whole-grid mask by its occupied box; pass every other value on."""
    from rfx.core.jax_utils import is_tracer
    if mask is None or isinstance(mask, _PlaneArray) or is_tracer(mask) or np.ndim(mask) != 3:
        return mask
    return CellMask.of(mask)
