"""Immutable NumPy plane masks and their dense inspection protocols."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


class _ReadOnlyFlags:
    """The writeability portion of ndarray flags for immutable host masks."""

    @property
    def writeable(self):
        return False

    @writeable.setter
    def writeable(self, value):
        if value:
            raise ValueError("cannot set WRITEABLE flag to True of this array")

    def __getitem__(self, key):
        if not isinstance(key, str) or key.upper() not in ('W', 'WRITEABLE'):
            raise KeyError(key)
        return False

    def __setitem__(self, key, value):
        self[key]
        self.writeable = value


def _dense_masks(value):
    """Convert nested duck arrays without changing NumPy argument structure."""
    if isinstance(value, _PlaneArray):
        return np.asarray(value)
    if isinstance(value, tuple):
        return tuple(_dense_masks(v) for v in value)
    if isinstance(value, list):
        return [_dense_masks(v) for v in value]
    if isinstance(value, dict):
        return {k: _dense_masks(v) for k, v in value.items()}
    return value


def _check_mask_out(out):
    """Refuse immutable destinations before a dense fallback can copy them."""
    if isinstance(out, _PlaneArray) or (isinstance(out, (tuple, list))
                                      and any(isinstance(v, _PlaneArray) for v in out)):
        raise ValueError("output array is read-only")


def _axis_index(axis):
    from operator import index
    if isinstance(axis, (bool, np.bool_)):
        raise TypeError("an integer is required")
    axis = index(axis)
    if axis < -3 or axis >= 3:
        exceptions = getattr(np, 'exceptions', np)
        raise exceptions.AxisError(axis, ndim=3)
    return axis % 3


def _integer_index(value):
    return isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_))


class _PlaneArray:
    """Plane queries stay sparse; ndarray operators and inspection methods densify."""

    shape: tuple[int, int, int]

    ndim = 3
    dtype = np.dtype(bool)
    __array_priority__ = 1000

    @property
    def size(self) -> int:
        return self.shape[0] * self.shape[1] * self.shape[2]

    @property
    def flags(self):
        return _ReadOnlyFlags()

    def setflags(self, write=None, align=None, uic=None):
        if write:
            raise ValueError("cannot set WRITEABLE flag to True of this array")

    def __len__(self):
        return self.shape[0]

    def __bool__(self):
        if self.size != 1:
            raise ValueError("The truth value of an array with more than one element is ambiguous. Use a.any() or a.all()")
        return bool(self.any())

    def __jax_array__(self):
        return np.asarray(self)

    @property
    def T(self):
        return np.asarray(self).T

    def copy(self, *args, **kwargs):
        return np.asarray(self).copy(*args, **kwargs)

    def astype(self, *args, **kwargs):
        return np.asarray(self).astype(*args, **kwargs)

    def ravel(self, *args, **kwargs):
        return np.asarray(self).ravel(*args, **kwargs)

    def flatten(self, *args, **kwargs):
        return np.asarray(self).flatten(*args, **kwargs)

    def reshape(self, *args, **kwargs):
        return np.asarray(self).reshape(*args, **kwargs)

    def transpose(self, *args, **kwargs):
        return np.asarray(self).transpose(*args, **kwargs)

    def max(self, *args, **kwargs):
        return np.asarray(self).max(*args, **kwargs)

    def min(self, *args, **kwargs):
        return np.asarray(self).min(*args, **kwargs)

    def mean(self, *args, **kwargs):
        return np.asarray(self).mean(*args, **kwargs)

    def tolist(self, *args, **kwargs):
        return np.asarray(self).tolist(*args, **kwargs)

    def argmax(self, *args, **kwargs):
        return np.asarray(self).argmax(*args, **kwargs)

    def __mul__(self, other):
        return np.asarray(self) * _dense_masks(other)

    def __rmul__(self, other):
        return _dense_masks(other) * np.asarray(self)

    def __add__(self, other):
        return np.asarray(self) + _dense_masks(other)

    def __radd__(self, other):
        return _dense_masks(other) + np.asarray(self)

    def __sub__(self, other):
        return np.asarray(self) - _dense_masks(other)

    def __rsub__(self, other):
        return _dense_masks(other) - np.asarray(self)

    def __and__(self, other):
        return np.asarray(self) & _dense_masks(other)

    def __rand__(self, other):
        return _dense_masks(other) & np.asarray(self)

    def __or__(self, other):
        return np.asarray(self) | _dense_masks(other)

    def __ror__(self, other):
        return _dense_masks(other) | np.asarray(self)

    def __xor__(self, other):
        return np.asarray(self) ^ _dense_masks(other)

    def __rxor__(self, other):
        return _dense_masks(other) ^ np.asarray(self)

    def __eq__(self, other):
        return np.asarray(self) == _dense_masks(other)

    def __ne__(self, other):
        return np.asarray(self) != _dense_masks(other)

    def __lt__(self, other):
        return np.asarray(self) < _dense_masks(other)

    def __le__(self, other):
        return np.asarray(self) <= _dense_masks(other)

    def __gt__(self, other):
        return np.asarray(self) > _dense_masks(other)

    def __ge__(self, other):
        return np.asarray(self) >= _dense_masks(other)

    def __neg__(self):
        return -np.asarray(self)

    def __invert__(self):
        return ~np.asarray(self)

    def _parts(self) -> tuple[int | None, int | None, tuple[int, int], np.ndarray]:
        raise NotImplementedError

    def nonzero(self):
        a, k, origin, crop = self._parts()
        if a is None or k is None:
            return tuple(np.empty(0, dtype=np.intp) for _ in range(3))
        uv = np.nonzero(crop)
        coords = iter(uv[i] + origin[i] for i in range(2))
        return tuple(np.full(uv[0].size, k, dtype=np.intp) if t == a
                     else next(coords) for t in range(3))

    def _reduce(self, name, axis, dtype=None):
        axes = tuple(range(3)) if axis is None else tuple(
            _axis_index(a) for a in (axis if isinstance(axis, tuple) else (axis,)))
        if len(set(axes)) != len(axes):
            raise ValueError("duplicate value in 'axis'")
        if not axes:
            return getattr(np.asarray(self), name)(axis=(), **({'dtype': dtype} if name == 'sum' else {}))
        a, k, origin, crop = self._parts()
        remaining = tuple(t for t in range(3) if t not in axes)
        result_dtype = (np.dtype(np.int_) if dtype is None else np.dtype(dtype)) if name == 'sum' else bool
        result = np.zeros(tuple(self.shape[t] for t in remaining), dtype=result_dtype)
        if a is not None and k is not None:
            uv = tuple(t for t in range(3) if t != a)
            full = {a: self.shape[a] == 1}
            full.update({t: origin[p] == 0 and crop.shape[p] == self.shape[t] for p, t in enumerate(uv)})
            if name != 'all' or all(full[t] for t in axes):
                slab = np.expand_dims(crop, a)
                reduced = getattr(slab, name)(axis=axes, **({'dtype': dtype} if name == 'sum' else {}))
                intervals = {a: slice(k, k + 1)}
                intervals.update({t: slice(origin[p], origin[p] + crop.shape[p]) for p, t in enumerate(uv)})
                result[tuple(intervals[t] for t in remaining)] = reduced
        return result[()] if not remaining else result

    def any(self, axis=None, out=None, keepdims=False, *, where=True):
        _check_mask_out(out)
        if out is not None or keepdims or where is not True:
            return np.asarray(self).any(axis=axis, out=out, keepdims=keepdims, where=where)
        if axis is None:
            a, _, _, crop = self._parts()
            return np.bool_(a is not None and (True if isinstance(self, SparsePlaneMask) else crop.any()))
        return self._reduce('any', axis)

    def all(self, axis=None, out=None, keepdims=False, *, where=True):
        _check_mask_out(out)
        if out is not None or keepdims or where is not True:
            return np.asarray(self).all(axis=axis, out=out, keepdims=keepdims, where=where)
        return self._reduce('all', axis)

    def sum(self, axis=None, dtype=None, out=None, keepdims=False, initial=0, where=True):
        _check_mask_out(out)
        if out is not None or keepdims or initial != 0 or where is not True:
            return np.asarray(self).sum(axis=axis, dtype=dtype, out=out,
                                       keepdims=keepdims, initial=initial, where=where)
        if axis is None:
            return self._parts()[3].sum(dtype=dtype)
        return self._reduce('sum', axis, dtype)

    def __getitem__(self, index):
        indices = index if isinstance(index, tuple) else (index,)
        if (len(indices) > 3 or not any(_integer_index(i) for i in indices)
                or not all(_integer_index(i) or isinstance(i, slice) for i in indices)):
            return np.asarray(self)[_dense_masks(index)]
        indices += (slice(None),) * (3 - len(indices))
        fixed, ranges = {}, {}
        for t, idx in enumerate(indices):
            if _integer_index(idx):
                pos = int(idx)
                if not -self.shape[t] <= pos < self.shape[t]:
                    raise IndexError(f"index {pos} is out of bounds for axis {t} with size {self.shape[t]}")
                fixed[t] = pos % self.shape[t]
            else:
                ranges[t] = range(*idx.indices(self.shape[t]))
        a, k, origin, crop = self._parts()
        if not ranges:
            if a is None or k is None or fixed[a] != k:
                return np.bool_(False)
            uv = tuple(t for t in range(3) if t != a)
            local_pt = tuple(fixed[t] - origin[p] for p, t in enumerate(uv))
            if any(i < 0 or i >= crop.shape[p] for p, i in enumerate(local_pt)):
                return np.bool_(False)
            return np.bool_(crop[local_pt])
        result = np.zeros(tuple(len(r) for r in ranges.values()), dtype=bool)
        if a is None or k is None or (a in fixed and fixed[a] != k) or (a in ranges and k not in ranges[a]):
            return result
        uv = tuple(t for t in range(3) if t != a)
        selected, destinations = [], {}
        for p, t in enumerate(uv):
            if t in fixed:
                local_i = fixed[t] - origin[p]
                if not 0 <= local_i < crop.shape[p]:
                    return result
                selected.append(np.array([local_i], dtype=np.intp))
            else:
                r = ranges[t]
                local_arr = np.arange(crop.shape[p], dtype=np.intp)
                global_indices = local_arr + origin[p]
                keep = np.array([int(i) in r for i in global_indices], dtype=bool)
                selected.append(local_arr[keep])
                destinations[t] = (global_indices[keep] - r.start) // r.step
        if a in ranges:
            destinations[a] = np.array([(k - ranges[a].start) // ranges[a].step], dtype=np.intp)
        values = crop[np.ix_(*selected)]
        values = np.expand_dims(values, a)
        values = np.squeeze(values, axis=tuple(fixed))
        result[np.ix_(*(destinations[t] for t in ranges))] = values
        return result

    def plane_2d(self, axis: int, k: int) -> np.ndarray:
        axis = _axis_index(axis)
        index: list[int | slice] = [slice(None)] * 3
        index[axis] = k
        return self[tuple(index)]

    def __array_function__(self, func, types, args, kwargs):
        if not all(issubclass(t, (SparsePlaneMask, SheetFootprint, np.ndarray)) for t in types):
            return NotImplemented
        _check_mask_out(kwargs.get('out'))
        out_position = {np.any: 2, np.all: 2, np.sum: 3, np.take: 3}.get(func)
        if out_position is not None and len(args) > out_position:
            _check_mask_out(args[out_position])
        if func in (np.copyto, np.put, np.putmask, np.place) and args:
            _check_mask_out(args[0])
        if args and isinstance(args[0], _PlaneArray):
            primary, rest = args[0], args[1:]
            if func is np.shape:
                return primary.shape
            if func is np.ndim:
                return 3
            if func is np.size:
                axis = rest[0] if rest else kwargs.get('axis')
                return primary.size if axis is None else primary.shape[axis]
            if func in (np.any, np.all, np.sum):
                return getattr(primary, {np.any: 'any', np.all: 'all', np.sum: 'sum'}[func])(*rest, **kwargs)
            if func in (np.nonzero, np.where) and not rest and not kwargs:
                return primary.nonzero()
            if func is np.count_nonzero:
                axis = rest[0] if rest else kwargs.get('axis')
                keepdims = rest[1] if len(rest) > 1 else kwargs.get('keepdims', False)
                if not keepdims:
                    return int(primary.sum()) if axis is None else primary.sum(axis=axis, dtype=np.intp)
            if func is np.take:
                indices = rest[0] if rest else kwargs.get('indices')
                axis = rest[1] if len(rest) > 1 else kwargs.get('axis')
                out = rest[2] if len(rest) > 2 else kwargs.get('out')
                mode = rest[3] if len(rest) > 3 else kwargs.get('mode', 'raise')
                _check_mask_out(out)
                if _integer_index(indices) and _integer_index(axis) and out is None and mode in ('raise', 'wrap', 'clip'):
                    axis = _axis_index(axis)
                    k = int(indices)
                    if mode == 'wrap':
                        k %= primary.shape[axis]
                    elif mode == 'clip':
                        k = min(max(k, 0), primary.shape[axis] - 1)
                    return primary.plane_2d(axis, k)
        return func(*_dense_masks(args), **_dense_masks(kwargs))


@dataclass(frozen=True, eq=False)
class SparsePlaneMask(_PlaneArray):
    """Immutable, tightly cropped occupancy on one plane of a 3-D grid."""

    shape: tuple[int, int, int]
    normal_axis: int | None
    plane: int | None
    origin: tuple[int, int]
    crop: np.ndarray

    def _parts(self) -> tuple[int | None, int | None, tuple[int, int], np.ndarray]:
        return self.normal_axis, self.plane, self.origin, self.crop

    def __post_init__(self):
        shape = tuple(int(n) for n in self.shape)
        if len(shape) != 3 or any(n <= 0 for n in shape):
            raise ValueError("shape must contain three positive dimensions")
        crop = np.asarray(self.crop, dtype=bool)
        a, k = self.normal_axis, self.plane
        origin = tuple(int(i) for i in self.origin)
        if a is None:
            if k is not None or origin != (0, 0) or crop.shape != (0, 0):
                raise ValueError("invalid empty SparsePlaneMask")
        else:
            if k is None or not _integer_index(a) or a not in (0, 1, 2) or not _integer_index(k) or not 0 <= k < shape[a]:
                raise ValueError("invalid plane")
            uv = tuple(t for t in range(3) if t != a)
            if (crop.ndim != 2 or len(origin) != 2 or any(n == 0 for n in crop.shape)
                    or any(o < 0 or o + n > shape[t] for o, n, t in zip(origin, crop.shape, uv))
                    or not all((crop[0].any(), crop[-1].any(), crop[:, 0].any(), crop[:, -1].any()))):
                raise ValueError("crop must be a tight occupied bounding box inside the plane")
        frozen = np.frombuffer(np.ascontiguousarray(crop).tobytes(), dtype=bool).reshape(crop.shape)
        object.__setattr__(self, 'shape', shape)
        object.__setattr__(self, 'normal_axis', None if a is None else int(a))
        object.__setattr__(self, 'plane', None if k is None else int(k))
        object.__setattr__(self, 'origin', origin)
        object.__setattr__(self, 'crop', frozen)

    @classmethod
    def empty(cls, shape):
        return cls(tuple(shape), None, None, (0, 0), np.empty((0, 0), dtype=bool))

    @classmethod
    def from_plane(cls, shape, normal_axis, plane, plane_mask_2d):
        shape = tuple(int(n) for n in shape)
        if not _integer_index(normal_axis) or not _integer_index(plane):
            raise ValueError("invalid shape or plane")
        a = int(normal_axis)
        if len(shape) != 3 or any(n <= 0 for n in shape) or a not in (0, 1, 2) or not 0 <= plane < shape[a]:
            raise ValueError("invalid shape or plane")
        mask = np.asarray(plane_mask_2d, dtype=bool)
        if mask.shape != tuple(shape[t] for t in range(3) if t != a):
            raise ValueError("plane mask shape does not match grid")
        rows, cols = np.flatnonzero(mask.any(axis=1)), np.flatnonzero(mask.any(axis=0))
        if not rows.size:
            return cls.empty(shape)
        u, v = int(rows[0]), int(cols[0])
        return cls(shape, a, int(plane), (u, v), mask[u:int(rows[-1]) + 1, v:int(cols[-1]) + 1])

    @classmethod
    def from_footprint(cls, fp):
        return cls.from_plane(fp.shape, fp.normal_axis, fp.plane, fp.mask)

    @property
    def nbytes(self):
        return self.size * self.dtype.itemsize

    def __array__(self, dtype=None, copy=None):
        result = np.zeros(self.shape, dtype=bool if dtype is None else dtype)
        if self.normal_axis is not None and self.plane is not None:
            index: list[int | slice] = []
            p = 0
            for t in range(3):
                if t == self.normal_axis:
                    index.append(self.plane)
                else:
                    index.append(slice(self.origin[p], self.origin[p] + self.crop.shape[p]))
                    p += 1
            result[tuple(index)] = self.crop
        return result

    def occupied_ranges(self):
        if self.normal_axis is None or self.plane is None:
            return ()
        uv = iter((o, o + n - 1) for o, n in zip(self.origin, self.crop.shape))
        return tuple((self.plane, self.plane) if t == self.normal_axis else next(uv) for t in range(3))

    def occupied_planes(self, axis):
        axis = _axis_index(axis)
        if self.normal_axis is None or self.plane is None:
            return []
        if axis == self.normal_axis:
            return [self.plane]
        pos = tuple(t for t in range(3) if t != self.normal_axis).index(axis)
        return (np.flatnonzero(self.crop.any(axis=1 - pos)) + self.origin[pos]).tolist()

    def contact_faces_flat(self, normal):
        if self.normal_axis is None or self.plane is None:
            return np.empty(0, dtype=np.intp)
        if normal != self.normal_axis:
            metal = np.asarray(self, bool).copy()
            for a in (a for a in range(3) if a != normal):
                shifted = np.zeros_like(metal)
                low, high = [slice(None, -1) if t == a else slice(None) for t in range(3)], [slice(1, None) if t == a else slice(None) for t in range(3)]
                shifted[tuple(low)] = metal[tuple(high)]
                metal &= shifted
            return np.flatnonzero(metal)
        metal = self.crop[:-1, :-1] & self.crop[1:, :-1] & self.crop[:-1, 1:] & self.crop[1:, 1:]
        iu, iv = np.nonzero(metal)
        uv = tuple(t for t in range(3) if t != normal)
        strides = (self.shape[1] * self.shape[2], self.shape[2], 1)
        return np.asarray(self.plane * strides[normal] + (iu + self.origin[0]) * strides[uv[0]]
                          + (iv + self.origin[1]) * strides[uv[1]], dtype=np.intp)


@dataclass(frozen=True, eq=False)
class SheetFootprint(_PlaneArray):
    """Host plane storage with dense inspection and identity equality and hashing."""

    __array_priority__ = 0.0
    __eq__ = object.__eq__
    __ne__ = object.__ne__
    __hash__ = object.__hash__

    def __bool__(self):
        return True

    shape: tuple[int, int, int]
    normal_axis: int
    plane: int
    mask: np.ndarray

    def _parts(self) -> tuple[int | None, int | None, tuple[int, int], np.ndarray]:
        return self.normal_axis, self.plane, (0, 0), self.mask

    def __post_init__(self):
        shape = tuple(int(n) for n in self.shape)
        a, plane = int(self.normal_axis), int(self.plane)
        if len(shape) != 3 or a not in (0, 1, 2) or not 0 <= plane < shape[a]:
            raise ValueError("invalid SheetFootprint shape, normal_axis or plane")
        mask = np.array(self.mask, dtype=bool, copy=True)
        if mask.shape != tuple(n for t, n in enumerate(shape) if t != a):
            raise ValueError("SheetFootprint mask must have the two in-plane dimensions")
        mask.flags.writeable = False
        object.__setattr__(self, 'shape', shape)
        object.__setattr__(self, 'normal_axis', a)
        object.__setattr__(self, 'plane', plane)
        object.__setattr__(self, 'mask', mask)

    ndim = 3
    dtype = np.dtype(bool)

    @property
    def plane_view(self):
        return np.expand_dims(self.mask, self.normal_axis)

    @property
    def plane_index(self):
        return tuple(slice(self.plane, self.plane + 1) if a == self.normal_axis
                     else slice(None) for a in range(3))

    def __array__(self, dtype=None, copy=None):
        result = np.zeros(self.shape, dtype=bool if dtype is None else dtype)
        result[self.plane_index] = self.plane_view
        return result

    @property
    def nbytes(self):
        return int(self.mask.nbytes)

    def slab(self, lo, end):
        """Slice x without allocating the global inspection view."""
        shape = (end - lo,) + self.shape[1:]
        if self.normal_axis == 0:
            return SheetFootprint(shape, 0, self.plane - lo, self.mask)
        return SheetFootprint(shape, self.normal_axis, self.plane, self.mask[lo:end])

    @classmethod
    def normalize(cls, footprint, normal_axis, plane):
        if isinstance(footprint, cls) and (footprint.normal_axis, footprint.plane) == (normal_axis, plane):
            return footprint
        fp = np.asarray(footprint, dtype=bool)
        if fp.ndim != 3:
            raise ValueError("SheetSpec.footprint must be a 3-D (nx, ny, nz) boolean array")
        if not 0 <= plane < fp.shape[normal_axis]:
            raise ValueError(f"SheetSpec.plane={plane} is outside the array along axis "
                             f"{'xyz'[normal_axis]} (length {fp.shape[normal_axis]})")
        other = tuple(b for b in range(3) if b != normal_axis)
        layers = np.flatnonzero(np.any(fp, axis=other))
        if layers.size and (layers.size != 1 or int(layers[0]) != plane):
            raise ValueError(f"SheetSpec footprint must occupy exactly its own plane "
                             f"{plane} along {'xyz'[normal_axis]}; found layers {layers.tolist()}")
        return cls((int(fp.shape[0]), int(fp.shape[1]), int(fp.shape[2])),
                   normal_axis, plane, np.take(fp, plane, axis=normal_axis))
