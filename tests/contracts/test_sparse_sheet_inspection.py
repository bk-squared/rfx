"""Synthetic sparse sheet inspection contracts, intended for Linux lane execution."""
from dataclasses import fields, is_dataclass, replace
from itertools import product
from types import SimpleNamespace
import copy
import gc
import operator
import tracemalloc

import numpy as np
import pytest

from rfx import Box, Simulation
from rfx.boundaries.pec import (
    SheetFootprint, SheetSpec, SparsePlaneMask, realized_wall_planes,
    sheet_sparse_edge_masks,
)


def dense_plane(shape, normal, plane, mask):
    """Independent dense occupancy from a plane, without array protocol helpers."""
    result = np.zeros(shape, bool)
    index = [slice(None)] * 3
    index[normal] = plane
    result[tuple(index)] = mask
    return result


def dense_edges(sheet, periodic):
    """Enumerate physical node pairs and fold endpoint nodes after ownership."""
    shape = sheet.footprint.shape
    a = sheet.normal_axis
    raw = sheet.unwrapped_footprint
    full = dense_plane(shape, a, sheet.plane, sheet.footprint.mask)
    if raw is not None:
        extended_shape = tuple(n + int(periodic[t] and t != a) for t, n in enumerate(shape))
        expanded = np.zeros(extended_shape, bool)
        raw_dense = dense_plane(raw.shape, a, raw.plane, raw.mask)
        for idx in np.ndindex(extended_shape):
            wrapped = tuple(i % n for i, n in zip(idx, shape))
            raw_idx = tuple(i % n for i, n in zip(idx, raw.shape))
            expanded[idx] = full[wrapped] and raw_dense[raw_idx]
        full = expanded
    result = tuple(np.zeros(shape, bool) for _ in range(3))
    for c in range(3):
        if c == a and shape[a] != 1:
            continue
        for idx in np.ndindex(full.shape):
            if not full[idx]:
                continue
            owns = c == a
            if c != a:
                next_idx = list(idx)
                next_idx[c] += 1
                if next_idx[c] == full.shape[c]:
                    if full.shape[c] == 1 or (raw is None and periodic[c]):
                        next_idx[c] = 0
                    else:
                        continue
                owns = full[tuple(next_idx)]
            if owns:
                folded = tuple(i % n for i, n in zip(idx, shape))
                result[c][folded] = True
    return result


@pytest.fixture(params=tuple(product(range(3), (False, True), (False, True))), ids=str)
def plane_pair(request):
    normal, empty, singleton = request.param
    shape = (7, 8, 1) if singleton else (7, 8, 9)
    k = min(3, shape[normal] - 1)
    uv = tuple(t for t in range(3) if t != normal)
    mask = np.zeros(tuple(shape[t] for t in uv), bool)
    if not empty:
        mask[1:5 if mask.shape[0] > 1 else 1, :] = True
        if mask.shape[0] == 1:
            mask[:] = True
        mask[2::2, 2::3] = False
    fp = SheetFootprint(shape, normal, k, mask)
    return fp, SparsePlaneMask.from_footprint(fp), dense_plane(shape, normal, k, mask)


def assert_same(actual, expected):
    np.testing.assert_array_equal(actual, expected)
    if hasattr(expected, 'dtype'):
        assert np.asarray(actual).dtype == np.asarray(expected).dtype


def test_metadata_immutability_and_dense_copy(plane_pair):
    fp, sparse, dense = plane_pair
    for mask in (fp, sparse):
        assert mask.shape == dense.shape
        assert mask.ndim == 3 and mask.dtype == np.dtype(bool)
        assert mask.size == dense.size and len(mask) == len(dense)
        assert mask.nbytes == (dense.nbytes if isinstance(mask, SparsePlaneMask) else mask.mask.nbytes)
        assert not mask.flags.writeable and not mask.flags['W'] and not mask.flags['WRITEABLE']
        mask.flags.writeable = False
        mask.flags['W'] = False
        mask.setflags(write=False)
        mask.setflags()
        with pytest.raises(ValueError, match='WRITEABLE'):
            mask.setflags(write=True)
        with pytest.raises(ValueError, match='WRITEABLE'):
            mask.flags.writeable = True
        with pytest.raises(ValueError, match='WRITEABLE'):
            mask.flags['WRITEABLE'] = True
        for key in (None, 1, (), np.bool_(True)):
            with pytest.raises(KeyError):
                mask.flags[key]
            with pytest.raises(KeyError):
                mask.flags[key] = False
        for function, args in ((np.copyto, (mask, dense)),
                               (np.put, (mask, 0, True)),
                               (np.putmask, (mask, dense, True)),
                               (np.place, (mask, dense, [True])),
                               (np.any, (dense, None, mask)),
                               (np.all, (dense, None, mask)),
                               (np.sum, (dense, None, None, mask)),
                               (np.take, (dense, 0, 0, mask))):
            with pytest.raises(ValueError, match='output array is read-only'):
                function(*args)
        if isinstance(mask, SheetFootprint):
            assert bool(mask) is True
        else:
            with pytest.raises(ValueError, match='truth value'):
                bool(mask)
        assert_same(np.asarray(mask), dense)
        assert_same(mask.__jax_array__(), dense)
        copied = mask.copy()
        copied[:] = ~copied
        assert_same(np.asarray(mask), dense)
        assert_same(mask.astype(float, copy=False), dense.astype(float))
        assert_same(mask.ravel(), dense.ravel())
        for actual, expected in zip(mask.nonzero(), dense.nonzero(), strict=True):
            assert_same(actual, expected)
            assert actual.dtype == np.intp
    if not dense.any():
        assert sparse.normal_axis is None and sparse.plane is None
        assert sparse.origin == (0, 0) and sparse.crop.shape == (0, 0) and sparse.crop.nbytes == 0
    else:
        assert sparse.crop.flags.c_contiguous and not sparse.crop.flags.writeable
        with pytest.raises(ValueError):
            sparse.crop.setflags(write=True)
        assert sparse.crop[0].any() and sparse.crop[-1].any()
        assert sparse.crop[:, 0].any() and sparse.crop[:, -1].any()
    tiny = SparsePlaneMask.from_plane((1, 1, 1), 0, 0, np.ones((1, 1), bool))
    assert bool(tiny) and not bool(SparsePlaneMask.empty((1, 1, 1)))


AXES = (None, 0, 1, 2, -1, -3, (0, 1), (2, 0), (-1, -2), (0, 1, 2), ())


@pytest.mark.parametrize('axis', AXES)
@pytest.mark.parametrize('name', ('any', 'all', 'sum'))
def test_reductions_and_numpy_dispatch(plane_pair, axis, name):
    fp, sparse, dense = plane_pair
    for mask in (fp, sparse):
        method, oracle, function = getattr(mask, name), getattr(dense, name), getattr(np, name)
        assert_same(method(axis), oracle(axis))
        assert_same(function(mask, axis=axis), function(dense, axis=axis))
        for kwargs in ({'keepdims': True}, {'where': False}, {'where': dense},
                       {'keepdims': True, 'where': ~dense}):
            assert_same(method(axis=axis, **kwargs), oracle(axis=axis, **kwargs))
        if name == 'sum':
            for dtype in (np.int8, np.int64, np.float32, bool, object):
                assert_same(method(axis, dtype), oracle(axis, dtype))
            assert_same(method(axis, initial=3), oracle(axis, initial=3))
            output = np.empty_like(oracle(axis))
            assert method(axis, None, output) is output
            assert_same(output, oracle(axis))
            with pytest.raises(ValueError, match='read-only'):
                method(None, None, mask)
            with pytest.raises(ValueError, match='read-only'):
                function(mask, None, None, mask)
        else:
            output = np.empty_like(oracle(axis))
            assert method(axis, output) is output
            assert_same(output, oracle(axis))
            assert function(mask, axis, output) is output
            assert_same(output, oracle(axis))
            assert_same(method(axis, keepdims=True), oracle(axis, keepdims=True))
            assert_same(function(mask, axis, keepdims=True), function(dense, axis, keepdims=True))
            with pytest.raises(ValueError, match='read-only'):
                method(None, mask)
            with pytest.raises(ValueError, match='read-only'):
                function(mask, None, mask)
        with pytest.raises(ValueError, match='read-only'):
            function(mask, out=mask)
        for bad_axis in (3, -4, (0, 0), (1, -2)):
            with pytest.raises((ValueError, IndexError)):
                method(axis=bad_axis)


@pytest.mark.parametrize('index', (
    (0, 0, 0), (-1, -1, -1), (3, 4, 0), 0, -1, True, np.bool_(False),
    (slice(None), 2, slice(None)), (1, 2, slice(None)),
    (slice(None, None, -2), -1, slice(-20, 30, 2)),
    (slice(20, -20, -1), slice(30, -30, -2), 0),
    (slice(4, 1), 2, slice(None)), slice(1, 6),
    (Ellipsis, 0), (None, slice(None)), ([0, 2], slice(None), 0),
))
def test_indexing(plane_pair, index):
    fp, sparse, dense = plane_pair
    for mask in (fp, sparse):
        assert_same(mask[index], dense[index])
    for mask in (fp, sparse):
        for bad in ((7, 0, 0), (-8, 0, 0), (0, 8, 0), (0, 0, -dense.shape[2] - 1)):
            with pytest.raises(IndexError):
                mask[bad]
        selector = dense.copy()
        selector[0] = True
        assert_same(mask[selector], dense[selector])
        for selection in (sparse, fp, (sparse,), (fp,)):
            assert_same(mask[selection], dense[(dense,) if isinstance(selection, tuple) else dense])


def test_nep18_fast_paths_and_universal_fallback(plane_pair):
    fp, sparse, dense = plane_pair
    for mask in (fp, sparse):
        assert np.shape(mask) == dense.shape and np.ndim(mask) == 3
        assert np.size(mask) == dense.size
        for axis in (-3, -1, 0, 1, 2):
            assert np.size(mask, axis) == dense.shape[axis]
            for k in (-1, 0, dense.shape[axis] - 1):
                assert_same(mask.plane_2d(axis, k), np.take(dense, k, axis=axis))
                assert_same(np.take(mask, k, axis), np.take(dense, k, axis))
            for mode in ('clip', 'wrap'):
                for k in (-99, -1, 99):
                    assert_same(np.take(mask, k, axis, mode=mode), np.take(dense, k, axis, mode=mode))
            with pytest.raises(IndexError):
                np.take(mask, dense.shape[axis], axis)
            assert_same(np.take(mask, [0, -1], axis), np.take(dense, [0, -1], axis))
        for axis in AXES:
            assert_same(np.count_nonzero(mask, axis=axis), np.count_nonzero(dense, axis=axis))
            assert_same(np.count_nonzero(mask, axis=axis, keepdims=True), np.count_nonzero(dense, axis=axis, keepdims=True))
        for actual, expected in zip(np.where(mask), np.where(dense), strict=True):
            assert_same(actual, expected)
        for actual, expected in zip(np.nonzero(mask), np.nonzero(dense), strict=True):
            assert_same(actual, expected)
        assert np.array_equal(mask, dense) and np.array_equal(mask, mask)
        np.testing.assert_array_equal(mask, dense)
        assert_same(np.flatnonzero(mask), np.flatnonzero(dense))
        assert_same(np.argwhere(mask), np.argwhere(dense))
        assert_same(np.where(mask, 7, 11), np.where(dense, 7, 11))
        assert_same(np.moveaxis(mask, 0, 2), np.moveaxis(dense, 0, 2))
        assert_same(np.concatenate([mask, mask], axis=1), np.concatenate([dense, dense], axis=1))
        assert_same(np.stack((mask, dense)), np.stack((dense, dense)))
        assert_same(np.einsum('ijk->i', mask.astype(int)), np.einsum('ijk->i', dense.astype(int)))
        for operation in (operator.eq, operator.ne, operator.or_, operator.and_, operator.xor):
            for other in (True, dense, sparse, fp, SparsePlaneMask.from_footprint(fp)):
                if operation in (operator.eq, operator.ne) and isinstance(mask, SheetFootprint) and (isinstance(other, (SheetFootprint, bool))):
                    assert operation(mask, other) is operation(id(mask), id(other))
                    continue
                right = np.asarray(other)
                assert_same(operation(mask, other), operation(dense, right))
                assert_same(operation(other, mask), operation(right, dense))
        assert_same(~mask, ~dense)
        with pytest.raises(ValueError, match='read-only'):
            np.take(mask, 0, axis=0, out=mask)
        class Foreign:
            pass
        assert mask.__array_function__(np.shape, (Foreign,), (mask,), {}) is NotImplemented


def test_fast_paths_do_not_materialize_three_dimensions(monkeypatch, plane_pair):
    fp, sparse, dense = plane_pair
    expected = {(name, str(axis)): getattr(dense, name)(axis=axis)
                for name in ('any', 'all', 'sum') for axis in AXES if axis != ()}
    def forbidden(*args, **kwargs):
        raise AssertionError('3-D materialization')
    monkeypatch.setattr(SparsePlaneMask, '__array__', forbidden)
    monkeypatch.setattr(SheetFootprint, '__array__', forbidden)
    for mask in (fp, sparse):
        for name in ('any', 'all', 'sum'):
            for axis in AXES:
                if axis != ():
                    assert_same(getattr(mask, name)(axis), expected[name, str(axis)])
        for name in ('any', 'all', 'sum'):
            for axis in (None, 0, 1, 2):
                assert_same(getattr(np, name)(mask, axis=axis), expected[name, str(axis)])
        for axis in (None, 0, 1, 2):
            count = np.count_nonzero(mask, axis=axis)
            assert_same(count, np.count_nonzero(dense, axis=axis))
        np.nonzero(mask)
        np.where(mask)
        mask.nonzero()
        mask[0, :, :]
        mask[:, -1, ::-1]
        mask[0, 0, 0]
        np.take(mask, 0, axis=0)
        np.size(mask)
        from rfx.mesh_edges import solved_sheet_span
        from rfx.fidelity import _sheet_contact_faces_flat
        for axis in range(3):
            if axis != fp.normal_axis:
                solved_sheet_span(mask, axis, np.arange(mask.shape[axis] + 1),
                                  1., 4., float(mask.shape[axis]), normal_axis=fp.normal_axis)
        _sheet_contact_faces_flat(mask, fp.normal_axis)
    for axis in range(3):
        realized_wall_planes((sparse,) * 3, axis)
        realized_wall_planes((sparse,) * 3, axis, ij=(0, 0))
        realized_wall_planes((sparse,) * 3, axis, region=(slice(None),) * 3)
    from rfx.preflight.absorber import _pec_walls_closing_a_guide
    entry = SimpleNamespace(label="geometry[0]", kind="sheet", edges=lambda *args: (sparse,) * 3)
    ctx = SimpleNamespace(grid=SimpleNamespace(shape=sparse.shape), periodic=(False,) * 3,
                          error=None, pec_entries=lambda: (entry,))
    sim = SimpleNamespace(_pec_faces={f"{a}_{side}" for a in "xyz" for side in ("lo", "hi")},
                          _campaign_ctx=lambda: ctx)
    _pec_walls_closing_a_guide(sim)


@pytest.mark.parametrize('shape', ((7, 8, 9), (7, 8, 1)))
@pytest.mark.parametrize('normal', range(3))
@pytest.mark.parametrize('periodic', tuple(product((False, True), repeat=3)))
@pytest.mark.parametrize('unwrapped', (False, True))
def test_single_sheet_edges_against_enumerated_dense(shape, normal, periodic, unwrapped):
    uv = tuple(t for t in range(3) if t != normal)
    mask = np.ones(tuple(shape[t] for t in uv), bool)
    mask[2:4, 2:4] = False
    fp = SheetFootprint(shape, normal, shape[normal] - 1, mask)
    sheet = SheetSpec(normal, fp.plane, fp)
    if unwrapped:
        ext_shape = tuple(n + int(periodic[t] and t != normal) for t, n in enumerate(shape))
        ext_mask = np.ones(tuple(ext_shape[t] for t in uv), bool)
        ext_mask[2:4, 2:4] = False
        if ext_mask.shape[0] > shape[uv[0]]:
            ext_mask[-1] = False
        sheet = replace(sheet, unwrapped_footprint=SheetFootprint(ext_shape, normal, fp.plane, ext_mask))
    actual = sheet_sparse_edge_masks(sheet, shape, periodic)
    for value, oracle in zip(actual, dense_edges(sheet, periodic), strict=True):
        assert isinstance(value, SparsePlaneMask)
        assert_same(np.asarray(value), oracle)
    with pytest.raises(ValueError):
        sheet_sparse_edge_masks(sheet, (shape[0] + 1, *shape[1:]), periodic)


@pytest.mark.parametrize('normal', range(3))
def test_occupied_queries_wall_columns_regions_and_contacts(normal):
    shape = (8, 9, 10)
    uv = tuple(t for t in range(3) if t != normal)
    mask = np.zeros(tuple(shape[t] for t in uv), bool)
    mask[2:6, 1:7] = True
    mask[3, 3] = False
    sparse = SparsePlaneMask.from_plane(shape, normal, 3, mask)
    dense = dense_plane(shape, normal, 3, mask)
    coords = np.nonzero(dense)
    assert sparse.occupied_ranges() == tuple((int(c.min()), int(c.max())) for c in coords)
    for axis in range(3):
        assert sparse.occupied_planes(axis) == np.unique(coords[axis]).tolist()
        for periodic in product((False, True), repeat=3):
            for ij in (None, (0, 0), (3, 4), (-1, -1)):
                edges = (sparse,) * 3
                expected = realized_wall_planes((dense,) * 3, axis, ij=ij, periodic=periodic)
                assert realized_wall_planes(edges, axis, ij=ij, periodic=periodic) == expected
        for region in ((slice(None),) * 3, (slice(-30, 30, 2),) * 3,
                       (slice(None, None, -1),) * 3, (slice(4, 2),) * 3):
            expected = realized_wall_planes((dense,) * 3, axis, region=region)
            assert realized_wall_planes((sparse,) * 3, axis, region=region) == expected
    from rfx.fidelity import _sheet_contact_faces_flat
    for axis in range(3):
        faces = np.zeros(shape, bool)
        transverse = tuple(t for t in range(3) if t != axis)
        for idx in np.ndindex(shape):
            corners = []
            for steps in product((0, 1), repeat=2):
                corner = list(idx)
                for t, step in zip(transverse, steps):
                    corner[t] += step
                corners.append(all(i < n for i, n in zip(corner, shape)) and dense[tuple(corner)])
            faces[idx] = all(corners)
        expected = np.flatnonzero(faces)
        assert_same(sparse.contact_faces_flat(axis), expected)
        assert_same(_sheet_contact_faces_flat(SheetFootprint(shape, normal, 3, mask), axis), expected)


def dense_span(fp, axis, nodes, declared_lo, declared_hi, domain_hi, *, union=None,
               volume_edges=None, edge_offset=.35, periodic=False, fed=None, normal_axis=None,
               surroundings=None):
    """Dense oracle expressed as per-node end ownership and outside-cell lengths.

    With ``surroundings`` the end rows and the metal one cell past them are read
    node by node and handed to the shared edge rule.
    """
    from rfx.mesh_edges import SolvedSheetSpan
    fp = np.asarray(fp, bool)
    occupied = list(zip(*np.nonzero(fp)))
    if not occupied:
        return None
    shape = fp.shape
    rows = sorted({p[axis] for p in occupied})
    transverse = tuple(t for t in range(3) if t != axis)
    if normal_axis is None:
        candidates = [t for t in transverse if len({p[t] for p in occupied}) == 1]
        if len(candidates) == 1:
            normal_axis = candidates[0]
    nodes = np.asarray(nodes, float)[:shape[axis]]
    tol = 1e-9 * max(float(domain_hi), 1e-12)
    if periodic and abs(declared_hi - domain_hi) <= tol and declared_lo >= -tol and rows[0] == 0:
        rows = (rows[1:] if declared_lo > tol else rows) + [shape[axis]]
        nodes = np.append(nodes, domain_hi)
    i0, i1 = int(rows[0]), int(rows[-1])
    def joined(end, neighbor):
        edge = min(end, neighbor)
        if periodic:
            end, neighbor, edge = end % shape[axis], neighbor % shape[axis], edge % shape[axis]
        end_nodes = [p for p in occupied if p[axis] == end]
        for p in end_nodes:
            hit = False
            if normal_axis is not None and shape[normal_axis] > 1:
                for edges in (union if isinstance(union, (tuple, list)) else None, volume_edges):
                    if edges is None or edges[normal_axis] is None:
                        continue
                    for start in (p[normal_axis], p[normal_axis] - 1):
                        if 0 <= start < shape[normal_axis] - 1:
                            q = list(p)
                            q[normal_axis] = start
                            hit |= bool(edges[normal_axis][tuple(q)])
            q = list(p)
            q[axis] = edge
            if isinstance(union, (tuple, list)):
                if union[axis] is not None:
                    hit |= bool(union[axis][tuple(q)])
            elif union is not None:
                q[axis] = neighbor
                hit |= bool(union[tuple(q)])
                q[axis] = edge
            if volume_edges is not None:
                hit |= bool(volume_edges[axis][tuple(q)])
            if fed is not None:
                hit |= bool(fed[p])
            if not hit:
                return False
        return bool(end_nodes)
    free_lo = bool((periodic or i0 > 0) and (periodic or declared_lo > tol) and not joined(i0, i0 - 1))
    free_hi = bool((periodic or i1 + 1 < len(nodes)) and
                   (periodic or declared_hi < domain_hi - tol) and not joined(i1, i1 + 1))
    def offset(end, side):
        if surroundings is None:
            return None
        across = 3 - axis - normal_axis
        own = [p for p in occupied if p[axis] == end % shape[axis]]
        row = np.zeros(shape[across], bool)
        gap = False
        for p in own:
            row[p[across]] = True
            for edges in (union if isinstance(union, (tuple, list)) else None, volume_edges):
                for t in range(3):
                    q = list(p)
                    q[axis] = end + side if t != axis or side > 0 else end - 2
                    if periodic:
                        q[axis] %= shape[axis]
                    if edges is not None and edges[t] is not None and 0 <= q[axis] < shape[axis]:
                        gap |= bool(edges[t][tuple(q)])
        return surroundings.edge(axis, end, side, normal_axis, own[0][normal_axis], row,
                                 width=i1 - i0, one_cell_gap=gap)
    lo, hi = float(nodes[i0]), float(nodes[i1])
    below = offset(i0, -1) if free_lo else None
    above = offset(i1, 1) if free_hi else None
    if free_lo:
        previous = nodes[i0 - 1] if i0 else nodes[shape[axis] - 1] - domain_hi
        lo -= (edge_offset if below is None else below.cells) * float(nodes[i0] - previous)
    if free_hi:
        following = nodes[i1 + 1] if i1 + 1 < len(nodes) else nodes[(i1 + 1) % shape[axis]] + domain_hi
        hi += (edge_offset if above is None else above.cells) * float(following - nodes[i1])
    return SolvedSheetSpan(i0, i1, lo, hi, free_lo, free_hi, below, above)


@pytest.mark.parametrize('normal', range(3))
@pytest.mark.parametrize('top', (False, True))
@pytest.mark.parametrize('strip', (False, True))
@pytest.mark.parametrize('join', ('none', 'touching', 'volume', 'fed', 'partial', 'legacy'))
@pytest.mark.parametrize('periodic', (False, True))
def test_solved_spans_all_end_conditions(normal, top, strip, join, periodic):
    from rfx.mesh_edges import solved_sheet_span
    shape = (7, 8, 9)
    uv = tuple(t for t in range(3) if t != normal)
    k = shape[normal] - 1 if top else 3
    mask = np.zeros(tuple(shape[t] for t in uv), bool)
    mask[2:5, 2:3 if strip else 6] = True
    fp = SheetFootprint(shape, normal, k, mask)
    dense = dense_plane(shape, normal, k, mask)
    sparse = SparsePlaneMask.from_footprint(fp)
    for axis in range(3):
        nodes = np.cumsum(np.r_[0., np.linspace(.8, 1.2, shape[axis])])
        union = tuple(np.zeros(shape, bool) for _ in range(3))
        volume = tuple(np.zeros(shape, bool) for _ in range(3))
        fed = np.zeros(shape, bool)
        if join in ('volume', 'partial'):
            volume[normal][:] = True
            if join == 'partial':
                volume[normal][::2, ::2, ::2] = False
        if join == 'touching':
            union[axis][:] = True
        if join == 'fed':
            fed[:] = True
        if join == 'legacy':
            union = np.ones(shape, bool)
        for semantic_normal in (None, *(t for t in range(3) if t != axis)):
            kwargs = dict(union=union, volume_edges=volume, fed=fed,
                          normal_axis=semantic_normal, periodic=periodic)
            expected = dense_span(dense, axis, nodes, .5, float(nodes[-2]), float(nodes[-1]), **kwargs)
            for value in (fp, sparse):
                assert solved_sheet_span(value, axis, nodes, .5, float(nodes[-2]), float(nodes[-1]), **kwargs) == expected
    assert solved_sheet_span(SparsePlaneMask.empty(shape), 0, np.arange(7), 1, 4, 6) is None


@pytest.mark.parametrize('shape', tuple(product((1, 2, 3, 5), repeat=3)))
@pytest.mark.parametrize('normal', range(3))
def test_guide_closure_matches_dense_including_vacuous_axes(shape, normal):
    from rfx.preflight.absorber import _pec_walls_closing_a_guide
    mask = np.ones(tuple(n for t, n in enumerate(shape) if t != normal), bool)
    sheet = SheetSpec(normal, min(1, shape[normal] - 1), SheetFootprint(shape, normal, min(1, shape[normal] - 1), mask))
    dense = dense_edges(sheet, (False,) * 3)
    sparse = sheet_sparse_edge_masks(sheet, shape, (False,) * 3)
    expected = set()
    for n in range(3):
        transverse = tuple(t for t in range(3) if t != n)
        closed = np.ones(shape[n], bool)
        count = 0
        for c, p in (transverse, transverse[::-1]):
            sel = [slice(None)] * 3
            sel[c], sel[p] = slice(0, shape[c] - 1), slice(1, shape[p] - 1)
            view = dense[c][tuple(sel)]
            count += view.size
            closed &= view.all(axis=transverse)
        if count and closed.any():
            expected.add('geometry[0]')
    entry = SimpleNamespace(label='geometry[0]', kind='sheet', edges=lambda *args: sparse)
    ctx = SimpleNamespace(grid=SimpleNamespace(shape=shape), periodic=(False,) * 3,
                          error=None, pec_entries=lambda: (entry,))
    sim = SimpleNamespace(_pec_faces={f'{a}_{side}' for a in 'xyz' for side in ('lo', 'hi')},
                          _campaign_ctx=lambda: ctx)
    assert _pec_walls_closing_a_guide(sim) == expected


@pytest.mark.parametrize('normal', range(3))
@pytest.mark.parametrize('plane', (0, 2, 6))
@pytest.mark.parametrize('cell_axes', tuple(product((False, True), repeat=3)))
def test_interior_plane_clipping(normal, plane, cell_axes):
    from rfx.geometry.rasterize_grid import interior_lattice_mask
    shape = (7, 8, 9)
    mask = np.ones(tuple(n for t, n in enumerate(shape) if t != normal), bool)
    fp = SheetFootprint(shape, normal, plane, mask)
    grid = SimpleNamespace(periodic_axes='y', **{f'pad_{a}_{s}': 1 for a in 'xyz' for s in ('lo', 'hi')})
    dense = dense_plane(shape, normal, plane, mask)
    expected = np.zeros(shape, bool)
    for p in np.ndindex(shape):
        if all(1 <= p[t] < shape[t] - 1 - int(cell_axes[t] and t != 1) for t in range(3)):
            expected[p] = dense[p]
    actual = interior_lattice_mask(fp, grid, cell_axes=cell_axes)
    assert isinstance(actual, SheetFootprint)
    assert_same(np.asarray(actual), expected)


def inspection_model(scenario, normal=2):
    """Public synthetic boxes exercise all inspection routes without stepping."""
    from rfx.boundaries.spec import BoundarySpec
    kwargs = dict(freq_max=5e9, domain=(.012, .010, .008), dx=.001, boundary='pec', snap='declared')
    if scenario == 'graded':
        kwargs['dz_profile'] = np.array([.0008, .0012] * 4)
    if scenario == 'tmz':
        kwargs.update(domain=(.012, .010, .001), mode='2d_tmz')
    if scenario in ('periodic', 'wrapped'):
        kwargs['boundary'] = BoundarySpec(x='periodic', y='periodic', z='pec')
    if scenario in ('pad', 'guide'):
        kwargs.update(boundary=BoundarySpec(x='pec', y='pec', z='cpml'), cpml_layers=2)
    sim = Simulation(**kwargs)
    lo, hi = [.002, .002, .002], [.007, .007, .006]
    if scenario == 'tmz':
        lo[2], hi[2] = 0., .001
    lo[normal] = hi[normal] = 0. if scenario == 'tmz' and normal == 2 else .003
    seam_axis = 1 if normal == 0 else 0
    if scenario in ('periodic', 'wrapped'):
        length = kwargs['domain'][seam_axis]
        lo[seam_axis], hi[seam_axis] = (0., length) if scenario == 'periodic' else (length - .002, length)
    if scenario == 'pad':
        lo[2], hi[2] = -.002, .003
        lo[normal] = hi[normal] = .003
    if scenario == 'guide':
        lo, hi = [0., 0., .003], [.012, .010, .003]
    if scenario == 'pinned':
        sim.add_pinned_sheet(normal_axis=normal, plane_index=3, i_range=(2, 6), j_range=(2, 6))
    elif scenario == 'copper':
        sim.add_material('copper', sigma=5.8e7)
        sim.add(Box(lo, hi), material='copper')
    elif scenario == 'lossy':
        sim.add_thin_conductor(Box(lo, hi), sigma_bulk=1e4, surface_impedance_f0=5e9)
    elif scenario == 'refused':
        hi[normal] = lo[normal] + .0001
        sim.add(Box(lo, hi), material='pec')
    else:
        sim.add(Box(lo, hi), material='pec')
    if scenario == 'wrapped':
        left, right = list(lo), list(hi)
        left[seam_axis], right[seam_axis] = 0., .003
        sim.add(Box(left, right), material='pec')
    if scenario == 'dielectric':
        sim.add_material('slab', eps_r=3.)
        sim.add(Box((.001, .001, .001), (.009, .009, .007)), material='slab')
    if scenario == 'touching':
        other_lo, other_hi = list(lo), list(hi)
        a = (normal + 1) % 3
        other_lo[a], other_hi[a] = hi[a], hi[a] + .002
        sim.add(Box(other_lo, other_hi), material='pec')
    if scenario == 'junction':
        sim.add(Box((.006, .001, .001), (.009, .009, .007)), material='pec')
    return sim


def normalized(value):
    """Compare every record field, including dense bytes, without object identities."""
    if isinstance(value, (SheetFootprint, SparsePlaneMask, np.ndarray)):
        array = np.asarray(value)
        return array.shape, array.dtype.str, array.tobytes()
    if isinstance(value, np.generic):
        return value.item()
    if is_dataclass(value):
        return {f.name: normalized(getattr(value, f.name)) for f in fields(value) if f.compare}
    if isinstance(value, dict):
        return {k: normalized(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return tuple(normalized(v) for v in value)
    if hasattr(value, '__array__'):
        return normalized(np.asarray(value))
    return value


def inspect(sim):
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        record = sim.realized_geometry()
        report = sim.fidelity_report(print_report=False)
        issues = tuple(issue.to_dict() for issue in sim.preflight())
    return record, report, issues


def install_dense_oracle(monkeypatch):
    """Restore dense query execution while leaving public classification unchanged."""
    import rfx.boundaries.pec as pec
    import rfx.realized_geometry as records
    import rfx.fidelity as fidelity
    import rfx.mesh_edges as mesh
    from rfx.preflight.realization import _EntryRealization
    original_edges = _EntryRealization.edges
    def edges(self, periodic, shape):
        if self.kind == 'sheet':
            if self._edges is None:
                self._edges = dense_edges(self.sheet, periodic)
            return self._edges
        if self.kind not in ('volume', 'wire'):
            self._edges = tuple(np.zeros(shape, bool) for _ in range(3))
            return self._edges
        return original_edges(self, periodic, shape)
    def readonly(value):
        if isinstance(value, SheetFootprint):
            array = dense_plane(value.shape, value.normal_axis, value.plane, value.mask)
        elif isinstance(value, SparsePlaneMask):
            array = np.zeros(value.shape, bool)
            if value.normal_axis is not None:
                uv = iter(slice(o, o + n) for o, n in zip(value.origin, value.crop.shape))
                index = tuple(value.plane if t == value.normal_axis else next(uv) for t in range(3))
                array[index] = value.crop
        else:
            array = np.asarray(value)
        return np.frombuffer(array.tobytes(), dtype=array.dtype).reshape(array.shape)
    monkeypatch.setattr(_EntryRealization, 'edges', edges)
    monkeypatch.setattr(records, '_readonly', readonly)
    monkeypatch.setattr(pec, 'sheet_sparse_edge_masks', lambda sheet, shape, periodic: dense_edges(sheet, periodic))
    monkeypatch.setattr(mesh, 'solved_sheet_span', dense_span)
    for name in ('any', 'all', 'sum', 'nonzero'):
        def dense_method(self, *args, _name=name, **kwargs):
            return getattr(np.asarray(self), _name)(*args, **kwargs)
        monkeypatch.setattr(pec._PlaneArray, name, dense_method)
    monkeypatch.setattr(pec._PlaneArray, '__getitem__', lambda self, index: np.asarray(self)[index])
    monkeypatch.setattr(fidelity, '_sheet_contact_faces_flat',
                        lambda fp, normal: np.flatnonzero(fidelity._sheet_contact_faces(fp, normal)))


@pytest.mark.parametrize('normal', range(3))
@pytest.mark.parametrize('scenario', ('uniform', 'graded', 'copper', 'tmz', 'periodic', 'wrapped',
                                      'pinned', 'touching', 'junction', 'dielectric', 'pad', 'guide',
                                      'refused', 'lossy'))
def test_inspection_bit_identity_and_sparse_storage(monkeypatch, scenario, normal):
    sim = inspection_model(scenario, normal)
    record, report, issues = inspect(sim)
    expected = normalized((record, report, issues))
    for entity in record.entities:
        if entity.kind == 'sheet':
            assert isinstance(vars(entity)['mask'], SparsePlaneMask)
            assert all(isinstance(m, SparsePlaneMask) for m in vars(entity)['edge_masks'])
            assert entity.sheet.footprint.mask.ndim == 2
            assert not entity.mask.flags.writeable
            for actual, oracle in zip(entity.edge_masks, dense_edges(entity.sheet, record.periodic), strict=True):
                assert_same(np.asarray(actual), oracle)
    for entry in (*sim._campaign_ctx().entry_realizations(), *sim._campaign_ctx().interior_pec_entries()):
        if entry.kind in ('sheet', 'lossy', 'refused'):
            edges = entry.edges(record.periodic, record.edge_masks[0].shape)
            assert all(isinstance(m, SparsePlaneMask) for m in edges)
    assert all(isinstance(m, np.ndarray) and not m.flags.writeable for m in record.edge_masks)
    with monkeypatch.context() as dense_patch:
        install_dense_oracle(dense_patch)
        dense_record, dense_report, dense_issues = inspect(inspection_model(scenario, normal))
        for entity in dense_record.entities:
            if entity.kind == 'sheet':
                assert isinstance(entity.mask, np.ndarray)
                assert all(isinstance(m, np.ndarray) for m in entity.edge_masks)
        actual = normalized((dense_record, dense_report, dense_issues))
    assert actual == expected


@pytest.mark.parametrize('side', (24, 40, 64))
@pytest.mark.parametrize('entrypoint', ('realized_geometry', 'fidelity_report', 'preflight'))
def test_multisheet_peak_and_retained_memory(side, entrypoint):
    """Warm caches before tracing; compare count growth with the dense N*S cost."""
    import warnings
    def model(count):
        sim = Simulation(5e9, (side * .001,) * 3, dx=.001, boundary='pec', snap='declared')
        for i in range(count):
            z = (2 + i % (side - 4)) * .001
            sim.add_thin_conductor(Box((.003, .003, z), (.006, .006, z)))
        return sim
    def call(sim):
        return (sim.fidelity_report(print_report=False) if entrypoint == 'fidelity_report'
                else getattr(sim, entrypoint)())
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        call(model(0))
        measurements = []
        for count in (0, 16, 64, 192):
            sim = model(count)
            gc.collect()
            tracemalloc.start()
            result = call(sim)
            retained, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            record = sim.realized_geometry()
            masks = [m for entity in record.entities if entity.kind == 'sheet'
                     for m in (vars(entity)['mask'], *vars(entity)['edge_masks'])]
            assert len(masks) == 4 * count
            assert all(isinstance(m, SparsePlaneMask) for m in masks)
            assert sum(m.crop.nbytes for m in masks) <= count * 4 * 16
            for entity in record.entities:
                if entity.kind == 'sheet':
                    assert vars(entity)['mask'].crop.ndim == 2
                    assert all(m.crop.ndim == 2 for m in vars(entity)['edge_masks'])
            measurements.append((retained, peak))
            del result, record, sim, masks
        for column in (0, 1):
            incremental = measurements[-1][column] - measurements[1][column]
            assert incremental <= 15 * 1024 ** 2
            if side >= 40:
                assert incremental < 7 * (192 - 16) * side ** 3 / 10
        if side == 64:
            dense_cost = 7 * 192 * side ** 3
            for column in (0, 1):
                growth = measurements[-1][column] - measurements[0][column]
                assert growth <= 25 * 1024 ** 2
                assert growth < dense_cost / 10


def test_crop_storage_independent_of_full_plane_and_grid_volume():
    for side in (16, 64, 192):
        shape = (side,) * 3
        mask = np.zeros((side, side), bool)
        mask[3:6, 5:9] = True
        sparse = SparsePlaneMask.from_plane(shape, 2, 2, mask)
        assert sparse.origin == (3, 5) and sparse.crop.shape == (3, 4)
        assert sparse.crop.nbytes == 12
        assert SparsePlaneMask.empty(shape).crop.nbytes == 0


@pytest.mark.parametrize('shape', ((1, 1, 1), (1, 4, 5), (4, 1, 5), (4, 5, 1)))
def test_full_plane_all_and_reduction_dtype(shape):
    normal = shape.index(1)
    mask = np.ones(tuple(n for t, n in enumerate(shape) if t != normal), bool)
    fp = SheetFootprint(shape, normal, 0, mask)
    dense = np.ones(shape, bool)
    for value in (fp, SparsePlaneMask.from_footprint(fp)):
        for axis in AXES:
            for name in ('sum', 'any', 'all'):
                assert_same(getattr(value, name)(axis), getattr(dense, name)(axis))


def test_constructor_validation_and_source_independence():
    for shape in ((0, 2, 3), (2, -1, 3), (2, 3)):
        with pytest.raises(ValueError):
            SparsePlaneMask.empty(shape)
    shape = (5, 6, 7)
    mask = np.zeros((5, 6), bool)
    mask[1:3, 2:4] = True
    sparse = SparsePlaneMask.from_plane(shape, 2, 4, mask)
    mask[:] = False
    assert int(sparse.sum()) == 4
    for normal, plane, view in ((3, 0, mask), (2, 7, mask), (2, -1, mask), (2, 0, mask[:, :-1])):
        with pytest.raises(ValueError):
            SparsePlaneMask.from_plane(shape, normal, plane, view)
    with pytest.raises(ValueError):
        SparsePlaneMask(shape, 2, 1, (0, 0), np.zeros((2, 2), bool))


def test_entry_empty_edges_and_shifted_sheet_counts():
    from rfx.preflight.realization import _EntryRealization
    for kind in ('lossy', 'refused'):
        entry = _EntryRealization(label='thin_conductor[0]', name='synthetic', shape=None, kind=kind)
        edges = entry.edges((False,) * 3, (7, 8, 9))
        assert entry._edges is edges
        assert all(isinstance(m, SparsePlaneMask) and m.crop.nbytes == 0 for m in edges)
    sim = inspection_model('uniform')
    sim.realized_geometry()
    ctx = sim._campaign_ctx()
    for entry in ctx.entry_realizations():
        if entry.kind == 'sheet':
            expected = sum(int(m.sum()) for m in dense_edges(entry.sheet, ctx.periodic))
            assert entry.edge_count_shifted(ctx, 0, 0.) == expected


def test_fidelity_named_pec_and_dielectric_face_overlap():
    copper = inspection_model('copper')
    record, report, _ = inspect(copper)
    assert record.entities[0].kind == 'sheet'
    row = next(row for row in report if row['entity'].startswith('geometry[0]'))
    assert row['material']['sigma'] == 5.8e7 and row['n_cells'] == 0
    _, report, _ = inspect(inspection_model('dielectric'))
    row = next(row for row in report if row['entity'].startswith('geometry[1]'))
    assert any(finding['kind'] == 'dielectric-after-conductor-no-op' for finding in row['findings'])


@pytest.mark.parametrize('bad', (True, False, np.bool_(True), 1.0, np.float64(1.0)))
@pytest.mark.parametrize('field', ('normal_axis', 'plane'))
def test_sparse_plane_integer_validation(bad, field):
    kwargs = dict(shape=(5, 6, 7), normal_axis=2, plane=1)
    kwargs[field] = bad
    with pytest.raises(ValueError):
        SparsePlaneMask(**kwargs, origin=(0, 0), crop=np.ones((2, 2), bool))
    with pytest.raises(ValueError):
        SparsePlaneMask.from_plane(**kwargs, plane_mask_2d=np.ones((5, 6), bool))
    valid = SparsePlaneMask.from_plane((5, 6, 7), np.int64(2), np.int64(1), np.ones((5, 6), bool))
    assert type(valid.normal_axis) is int and type(valid.plane) is int


@pytest.mark.parametrize('normal', range(3))
def test_node_ranges_independent_dense(normal):
    shape = (7, 8, 9)
    uv = tuple(t for t in range(3) if t != normal)
    ranges = ((1, 4), (2, 5))
    sheet = SheetSpec.from_node_ranges(shape, normal_axis=normal, plane=3, in_plane_ranges=ranges)
    expected = np.zeros(shape, bool)
    for idx in np.ndindex(shape):
        expected[idx] = idx[normal] == 3 and all(lo <= idx[t] <= hi for t, (lo, hi) in zip(uv, ranges))
    assert_same(np.asarray(sheet.footprint), expected)
    for actual, oracle in zip(sheet_sparse_edge_masks(sheet, shape, (False,) * 3),
                              dense_edges(sheet, (False,) * 3), strict=True):
        assert_same(np.asarray(actual), oracle)


@pytest.mark.parametrize('periodic', (False, True))
@pytest.mark.parametrize('curved', (False, True))
@pytest.mark.parametrize('normal', range(3))
def test_shape_sheet_independent_dense_sampler(periodic, curved, normal):
    from rfx.geometry.csg import Sphere
    from rfx.geometry.rasterize_grid import GridCoords, sheet_spec_from_shape
    lines = tuple(np.arange(8, dtype=float) for _ in range(3))
    coords = GridCoords(*lines, (8, 8, 8))
    grid = SimpleNamespace(periodic_axes=''.join('xyz'[t] for t in range(3) if t != normal) if periodic else '',
                           domain=(8.,) * 3)
    lo, hi = [1., 1., 1.], [6., 6., 6.]
    if periodic:
        lo, hi = [0., 0., 0.], [8., 8., 8.]
    lo[normal] = hi[normal] = 3.
    shape = Sphere((3., 3., 3.), 2.25) if curved else Box(lo, hi)
    sheet = sheet_spec_from_shape(shape, coords, (np.ones(8),) * 3,
                                  normal_axis=normal, grid=grid)
    expected = np.zeros(coords.shape, bool)
    for idx in np.ndindex(coords.shape):
        point = tuple(float(i) for i in idx)
        inside = (sum((point[t] - 3.) ** 2 for t in range(3) if t != normal) <= 2.25 ** 2
                  if curved else all(lo[t] <= point[t] <= hi[t] for t in range(3) if t != normal))
        expected[idx] = idx[normal] == 3 and inside
    assert_same(np.asarray(sheet.footprint), expected)


@pytest.mark.parametrize('normal', range(3))
@pytest.mark.parametrize('precomputed', (False, True))
def test_conductor_width_axes_independent_dense(normal, precomputed):
    from rfx.model.conductors import ConductorWidthAxis, conductor_width_axes
    from rfx.model.sheet_surroundings import SheetSurroundings
    shape = (7, 8, 9)
    uv = tuple(t for t in range(3) if t != normal)
    mask = np.zeros(tuple(shape[t] for t in uv), bool)
    mask[2:5, 2:6] = True
    fp = SheetFootprint(shape, normal, 3, mask)
    sheet = SheetSpec(normal, 3, fp)
    dense = dense_plane(shape, normal, 3, mask)
    nodes = tuple(np.arange(n + 1, dtype=float) for n in shape)
    bounds = ((1.5,) * 3, (5.5,) * 3)
    union = dense_edges(sheet, (False,) * 3)
    spans = tuple(dense_span(dense, a, nodes[a], bounds[0][a], bounds[1][a], float(shape[a]),
                             union=union, normal_axis=normal,
                             surroundings=None if precomputed or a == normal else SheetSurroundings(
                                 nodes, shape, (False,) * 3, shape)) for a in range(3))
    source = SimpleNamespace(normal_axis=normal, solved_spans=spans) if precomputed else sheet
    root = SimpleNamespace(periodic=(False,) * 3, grid=SimpleNamespace(shape=shape, periodic_axes=''))
    sim = SimpleNamespace(_domain=shape)
    actual = conductor_width_axes(root, sim, fp, kind='sheet', sheet=source, node_based=True,
                                  f0_spec=None, bounds=bounds, sizes=(np.ones(9),) * 3, nodes=nodes,
                                  interior=(SimpleNamespace(sheet=sheet),))
    expected = []
    for a in range(3):
        rows = [idx[a] for idx in np.ndindex(shape) if dense[idx]]
        i0, i1 = min(rows), max(rows)
        span = spans[a]
        expected.append(ConductorWidthAxis(i0, i1, None, float(i0) if a == normal else span.lo,
                        float(i1) if a == normal else span.hi,
                        None if a == normal else span.comparison_bounds(bounds[0][a], bounds[1][a], shape[a]),
                        None if a == normal else (span.free_lo, span.free_hi),
                        None if a == normal else (span.offset_lo, span.offset_hi)))
    assert actual == tuple(expected)


@pytest.mark.parametrize('name', ('mul', 'add', 'sub', 'and_', 'or_', 'xor', 'eq', 'ne', 'lt', 'le', 'gt', 'ge'))
@pytest.mark.parametrize('operand', ('numpy', 'scalar', 'jax'))
@pytest.mark.parametrize('reverse', (False, True))
def test_public_plane_operators(name, operand, reverse):
    """Public entity arrays preserve dense values, dtypes and unsupported operations."""
    import jax.numpy as jnp
    record = inspection_model('uniform').realized_geometry()
    entity = next(e for e in record.entities if e.kind == 'sheet')
    sheet = entity.sheet
    dense = dense_plane(sheet.footprint.shape, sheet.normal_axis, sheet.plane, sheet.footprint.mask)
    pairs = [(entity.mask, dense), *zip(entity.edge_masks, dense_edges(sheet, record.periodic))]
    if name not in ('eq', 'ne'):
        pairs.append((sheet.footprint, dense))
    other = {'numpy': np.ones(dense.shape, np.int32), 'scalar': 2,
             'jax': jnp.ones(dense.shape, jnp.int32)}[operand]
    op = getattr(operator, name)
    for value, oracle in pairs:
        args = (other, value) if reverse else (value, other)
        expected_args = (other, oracle) if reverse else (oracle, other)
        try:
            expected = op(*expected_args)
        except (TypeError, ValueError) as error:
            with pytest.raises(type(error)):
                op(*args)
        else:
            actual = op(*args)
            assert np.array_equal(actual, expected)
            assert np.asarray(actual).dtype == np.asarray(expected).dtype


@pytest.mark.parametrize('name', ('neg', 'invert', 'T', 'reshape', 'transpose', 'max', 'min', 'mean',
                                  'tolist', 'astype', 'copy', 'ravel', 'flatten', 'argmax', 'size', 'nbytes'))
def test_public_plane_methods(name):
    record = inspection_model('uniform').realized_geometry()
    entity = next(e for e in record.entities if e.kind == 'sheet')
    sheet = entity.sheet
    dense = dense_plane(sheet.footprint.shape, sheet.normal_axis, sheet.plane, sheet.footprint.mask)
    for value, oracle in [(entity.mask, dense), *zip(entity.edge_masks, dense_edges(sheet, record.periodic))]:
        def call(array):
            if name in ('neg', 'invert'):
                return getattr(operator, name)(array)
            if name in ('T', 'size', 'nbytes'):
                return getattr(array, name)
            args = {'reshape': ((-1,),), 'astype': (np.float32,)}.get(name, ())
            return getattr(array, name)(*args)
        try:
            expected = call(oracle)
        except TypeError:
            with pytest.raises(TypeError):
                call(value)
        else:
            actual = call(value)
            assert np.array_equal(actual, expected)
            assert np.asarray(actual).dtype == np.asarray(expected).dtype


def test_public_footprint_numpy_multiply():
    sheet = next(e.sheet for e in inspection_model('uniform').realized_geometry().entities if e.kind == 'sheet')
    dense = dense_plane(sheet.footprint.shape, sheet.normal_axis, sheet.plane, sheet.footprint.mask)
    assert_same(np.ones(dense.shape) * sheet.footprint, np.ones(dense.shape) * dense)


def test_public_sheet_identity():
    first = SheetSpec.from_node_ranges((7, 8, 9), normal_axis=2, plane=3, in_plane_ranges=((1, 4), (2, 5)))
    second = SheetSpec.from_node_ranges((7, 8, 9), normal_axis=2, plane=3, in_plane_ranges=((1, 4), (2, 5)))
    assert isinstance(hash(first), int)
    assert first == first
    assert not (first == second)
    assert first.footprint == first.footprint
    assert first.footprint != second.footprint
    with pytest.raises(TypeError):
        hash(SparsePlaneMask.from_footprint(first.footprint))


@pytest.mark.parametrize('scenario', ('uniform', 'lossy', 'refused', 'junction'))
def test_public_entity_masks_keep_main_contract(monkeypatch, scenario):
    import jax
    import jax.numpy as jnp
    sim = inspection_model(scenario)
    record = sim.realized_geometry()
    with monkeypatch.context() as patch:
        install_dense_oracle(patch)
        oracle = inspection_model(scenario).realized_geometry()
    for entity, expected in zip(record.entities, oracle.entities, strict=True):
        assert type(entity.mask) is np.ndarray
        assert_same(entity.mask, expected.mask)
        assert entity.mask.dtype == bool and not entity.mask.flags.writeable
        for actual, dense in zip(entity.edge_masks, expected.edge_masks, strict=True):
            assert type(actual) is np.ndarray
            assert_same(actual, dense)
            assert actual.dtype == bool and not actual.flags.writeable
        assert entity == entity and replace(entity) == entity and copy.copy(entity) == entity
        if entity.kind != 'sheet':
            assert entity.mask is entity.mask
        mask = entity.mask
        dense = expected.mask
        assert_same(jnp.sum(mask), jnp.sum(dense))
        assert_same(jnp.where(mask, 1, 0), jnp.where(dense, 1, 0))
        assert int(jax.jit(lambda m: m.sum())(mask)) == int(dense.sum())
        assert_same(mask / 2, dense / 2)
        with np.errstate(divide='ignore', invalid='ignore'):
            assert_same(np.ones(mask.shape) / mask, np.ones(dense.shape) / dense)
        assert mask.argmin() == dense.argmin()
        assert (True in mask) == (True in dense)
        if entity.kind == 'sheet':
            assert isinstance(vars(entity)['mask'], SparsePlaneMask)
            assert all(isinstance(m, SparsePlaneMask) for m in vars(entity)['edge_masks'])
            assert bool(entity.sheet.footprint) is True
        assert {'mask', 'edge_masks'} <= {f.name for f in fields(entity)}
        copied = replace(entity, mask=mask, edge_masks=entity.edge_masks)
        assert_same(copied.mask, dense)
        assert_same(copied.edge_masks, expected.edge_masks)
        if entity.kind == 'sheet':
            assert isinstance(vars(copied)['mask'], SparsePlaneMask)
            assert all(isinstance(m, SparsePlaneMask) for m in vars(copied)['edge_masks'])
