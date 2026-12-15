"""Stage-1 node tensors and the Werner--Bauer--Cary triplet mean."""
from dataclasses import dataclass, field, replace
from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from rfx.geometry import smoothing as smooth


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class NodeTensor:
    """Kottke fallback, triplet tensors, Eq. 10 couplings and edge masks.

    ``xi`` retains attempt 1's node tensors solely for fallback/composition.
    The update uses ``cross`` and the assembled triplet diagonal instead.
    ``guard_count`` counts replaced triplets over all material groups.
    Concrete geometry keeps ``triplets`` on the host. A run needs only their
    per-node identity test for TF/SF admission, never the matrices themselves.
    """

    xi: tuple
    bulk: tuple
    active: tuple
    triplets: object
    triplet_identity: object = field(default=None, kw_only=True)
    cross: tuple
    guard_count: object
    pec_keep: tuple | None = None
    cross_reverse: tuple | None = None


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class SmoothedEps:
    """Assembly-only iterable; TensorOperands.of separates its two operands."""

    diagonal: tuple
    nodes: NodeTensor

    def __iter__(self):
        return iter(self.diagonal)

    def __len__(self):
        return 3

    def __getitem__(self, index):
        return self.diagonal[index]


def uniform_cell(grid):
    """The one cell width of a grid whose three axes are equal and constant."""
    widths = {float(grid.cells(a)[0]) for a in range(3)}
    if not all(grid.is_constant(a) for a in range(3)) or len(widths) != 1:
        raise NotImplementedError("the node/triplet tensor needs equal constant cells on every axis")
    return widths.pop()


def node_metrics(grid):
    """Node-local (minus, plus) cell lengths and per-axis dual extents."""
    from rfx.geometry.rasterize_grid import cell_sizes_from_nonuniform_grid

    sizes = cell_sizes_from_nonuniform_grid(grid)
    xp = np if smooth._host_path(*sizes) else jnp
    lengths = smooth._cell_width_pairs(xp, sizes, grid.periodic_axes)
    return lengths, tuple((minus + plus) / 2 for minus, plus in lengths)


def _union(xp, grid, shapes, coords, *, distance=False, fill_length=None,
           normal_source=False, record=None):
    from rfx._internal._periodic import periodic_sdf

    from rfx.model.realization_integrals import host_owner
    union = nearest = normal = owner = None
    for shape_index, shape in enumerate(shapes):
        sdf, ns, image = periodic_sdf(
            grid, shape, coords, smooth._get_sdf_fn(shape), xp=xp,
            normal_fn=smooth._grid_normal_fn(grid, shape), return_image=True)
        if union is None or normal is None:
            owner = host_owner(sdf) if distance else None
            union, nearest, normal = sdf, xp.abs(sdf), ns
            best_s = sdf
            source = xp.asarray(shape_index, dtype=xp.int32)
            source_image = image
        else:
            owner = host_owner(sdf, shape_index, owner, union) if distance else None
            closer = xp.abs(sdf) < nearest
            best_s = xp.where(closer, sdf, best_s)
            source = xp.where(closer, shape_index, source)
            source_image = tuple(xp.where(closer, k, old)
                                 for k, old in zip(image, source_image))
            normal = tuple(xp.where(closer, n, old) for n, old in zip(ns, normal))
            nearest = xp.minimum(nearest, xp.abs(sdf))
            union = xp.minimum(union, sdf)
    h = (uniform_cell(grid) if fill_length is None else
         smooth._normal_cell_length(xp, fill_length, normal))
    result = (xp.clip(0.5 - union / h, 0.0, 1.0), normal)
    if distance:
        from rfx.model.realization_integrals import capture
        (capture if record is None else record)(grid, shapes, result[0], owner, 3)
        distance_result = result + (union,)
        return distance_result + (source, source_image, best_s) if normal_source else distance_result
    return result + (source, source_image, best_s) if normal_source else result


def _next(xp, a, axis, periodic):
    if periodic[axis]:
        return xp.roll(a, -1, axis)
    return xp.take(a, xp.minimum(xp.arange(a.shape[axis]) + 1, a.shape[axis] - 1), axis)


class _NodeInputs(NamedTuple):
    lengths: tuple | None
    fill_length: tuple | None
    samples: dict
    mid_length: dict | None
    midpoint: tuple | None
    pad: np.ndarray


def compute_node_tensor_eps(grid, shapes, background_eps=1.0, *, field_dtype=None,
                            nominal_h_max=None):
    """Host-float64 concrete geometry, or the smoother's traced JAX path.

    Same-material groups use the existing union, nearest analytic normal and
    SDF cell-length rule. Outside media are sampled beyond the surface,
    excluding only the normal-source (SDF shape, image), as for Yee operands.
    """
    from rfx.geometry.rasterize_grid import (
        coords_from_uniform_grid, coords_from_nonuniform_grid, centres_from_nonuniform_grid,
    )
    from rfx.geometry._smoothing_slabs import slab_width
    from rfx.model.graded_grid import NonUniformGrid
    from rfx.geometry.box_content import box_scope

    graded = isinstance(grid, NonUniformGrid)
    coords = coords_from_nonuniform_grid(grid) if graded else coords_from_uniform_grid(grid)
    lengths, fill_length = node_metrics(grid) if graded else (None, None)
    cell_lengths = fill_length if fill_length is not None else (uniform_cell(grid),)
    masks = smooth._fallback_masks([s for s, _ in shapes], lambda s: smooth._material_fallback_mask(s, grid))
    host = smooth._host_path(*coords[:3], *cell_lengths, background_eps,
                            *(e for _, e in shapes),
                            *(p for s, _ in shapes for p in smooth._shape_parameters(s)),
                            *masks.values())
    xp = np if host else jnp
    width = slab_width(grid.shape) if host else None
    split = width is not None and width < grid.shape[0]
    if not split:
        scope = box_scope(grid, shapes, coords, lengths, background_eps, masks, host=host)
    field_dtype = jnp.float32 if field_dtype is None else field_dtype
    acc_dtype = np.float64 if host else field_dtype
    midpoint = None
    if graded:
        centres = centres_from_nonuniform_grid(grid, coords)
        nodes_1d = [xp.asarray(a).reshape(tuple(len(a) if b == axis else 1 for b in range(3)))
                    for axis, a in enumerate(coords[:3])]
        centres_1d = [xp.asarray(a).reshape(tuple(len(a) if b == axis else 1 for b in range(3)))
                      for axis, a in enumerate(centres[:3])]
        samples = {name: tuple(centres_1d[b] if b == a else nodes_1d[b] for b in range(3))
                   for a, name in enumerate(('ex', 'ey', 'ez'))}
        mid_length = smooth._yee_cell_extents(lengths)
        if not split:
            midpoint = smooth._kottke_smooth(
                xp, shapes, samples, mid_length,
                tuple(xp.full(grid.shape, background_eps, dtype=acc_dtype) for _ in range(3)),
                masks, grid=grid, nominal_h_max=nominal_h_max)
    else:
        if not split:
            midpoint = smooth._smoothed_eps_uniform(
                xp, grid, coords, shapes, background_eps, masks, nominal_h_max=nominal_h_max, dtype=field_dtype)
        samples = smooth._uniform_sample_coords(xp, coords, uniform_cell(grid))
        mid_length = None
    pad = np.zeros(grid.shape, dtype=bool)
    for axis, a in enumerate('xyz'):
        for side in ('lo', 'hi'):
            count = getattr(grid, f'pad_{a}_{side}')
            if count:
                sl = [slice(None)] * 3
                sl[axis] = slice(0, count) if side == 'lo' else slice(-count, None)
                pad[tuple(sl)] = True
    groups = smooth._medium_groups(shapes, grid, nominal_h_max=nominal_h_max)
    evaluate = partial(_node_region, xp, grid, groups, masks, background_eps, nominal_h_max,
                       acc_dtype, graded)
    periodic = tuple(a in grid.periodic_axes or (a == 'z' and getattr(grid, 'is_2d', False))
                     for a in 'xyz')
    data = _NodeInputs(lengths, fill_length, samples, mid_length, midpoint, pad)
    if split:
        return _host_nodes(grid, shapes, coords, data, background_eps, masks, field_dtype,
                           width, evaluate, periodic)
    xi, triplets, guard_count, mid_bulk, midpoint = evaluate(coords, data, scope)
    return _assemble_edges(xp, periodic, lengths, pad, xi, triplets, guard_count,
                           mid_bulk, midpoint, field_dtype=field_dtype)


def _node_region(xp, grid, groups, masks, background_eps, nominal_h_max, acc_dtype,
                 graded, coords, data, scope, *, region=None, owned=None,
                 record=None):
    from rfx.geometry.triplet_tensor import build_triplets, matrices
    from rfx.geometry.box_content import apply_box_scope

    lengths, fill_length, samples, mid_length, midpoint, pad = data
    region_shape = pad.shape
    if region is not None:
        background = smooth._background_arrays(np, region_shape, background_eps, np.float64)
        midpoint = smooth._kottke_region(
            np, groups, samples, mid_length if graded else grid.dx,
            background, masks, grid, nominal_h_max, record, region)
    x, y, z = (xp.asarray(a, dtype=acc_dtype) for a in coords[:3])
    nodes = (x[:, None, None], y[None, :, None], z[None, None, :])
    xi = [xp.full(region_shape, 1.0 / background_eps, dtype=acc_dtype) for _ in range(3)]
    xi += [xp.zeros(region_shape, dtype=acc_dtype) for _ in range(3)]
    triplets = xp.broadcast_to(matrices(xp, xi), (8,) + region_shape + (3, 3))
    guard_count = xp.asarray(0, dtype=xp.int32)
    bulk = xp.ones(region_shape, dtype=bool)
    mid_bulk = [bulk.copy() for _ in range(3)]
    for key, (eps, group) in groups.items():
        for shape in group:
            if smooth._has_sdf(shape):
                continue
            mask = masks[id(shape)]
            if mask is None:
                continue
            if region is not None:
                mask = np.broadcast_to(mask, grid.shape)[region]
            xi = [xp.where(mask, 1.0 / eps if i < 3 else 0.0, a) for i, a in enumerate(xi)]
            triplets = xp.where(mask[None, ..., None, None], xp.eye(3) / eps, triplets)
            bulk = xp.where(mask, True, bulk)
        supported = [s for s in group if smooth._has_sdf(s)]
        if not supported:
            continue
        f, ns, signed_distance, source, source_image, best_s = _union(
            xp, grid, supported, nodes, distance=True, fill_length=fill_length,
            normal_source=True, record=record)
        interface = (f > 0) & (f < 1)
        length = (smooth._normal_cell_length(xp, fill_length, ns) if graded
                  else uniform_cell(grid))
        pieces = smooth._outside_pieces(
            xp, groups, key, nodes, signed_distance, ns, length,
            background_eps, masks, grid, normal_source=source,
            normal_image=source_image, best_s=best_s, nominal_h_max=nominal_h_max)
        content = smooth._segment_content(xp, pieces, pieces.face, length / 2)
        outside = content.eps
        inv_perp = xp.where(content.single,
                            f / eps + (1.0 - f) / (outside + 1e-30),
                            f / eps + (1.0 - f) * content.inv)
        inv_par = 1.0 / (f * eps + (1.0 - f) * outside + 1e-30)
        entries = [n * n * inv_perp + (1 - n * n) * inv_par for n in ns]
        entries += [ns[i] * ns[j] * (inv_perp - inv_par) for i, j in ((0, 1), (0, 2), (1, 2))]
        xi = [xp.where(f >= 1, 1.0 / eps if i < 3 else 0.0,
                       xp.where(interface, value, old))
              for i, (value, old) in enumerate(zip(entries, xi))]
        current, guards, touched = build_triplets(
            xp, grid, supported, nodes, ns, eps, outside, matrices(xp, xi),
            signed_distance=signed_distance, cell_lengths=lengths, outside_pieces=pieces)
        triplets = xp.where(touched[..., None, None], current, triplets)
        if scope is not None:
            touched = touched & ~scope.replaced
        counted = guards & touched
        if region is not None:
            counted = counted[:, :owned]
        guard_count = guard_count + xp.sum(counted, dtype=xp.int32)
        bulk = xp.where(f > 0, ~interface, bulk)
        for axis, sample in enumerate(samples.values()):
            fm, _ = _union(xp, grid, supported, sample,
                           fill_length=mid_length[('ex', 'ey', 'ez')[axis]] if graded else None)
            mid_bulk[axis] = xp.where(fm > 0, fm >= 1, mid_bulk[axis])
    triplets = apply_box_scope(triplets, scope)
    return xi, triplets, guard_count, mid_bulk, midpoint


def _assemble_edges(xp, periodic, lengths, pad, xi, triplets, guard_count, mid_bulk,
                    midpoint, *, field_dtype=None):
    """Combine the incident triplets before narrowing the assembled operands."""
    from rfx.geometry.triplet_tensor import SIGNS, coefficients, triplet_weights

    triplet_bulk = xp.all(triplets == triplets[..., :1, :1] * xp.eye(3), axis=(-2, -1))
    bulk_ends = tuple(tuple(xp.all(xp.stack([
        triplet_bulk[t] for t, signs in enumerate(SIGNS) if signs[a] == s]), axis=0)
        for s in (0, 1)) for a in range(3))
    edge_bulk = tuple(bulk_ends[a][0] & _next(xp, bulk_ends[a][1], a, periodic)
                      & mid_bulk[a] for a in range(3))
    cross_reverse = None
    if lengths is not None:
        ends, cross, cross_reverse = coefficients(xp, triplets, triplet_weights(xp, lengths))
    else:
        ends, cross = coefficients(xp, triplets)
    diagonal = tuple(xp.where(edge_bulk[a] | pad, midpoint[a],
                             1.0 / (ends[a][0] + _next(xp, ends[a][1], a, periodic)))
                     for a in range(3))
    if field_dtype is None:
        return SmoothedEps(diagonal, NodeTensor(
            tuple(xi), edge_bulk, tuple(~(b | pad) for b in edge_bulk),
            triplets, cross, guard_count, cross_reverse=cross_reverse))

    def cast_arrays(arrays):
        return tuple(jnp.asarray(a, dtype=field_dtype) for a in arrays)
    return SmoothedEps(cast_arrays(diagonal), NodeTensor(
        cast_arrays(xi), tuple(jnp.asarray(b) for b in edge_bulk),
        tuple(jnp.asarray(~(b | pad)) for b in edge_bulk),
        xp.asarray(triplets, dtype=jax.dtypes.canonicalize_dtype(field_dtype)), cast_arrays(cross),
        jnp.asarray(guard_count),
        cross_reverse=None if cross_reverse is None else cast_arrays(cross_reverse)))


def _host_nodes(grid, shapes, coords, data, background_eps, masks, field_dtype,
                width, evaluate, periodic):
    """Write final-precision leaves once. Only the plus-x neighbour needs a halo."""
    from rfx.geometry._smoothing_slabs import Slabs, cut
    from rfx.geometry.box_content import box_scope

    slabs = Slabs(grid, shapes, coords, width)
    dtype = jax.dtypes.canonicalize_dtype(field_dtype)
    shape = grid.shape
    inv = 1.0 / background_eps
    diagonal = tuple(np.full(shape, background_eps, dtype=dtype) for _ in range(3))
    xi = tuple(np.full(shape, inv if a < 3 else 0., dtype=dtype) for a in range(6))
    bulk = tuple(np.ones(shape, dtype=bool) for _ in range(3))
    active = tuple(np.zeros(shape, dtype=bool) for _ in range(3))
    triplets = np.empty((8,) + shape + (3, 3), dtype=dtype)
    triplets[...] = np.diag([inv] * 3)

    def couplings():
        return tuple(np.zeros((2, 2) + shape, dtype=dtype) for _ in range(3))

    cross = couplings()
    reverse = None if data.lengths is None else couplings()
    guards = np.int32(0)
    for dest, record in slabs:
        x = dest[0]
        n = x.stop - x.start
        indices = np.arange(x.start, x.stop + 1)
        if x.stop == shape[0]:
            indices[-1] = 0 if 'x' in grid.periodic_axes else x.stop - 1
        region = (indices, *dest[1:])
        lines = tuple(a[s] for a, s in zip(coords[:3], region))
        part = cut(data, region)
        scope = box_scope(grid, shapes, lines, part.lengths, background_eps, masks, host=True)
        local = _assemble_edges(
            np, periodic, part.lengths, part.pad,
            *evaluate(lines, part, scope, region=region, owned=n, record=record))
        nodes = local.nodes
        guards += nodes.guard_count
        for targets, values in ((diagonal, local.diagonal), (xi, nodes.xi),
                                (bulk, nodes.bulk), (active, nodes.active),
                                (cross, nodes.cross), (reverse, nodes.cross_reverse)):
            if targets is not None:
                for target, value in zip(targets, values):
                    target[(..., *dest)] = value[..., :n, :, :]
        triplets[(slice(None), *dest)] = nodes.triplets[:, :n]
    slabs.finish()
    result = jax.device_put(SmoothedEps(diagonal, NodeTensor(
        xi, bulk, active, None, cross, guards, cross_reverse=reverse)))
    return replace(result, nodes=replace(result.nodes, triplets=triplets))
