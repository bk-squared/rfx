"""Stage-1 node tensors and the Werner--Bauer--Cary triplet mean."""
from dataclasses import dataclass
from functools import partial
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from rfx.geometry import smoothing as smooth
from rfx.geometry._smoothing_media import Media, decode, material_tangent
from rfx.geometry._smoothing_support import CellSupport, edge_supports, node_support, normal_support


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class NodeTensor:
    """Kottke fallback, triplet tensors, Eq. 10 couplings and edge masks.

    ``xi`` retains attempt 1's node tensors solely for fallback/composition.
    The update uses ``cross`` and the assembled triplet diagonal instead.
    ``guard_count`` counts replaced triplets over all material groups.
    """

    xi: tuple
    bulk: tuple
    active: tuple
    triplets: object
    cross: tuple
    guard_count: object
    pec_keep: tuple | None = None
    cross_reverse: tuple | None = None


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class SmoothedEps:
    """Assembly-only iterable; TensorOperands.of separates its operands. The diagonal smoothing has no nodes."""

    diagonal: tuple
    nodes: Any
    sigma: tuple | None = None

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
    """Node-local (minus, plus) cell lengths and the dual cell they form."""
    from rfx.geometry.rasterize_grid import cell_sizes_from_nonuniform_grid

    sizes = cell_sizes_from_nonuniform_grid(grid)
    xp = np if smooth._host_path(*sizes) else jnp
    lengths = smooth._cell_width_pairs(xp, sizes, grid.periodic_axes)
    return lengths, node_support(lengths)


def _union(xp, grid, shapes, coords, *, distance=False, cell=None,
           normal_source=False, record=None, contact_fn=None, solids=None):
    from rfx._internal._periodic import periodic_sdf
    from rfx.geometry._smoothing_solid import capture_solid
    from rfx.model.realization_integrals import host_owner
    union = owner = None
    normal: tuple | None = None
    cell = uniform_cell(grid) if cell is None else cell
    for shape_index, shape in enumerate(shapes):
        normal_fn = smooth._grid_normal_fn(grid, shape)
        read = partial(periodic_sdf, grid, shape, coords, smooth._get_sdf_fn(shape), xp=xp,
                       normal_fn=normal_fn, return_image=True)
        sdf, ns, image = (read(contact_fn=contact_fn) if solids is None else solids.distance(
            xp, lambda lookup: read(contact_fn=lookup), shape_index, coords, cell, contact_fn, normal_fn))
        if union is None or normal is None:
            owner = host_owner(sdf) if distance else None
            union, normal = sdf, ns
            source = xp.asarray(shape_index, dtype=xp.int32)
            source_image = image
        else:
            owner = host_owner(sdf, shape_index, owner, union) if distance else None
            closer = sdf < union
            source = xp.where(closer, shape_index, source)
            source_image = tuple(xp.where(closer, k, old)
                                 for k, old in zip(image, source_image))
            normal = tuple(xp.where(closer, n, old) for n, old in zip(ns, normal))
            union = xp.minimum(union, sdf)
    support = normal_support(xp, cell, normal)
    result = (support.fill(xp, union), normal)
    if distance:
        from rfx.model.realization_integrals import capture
        record = capture if record is None else record
        if solids is None:
            record(grid, shapes, result[0], owner, 3)
        else:
            capture_solid(grid, solids.stacks.lattice, record, solids.stacks.groups, solids.key, shapes, result[0],
                          owner, coords, normal, 3)
        distance_result = result + (union,)
        return distance_result + (source, source_image) if normal_source else distance_result
    return result + (source, source_image) if normal_source else result


def _next(xp, a, axis, periodic):
    if periodic[axis]:
        return xp.roll(a, -1, axis)
    return xp.take(a, xp.minimum(xp.arange(a.shape[axis]) + 1, a.shape[axis] - 1), axis)


class _NodeInputs(NamedTuple):
    lengths: tuple | None
    node_cell: CellSupport | None
    samples: dict
    edge_cells: dict | None
    pad: np.ndarray


def _box_tangent(grid, shapes, coords, lengths, masks, scope, media):
    """Differentiate the exact Box series of parallel slices on the written supports.

    A slice of relative length l contributes -l <sigma> / <eps>² to
    inverse permittivity. Each rectangle uses the last covering image.
    """
    from rfx.geometry.box_content import _breaks, _classify, _widths

    lines, widths = _widths(grid, coords, lengths)
    boxes, _ = _classify(grid, shapes, masks, float(lines[2][0]))
    lo, hi, codes = (np.asarray(v) for v in zip(*boxes))
    codes = codes.astype(np.intp)
    indices = np.nonzero(scope.written)
    points = np.stack([line[i] for line, i in zip(lines, indices)], axis=1)
    minus, plus = (np.stack([w[s][i] for w, i in zip(widths, indices)], axis=1)
                   for s in (0, 1))

    def support(axis, sign):
        start, stop = points - minus / 2, points + plus / 2
        start[:, axis] = points[:, axis] - sign * minus[:, axis]
        stop[:, axis] = points[:, axis] + (1 - sign) * plus[:, axis]
        meets = np.all((lo <= stop[:, None]) & (hi >= start[:, None]), axis=-1)
        count = meets.sum(axis=1)
        k = max(1, int(count.max()))
        slots = np.argsort(~meets, axis=1, kind="stable")[:, :k]
        valid = np.arange(k) < count[:, None]

        def slices(a):
            lower, upper = lo[slots, a], hi[slots, a]
            cuts = _breaks(start[:, a], stop[:, a], lower, upper, valid)
            for left, right in zip(cuts.T, cuts.T[1:]):
                if np.any(right > left):
                    mid = ((left + right) / 2)[:, None]
                    yield ((right - left) / (stop[:, a] - start[:, a]),
                           valid & (lower < mid) & (mid < upper))

        b, c = (a for a in range(3) if a != axis)
        rows, columns = list(slices(b)), list(slices(c))
        tangent = np.zeros(len(points))
        low = np.full(len(points), len(media.eps), dtype=np.intp)
        high = np.full(len(points), -1, dtype=np.intp)
        for fraction, along in slices(axis):
            eps, loss = np.zeros(len(points)), np.zeros(len(points))
            for width, row in rows:
                for height, column in columns:
                    inside = along & row & column
                    owner = np.zeros(len(points), dtype=np.intp)
                    for i in range(k):
                        owner = np.where(inside[:, i], codes[slots[:, i]], owner)
                    area = width * height
                    eps += area * media.eps[owner]
                    loss += area * media.sigma[owner]
                    present = (fraction > 0) & (area > 0)
                    low = np.where(present, np.minimum(low, owner), low)
                    high = np.where(present, np.maximum(high, owner), high)
            tangent -= fraction * loss / eps**2
        inverse = scope.values[axis][sign][indices]
        result = np.zeros_like(scope.weight)
        result[indices] = np.where(low == high, -media.sigma[low] * inverse**2, tangent)
        return result

    return tuple(tuple(support(a, s) for s in (0, 1)) for a in range(3))


def _planar_triplets(xp, grid, supported, nodes, ns, f, support, signed_distance,
                     lengths, pieces, eps, xi):
    """Build the guarded triplets and their node fallback from one painted line."""
    from rfx.geometry.triplet_tensor import build_triplets, matrices

    interface = (f > 0) & (f < 1)
    content, series = smooth._support_content(
        xp, pieces, pieces.face, support.outer, mixture=(f, eps, None))
    outside = content.eps
    inv_perp = xp.where(content.single,
                        f / eps + (1.0 - f) / (outside + 1e-30),
                        f / eps + (1.0 - f) * content.inv)
    inv_par = 1.0 / (f * eps + (1.0 - f) * outside + 1e-30)
    entries = [n * n * inv_perp + (1 - n * n) * inv_par for n in ns]
    for a, (hit, inv) in series.items():
        entries[a] = xp.where(hit, inv, entries[a])
    entries += [ns[i] * ns[j] * (inv_perp - inv_par) for i, j in ((0, 1), (0, 2), (1, 2))]
    xi = [xp.where(f >= 1, 1.0 / eps if i < 3 else 0.0,
                   xp.where(interface, value, old))
          for i, (value, old) in enumerate(zip(entries, xi))]
    current, guards, touched = build_triplets(
        xp, grid, supported, nodes, ns, eps, outside, matrices(xp, xi),
        signed_distance=signed_distance, cell_lengths=lengths, outside_pieces=pieces)
    return xi, current, guards, touched


def _planar_diagonals(planar, medium, codes, table, old):
    """Node fallback and triplet diagonals of one painted line under a medium table."""
    fallback, tensors, _, _ = planar(jnp, table[medium], decode(codes, table), old)
    return fallback, jnp.diagonal(tensors, axis1=-2, axis2=-1)


def compute_node_tensor_eps(grid, shapes, background_eps=1.0, *, field_dtype=None,
                            nominal_h_max=None, sigmas=None, keys=None):
    """Host-float64 concrete geometry, or the smoother's traced JAX path.

    Same-material groups use the existing union, nearest analytic normal and
    SDF cell-length rule. Outside media are sampled beyond the surface,
    excluding only the normal-source (SDF shape, image), as for Yee operands.
    With sigmas, also return the material directional derivative of the
    diagonal on the same edge selection, before any film or lumped stamp.
    keys group the shapes by declared medium when ε holds sampled values.
    """
    from rfx.geometry.rasterize_grid import (
        coords_from_uniform_grid, coords_from_nonuniform_grid, centres_from_nonuniform_grid,
    )
    from rfx.geometry._smoothing_slabs import slab_width
    from rfx.model.graded_grid import NonUniformGrid
    from rfx.geometry.box_content import box_scope
    from rfx.geometry._smoothing_solid import solver_media

    graded = isinstance(grid, NonUniformGrid)
    coords = coords_from_nonuniform_grid(grid) if graded else coords_from_uniform_grid(grid)
    shapes, sigmas, keys = solver_media(grid, shapes, sigmas, keys)
    lengths, node_cell = node_metrics(grid) if graded else (None, None)
    cell_lengths = node_cell.widths if node_cell is not None else (uniform_cell(grid),)
    masks = smooth._fallback_masks([s for s, _ in shapes], lambda s: smooth._material_fallback_mask(s, grid))
    host = smooth._host_path(*coords[:3], *cell_lengths, background_eps,
                            *(e for _, e in shapes), *(sigmas if sigmas is not None else ()),
                            *(p for s, _ in shapes for p in smooth._shape_parameters(s)),
                            *masks.values())
    xp = np if host else jnp
    width = slab_width(grid.shape) if host else None
    split = width is not None and width < grid.shape[0]
    if not split:
        scope = box_scope(grid, shapes, coords, lengths, background_eps, masks, host=host)
    field_dtype = jnp.float32 if field_dtype is None else field_dtype
    acc_dtype = np.float64 if host else field_dtype
    painted, media = shapes, None
    if sigmas is not None or keys is not None:
        painted, media = Media.encode(xp, shapes, sigmas, background_eps, acc_dtype, keys)
    centres = None
    if graded:
        centres = centres_from_nonuniform_grid(grid, coords)
        nodes_1d = [xp.asarray(a).reshape(tuple(len(a) if b == axis else 1 for b in range(3)))
                    for axis, a in enumerate(coords[:3])]
        centres_1d = [xp.asarray(a).reshape(tuple(len(a) if b == axis else 1 for b in range(3)))
                      for axis, a in enumerate(centres[:3])]
        samples = {name: tuple(centres_1d[b] if b == a else nodes_1d[b] for b in range(3))
                   for a, name in enumerate(('ex', 'ey', 'ez'))}
        edge_cells = edge_supports(lengths)
    else:
        samples = smooth._uniform_sample_coords(xp, coords, uniform_cell(grid))
        edge_cells = None
    pad = np.zeros(grid.shape, dtype=bool)
    for axis, a in enumerate('xyz'):
        for side in ('lo', 'hi'):
            count = getattr(grid, f'pad_{a}_{side}')
            if count:
                sl = [slice(None)] * 3
                sl[axis] = slice(0, count) if side == 'lo' else slice(-count, None)
                pad[tuple(sl)] = True
    groups = smooth._medium_groups(painted, grid, nominal_h_max=nominal_h_max)
    contact_grid = partial(smooth.ContactGrid, grid, coords, centres, lengths)
    evaluate = partial(_node_region, xp, grid, groups, masks, background_eps, nominal_h_max,
                       acc_dtype, graded, media, painted)
    periodic = tuple(a in grid.periodic_axes or (a == 'z' and getattr(grid, 'is_2d', False))
                     for a in 'xyz')
    data = _NodeInputs(lengths, node_cell, samples, edge_cells, pad)
    if split:
        return _host_nodes(grid, shapes, coords, data, background_eps, masks, field_dtype,
                           width, evaluate, periodic, contact_grid, sigmas is not None)

    lattice = contact_grid()

    def assemble(contacts):
        return _assemble_edges(xp, periodic, lengths, pad, *evaluate(contacts, coords, data, scope, lattice=lattice),
                               field_dtype=field_dtype)

    return lattice.evaluate(xp, groups.declared, nominal_h_max, assemble, nodes=True)


def _node_region(xp, grid, groups, masks, background_eps, nominal_h_max, acc_dtype,
                 graded, media, drawn, contacts, coords, data, scope, *, lattice, region=None, owned=None,
                 record=None):
    from rfx.geometry.triplet_tensor import matrices
    from rfx.geometry.box_content import apply_box_scope, is_exact_box
    from rfx.geometry._smoothing_solid import magnetic_walls, mirror_wall_nodes
    from rfx.geometry._smoothing_stack import Solids

    from rfx.model.realization_integrals import capture

    lengths, node_cell, samples, edge_cells, pad = data
    region_shape = pad.shape
    background = smooth._background_arrays(xp, region_shape, background_eps, acc_dtype)
    midpoint = smooth._kottke_region(
        xp, groups, samples, edge_cells if graded else grid.dx,
        background, masks, grid, nominal_h_max, capture if record is None else record,
        contacts, region, lattice=lattice, media=media)
    x, y, z = (xp.asarray(a, dtype=acc_dtype) for a in coords[:3])
    nodes = (x[:, None, None], y[None, :, None], z[None, None, :])
    xi = [xp.full(region_shape, 1.0 / background_eps, dtype=acc_dtype) for _ in range(3)]
    xi += [xp.zeros(region_shape, dtype=acc_dtype) for _ in range(3)]
    triplets = xp.broadcast_to(matrices(xp, xi), (8,) + region_shape + (3, 3))
    midpoint_sigma = dtriplets = box_tangent = None
    lossy = media is not None and media.sigma is not None
    if lossy:
        midpoint, midpoint_sigma = midpoint
        if not all(is_exact_box(shape) for shape, _ in groups.declared):
            dxi = [xp.zeros_like(a) for a in xi]
            dtriplets = xp.zeros((8,) + region_shape + (3,), dtype=acc_dtype)
    guard_count = xp.asarray(0, dtype=xp.int32)
    bulk = xp.ones(region_shape, dtype=bool)
    mid_bulk = [bulk.copy() for _ in range(3)]
    for key, (medium, group) in groups.items():
        eps = medium if media is None else media.eps[medium]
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
            if lossy:
                slope = -media.sigma[medium] / eps**2
                dxi = [xp.where(mask, slope if i < 3 else 0., a) for i, a in enumerate(dxi)]
                dtriplets = xp.where(mask[None, ..., None], slope, dtriplets)
            bulk = xp.where(mask, True, bulk)
        supported = [s for s in group if smooth._has_sdf(s)]
        if not supported:
            continue
        positions = [i for i, owner_key in enumerate(groups.declaration_groups) if owner_key == key
                     and i not in groups.images and smooth._has_sdf(groups.declared[i][0])]
        solids = Solids(groups.stacks.on(lattice), key, None, positions, {})
        f, ns, signed_distance, source, source_image = _union(
            xp, grid, supported, nodes, distance=True, cell=node_cell,
            normal_source=True, record=record, solids=solids,
            contact_fn=None if contacts is None else partial(contacts.contact, None))
        interface = (f > 0) & (f < 1)
        support = normal_support(xp, node_cell if graded else uniform_cell(grid), ns)
        pieces = smooth._outside_pieces(
            xp, groups, key, nodes, signed_distance, ns, support,
            background_eps if media is None else 0, masks, grid, normal_source=source,
            normal_image=source_image, nominal_h_max=nominal_h_max,
            contacts=contacts, readers=solids.found)
        codes = None
        if media is not None:
            codes, pieces = pieces, decode(pieces, media.eps)

        def planar(module, e, line, previous):
            return _planar_triplets(module, grid, supported, nodes, ns, f, support,
                                    signed_distance, lengths, line, e, previous)

        previous = xi
        xi, current, guards, touched = planar(xp, eps, pieces, previous)
        del pieces
        if dtriplets is not None:
            dxi, dcurrent = material_tangent(
                xp, partial(_planar_diagonals, planar, medium, codes),
                (media.eps, previous), (media.sigma, dxi))
            dtriplets = xp.where(touched[..., None], dcurrent, dtriplets)
        del codes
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
                           cell=edge_cells[('ex', 'ey', 'ez')[axis]] if graded else None,
                           solids=solids._replace(component=axis, found={}),
                           contact_fn=None if contacts is None else partial(contacts.contact, axis))
            mid_bulk[axis] = xp.where(fm > 0, fm >= 1, mid_bulk[axis])
    triplets = mirror_wall_nodes(xp, grid, apply_box_scope(triplets, scope), region)
    if dtriplets is not None and magnetic_walls(grid):
        dtriplets = xp.diagonal(mirror_wall_nodes(
            xp, grid, dtriplets[..., None] * xp.eye(3, dtype=dtriplets.dtype), region), axis1=-2, axis2=-1)
    if lossy and scope is not None and scope.written.any():
        exact = _box_tangent(grid, drawn, coords, lengths, masks, scope, media)
        box_tangent = (np.where(scope.written, scope.weight, 0.), exact)
    return xi, triplets, guard_count, mid_bulk, midpoint, midpoint_sigma, dtriplets, box_tangent


def _tangent_ends(xp, dtriplets, weights, box_tangent):
    """Differentiate the four incident diagonal terms of each node end.

    The four weights at either end sum to one half on both meshes.
    Exact Box content is common to all four, so blend it once per end.
    """
    from rfx.geometry.triplet_tensor import SIGNS

    def end(a, s):
        planar = 0.
        if dtriplets is not None:
            planar = sum((weights[a][t] if weights is not None else 0.125) * dtriplets[t, ..., a]
                         for t, signs in enumerate(SIGNS) if signs[a] == s)
        if box_tangent is None:
            return planar
        w, exact = box_tangent
        return xp.where(w == 1, exact[a][s] / 2, w * exact[a][s] / 2 + (1 - w) * planar)

    return tuple(tuple(end(a, s) for s in (0, 1)) for a in range(3))


def _assemble_edges(xp, periodic, lengths, pad, xi, triplets, guard_count, mid_bulk,
                    midpoint, midpoint_sigma, dtriplets, box_tangent, *, field_dtype=None):
    """Combine the incident triplets before narrowing the assembled operands."""
    from rfx.geometry.triplet_tensor import SIGNS, coefficients, triplet_weights

    triplet_bulk = xp.all(triplets == triplets[..., :1, :1] * xp.eye(3), axis=(-2, -1))
    bulk_ends = tuple(tuple(xp.all(xp.stack([
        triplet_bulk[t] for t, signs in enumerate(SIGNS) if signs[a] == s]), axis=0)
        for s in (0, 1)) for a in range(3))
    edge_bulk = tuple(bulk_ends[a][0] & _next(xp, bulk_ends[a][1], a, periodic)
                      & mid_bulk[a] for a in range(3))
    cross_reverse = None
    weights = triplet_weights(xp, lengths) if lengths is not None else None
    if weights is not None:
        ends, cross, cross_reverse = coefficients(xp, triplets, weights)
    else:
        ends, cross = coefficients(xp, triplets)
    diagonal = tuple(xp.where(edge_bulk[a] | pad, midpoint[a],
                             1.0 / (ends[a][0] + _next(xp, ends[a][1], a, periodic)))
                     for a in range(3))
    sigma = midpoint_sigma
    if dtriplets is not None or box_tangent is not None:
        dends = _tangent_ends(xp, dtriplets, weights, box_tangent)
        sigma = tuple(
            xp.where(edge_bulk[a] | pad, midpoint_sigma[a],
                     -diagonal[a]**2 * (dends[a][0] + _next(xp, dends[a][1], a, periodic)))
            for a in range(3))
    if field_dtype is None:
        return SmoothedEps(diagonal, NodeTensor(
            tuple(xi), edge_bulk, tuple(~(b | pad) for b in edge_bulk),
            triplets, cross, guard_count, cross_reverse=cross_reverse), sigma)

    def cast_arrays(arrays):
        return tuple(jnp.asarray(a, dtype=field_dtype) for a in arrays)
    return SmoothedEps(cast_arrays(diagonal), NodeTensor(
        cast_arrays(xi), tuple(jnp.asarray(b) for b in edge_bulk),
        tuple(jnp.asarray(~(b | pad)) for b in edge_bulk),
        cast_arrays((triplets,))[0], cast_arrays(cross),
        jnp.asarray(guard_count),
        cross_reverse=None if cross_reverse is None else cast_arrays(cross_reverse)),
        None if sigma is None else cast_arrays(sigma))


def _host_nodes(grid, shapes, coords, data, background_eps, masks, field_dtype,
                width, evaluate, periodic, contact_grid, with_sigma):
    """Write final-precision leaves once. Only the plus-x neighbour needs a halo."""
    from rfx.geometry._smoothing_slabs import Slabs, cut
    from rfx.geometry.box_content import box_scope

    slabs = Slabs(grid, shapes, coords, width)
    dtype = jax.dtypes.canonicalize_dtype(field_dtype)
    shape = grid.shape
    inv = 1.0 / background_eps
    diagonal = tuple(np.full(shape, background_eps, dtype=dtype) for _ in range(3))
    sigma = tuple(np.zeros(shape, dtype=dtype) for _ in range(3)) if with_sigma else None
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
        lattice = contact_grid(region=region)
        local = _assemble_edges(
            np, periodic, part.lengths, part.pad,
            *evaluate(lattice, lines, part, scope, lattice=lattice, region=region, owned=n, record=record))
        nodes = local.nodes
        guards += nodes.guard_count
        for targets, values in ((diagonal, local.diagonal), (sigma, local.sigma),
                                (xi, nodes.xi),
                                (bulk, nodes.bulk), (active, nodes.active),
                                (cross, nodes.cross), (reverse, nodes.cross_reverse)):
            if targets is not None:
                for target, value in zip(targets, values):
                    target[(..., *dest)] = value[..., :n, :, :]
        triplets[(slice(None), *dest)] = nodes.triplets[:, :n]
    slabs.finish()
    return jax.device_put(SmoothedEps(diagonal, NodeTensor(
        xi, bulk, active, triplets, cross, guards, cross_reverse=reverse), sigma))
