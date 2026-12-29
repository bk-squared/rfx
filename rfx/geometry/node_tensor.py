"""Stage-1 node tensors and the Werner--Bauer--Cary triplet mean."""
from dataclasses import dataclass, replace
from functools import partial
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from rfx.geometry import smoothing as smooth
from rfx.geometry._smoothing_media import (
    Media, decode, material_samples, material_tangent, picked, sampled_tangent, with_empty_pieces)
from rfx.geometry._smoothing_support import CellSupport, Surface, edge_supports, node_support, normal_support


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class NodeTensor:
    """Kottke fallback, triplet tensors, Eq. 10 couplings and edge masks.

    ``xi`` retains attempt 1's node tensors solely for fallback/composition.
    The update uses ``cross`` and the assembled triplet diagonal instead, so a
    solve asks the builder for neither ``xi`` nor ``triplets`` (324 bytes per
    node in single precision); there they are ``()`` and None.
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
    mu: tuple | None = None
    volume_eps: tuple | None = None
    poles: tuple | None = None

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
    cell = uniform_cell(grid) if cell is None else cell
    surface = Surface(xp, grid, coords, cell)
    for shape_index, shape in enumerate(shapes):
        normal_fn = smooth._grid_normal_fn(grid, shape)
        read = partial(periodic_sdf, grid, shape, coords, smooth._get_sdf_fn(shape), xp=xp,
                       normal_fn=normal_fn, return_image=True)
        sdf, ns, image = (read(contact_fn=contact_fn) if solids is None else solids.distance(
            xp, lambda lookup: read(contact_fn=lookup), shape_index, coords, cell, contact_fn, normal_fn))
        carried = [] if solids is None else [r for (index, _), r in solids.found.items()
                                             if index == solids.positions[shape_index]]
        surface.add(shape_index, shape, sdf, ns, image, carried)
    union, normal, owner = surface.distance, surface.normal, surface.owner
    source, source_image = surface.source, surface.image
    support = normal_support(xp, cell, normal)
    result = (support.fill(xp, union), normal)
    if distance:
        from rfx.model.realization_integrals import capture
        record = capture if record is None else record
        if solids is None:
            record(grid, shapes, result[0], owner, 3)
        else:
            capture_solid(grid, solids.stacks.lattice, record, solids.stacks.groups, solids.key, shapes, result[0],
                          owner, normal, 3)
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


def _box_tangent(grid, shapes, coords, lengths, masks, scope, permittivities, sigmas):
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
        low = np.full(len(points), len(permittivities), dtype=np.intp)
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
                    eps += area * permittivities[owner]
                    loss += area * sigmas[owner]
                    present = (fraction > 0) & (area > 0)
                    low = np.where(present, np.minimum(low, owner), low)
                    high = np.where(present, np.maximum(high, owner), high)
            tangent -= fraction * loss / eps**2
        inverse = scope.values[axis][sign][indices]
        result = np.zeros_like(scope.weight)
        result[indices] = np.where(low == high, -sigmas[low] * inverse**2, tangent)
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


class _PlanarBody(NamedTuple):
    """The plane of one painted group at the nodes, and its line of outside media."""
    grid: Any
    supported: Any
    nodes: Any
    ns: Any
    f: Any
    support: Any
    distance: Any
    lengths: Any
    line: Any

    def tensors(self, xp, eps, line, previous):
        return _planar_triplets(xp, self.grid, self.supported, self.nodes, self.ns, self.f, self.support,
                                self.distance, self.lengths, line, eps, previous)

    def geometry(self):
        return self.ns, self.f, self.support, self.distance, self.lengths, self.line

    def on(self, geometry):
        return self._replace(**dict(zip(("ns", "f", "support", "distance", "lengths", "line"), geometry)))

    def near(self):
        """The body at the nodes whose dual cell its plane can cut, their indices, and the nodes whole inside.

        Host arrays only. The picked nodes keep three axes, (1, 1, n), so nothing takes a medium table for one.
        """
        widths = self.lengths or ((uniform_cell(self.grid),) * 2,) * 3
        reach = sum(np.abs(n) * np.maximum(*w) for n, w in zip(self.ns, widths))
        whole = np.abs(self.distance) > reach * (1 + 1e-9)
        inside = whole & (self.f >= 1) & (self.distance < 0)
        index = tuple(i[None, None] for i in np.nonzero(~(inside | whole & (self.f <= 0) & (self.distance > 0))))
        return self.on(picked(self.geometry(), inside.shape, index)), index, inside


def _planar_diagonals(body, medium, xp, geometry, table, old):
    """Node fallback and triplet diagonals of one painted line under a medium table, the node axes last."""
    body = body.on(geometry)
    fallback, tensors, _, _ = body.tensors(xp, table[medium], decode(body.line, table), old)
    return fallback, xp.moveaxis(xp.diagonal(tensors, axis1=-2, axis2=-1), -1, 1)


class _NodeEdges:
    """Node fallback and triplets under one medium table, and their changes along its directions."""

    def __init__(self, xp, media, xi, triplets, *, boxes_only):
        self.xp, self.media, self.triplets = xp, media, triplets
        self.xi = [np.array(a) for a in xi] if xp is np else list(xi)
        self.guard_count = xp.asarray(0, dtype=xp.int32)
        self.directions = () if media is None or boxes_only else media.sigma
        self.changes = [([xp.zeros_like(a) for a in xi], xp.zeros(triplets.shape[:-1], dtype=triplets.dtype))
                        for _ in self.directions]

    def permittivity(self, medium):
        return medium if self.media is None else self.media.eps[medium]

    def paint(self, mask, medium):
        xp, eps = self.xp, self.permittivity(medium)
        self.xi = [xp.where(mask, 1.0 / eps if i < 3 else 0.0, a) for i, a in enumerate(self.xi)]
        self.triplets = xp.where(mask[None, ..., None, None], xp.eye(3) / eps, self.triplets)
        for n, (table, (dxi, dtriplets)) in enumerate(zip(self.directions, self.changes)):
            slope = -table[medium] / eps**2
            self.changes[n] = ([xp.where(mask, slope if i < 3 else 0., a) for i, a in enumerate(dxi)],
                               xp.where(mask[None, ..., None], slope, dtriplets))

    def line(self, body):
        return body.line if self.media is None else decode(body.line, self.media.eps)

    def cut(self, body, medium, scope, owned):
        """Lay the group's planar triplets over the earlier ones where its surface touches."""
        xp, media, previous = self.xp, self.media, self.xi
        self.xi, current, guards, touched = body.tensors(xp, self.permittivity(medium), self.line(body), previous)
        for n, (table, (dxi, dtriplets)) in enumerate(zip(self.directions, self.changes)):
            dxi, dcurrent = material_tangent(xp, partial(_planar_diagonals, body, medium), body.geometry(),
                                             (media.eps, previous), (table, dxi))
            self.changes[n] = dxi, xp.where(touched[..., None], xp.moveaxis(dcurrent, 1, -1), dtriplets)
        self.triplets = xp.where(touched[..., None, None], current, self.triplets)
        if scope is not None:
            touched = touched & ~scope.replaced
        self.guard_count = self.guard_count + xp.sum((guards & touched)[:, :owned], dtype=xp.int32)

    def cut_near(self, near, medium, scope, owned):
        """``cut`` on host arrays: the tensors at the nodes near the plane, the bulk value at those inside.

        Every node is computed alone, so the nodes left out change no bit of the others.
        """
        body, index, inside = near
        eps, previous = self.permittivity(medium), [a[index] for a in self.xi]
        entries, current, guards, touched = body.tensors(np, eps, self.line(body), previous)
        if not self.triplets.flags.writeable:
            self.triplets = np.array(self.triplets)
        octant, _, _, sample = np.nonzero(touched)
        there = (octant, *(i[0, 0, sample] for i in index))
        for i, (whole, part) in enumerate(zip(self.xi, entries)):
            whole[inside], whole[index] = 1.0 / eps if i < 3 else 0.0, part
        self.triplets[:, inside] = np.eye(3) / eps
        self.triplets[there] = current[octant, 0, 0, sample]
        if self.directions:
            padded = body._replace(line=with_empty_pieces(body.line, 4)).geometry()
        for table, (dxi, dtriplets) in zip(self.directions, self.changes):
            old = [np.zeros_like(a) for a in previous], np.zeros((8, 3) + index[0].shape)
            slopes, ends = sampled_tangent(
                partial(_planar_diagonals, body, medium), padded, (self.media.eps, previous),
                (table, [a[index] for a in dxi]), old, np.ones(index[0].shape, dtype=bool))
            bulk = -table[medium] / eps**2
            for i, (whole, part) in enumerate(zip(dxi, slopes)):
                whole[inside], whole[index] = bulk if i < 3 else 0.0, part
            dtriplets[:, inside] = bulk
            dtriplets[there] = ends[octant, :, 0, 0, sample]
        counted = guards & touched & (index[0] < (inside.shape[0] if owned is None else owned))
        if scope is not None:
            counted = counted & ~np.broadcast_to(scope.replaced, (8,) + inside.shape)[(slice(None), *index)]
        self.guard_count = self.guard_count + np.sum(counted, dtype=np.int32)

    def finish(self, grid, scope, region, box_tangent):
        """The triplets, and for every direction their change and that of the exact Box content."""
        from rfx.geometry.box_content import apply_box_scope
        from rfx.geometry._smoothing_solid import magnetic_walls, mirror_wall_nodes
        xp = self.xp
        triplets = mirror_wall_nodes(xp, grid, apply_box_scope(self.triplets, scope), region)
        changes = [dtriplets for _, dtriplets in self.changes]
        if changes and magnetic_walls(grid):
            changes = [xp.diagonal(mirror_wall_nodes(xp, grid, d[..., None] * xp.eye(3, dtype=d.dtype), region),
                                   axis1=-2, axis2=-1) for d in changes]
        along = () if self.media is None else self.media.sigma
        exact: list[Any] = [None] * len(along)
        if along and scope is not None and scope.written.any():
            weight = np.where(scope.written, scope.weight, 0.)
            exact = [(weight, box_tangent(scope, self.media.eps, table)) for table in along]
        return self.xi, triplets, self.guard_count, list(zip(changes or [None] * len(along), exact, strict=True))


def compute_node_tensor_eps(grid, shapes, background_eps=1.0, *, field_dtype=None,
                            nominal_h_max=None, sigmas=None, keys=None, samples=None, matrices=True):
    """Host-float64 concrete geometry, or the smoother's traced JAX path.

    Same-material groups use the existing union, nearest analytic normal and
    SDF cell-length rule. Outside media are sampled beyond the surface,
    excluding only the normal-source (SDF shape, image), as for Yee operands.
    With sigmas, also return the material directional derivative of the
    diagonal on the same edge selection, before any film or lumped stamp.
    keys group the shapes by declared medium when ε holds sampled values.
    With samples, sets of material values as in compute_smoothed_eps, the geometry
    is read once and a list is returned: sigma holds one conductivity per direction,
    and only the first entry keeps its node tensors.
    ``matrices=False`` leaves ``xi`` and ``triplets`` out of the result.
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
    values, keys = material_samples(shapes, sigmas, keys, samples)
    shapes, values, keys = solver_media(grid, shapes, values, keys)
    drawn = [shapes] if values is None else [
        [(shape, e) for (shape, _), e in zip(shapes, eps, strict=True)] for eps, _ in values]
    lengths, node_cell = node_metrics(grid) if graded else (None, None)
    cell_lengths = node_cell.widths if node_cell is not None else (uniform_cell(grid),)
    masks = smooth._fallback_masks([s for s, _ in shapes], lambda s: smooth._material_fallback_mask(s, grid))
    host = smooth._host_path(*coords[:3], *cell_lengths, background_eps,
                            *(e for bodies in drawn for _, e in bodies),
                            *(s for _, along in values or () for direction in along for s in direction),
                            *(p for s, _ in shapes for p in smooth._shape_parameters(s)),
                            *masks.values())
    xp = np if host else jnp
    width = slab_width(grid.shape) if host else None
    split = width is not None and width < grid.shape[0]
    if not split:
        scopes = [box_scope(grid, bodies, coords, lengths, background_eps, masks, host=host) for bodies in drawn]
    field_dtype = jnp.float32 if field_dtype is None else field_dtype
    acc_dtype = np.float64 if host else field_dtype
    painted, media = shapes, None
    if values is not None:
        painted, media = Media.encode(xp, shapes, values, background_eps, acc_dtype, keys)
    centres = None
    if graded:
        centres = centres_from_nonuniform_grid(grid, coords)
        nodes_1d = [xp.asarray(a).reshape(tuple(len(a) if b == axis else 1 for b in range(3)))
                    for axis, a in enumerate(coords[:3])]
        centres_1d = [xp.asarray(a).reshape(tuple(len(a) if b == axis else 1 for b in range(3)))
                      for axis, a in enumerate(centres[:3])]
        edge_coords = {name: tuple(centres_1d[b] if b == a else nodes_1d[b] for b in range(3))
                       for a, name in enumerate(('ex', 'ey', 'ez'))}
        edge_cells = edge_supports(lengths)
    else:
        edge_coords = smooth._uniform_sample_coords(xp, coords, uniform_cell(grid))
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
    data = _NodeInputs(lengths, node_cell, edge_coords, edge_cells, pad)
    if split:
        results = _host_nodes(grid, drawn, coords, data, background_eps, masks, field_dtype,
                              width, evaluate, periodic, contact_grid, media, matrices)
    else:
        lattice = contact_grid()

        def assemble(contacts):
            return [_assemble_edges(xp, periodic, lengths, pad, *table, field_dtype=field_dtype, keep_nodes=n == 0,
                                    matrices=matrices)
                    for n, table in enumerate(evaluate(contacts, coords, data, scopes, lattice=lattice))]

        results = lattice.evaluate(xp, groups.declared, nominal_h_max, assemble, nodes=True)
    if samples is not None:
        return results
    result, = results
    return result if media is None else replace(result, sigma=None if sigmas is None else result.sigma[0])


def _node_region(xp, grid, groups, masks, background_eps, nominal_h_max, acc_dtype,
                 graded, media, painted, contacts, coords, data, scopes, *, lattice, region=None, owned=None,
                 record=None):
    """Read the geometry of one region once, and build the tensors of every medium table on it."""
    from rfx.geometry.triplet_tensor import matrices
    from rfx.geometry.box_content import is_exact_box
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
    boxes_only = all(is_exact_box(shape) for shape, _ in groups.declared)
    edges = [_NodeEdges(xp, table, xi, triplets, boxes_only=boxes_only)
             for table in ((None,) if media is None else media)]
    bulk = xp.ones(region_shape, dtype=bool)
    mid_bulk = [bulk.copy() for _ in range(3)]
    for key, (medium, group) in groups.items():
        for shape in group:
            if smooth._has_sdf(shape):
                continue
            mask = masks[id(shape)]
            if mask is None:
                continue
            if region is not None:
                mask = np.broadcast_to(mask, grid.shape)[region]
            for table in edges:
                table.paint(mask, medium)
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

        body = _PlanarBody(grid, supported, nodes, ns, f, support, signed_distance, lengths, pieces)
        near = body.near() if xp is np else None
        for table, scope in zip(edges, scopes, strict=True):
            if near is None:
                table.cut(body, medium, scope, owned)
            else:
                table.cut_near(near, medium, scope, owned)
        del pieces, body, near
        bulk = xp.where(f > 0, ~interface, bulk)
        for axis, sample in enumerate(samples.values()):
            fm, _ = _union(xp, grid, supported, sample,
                           cell=edge_cells[('ex', 'ey', 'ez')[axis]] if graded else None,
                           solids=solids._replace(component=axis, found={}),
                           contact_fn=None if contacts is None else partial(contacts.contact, axis))
            mid_bulk[axis] = xp.where(fm > 0, fm >= 1, mid_bulk[axis])
    box_tangent = partial(_box_tangent, grid, painted, coords, lengths, masks)
    results = []
    for table, scope, middle in zip(edges, scopes, [(midpoint, None)] if media is None else midpoint, strict=True):
        xi, triplets, guard_count, changes = table.finish(grid, scope, region, box_tangent)
        results.append((xi, triplets, guard_count, mid_bulk, *middle, changes))
    return results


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
                    midpoint, midpoint_sigma, changes, *, field_dtype=None, keep_nodes=True, matrices=True):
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
    along = []
    for middle, (dtriplets, box_tangent) in zip(midpoint_sigma or (), changes, strict=True):
        if dtriplets is not None or box_tangent is not None:
            dends = _tangent_ends(xp, dtriplets, weights, box_tangent)
            middle = tuple(
                xp.where(edge_bulk[a] | pad, middle[a],
                         -diagonal[a]**2 * (dends[a][0] + _next(xp, dends[a][1], a, periodic)))
                for a in range(3))
        along.append(middle)
    sigma = None if midpoint_sigma is None else tuple(along)
    if field_dtype is None:
        return SmoothedEps(diagonal, NodeTensor(
            tuple(xi), edge_bulk, tuple(~(b | pad) for b in edge_bulk),
            triplets, cross, guard_count, cross_reverse=cross_reverse), sigma)

    def cast_arrays(arrays):
        return tuple(jnp.asarray(a, dtype=field_dtype) for a in arrays)
    return SmoothedEps(cast_arrays(diagonal), None if not keep_nodes else NodeTensor(
        cast_arrays(xi) if matrices else (), tuple(jnp.asarray(b) for b in edge_bulk),
        tuple(jnp.asarray(~(b | pad)) for b in edge_bulk),
        cast_arrays((triplets,))[0] if matrices else None, cast_arrays(cross),
        jnp.asarray(guard_count),
        cross_reverse=None if cross_reverse is None else cast_arrays(cross_reverse)),
        None if sigma is None else tuple(map(cast_arrays, sigma)))


def _host_nodes(grid, drawn, coords, data, background_eps, masks, field_dtype,
                width, evaluate, periodic, contact_grid, media, matrices):
    """Write final-precision leaves once. Only the plus-x neighbour needs a halo."""
    from rfx.geometry._smoothing_slabs import Slabs, cut
    from rfx.geometry.box_content import box_scope

    slabs = Slabs(grid, drawn[0], coords, width)
    dtype = jax.dtypes.canonicalize_dtype(field_dtype)
    shape = grid.shape
    inv = 1.0 / background_eps
    diagonals = [tuple(np.full(shape, background_eps, dtype=dtype) for _ in range(3)) for _ in drawn]
    sigmas = [None] if media is None else [
        tuple(tuple(np.zeros(shape, dtype=dtype) for _ in range(3)) for _ in table.sigma) for table in media]
    xi = tuple(np.full(shape, inv if a < 3 else 0., dtype=dtype) for a in range(6)) if matrices else ()
    bulk = tuple(np.ones(shape, dtype=bool) for _ in range(3))
    active = tuple(np.zeros(shape, dtype=bool) for _ in range(3))
    triplets = None
    if matrices:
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
        scopes = [box_scope(grid, bodies, lines, part.lengths, background_eps, masks, host=True) for bodies in drawn]
        lattice = contact_grid(region=region)
        tables = evaluate(lattice, lines, part, scopes, lattice=lattice, region=region, owned=n, record=record)
        for number, (table, diagonal, sigma) in enumerate(zip(tables, diagonals, sigmas, strict=True)):
            local = _assemble_edges(np, periodic, part.lengths, part.pad, *table)
            pairs = [(diagonal, local.diagonal), *zip(sigma or (), local.sigma or ())]
            if number == 0:
                nodes = local.nodes
                guards += nodes.guard_count
                if matrices:
                    triplets[(slice(None), *dest)] = nodes.triplets[:, :n]
                pairs += [(xi, nodes.xi), (bulk, nodes.bulk), (active, nodes.active), (cross, nodes.cross)]
                pairs += [] if reverse is None else [(reverse, nodes.cross_reverse)]
            for targets, values in pairs:
                for target, value in zip(targets, values):
                    target[(..., *dest)] = value[..., :n, :, :]
    slabs.finish()
    first = NodeTensor(xi, bulk, active, triplets, cross, guards, cross_reverse=reverse)
    return jax.device_put([SmoothedEps(diagonal, None if number else first, sigma)
                           for number, (diagonal, sigma) in enumerate(zip(diagonals, sigmas))])
