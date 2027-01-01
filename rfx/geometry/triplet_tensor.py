"""Werner--Bauer--Cary Sec. 7, scalar materials (Eqs. 15--20).

Triplet signs are ordered +++, ++-, +-+, +--, -++, -+-, --+, ---.
Fractions analytically clip edges and dual faces against one local plane.
Concrete inputs accumulate in host float64; tracers use the field dtype.
"""
from itertools import product
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import jaxlib
import numpy as np

from rfx._internal._precision import HIGHEST
from rfx._runtime_floor import _version_key
from rfx.backend import backend_class

SIGNS = tuple(product((0, 1), repeat=3))
PAIRS = ((0, 1), (0, 2), (1, 2))
MATRIX_BATCH_SIZE = 2**20
_JAXLIB_VERSION = jaxlib.__version__
_FIRST_JAXLIB_WITHOUT_CPU_DEADLOCK = "0.11.1"
CPU_SOLVE_PIECE = {"inv": 4096, "eigh": 1024, "eigvalsh": 1024}


def _serial_pieces():
    return backend_class().name == "cpu" and _version_key(_JAXLIB_VERSION) < _version_key(_FIRST_JAXLIB_WITHOUT_CPU_DEADLOCK)


def _linalg(xp, operation, matrix):
    """Bound traced solver batches without changing individual matrix solves.

    Before jaxlib 0.11.1 a CPU call of batch x cost >= 2e5 (cost n^3 = 27 for LU, 5 n^3 = 135 for the eigenvalues)
    hands its parts to the pool that runs it and waits; calls that fill the pool then wait forever.
    ``CPU_SOLVE_PIECE`` stays below that; a ``jax.vmap`` the caller puts around the build multiplies it.
    """
    solve = getattr(xp.linalg, operation)
    if xp is np:
        return solve(matrix)
    flat = matrix.reshape((-1, 3, 3))
    n, size = flat.shape[0], min(CPU_SOLVE_PIECE[operation], MATRIX_BATCH_SIZE)
    if n > size and _serial_pieces():
        k = -(-n // size)
        pad = k * size - n
        if pad:
            flat = jnp.concatenate([flat, jnp.broadcast_to(jnp.eye(3, dtype=flat.dtype), (pad, 3, 3))])
        out = jax.lax.map(solve, flat.reshape((k, size, 3, 3)))
        if operation == "eigh":
            w, v = out
            return (w.reshape((-1, 3))[:n].reshape(matrix.shape[:-1]), v.reshape((-1, 3, 3))[:n].reshape(matrix.shape))
        tail = (3,) if operation == "eigvalsh" else (3, 3)
        return out.reshape((-1,) + tail)[:n].reshape(matrix.shape[:-2] + tail)
    pieces = [solve(flat[start:start + MATRIX_BATCH_SIZE])
              for start in range(0, flat.shape[0], MATRIX_BATCH_SIZE)]
    if operation == "eigh":
        w, v = zip(*pieces)
        return (jnp.concatenate(w).reshape(matrix.shape[:-1]),
                jnp.concatenate(v).reshape(matrix.shape))
    tail = (3,) if operation == "eigvalsh" else (3, 3)
    return jnp.concatenate(pieces).reshape(matrix.shape[:-2] + tail)


def _matmul(xp, a, b):
    """Full float32 products on the traced path; preserve host NumPy products."""
    return jnp.matmul(a, b, precision=HIGHEST) if xp is jnp else a @ b


def fractions(xp, grid, shapes, nodes, *, signed_distance=None, normal=None,
              cell_lengths=None):
    """Planar length/area fractions indexed [axis][sign] (decision record 6).

    The optional plane reuses the union SDF and nearest normal from the node
    builder. Direct callers construct that same plane, never sample the shape.

    Each dual-face area clips the unit square by the local plane in one Sutherland-Hodgman half-plane pass.
    """
    if signed_distance is None:
        from rfx.geometry._smoothing_support import node_support
        from rfx.geometry.node_tensor import _union

        _, normal, signed_distance = _union(
            xp, grid, shapes, nodes, distance=True,
            cell=None if cell_lengths is None else node_support(cell_lengths))
    dtype = np.float64 if xp is np else getattr(signed_distance, 'dtype', jnp.float32)
    from rfx.geometry.node_tensor import uniform_cell
    h = uniform_cell(grid) if cell_lengths is None else None
    s, *ns = xp.broadcast_arrays(xp.asarray(signed_distance, dtype=dtype),
                                 *(xp.asarray(n, dtype=dtype) for n in normal))
    corners = xp.asarray([[-.5, -.5], [.5, -.5], [.5, .5], [-.5, .5]], dtype=dtype)
    following = xp.roll(corners, -1, axis=0)
    lengths, areas = [], []
    for axis in range(3):
        other = [a for a in range(3) if a != axis]
        ls, ars = [], []
        for sign in (1, -1):
            if cell_lengths is not None:
                h = cell_lengths[axis][1 if sign == 1 else 0]
            d1 = s + sign * h * ns[axis]
            crossing = (s < 0) != (d1 < 0)
            t = xp.where(crossing, s, 0) / xp.where(crossing, s - d1, 1)
            ls.append(xp.where(crossing, xp.where(s < 0, t, 1 - t),
                               (s < 0).astype(dtype)))
            mid = s + sign * h * ns[axis] / 2
            if cell_lengths is None:
                d = mid[..., None] + h * (
                    ns[other[0]][..., None] * corners[:, 0]
                    + ns[other[1]][..., None] * corners[:, 1])
            else:
                b, c = other
                bm, bp = cell_lengths[b]
                cm, cp = cell_lengths[c]
                wb, wc = (bm + bp) / 2, (cm + cp) / 2
                mid = mid + ns[b] * (bp - bm) / 4 + ns[c] * (cp - cm) / 4
                d = mid[..., None] + wb[..., None] * (
                    ns[b][..., None] * corners[:, 0]
                    + ns[c][..., None] * (wc / wb)[..., None] * corners[:, 1])
            dn = xp.roll(d, -1, axis=-1)
            inside = d < 0
            cross = inside != (dn < 0)
            t = xp.where(cross, d, 0) / xp.where(cross, d - dn, 1)
            intersections = corners + t[..., None] * (following - corners)
            candidates = xp.stack((xp.broadcast_to(corners, intersections.shape),
                                   intersections), axis=-2).reshape(s.shape + (8, 2))
            valid = xp.stack((inside, cross), axis=-1).reshape(s.shape + (8,))
            slots = xp.cumsum(valid, axis=-1) - 1
            select = valid[..., :, None] & (slots[..., :, None] == xp.arange(5))
            polygon = xp.sum(xp.where(select[..., None], candidates[..., :, None, :], 0),
                             axis=-3)
            count = xp.sum(valid, axis=-1)
            successor = xp.where(xp.arange(5) + 1 < count[..., None], xp.arange(5) + 1, 0)
            q = xp.take_along_axis(polygon, successor[..., None], axis=-2)
            terms = polygon[..., 0] * q[..., 1] - polygon[..., 1] * q[..., 0]
            area = xp.abs(xp.sum(xp.where(xp.arange(5) < count[..., None], terms, 0),
                                 axis=-1)) / 2
            ars.append(area)
        lengths.append(tuple(ls))
        areas.append(tuple(ars))
    return tuple(lengths), tuple(areas)


class _TripletOutside(NamedTuple):
    operand: Any
    edge_eps: Any
    edge_inv: Any
    edge_single: Any
    face_eps: Any
    face_single: Any


def accurate_tensor(xp, normal, lengths, areas, eps1, eps2):
    """Eqs. 15--19, with vector/matrix dimensions last; also return singular mask."""
    eye = xp.eye(3, dtype=lengths.dtype)
    nn = normal[..., :, None] * normal[..., None, :]
    content = eps2 if isinstance(eps2, _TripletOutside) else None
    eps2 = content.operand if content is not None else eps2
    e1, e2 = xp.asarray(eps1, dtype=lengths.dtype)[..., None, None], xp.asarray(eps2, dtype=lengths.dtype)[..., None, None]
    g1, g2 = eye + (1 / e1 - 1) * nn, eye + (1 / e2 - 1) * nn
    face_map = e2 * g2
    if content is not None:
        edge = content.edge_eps[..., :, None]
        face = content.face_eps[..., :, None]
        g2 = xp.where(content.edge_single[..., :, None],
                      eye + (1 / edge - 1) * nn,
                      eye + (content.edge_inv[..., :, None] - 1) * nn)
        face_map = xp.where(content.face_single[..., :, None],
                            face * (eye + (1 / face - 1) * nn),
                            face * (eye - nn) + nn)
    gamma = lengths[..., :, None] * g1 + (1 - lengths[..., :, None]) * g2
    if content is None:
        pi = areas[..., :, None] * e1 * g1 + (1 - areas[..., :, None]) * e2 * g2
    else:
        face = content.face_eps[..., :, None]
        outside_pi = xp.where(content.face_single[..., :, None],
                              (1 - areas[..., :, None]) * face * (eye + (1 / face - 1) * nn),
                              (1 - areas[..., :, None]) * face_map)
        pi = areas[..., :, None] * e1 * g1 + outside_pi
    singular = xp.linalg.det(pi) == 0
    safe_pi = xp.where(singular[..., None, None], eye, pi)
    return _matmul(xp, gamma, _linalg(xp, "inv", safe_pi)), singular


def _clip_primal(xp, tensor, lo, hi):
    w, v = _linalg(xp, "eigh", tensor)
    w = xp.clip(w, lo[..., None], hi[..., None])
    return xp.sum(v[..., :, None, :] * v[..., None, :, :]
                  * w[..., None, None, :], axis=-1)


@jax.custom_jvp
def _spectral_clip(tensor, lo, hi):
    return _clip_primal(jnp, tensor, lo, hi)


@_spectral_clip.defjvp
def _spectral_clip_jvp(primals, tangents):
    tensor, lo, hi = primals
    dt, dlo, dhi = tangents
    result = _spectral_clip(tensor, lo, hi)
    w, v = _linalg(jnp, "eigh", tensor)
    f = jnp.clip(w, lo[..., None], hi[..., None])
    inside = (w >= lo[..., None]) & (w <= hi[..., None])
    gap = w[..., :, None] - w[..., None, :]
    tol = jnp.finfo(w.dtype).eps * jnp.max(jnp.abs(w), axis=-1)[..., None, None]
    separated = jnp.abs(gap) > tol
    divided = jnp.where(separated, f[..., :, None] - f[..., None, :], 0) / jnp.where(separated, gap, 1)
    L = jnp.where(separated, divided, inside[..., :, None].astype(w.dtype))
    vt = jnp.swapaxes(v, -1, -2)
    tangent = _matmul(jnp, _matmul(jnp, v, L * _matmul(jnp, _matmul(jnp, vt, dt), v)), vt)
    bound_tangent = jnp.where(w < lo[..., None], dlo[..., None],
                             jnp.where(w > hi[..., None], dhi[..., None], 0))
    tangent = tangent + jnp.sum(v[..., :, None, :] * v[..., None, :, :]
                               * bound_tangent[..., None, None, :], axis=-1)
    return result, tangent



def guarded_tensor(xp, normal, lengths, areas, eps1, eps2, fallback):
    """Bound Eq. 20 to the material pair; only singular Pi uses the fallback.

    The returned guard mask counts singular fallbacks, not spectral clips.
    In-range and bulk tensors retain their bits (decision record 3).
    """
    acc, singular = accurate_tensor(xp, normal, lengths, areas, eps1, eps2)
    content = eps2 if isinstance(eps2, _TripletOutside) else None
    eps2 = content.operand if content is not None else eps2
    tensor = (acc + xp.swapaxes(acc, -1, -2)) * .5
    bulk_any = xp.zeros_like(singular)
    for fraction, eps in ((0, eps2), (1, eps1)):
        bulk = xp.all(lengths == fraction, axis=-1) & xp.all(areas == fraction, axis=-1)
        tensor = xp.where(bulk[..., None, None],
                          xp.eye(3, dtype=tensor.dtype) / xp.asarray(eps, dtype=tensor.dtype)[..., None, None], tensor)
        bulk_any = bulk_any | bulk
    guard = singular & ~bulk_any
    lo = xp.asarray(1 / xp.maximum(eps1, eps2), dtype=tensor.dtype)
    hi = xp.asarray(1 / xp.minimum(eps1, eps2), dtype=tensor.dtype)
    if content is not None:
        edge = xp.where(content.edge_single, content.edge_eps, 1 / content.edge_inv)
        maximum = xp.maximum(eps1, xp.maximum(xp.max(edge, axis=-1), xp.max(content.face_eps, axis=-1)))
        minimum = xp.minimum(eps1, xp.minimum(xp.min(edge, axis=-1), xp.min(content.face_eps, axis=-1)))
        lo, hi = 1 / maximum, 1 / minimum
    w = _linalg(xp, "eigvalsh", tensor)
    clip = ((w[..., 0] < lo) | (w[..., -1] > hi)) & ~bulk_any & ~singular
    dummy = xp.diag(xp.asarray([1., 2., 3.], dtype=tensor.dtype))
    safe_tensor = xp.where(clip[..., None, None], tensor, dummy)
    clipped = (_clip_primal(xp, safe_tensor, lo, hi) if xp is np else
               _spectral_clip(safe_tensor, lo, hi))
    tensor = xp.where(clip[..., None, None], clipped, tensor)
    tensor = xp.where(guard[..., None, None], fallback, tensor)
    return tensor, guard


def matrices(xp, entries):
    xx, yy, zz, xy, xz, yz = entries
    return xp.stack([xp.stack(row, axis=-1) for row in
                     ((xx, xy, xz), (xy, yy, yz), (xz, yz, zz))], axis=-2)


def rounding_fraction(dtype):
    """A fraction this small is the rounding of a surface that only touches the octant.

    Taken as content it hands the octant to the body on one side of a symmetric drawing and not on the other.
    """
    return 16 * np.finfo(np.float32).eps if np.finfo(dtype).bits < 64 else 2. ** -40


def build_triplets(xp, grid, shapes, nodes, normal, eps, outside, fallback,
                   *, signed_distance=None, cell_lengths=None, outside_pieces=None):
    lengths, areas = fractions(xp, grid, shapes, nodes,
                               signed_distance=signed_distance, normal=normal,
                               cell_lengths=cell_lengths)
    ns = xp.stack(xp.broadcast_arrays(*normal), axis=-1)
    portions = None
    if outside_pieces is not None:
        from rfx.geometry.outside_content import _support_content, _depth_cdf
        from rfx.geometry.node_tensor import uniform_cell
        widths = cell_lengths
        if widths is None:
            h = uniform_cell(grid)
            widths = ((h, h),) * 3
        portions = []
        for a in range(3):
            b, c = [axis for axis in range(3) if axis != a]
            bm, bp = widths[b]
            cm, cp = widths[c]
            alpha = xp.abs((bm + bp) * normal[b]) / 4
            beta = xp.abs((cm + cp) * normal[c]) / 4
            rows = []
            for sign in (1, -1):
                h = widths[a][1 if sign == 1 else 0]
                end = sign * h * normal[a]
                edge, _ = _support_content(
                    xp, outside_pieces, outside_pieces.face, xp.maximum(0, end),
                    start=xp.minimum(0, end), signed=(a, sign))
                mid = end / 2 + normal[b] * (bp - bm) / 4 + normal[c] * (cp - cm) / 4
                face, _ = _support_content(
                    xp, outside_pieces, outside_pieces.face, outside_pieces.hi[-1], signed=(a, sign),
                    cdf=lambda t: _depth_cdf(xp, t - mid, alpha, beta))
                rows.append((edge, face))
            portions.append(rows)
    tensors, guards, touched = [], [], []
    least = rounding_fraction(lengths[0][0].dtype)
    for signs in SIGNS:
        ls = xp.stack([lengths[a][s] for a, s in enumerate(signs)], axis=-1)
        ars = xp.stack([areas[a][s] for a, s in enumerate(signs)], axis=-1)
        operand = outside
        if portions is not None:
            edges, faces = zip(*(portions[a][s] for a, s in enumerate(signs)))
            def stack(values, field):
                return xp.stack(xp.broadcast_arrays(*(getattr(v, field) for v in values)), axis=-1)
            operand = _TripletOutside(outside, stack(edges, 'eps'), stack(edges, 'inv'),
                                      stack(edges, 'single'), stack(faces, 'eps'), stack(faces, 'single'))
        tensor, guard = guarded_tensor(xp, ns, ls, ars, eps, operand, fallback)
        tensors.append(tensor)
        guards.append(guard)
        touched.append(xp.any(ls > least, axis=-1) | xp.any(ars > least, axis=-1))
    return xp.stack(tensors), xp.stack(guards), xp.stack(touched)


def triplet_weights(xp, cell_lengths):
    """Octant volume divided by the incident edge's dual volume."""
    weights = []
    for a in range(3):
        b, c = [axis for axis in range(3) if axis != a]
        weights.append(tuple(
            cell_lengths[b][1 - signs[b]] * cell_lengths[c][1 - signs[c]]
            / (2 * sum(cell_lengths[b]) * sum(cell_lengths[c])) for signs in SIGNS))
    return tuple(weights)


def coefficients(xp, triplets, weights=None):
    """Eq. 10: node-end diagonals (four triplets) and pair couplings (two)."""
    if weights is not None:
        diagonal = tuple(tuple(sum(weights[a][t] * triplets[t, ..., a, a]
                                   for t, signs in enumerate(SIGNS) if signs[a] == s)
                               for s in (0, 1)) for a in range(3))
        def cross_for(reverse):
            return tuple(xp.stack([xp.stack([
                sum(weights[b if reverse else a][t] * triplets[t, ..., a, b]
                    for t, signs in enumerate(SIGNS) if signs[a] == sa and signs[b] == sb)
                for sb in (0, 1)]) for sa in (0, 1)]) for a, b in PAIRS)
        return diagonal, cross_for(False), cross_for(True)
    diagonal = tuple(tuple(sum(triplets[t, ..., a, a]
                              for t, signs in enumerate(SIGNS) if signs[a] == s) / 8
                           for s in (0, 1)) for a in range(3))
    cross = tuple(xp.stack([xp.stack([
        sum(triplets[t, ..., a, b] for t, signs in enumerate(SIGNS)
            if signs[a] == sa and signs[b] == sb) / 8
        for sb in (0, 1)]) for sa in (0, 1)]) for a, b in PAIRS)
    return diagonal, cross
