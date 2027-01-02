"""Encoded media and their material derivative for smoothed conductivity."""

from functools import partial
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from rfx.geometry._smoothing_solid import Bodies
from rfx.geometry.outside_content import _support_content
from rfx.geometry.smoothing import _host_path, medium_key


class Media(NamedTuple):
    """One sample of the medium table, vacuum included: permittivities, and conductivities along each direction.

    The painted line holds the codes of the media and is the same for every sample.
    """

    eps: Any
    sigma: tuple

    @property
    def host(self):
        """Whether every property is a host value, so the build may stay in float64."""
        return all(isinstance(table, np.ndarray) for table in (self.eps, *self.sigma))

    @classmethod
    def encode(cls, xp, shapes, samples, background_eps, dtype, keys):
        """Give a union and its outside runs the same medium identities, and read every sample by them.

        A traced property gives ``jax.numpy`` tables to its sample, on host geometry too.
        """
        codes = {(medium_key(background_eps), medium_key(0.)): 0}
        first: list[int] = []
        for index, key in enumerate(keys):
            if key not in codes:
                codes[key] = len(codes)
                first.append(index)
        encoded = Bodies((shape, codes[key]) for (shape, _), key in zip(shapes, keys, strict=True))
        encoded.images = getattr(shapes, "images", frozenset())
        encoded.rounding, encoded.exact = getattr(shapes, "rounding", ()), getattr(shapes, "exact", ())

        def table(values, directions):
            rows = [(background_eps, *(values[i] for i in first))]
            rows += [(0., *(sigmas[i] for i in first)) for sigmas in directions]
            of, kind = xp, dtype
            if xp is np and not _host_path(*(v for row in rows for v in row)):
                of, kind = jnp, jax.dtypes.canonicalize_dtype(dtype)
            eps, *sigma = (of.asarray(row, dtype=kind) for row in rows)
            return cls(eps, tuple(sigma))
        return encoded, tuple(table(*sample) for sample in samples)


def medium_keys(shapes, sigmas):
    """Identity of each shape's declared medium: equal values, or one and the same tracer."""
    return tuple((medium_key(e), medium_key(s)) for (_, e), s in zip(shapes, sigmas, strict=True))


def material_samples(shapes, sigmas, keys, samples):
    """``(samples, keys)`` of a build; None for the permittivities alone, painted without a medium table.

    A sample is the permittivity of every shape and the directions, each a conductivity of every shape,
    along which its first-order change is wanted.
    """
    if samples is None:
        if sigmas is None and keys is None:
            return None, None
        samples = ((tuple(e for _, e in shapes), () if sigmas is None else (sigmas,)),)
    if keys is None:
        keys = medium_keys(shapes, (0.,) * len(shapes) if sigmas is None else sigmas)
    return samples, keys


def through_tables(xp, smooth, painted, media):
    """``(eps, one sigma per direction)`` of the smoother for every medium table.

    Traced tables are read apart from the host ones, which stay in float64. A traced geometry is
    traced once and mapped over all tables and directions.
    """
    if xp is np:
        groups = [[n for n, table in enumerate(media) if table.host is host] for host in (True, False)]
        found = {n: result for group in groups if group
                 for n, result in zip(group, smooth(painted, media=[media[n] for n in group]), strict=True)}
        return [found[n] for n in range(len(media))]

    def one(eps, along):
        (diagonal, (slope,)), = smooth(painted, media=[Media(eps, (along,))])
        return diagonal, slope
    rows = [(n, table.eps, along) for n, table in enumerate(media) for along in table.sigma or (0. * table.eps,)]
    owners, eps, along = zip(*rows)
    diagonal, slope = jax.vmap(one)(jnp.stack(eps), jnp.stack(along))

    def row(edges, n):
        return tuple(values[n] for values in edges)
    first = [owners.index(n) for n in range(len(media))]
    return [(row(diagonal, start), [row(slope, start + k) for k in range(len(table.sigma))])
            for start, table in zip(first, media, strict=True)]


def decode(pieces, table):
    """Read the merged line and its unmerged contact paint through one medium table."""
    paint = pieces.sides
    if paint is not None:
        paint = paint._replace(
            background=table[paint.background],
            intervals=[(lo, hi, table[medium], code, sides)
                       for lo, hi, medium, code, sides in paint.intervals])
    return pieces._replace(eps=table[pieces.eps], sides=paint)


def material_tangent(xp, law, geometry, primals, tangents):
    """Differentiate the material law ``law(jnp, geometry, *primals)`` with the builder's geometry and precision."""
    if xp is np:
        with jax.enable_x64(), jax.ensure_compile_time_eval():
            return jax.tree.map(np.asarray, material_tangent(jnp, law, geometry, primals, tangents))
    return jax.jvp(partial(law, jnp, geometry), primals, tangents)[1]


SAMPLE_BLOCKS = 512, 8192


def rounded_count(count, least):
    """The next power of two, and no fewer than ``least``; one alone stays alone."""
    return count if count == 1 else max(least, 1 << (count - 1).bit_length())


def with_empty_pieces(line, least):
    """A painted line on host values, with empty pieces after its last one up to a rounded number.

    JAX compiles every operation once per array size, and every body lies beside another number of bodies.
    """
    def longer(values, last):
        return np.concatenate([values, np.repeat(last[-1:], rounded_count(len(values), least) - len(values), axis=0)])
    paint = line.sides
    if paint is not None:
        paint = paint._replace(low=longer(paint.low, paint.high), high=longer(paint.high, paint.high),
                               covers=[longer(inside, np.zeros_like(inside)) for inside in paint.covers])
    return line._replace(lo=longer(line.lo, line.hi), hi=longer(line.hi, line.hi), eps=longer(line.eps, line.eps),
                         sides=paint, bodies=())


def picked(tree, shape, index):
    """The samples at ``index`` of every array that ends in the sample axes; anything else as it is.

    They stay contiguous along the samples, so that NumPy adds the pieces of a line one after another, as on the grid.
    """
    if isinstance(tree, dict):
        return {key: picked(value, shape, index) for key, value in tree.items()}
    if isinstance(tree, (tuple, list)):
        parts = [picked(value, shape, index) for value in tree]
        return type(tree)(*parts) if hasattr(tree, "_fields") else type(tree)(parts)
    if np.ndim(tree) < len(shape):
        return tree
    return np.ascontiguousarray(np.broadcast_to(tree, np.shape(tree)[:-len(shape)] + shape)[(..., *index)])


def at_marked(law, geometry, mask, shape):
    """A law of independent samples where ``mask`` holds, and zero elsewhere, in host float64.

    A single sample goes through the law twice: NumPy would add its pieces in another order than those of several.
    """
    result = np.zeros(shape)
    index = np.nonzero(np.broadcast_to(mask, shape))
    if index[0].size:
        index = tuple(np.resize(i, max(i.size, 2)) for i in index)
        result[index] = law(*picked(geometry, shape, index))
    return result


def sampled_tangent(law, geometry, primals, tangents, old, mask):
    """``old`` with the derivative of a law of independent samples written where ``mask`` holds, in host float64.

    JAX runs the law operation by operation here and compiles each operation once per array size, and every body
    cuts another number of samples. The marked samples therefore go through it in blocks of two sizes, and the
    last block is filled up with copies of its last sample. Every array of the result ends in the sample axes.
    """
    result = jax.tree.map(np.array, old)
    shape = jax.tree.leaves(result)[0].shape[-np.ndim(mask):]
    index = np.nonzero(np.broadcast_to(mask, shape))
    count, start = len(index[0]), 0
    while start < count:
        size = next((n for n in SAMPLE_BLOCKS if count - start <= n), SAMPLE_BLOCKS[-1])
        rows = np.minimum(np.arange(start, start + size), count - 1)
        used = min(size, count - start)
        fixed, values, along = picked((geometry, primals, tangents), shape, tuple(i[rows] for i in index))
        block = material_tangent(np, law, fixed, values, along)
        here = (..., *(i[start:start + used] for i in index))
        for whole, part in zip(jax.tree.leaves(result), jax.tree.leaves(block), strict=True):
            whole[here] = part[..., :used]
        start += used
    return result


def _kottke_tensor_eps(
    f: jnp.ndarray,
    eps_inside: float,
    eps_outside: jnp.ndarray,
    nx: jnp.ndarray,
    ny: jnp.ndarray,
    nz: jnp.ndarray,
    *, outside_content=None, xp=jnp,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Compute the Kottke tensor-averaged ε and return its diagonals.

    The effective inverse-permittivity tensor is:

        (ε_eff)⁻¹ = Pₙ · [f/ε₁ + (1−f)/ε₂]  +  Pₜ · 1/[f·ε₁ + (1−f)·ε₂]

    where  Pₙ = n̂ n̂ᵀ,  Pₜ = I − Pₙ.

    We invert element-wise to get ε_eff and extract the diagonal for
    each E-field component.  Off-diagonal terms are discarded (standard
    practice for Yee FDTD; Meep does the same).

    Returns (eps_xx, eps_yy, eps_zz).
    """
    inv_perp = f / eps_inside + (1.0 - f) / (eps_outside + 1e-30)
    if outside_content is not None:
        inv_perp = xp.where(outside_content.single, inv_perp,
                            f / eps_inside + (1.0 - f) * outside_content.inv)

    eps_par = f * eps_inside + (1.0 - f) * eps_outside
    inv_par = 1.0 / (eps_par + 1e-30)

    nxnx = nx * nx
    nyny = ny * ny
    nznz = nz * nz

    inv_xx = nxnx * inv_perp + (1.0 - nxnx) * inv_par
    inv_yy = nyny * inv_perp + (1.0 - nyny) * inv_par
    inv_zz = nznz * inv_perp + (1.0 - nznz) * inv_par

    eps_xx = 1.0 / (inv_xx + 1e-30)
    eps_yy = 1.0 / (inv_yy + 1e-30)
    eps_zz = 1.0 / (inv_zz + 1e-30)

    return eps_xx, eps_yy, eps_zz


def midpoint_value(xp, surface, eps, pieces, *, axis):
    """Kottke diagonal, or its series value across a contact plane, for both material laws.

    ``surface`` holds the support along the normal, the fill, the normal and the shares at an isolated box's corner.
    """
    support, f, normal, corner = surface
    from rfx.geometry._smoothing_cells import _component
    mapped = isinstance(axis, jax.core.Tracer)
    content, series = _support_content(
        xp, pieces, pieces.face, support.outer, own=pieces.own, mixture=(f, eps, axis))
    smooth = _component(_kottke_tensor_eps(f, eps, content.eps, *normal,
                                           outside_content=content, xp=xp), axis)
    if mapped:
        for a, (hit, inv) in series.items():
            smooth = xp.where(hit & (axis == a), 1 / inv, smooth)
    elif axis in series:
        hit, inv = series[axis]
        smooth = xp.where(hit, 1 / inv, smooth)
    if corner is not None:
        cut, along, across = corner
        column = across * eps + (1 - across) * content.eps
        smooth = xp.where(cut, 1 / (along / column + (1 - along) / content.eps), smooth)
    return smooth


class MidpointEdges:
    """The Yee midpoint permittivity of every edge under one medium table, and its change along the directions.

    ``xp`` is the array module of the painted values: the geometry's, or
    ``jax.numpy`` where the medium table is traced.
    """

    def __init__(self, xp, media, background):
        self.xp, self.media, self.eps = xp if media is None or media.host else jnp, media, dict(background)
        self.directions = () if media is None else media.sigma
        self.changes = [{n: self.xp.zeros_like(e) for n, e in background.items()} for _ in self.directions]

    def permittivity(self, medium):
        return medium if self.media is None else self.media.eps[medium]

    def paint(self, comp, mask, medium):
        self.eps[comp] = self.xp.where(mask, self.permittivity(medium), self.eps[comp])
        for sigma, table in zip(self.changes, self.directions):
            sigma[comp] = self.xp.where(mask, table[medium], sigma[comp])

    def cut(self, comp, medium, pieces, bnd, inside, surface, cells, touched=None, *, component):
        """The declared medium in bulk, the midpoint rule on cut edges, ``cells`` where a face cuts beside the line.

        The midpoint rule reads the bulk content along the normal, so the smallest share takes away what the bodies
        before left in a cell. Where a compiled call finds a body ``touched`` by rounding alone, that stays, and only
        what the share adds to the bulk content is painted.
        """
        xp, media, eps_r = self.xp, self.media, self.permittivity(medium)
        midpoint = partial(midpoint_value, axis=component)

        def value(of, geometry, table):
            plane, line = geometry
            return midpoint(of, plane, table[medium], decode(line, table))

        def painted(old, new):
            if touched is None:
                return new
            added, least = old + new[0] - new[1], xp.minimum(old, new[0])
            least = least - abs(least) / 2
            return xp.where(touched, xp.where(added < least, least, added), new[0])
        if touched is not None:
            support, share, normal, corner = surface
            surface = support, xp.stack([share, xp.zeros_like(share)]), normal, corner
        filled = with_empty_pieces(pieces, 16) if self.directions and xp is np else None
        for n, (sigma, table) in enumerate(zip(self.changes, self.directions)):
            if xp is np:
                sigma[comp] = sampled_tangent(value, (surface, filled), (media.eps,), (table,), sigma[comp], bnd)
            else:
                tangent = painted(sigma[comp], material_tangent(xp, value, (surface, pieces), (media.eps,), (table,)))
                sigma[comp] = xp.where(bnd, tangent, sigma[comp])
            sigma[comp] = xp.where(inside, table[medium], sigma[comp])
            if cells is not None:
                sigma[comp] = cells.tangent(n, sigma[comp])
        if isinstance(component, jax.core.Tracer):
            from rfx.geometry._smoothing_fold import _midpoint
            smooth = _midpoint(surface, eps_r, pieces, component)
        else:
            line = pieces if media is None else decode(pieces, media.eps)

            def smoothed(plane, line):
                return midpoint(xp, plane, eps_r, line)
            if xp is np:
                smooth = at_marked(smoothed, (surface, line._replace(bodies=())), bnd, np.shape(self.eps[comp]))
            else:
                smooth = smoothed(surface, line)
        smooth = painted(self.eps[comp], smooth)
        self.eps[comp] = xp.where(inside, eps_r, xp.where(bnd, smooth, self.eps[comp]))
        if cells is not None:
            self.eps[comp] = cells.edge(self.eps[comp])

    def result(self):
        diagonal = self.eps["ex"], self.eps["ey"], self.eps["ez"]
        return diagonal if self.media is None else (diagonal, tuple(tuple(s.values()) for s in self.changes))
