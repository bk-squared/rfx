"""Encoded media and their material derivative for smoothed conductivity."""

from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from rfx.geometry._smoothing_solid import Bodies
from rfx.geometry.outside_content import _support_content
from rfx.geometry.smoothing import _host_path, medium_key


class Media(NamedTuple):
    """Index the painted line by both material properties, including vacuum."""

    eps: Any
    sigma: Any

    @property
    def host(self):
        """Whether every property is a host value, so the build may stay in float64."""
        return isinstance(self.eps, np.ndarray) and (self.sigma is None or isinstance(self.sigma, np.ndarray))

    @classmethod
    def encode(cls, xp, shapes, sigmas, background_eps, dtype, keys=None):
        """Give a union and its outside runs the same medium identities.

        ``keys`` name the declared media when the tables hold sampled values.
        Without sigmas the permittivity is painted alone, with the same grouping.
        A traced property gives ``jax.numpy`` tables, on host geometry too.
        """
        codes = {}
        values: list[tuple] = []
        losses = (0.,) * len(shapes) if sigmas is None else sigmas
        if keys is None:
            keys = medium_keys(shapes, losses)

        def code(key, eps, sigma):
            if key not in codes:
                codes[key] = len(values)
                values.append((eps, sigma))
            return codes[key]

        code((medium_key(background_eps), medium_key(0.)), background_eps, 0.)
        encoded = Bodies((shape, code(k, e, s))
                         for (shape, e), s, k in zip(shapes, losses, keys, strict=True))
        encoded.images = getattr(shapes, "images", frozenset())
        if xp is np and not _host_path(*(v for value in values for v in value)):
            xp, dtype = jnp, jax.dtypes.canonicalize_dtype(dtype)
        eps, sigma = (xp.asarray(v, dtype=dtype) for v in zip(*values))
        return encoded, cls(eps, None if sigmas is None else sigma)


def medium_keys(shapes, sigmas):
    """Identity of each shape's declared medium: equal values, or one and the same tracer."""
    return tuple((medium_key(e), medium_key(s)) for (_, e), s in zip(shapes, sigmas, strict=True))


def decode(pieces, table):
    """Read the merged line and its unmerged contact paint through one medium table."""
    paint = pieces.sides
    if paint is not None:
        paint = paint._replace(
            background=table[paint.background],
            intervals=[(lo, hi, table[medium], code, sides)
                       for lo, hi, medium, code, sides in paint.intervals])
    return pieces._replace(eps=table[pieces.eps], sides=paint)


def material_tangent(xp, function, primals, tangents):
    """Differentiate the material law with the builder's fixed geometry and precision."""
    if xp is np:
        with jax.enable_x64(), jax.ensure_compile_time_eval():
            return jax.tree.map(np.asarray, jax.jvp(function, primals, tangents)[1])
    return jax.jvp(function, primals, tangents)[1]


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


def midpoint_value(xp, eps, pieces, *, support, f, normal, axis):
    """Kottke diagonal, or its series value across a contact plane, for both material laws."""
    content, series = _support_content(
        xp, pieces, pieces.face, support.outer, own=pieces.own, mixture=(f, eps, axis))
    smooth = _kottke_tensor_eps(f, eps, content.eps, *normal,
                                outside_content=content, xp=xp)[axis]
    if axis in series:
        hit, inv = series[axis]
        smooth = xp.where(hit, 1 / inv, smooth)
    return smooth


class MidpointSigma:
    """Paint the Yee midpoint conductivity beside its permittivity; nothing without media.

    ``xp`` is the array module of the painted values: the geometry's, or
    ``jax.numpy`` where the medium table is traced.
    """

    def __init__(self, xp, media, eps):
        self.xp, self.media = xp if media is None or media.host else jnp, media
        self.lossy = media is not None and media.sigma is not None
        self.values: dict = {n: self.xp.zeros_like(e) for n, e in eps.items()} if self.lossy else {}

    def background(self, eps):
        """The declared background permittivities, or the background medium's code."""
        return eps.copy() if self.media is None else dict.fromkeys(eps, 0)

    def permittivity(self, medium):
        return medium if self.media is None else self.media.eps[medium]

    def paint(self, comp, mask, medium):
        if self.lossy:
            self.values[comp] = self.xp.where(mask, self.media.sigma[medium], self.values[comp])

    def cut(self, comp, medium, pieces, bnd, inside, midpoint, cells):
        """Declared conductivity in bulk, the midpoint's material tangent on cut edges.

        ``cells`` replaces it where a face cuts the support beside the line.
        Returns the line read through the medium table for the permittivity.
        """
        xp, media = self.xp, self.media
        if media is None:
            return pieces
        if not self.lossy:
            return decode(pieces, media.eps)
        if xp is not np or np.any(bnd):
            def value(table):
                return midpoint(jnp, table[medium], decode(pieces, table))
            tangent = material_tangent(xp, value, (media.eps,), (media.sigma,))
            if cells is not None:
                tangent = cells.tangent(tangent)
            self.values[comp] = xp.where(bnd, tangent, self.values[comp])
        self.values[comp] = xp.where(inside, media.sigma[medium], self.values[comp])
        return decode(pieces, media.eps)

    def result(self, eps):
        diagonal = eps["ex"], eps["ey"], eps["ez"]
        return (diagonal, tuple(self.values.values())) if self.lossy else diagonal
