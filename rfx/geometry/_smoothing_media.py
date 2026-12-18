"""Encoded media and their material derivative for full-tensor conductivity."""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from rfx.geometry.outside_content import _support_content
from rfx.geometry.smoothing import _kottke_tensor_eps, medium_key


class Media(NamedTuple):
    """Index the painted line by both material properties, including vacuum."""

    eps: object
    sigma: object

    @classmethod
    def encode(cls, xp, shapes, sigmas, background_eps, dtype):
        """Give a union and its outside runs the same medium identities."""
        codes = {}
        values: list[tuple] = []

        def code(eps, sigma):
            key = (medium_key(eps), medium_key(sigma))
            if key not in codes:
                codes[key] = len(values)
                values.append((eps, sigma))
            return codes[key]

        code(background_eps, 0.)
        encoded = [(shape, code(e, s)) for (shape, e), s in zip(shapes, sigmas, strict=True)]
        return encoded, cls(*(xp.asarray(v, dtype=dtype) for v in zip(*values)))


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


def midpoint_value(xp, eps, pieces, *, length, f, normal, axis):
    """Kottke diagonal, or its series value across a contact plane, for both material laws."""
    content, series = _support_content(
        xp, pieces, pieces.face, length / 2, own=pieces.own, mixture=(f, eps, axis))
    smooth = _kottke_tensor_eps(f, eps, content.eps, *normal,
                                outside_content=content, xp=xp)[axis]
    if axis in series:
        hit, inv = series[axis]
        smooth = xp.where(hit, 1 / inv, smooth)
    return smooth


class MidpointSigma:
    """Paint the Yee midpoint conductivity beside its permittivity; nothing without media."""

    def __init__(self, xp, media, eps):
        self.xp, self.media = xp, media
        self.values: dict = {} if media is None else {n: xp.zeros_like(e) for n, e in eps.items()}

    def background(self, eps):
        """The declared background permittivities, or the background medium's code."""
        return eps.copy() if self.media is None else dict.fromkeys(eps, 0)

    def permittivity(self, medium):
        return medium if self.media is None else self.media.eps[medium]

    def paint(self, comp, mask, medium):
        if self.media is not None:
            self.values[comp] = self.xp.where(mask, self.media.sigma[medium], self.values[comp])

    def cut(self, comp, medium, pieces, bnd, inside, midpoint):
        """Declared conductivity in bulk, the midpoint's material tangent on cut edges.

        Returns the line read through the medium table for the permittivity.
        """
        xp, media = self.xp, self.media
        if media is None:
            return pieces
        if xp is not np or np.any(bnd):
            def value(table):
                return midpoint(jnp, table[medium], decode(pieces, table))
            tangent = material_tangent(xp, value, (media.eps,), (media.sigma,))
            self.values[comp] = xp.where(bnd, tangent, self.values[comp])
        self.values[comp] = xp.where(inside, media.sigma[medium], self.values[comp])
        return decode(pieces, media.eps)

    def result(self, eps):
        diagonal = eps["ex"], eps["ey"], eps["ez"]
        return diagonal if self.media is None else (diagonal, tuple(self.values.values()))
