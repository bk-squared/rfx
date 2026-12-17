"""Encoded media and their material derivative for full-tensor conductivity."""

from typing import NamedTuple

import jax
import numpy as np

from rfx.geometry.smoothing import medium_key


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
