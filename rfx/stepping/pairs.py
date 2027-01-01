"""Sums and products of float32 values carried as a rounded part and a remainder.

A pair ``(a, r)`` stands for ``a + r``. Every partial product is exact in
float32, so a compiler that fuses a multiply into an add changes no bit.
"""

import jax.numpy as jnp
import numpy as np

from rfx.core.jax_utils import is_tracer
from rfx.core.yee import _EXACT_PARTS, _exact_parts


def constant(x):
    """Pair of a float64 host value; a traced value has no remainder."""
    if is_tracer(x):
        x = jnp.asarray(x, jnp.float32)
        return x, jnp.zeros_like(x)
    x = np.asarray(x, np.float64)
    head = x.astype(np.float32)
    return head, (x - head).astype(np.float32)


def _two_sum(a, b):
    s = a + b
    t = s - a
    return s, (a - (s - t)) + (b - t)


def _renormalize(a, b):
    s = a + b
    return s, b - (s - a)


def add(a, b):
    s, e = _two_sum(a[0], b[0])
    return _renormalize(s, e + (a[1] + b[1]))


def sub(a, b):
    return add(a, (-b[0], -b[1]))


def mul(a, b):
    leading, _, word, width, digits = _EXACT_PARTS["float32"]
    a1, a2 = _exact_parts(jnp.asarray(a[0]), leading, word, width, digits, jnp)
    b1, b2 = _exact_parts(jnp.asarray(b[0]), leading, word, width, digits, jnp)
    p, e = _two_sum(a1 * b1, a1 * b2)
    p, f = _two_sum(p, a2 * b1)
    return _renormalize(p, ((e + f) + a2 * b2) + (a[0] * b[1] + a[1] * b[0]))
