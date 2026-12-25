"""Least-squares amplitudes of two waves, differentiated without the singular vectors."""
from __future__ import annotations

import jax
import jax.numpy as jnp

from rfx._internal._precision import HIGHEST


@jax.custom_jvp
def two_wave_amplitudes(columns, values):
    """Return the two coefficients c that minimize ``|values - columns @ c|``.

    ``columns`` is (N, 2), ``values`` is (N,). The value is that of
    ``jnp.linalg.lstsq``. Its built-in derivative divides by the difference of
    the two singular values, which is zero where the two waves are orthogonal
    over the probes, although c is smooth there. The rule below differentiates
    ``columns^H (values - columns @ c) = 0`` instead:

        dc = P (dvalues - dcolumns @ c) + (columns^H columns)^-1 dcolumns^H residual,

    with P the pseudo-inverse of ``columns``. It holds for a nonzero residual and
    is not finite where the two columns are parallel, as c itself is not unique there.
    """
    return jnp.linalg.lstsq(columns, values, rcond=None)[0]


@two_wave_amplitudes.defjvp
def _two_wave_amplitudes_jvp(primals, tangents):
    columns, values = primals
    d_columns, d_values = tangents
    c = two_wave_amplitudes(columns, values)

    def project(vector, onto):
        return jnp.sum(jnp.conj(onto) * vector)

    first, second = columns[:, 0], columns[:, 1]
    r11 = jnp.linalg.norm(first)
    q1 = first / r11
    r12 = project(second, q1)
    rest = second - r12 * q1
    again = project(rest, q1)
    rest, r12 = rest - again * q1, r12 + again
    r22 = jnp.linalg.norm(rest)
    q2 = rest / r22

    residual = values - jnp.matmul(columns, c, precision=HIGHEST)
    change = d_values - jnp.matmul(d_columns, c, precision=HIGHEST)
    g1, g2 = project(residual, d_columns[:, 0]), project(residual, d_columns[:, 1])
    u1 = g1 / r11
    u2 = (g2 - jnp.conj(r12) * u1) / r22
    t1, t2 = project(change, q1) + u1, project(change, q2) + u2
    d2 = t2 / r22
    d1 = (t1 - r12 * d2) / r11
    return c, jnp.stack([d1, d2]).astype(c.dtype)


def power_of_two_scale(values):
    """Return a power of two near the largest magnitude, constant for the derivative.

    Dividing by it changes no bit of a normal number. It is 1 where every value is zero or not finite.
    """
    largest = jnp.max(jnp.maximum(jnp.abs(jnp.real(values)), jnp.abs(jnp.imag(values))))
    largest = jax.lax.stop_gradient(largest)
    usable = jnp.isfinite(largest) & (largest > 0)
    _, exponent = jnp.frexp(jnp.where(usable, largest, 1.0))
    limit = jnp.finfo(largest.dtype).maxexp - 2
    return jnp.where(usable, jnp.ldexp(jnp.ones_like(largest), jnp.clip(exponent, -limit, limit)), 1.0)
