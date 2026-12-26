"""Least-squares amplitudes of two waves, differentiated without the singular vectors."""
from __future__ import annotations

import jax
import jax.numpy as jnp

from rfx._internal._precision import HIGHEST


@jax.custom_jvp
def two_wave_amplitudes(columns, values, rounding):
    """Return the two coefficients c that minimize ``|values - columns @ c|``.

    ``columns`` is (N, 2), ``values`` is (N,). ``rounding`` is the relative size of a singular value
    that counts as zero, from :func:`column_rounding`. The value is that of ``jnp.linalg.lstsq``. Its built-in derivative divides by the difference of
    the two singular values, which is zero where the two waves are orthogonal
    over the probes, although c is smooth there. The rule below differentiates
    ``columns^H (values - columns @ c) = 0`` instead:

        dc = P (dvalues - dcolumns @ c) + (columns^H columns)^-1 dcolumns^H residual,

    with P the pseudo-inverse of ``columns``. It holds for a nonzero residual.
    Where the two columns are parallel to rounding, ``lstsq`` drops the smaller
    singular value and returns the shortest c. The derivative keeps the same rank.
    """
    return jnp.linalg.lstsq(columns, values, rcond=rounding)[0]


@two_wave_amplitudes.defjvp
def _two_wave_amplitudes_jvp(primals, tangents):
    columns, values, rounding = primals
    d_columns, d_values, _ = tangents
    c = two_wave_amplitudes(columns, values, rounding)

    def project(vector, onto):
        return jnp.sum(jnp.conj(onto) * vector)

    both = two_directions(columns, rounding)
    first, second = columns[:, 0], columns[:, 1]
    r11 = jnp.linalg.norm(first)
    q1 = first / r11
    r12 = project(second, q1)
    rest = second - r12 * q1
    again = project(rest, q1)
    rest, r12 = rest - again * q1, r12 + again
    rest = jnp.where(both, rest, first)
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
    one = _one_direction_change(columns, d_columns, residual, change, c)
    return c, jnp.where(both, jnp.stack([d1, d2]), one).astype(c.dtype)


def column_rounding(phases):
    """The relative rounding of the columns exp(+-j phases): that of N sums and of the phases themselves."""
    phases = jax.lax.stop_gradient(phases)
    return jnp.finfo(phases.dtype).eps * (phases.shape[-1] + 2 * jnp.max(jnp.abs(phases)))


def two_directions(columns, rounding):
    """Whether the fit keeps both singular values of ``columns``, so that the samples hold two waves."""
    sizes = jnp.linalg.svd(jax.lax.stop_gradient(columns), full_matrices=False)[1]
    return sizes[1] >= rounding * sizes[0]


def _one_direction_change(columns, d_columns, residual, change, c):
    """The derivative of the shortest solution for two parallel columns.

    ``columns`` is then w v^H with a unit vector v, and c = v w^H values / |w|^2.
    """
    first, second = columns[:, 0], columns[:, 1]
    v = jnp.stack([jnp.sum(jnp.abs(first) ** 2) + 0j, jnp.sum(jnp.conj(second) * first)])
    v = v / jnp.linalg.norm(v)
    w = jnp.matmul(columns, v, precision=HIGHEST)
    size = jnp.sum(jnp.abs(w) ** 2)

    def adjoint(vector):
        return jnp.matmul(jnp.conj(d_columns).T, vector, precision=HIGHEST)

    along = jnp.sum(jnp.conj(w) * change) / size + jnp.sum(jnp.conj(v) * adjoint(residual)) / size
    turn = adjoint(w * jnp.sum(jnp.conj(v) * c) / size)
    return v * along + turn - v * jnp.sum(jnp.conj(v) * turn)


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
