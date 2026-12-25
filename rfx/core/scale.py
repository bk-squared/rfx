"""Products and quotients of fields that do not depend on the strength of the drive.

The product of two weak fields can fall below the smallest normal number of
its precision although each field is well inside it. The derivative of a
quotient holds the square of the denominator and fails earlier still. The
readers of normalized results therefore scale by a power of two first. That
adds no rounding, so a result that was in range keeps its bits.
"""

import jax
import jax.numpy as jnp
import numpy as np


def working(*arrays, xp=jnp):
    """The arrays in at least single precision, as a tuple; double precision stays."""
    arrays = tuple(xp.asarray(a) for a in arrays)
    return tuple(a.astype(xp.result_type(a, xp.float32)) for a in arrays)


def _largest_part(field, xp):
    if xp.iscomplexobj(field):
        return xp.maximum(xp.abs(field.real), xp.abs(field.imag))
    return xp.abs(field)


def _exponent(size, xp):
    """The binary exponent of ``size``, held where both 2**exponent and its inverse are finite."""
    if xp is jnp:
        size = jax.lax.stop_gradient(size)
    limits = np.finfo(size.dtype)
    return xp.clip(xp.frexp(size)[1], 1 - limits.maxexp, -limits.minexp)


def _divided(field, exponent, xp):
    real = np.finfo(field.dtype).dtype
    return field * xp.ldexp(xp.ones(exponent.shape, dtype=real), -exponent)


def over_power_of_two(*fields, axis, xp=jnp):
    """The fields over one power of two for each slice along ``axis``, and its exponent.

    The largest real or imaginary part of all fields in a slice ends between
    1/2 and 1. ``field == scaled * 2**exponent``, with the reduced axes kept
    at length one. The factor is a constant of the derivative. A slice
    without field stays zero, with exponent 0.
    """
    fields = working(*fields, xp=xp)
    top = xp.max(_largest_part(fields[0], xp), axis=axis, keepdims=True)
    for field in fields[1:]:
        top = xp.maximum(top, xp.max(_largest_part(field, xp), axis=axis, keepdims=True))
    exponent = _exponent(top, xp)
    return tuple(_divided(field, exponent, xp) for field in fields), exponent


def wave_ratio(numerator, denominator, *, missing=0., xp=jnp):
    """``numerator / denominator`` at any strength the precision can hold.

    No floor enters the quotient. An element whose denominator is zero or
    subnormal gives ``missing``, one with a nonfinite operand gives NaN, and
    neither reaches the derivative of the others.
    """
    numerator, denominator = xp.broadcast_arrays(*working(numerator, denominator, xp=xp))
    size = _largest_part(denominator, xp)
    present = ~(size < np.finfo(size.dtype).tiny)
    usable = present & xp.isfinite(numerator) & xp.isfinite(denominator)
    above = xp.where(usable, numerator, 0)
    below = xp.where(usable, denominator, 1)
    exponent = _exponent(_largest_part(below, xp), xp)
    ratio = _divided(above, exponent, xp) / _divided(below, exponent, xp)
    absent, undefined = missing, np.nan
    if xp.iscomplexobj(ratio):
        undefined = complex(np.nan, np.nan)
        absent = undefined if np.isnan(missing) else missing
    return xp.where(usable, ratio, xp.where(present, undefined, absent).astype(ratio.dtype))
