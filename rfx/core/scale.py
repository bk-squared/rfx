"""Products and quotients of fields that do not depend on the strength of the drive.

The product of two weak fields can fall below the smallest normal number of
its precision although each field is well inside it. The derivative of a
quotient holds the square of the denominator and fails earlier still. The
readers of normalized results therefore scale by a power of two first. That
adds no rounding, so a result that was in range keeps its bits.

A reference that was not measured has no ratio. It reads NaN, never 0: a zero
reflection is a perfect match.

Range. A quotient holds for every normal number of the precision. A slope in
reverse mode with respect to a field of size A is of size 1/A, which single
precision holds from about 1e-37 to 1e37; beyond that use forward mode or double
precision. A reader that adds two fields before it divides needs their sum in range.
Subnormal numbers count as zero on every backend, as XLA treats them.
"""

from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax.typing import ArrayLike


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


def times_power_of_two(values, exponent, xp=jnp):
    """``values * 2**exponent``, also where ``2**exponent`` itself is out of range."""
    exponent = xp.asarray(exponent)
    real = np.finfo(values.dtype).dtype
    limits = np.finfo(real)
    half = exponent // 2
    one = xp.ones(exponent.shape, dtype=real)
    for part in (half, exponent - half):
        values = values * xp.ldexp(one, xp.clip(part, limits.minexp, limits.maxexp - 1))
    return values


def _absent_or_undefined(ratio, numerator, denominator, missing, xp):
    finite = xp.isfinite(numerator) & xp.isfinite(denominator)
    kind = complex if xp.iscomplexobj(ratio) else float
    undefined = complex(np.nan, np.nan) if kind is complex else np.nan
    absent = undefined if np.isnan(missing) else missing
    return xp.where(finite, xp.asarray(absent, ratio.dtype), xp.asarray(undefined, ratio.dtype))


def wave_ratio(numerator, denominator, *, missing=np.nan, xp=jnp):
    """``numerator / denominator`` at any strength the precision can hold.

    No floor enters the quotient. An element with a nonfinite operand gives
    NaN, one whose denominator is zero or subnormal gives ``missing``, and
    neither reaches the derivative of the others.
    """
    numerator, denominator = xp.broadcast_arrays(*working(numerator, denominator, xp=xp))
    size = _largest_part(denominator, xp)
    usable = ~(size < np.finfo(size.dtype).tiny) & xp.isfinite(numerator) & xp.isfinite(denominator)
    above = xp.where(usable, numerator, 0)
    below = xp.where(usable, denominator, 1)
    exponent = _exponent(_largest_part(below, xp), xp)
    ratio = _divided(above, exponent, xp) / _divided(below, exponent, xp)
    return xp.where(usable, ratio, _absent_or_undefined(ratio, numerator, denominator, missing, xp))


def power_ratio(power: ArrayLike, reference: ArrayLike) -> jax.Array:
    """``power / reference`` for two powers, with a gradient that holds however small they are.

    The powers of :func:`~rfx.flux_spectrum` are often below 1e-25. The slope of a plain
    quotient holds the square of the reference, which leaves single precision once the
    reference is below about 1e-19, and ``jax.grad`` then returns NaN although the quotient
    is right. Here both are divided by one power of two first. That adds no rounding, so
    the ratio has the bits of ``power / reference``. The gradient holds in reverse and
    forward mode and under ``jax.jit``, for a reference down to about 1e-37.

    Parameters
    ----------
    power, reference : array_like
        Two powers of the same unit, per frequency, such as the transmitted and the
        incident one. Either may be negative: a flux carries the sign of its direction.

    Returns
    -------
    jax.Array
        The ratio. NaN where the reference is zero or below the smallest normal number of
        its precision, and where either input is not finite.
    """
    return wave_ratio(power, reference)


def times_measured(values, factor, *, xp=jnp):
    """``values * factor``. A value that is not finite stays as it is and gives the factor no derivative.

    The derivative of ``nan * factor`` is NaN even where nothing reads the product, and a factor that all
    frequencies share would carry it to every one of them.
    """
    measured = xp.isfinite(values)
    return xp.where(measured, xp.where(measured, values, 0) * factor, values)


class Scaled(NamedTuple):
    """``value * 2**exponent``: a number whose size need not fit its precision.

    The power of a weak drive in watts lies below the smallest normal number.
    The ratio of two powers does not, nor does its square root, so both are
    formed from these. Works on NumPy and JAX arrays; ``xp`` names the library.
    """
    value: Any
    exponent: Any

    def minus(self, other, *, xp=jnp):
        """The difference on the larger of the two scales, where only a negligible term can be lost.

        A zero has no say in the scale. It keeps its own exponent, because its derivative need not be zero.
        """
        mine = xp.where(self.value == 0, other.exponent, self.exponent)
        common = xp.maximum(mine, xp.where(other.value == 0, mine, other.exponent))
        return Scaled(times_power_of_two(self.value, self.exponent - common, xp)
                      - times_power_of_two(other.value, other.exponent - common, xp), common)

    def over(self, other, *, missing=np.nan, xp=jnp):
        """The quotient."""
        return times_power_of_two(wave_ratio(self.value, other.value, missing=missing, xp=xp),
                                  self.exponent - other.exponent, xp)

    def root_over(self, other, *, xp=jnp):
        """The square root of the quotient of the magnitudes; 0 for no numerator, NaN for no denominator.

        Half the exponent leaves the root, so a ratio of powers that is itself out of range has a root in range.
        """
        ratio = wave_ratio(xp.abs(self.value), xp.abs(other.value), xp=xp)
        shift = self.exponent - other.exponent
        odd = shift % 2
        ratio = times_power_of_two(ratio, odd, xp)
        some = ratio > 0
        root = times_power_of_two(xp.sqrt(xp.where(some, ratio, 1)), (shift - odd) // 2, xp)
        return xp.where(some, root, xp.where(ratio == 0, 0, xp.nan).astype(root.dtype))


def scaled_sums(first, second, *, factor, xp=jnp):
    """``first - factor * second`` and ``first + factor * second`` per element, each as :class:`Scaled`.

    The two waves of a voltage and a current. The fields are scaled together
    before the sum, so the sum of two fields near the largest number is finite.
    """
    first, second = xp.broadcast_arrays(*working(first, second, xp=xp))
    top = xp.maximum(_largest_part(first, xp), _largest_part(second, xp))
    exponent = _exponent(xp.where(xp.isfinite(top), top, 1), xp)
    first, second = _divided(first, exponent, xp), factor * _divided(second, exponent, xp)
    return Scaled(first - second, exponent), Scaled(first + second, exponent)
