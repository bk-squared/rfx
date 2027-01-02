"""Per-axis Yee differences in metres or inverse metres."""

from __future__ import annotations

from typing import NamedTuple, TypeAlias

import jax


_Axes: TypeAlias = "tuple[float | jax.Array, float | jax.Array, float | jax.Array]"


class Spacing(NamedTuple):
    """Scalar cell widths divide, one-dimensional inverse metrics multiply."""

    e: _Axes
    h: _Axes


def uniform_spacing(dx: float) -> Spacing:
    axes = (dx, dx, dx)
    return Spacing(axes, axes)


def graded_spacing(inv_e: _Axes, inv_h: _Axes) -> Spacing:
    return Spacing(inv_e, inv_h)


def is_graded(axes) -> bool:
    """Whether a per-axis triple holds a one-dimensional inverse metric."""
    return isinstance(axes, tuple) and any(getattr(entry, "ndim", 0) for entry in axes)


def refuse_graded_fourth_order(axes, stencil_order: int):
    """The (2,4) weights hold for equal cells only."""
    if stencil_order != 2 and is_graded(axes):
        raise NotImplementedError(
            f"stencil_order={stencil_order} needs one width per axis; graded inverse spacings take stencil_order=2")


def scaled(diff, axis: int, entry):
    """A one-dimensional entry is an inverse metric; a scalar or a whole-grid array is a width."""
    if getattr(entry, "ndim", 0) != 1:
        return diff / entry
    return diff * entry[(None,) * axis + (slice(None),) + (None,) * (2 - axis)]


def _same_width(a, b):
    """Only factor a common scalar, without comparing traced values."""
    return (a is b and getattr(a, "ndim", 0) == 0
            or isinstance(a, float) and isinstance(b, float) and a == b)
