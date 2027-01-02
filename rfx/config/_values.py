"""Numbers of a config file, read so that no other value passes for one."""

from __future__ import annotations


def as_number(value, ctx: str) -> float:
    """A number, also one written as text; ``true`` and ``yes``, which Python counts as 1, are refused."""
    try:
        if not isinstance(value, bool):
            return float(value)
    except (TypeError, ValueError):
        pass
    raise ValueError(f"{ctx} must be a number, got {value!r}")


def as_count(value, ctx: str) -> int:
    """A whole number; ``8.5`` or ``true`` is refused instead of cut to an integer."""
    try:
        number = as_number(value, ctx)
    except ValueError:
        number = float("nan")
    if not number.is_integer():
        raise ValueError(f"{ctx} must be a whole number, got {value!r}")
    return int(number)
