"""Render preflight text from the observations used by the check."""
from __future__ import annotations

from dataclasses import dataclass

from rfx.diagnostic_records import _number, _limit
from rfx.preflight._msl_text import SIFormatter


@dataclass(frozen=True)
class Quantity:
    """A host scalar and its bound in the same unit. A pair denotes a closed interval."""

    value: float
    unit: str
    limit: float | tuple[float, float] | None = None

    def __post_init__(self):
        if not isinstance(self.unit, str) or not self.unit.strip():
            raise ValueError("a measured quantity needs a unit")
        object.__setattr__(self, "value", _number(self.value))
        object.__setattr__(self, "limit", _limit(self.limit))


class _Formatter(SIFormatter):
    def format_field(self, value, spec):
        if isinstance(value, Quantity):
            value = value.value
        if spec == "freq|":
            from rfx.preflight._common import _fmt_freq
            return _fmt_freq(value)
        return super().format_field(value, spec)


class _Measured(str):
    """Carry raw observations up to construction of the immutable diagnostic."""

    observations: dict
    measurements: tuple


def measured(template: str, **fields: Quantity | str) -> str:
    """Format named quantities, retaining their values before unit conversion.

    Use e.g. measured("Gap {gap:len|} needs {gap.limit:len|}",
                     gap=Quantity(distance, "m", required)).
    String fields carry context such as the axis or material name.
    """
    observations: dict[str, float | str] = {}
    measurements = []
    for name, item in fields.items():
        if isinstance(item, Quantity):
            observations[name] = item.value
            measurements.append((name, item.unit, item.limit))
        elif isinstance(item, str):
            observations[name] = item
        else:
            raise TypeError(f"{name} must be a Quantity or a label")
    if not measurements:
        raise ValueError("a measured finding needs at least one Quantity")
    result = _Measured(_Formatter().vformat(template, (), fields))
    result.observations = observations
    result.measurements = tuple(measurements)
    return result
