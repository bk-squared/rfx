"""Immutable solver-independent diagnostic records."""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
from numbers import Integral, Real
from typing import Literal, Mapping


Severity = Literal["info", "advisory", "warning", "refusal"]
LEGACY_SEVERITY = {
    "info": "info",
    "advisory": "warning",
    "warning": "warning",
    "refusal": "error",
}


def _number(value):
    if isinstance(value, Integral):
        return int(value)
    if isinstance(value, Real):
        return float(value)
    raise TypeError("a measured quantity needs a real host scalar")


def _limit(value):
    if value is None:
        return None
    if isinstance(value, tuple):
        lo, hi = map(_number, value)
        if not lo <= hi:
            raise ValueError("expected ordered interval limits")
        return lo, hi
    return _number(value)


def _json_number(value):
    if isinstance(value, tuple):
        return [_json_number(v) for v in value]
    return str(value) if isinstance(value, float) and not math.isfinite(value) else value


class _ImmutableValues(dict):
    """Scalar mapping compatible with dataclasses.asdict, deepcopy and pickle."""

    def _immutable(self, *args, **kwargs):
        raise TypeError("diagnostic values are immutable")

    __setitem__ = __delitem__ = clear = pop = popitem = setdefault = update = __ior__ = _immutable

    def __deepcopy__(self, memo):
        return self

    def __reduce__(self):
        return type(self), (dict(self),)


@dataclass(frozen=True)
class Diagnostic:
    """One finding, with named SI scalars or explanatory strings.

    Values are copied and made read-only. Path is absent for checks performed
    before execution dispatch. The record contains no solver or array objects.
    """

    code: str
    severity: Severity
    subject: str | None
    message: str
    values: Mapping[str, int | float | str]
    path: str | None = None
    source: str | None = None
    measurements: tuple[tuple[str, str, int | float | tuple | None], ...] = ()

    part_detail: str | None = None

    def __post_init__(self):
        for name in ("code", "message", "subject", "path", "source", "part_detail"):
            value = getattr(self, name)
            if not isinstance(value, str) and not (
                value is None and name in ("subject", "path", "source", "part_detail")
            ):
                raise TypeError(
                    f"diagnostic {name} must be a string"
                    + (" or None" if name in ("subject", "path", "source", "part_detail") else "")
                )
        if self.severity not in LEGACY_SEVERITY:
            raise ValueError(f"unknown diagnostic severity: {self.severity!r}")
        values = {}
        for name, value in self.values.items():
            if not isinstance(name, str):
                raise TypeError("diagnostic value names must be strings")
            if isinstance(value, Integral):
                value = int(value)
            elif isinstance(value, Real):
                value = float(value)
            elif not isinstance(value, str):
                raise TypeError(f"diagnostic value {name!r} must be a scalar or string")
            values[name] = value
        metadata = {}
        for key, unit, limit in self.measurements:
            if key in metadata or not isinstance(values.get(key), Real):
                raise ValueError(f"expected a unique numerical diagnostic value for {key!r}")
            if not isinstance(unit, str) or not unit.strip():
                raise ValueError(f"missing unit for diagnostic value {key!r}")
            metadata[key] = (key, unit, _limit(limit))
        object.__setattr__(self, "values", _ImmutableValues(values))
        object.__setattr__(self, "measurements", tuple(metadata.values()))

    def quantities(self) -> dict:
        """Named observations in their original units, safe for strict JSON."""
        meta = {key: (unit, _json_number(limit)) for key, unit, limit in self.measurements}
        result = {}
        for key, value in self.values.items():
            unit, limit = meta.get(key, (None, None))
            result[key] = {"value": _json_number(value), "unit": unit, "limit": limit}
        return result

    @property
    def legacy_severity(self) -> str:
        return LEGACY_SEVERITY[self.severity]

    def __hash__(self):
        return hash(
            (
                self.code,
                self.severity,
                self.subject,
                self.message,
                tuple(sorted(self.values.items())),
                self.path,
                self.source,
                self.measurements,
                self.part_detail,
            )
        )

    def __reduce__(self):
        """Keep legacy report copying/pickling compatible with immutable values."""
        return type(self), (
            self.code, self.severity, self.subject, self.message,
            dict(self.values), self.path, self.source, self.measurements, self.part_detail,
        )

    def to_dict(self) -> dict:
        """JSON-safe even for a nonfinite numerical observation."""
        return {
            "code": self.code,
            "severity": self.severity,
            "subject": self.subject,
            "message": self.message,
            "values": {name: _json_number(value) for name, value in self.values.items()},
            **({"measurements": self.quantities()} if self.measurements else {}),
            "path": self.path,
            "source": self.source,
        }


def from_legacy(
    message, *, code="uncoded", severity="warning", loc=None, source=None, refusal=False
):
    """Mechanical bridge for families not yet migrated to structured values."""
    return Diagnostic(
        code,
        "refusal"
        if refusal
        else {
            "error": "refusal",
            "warning": "advisory",
            "info": "info",
        }.get(severity, "advisory"),
        loc,
        str(message),
        getattr(message, "observations", {}),
        source=source,
        measurements=getattr(message, "measurements", ()),
    )


def for_legacy_issue(diagnostic, message, severity):
    """Match the actual issue: errors block, warnings advise, and info informs.

    Any other severity word advises, as the report's own filter has always
    treated it (only "error" blocks, only "info" is a record).
    """
    level = {"error": "refusal", "warning": "advisory", "info": "info"}.get(severity, "advisory")
    text = str(message)
    if diagnostic.severity == level and diagnostic.message == text:
        return diagnostic
    return replace(
        diagnostic,
        severity=level,
        message=text,
        part_detail=diagnostic.part_detail if diagnostic.message == text else None,
    )
