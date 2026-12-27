"""Per-axis, per-face boundary specification.

The ``BoundarySpec`` / ``Boundary`` types replace the asymmetric
``boundary=<scalar> + pec_faces + set_periodic_axes()`` triad with a
single canonical object. A ``BoundarySpec`` holds one ``Boundary`` per
axis, and each ``Boundary`` names the ``lo`` and ``hi`` face.

The shape is modelled on Tidy3D's ``BoundarySpec`` (axis-grouped with
per-face fields). The naming convention uses ``lo`` / ``hi`` to match
the existing rfx ``pec_faces`` convention (``x_lo`` / ``x_hi`` / ...).

T7-A scope — this module is types + construction-time validation only.
Per-face CPML thickness (T7-C), preflight per-face refactoring (T7-D),
and PMC runtime (T7-E) layer onto this foundation in later stories.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Union

from rfx._traced_inputs import admit_traced_inputs
from rfx.errors import RfxRefusal

BOUNDARY_TOKENS = ("cpml", "upml", "pec", "pmc", "periodic")


def declared_name(name):
    """The boundary a declared ``name`` is built with: ``"upml"`` is another name for ``"cpml"``."""
    return "cpml" if isinstance(name, str) and name == "upml" else name


def refuse_unresolved_name(name, where):
    """Below the declaration only ``"cpml"`` selects the absorber, so an unread ``"upml"`` would run without one."""
    if declared_name(name) != name:
        raise RfxRefusal(
            f"{where} takes the built boundary name, and {name!r} is only a declared one. "
            "Pass 'cpml', which is what it is built with.")


def _normalise_token(value: str | "Boundary") -> str:
    if isinstance(value, Boundary):
        raise TypeError(
            "expected a string token, got Boundary; pass the Boundary "
            "object directly to the axis kwarg instead of to from_string."
        )
    if not isinstance(value, str):
        raise TypeError(
            f"boundary token must be a string, got {type(value).__name__}"
        )
    token = value.strip().lower()
    if token not in BOUNDARY_TOKENS:
        raise ValueError(
            f"unknown boundary token {value!r}; valid tokens are "
            f"{BOUNDARY_TOKENS}"
        )
    return declared_name(token)


@dataclass(frozen=True)
class Boundary:
    """Per-face boundary specification for one axis.

    ``lo`` and ``hi`` carry one of the tokens ``cpml``, ``pec``, ``pmc``,
    ``periodic``; ``upml`` is another name for ``cpml`` and is stored as
    ``cpml``.  A ``periodic`` axis must be symmetric: both faces must be
    ``periodic`` or neither.

    Optional ``lo_thickness`` / ``hi_thickness`` (CPML only) override
    the global ``cpml_layers`` scalar for that face. A ``None`` value
    (default) defers to the scalar.

    ``conformal=True`` opts the axis into Stage 1 Dey-Mittra conformal PEC
    face-shift (boundary-face Box injection). Only valid when both ``lo``
    and ``hi`` are ``pec`` — the flag drives the PEC face-shift path and
    is meaningless on absorbing or periodic faces. Default ``False``
    keeps today's binary ``apply_pec_faces`` behaviour bit-identical.
    """

    lo: str
    hi: str
    lo_thickness: int | None = None
    hi_thickness: int | None = None
    conformal: bool = False

    def __post_init__(self):
        admit_traced_inputs("Boundary", {"lo_thickness": self.lo_thickness, "hi_thickness": self.hi_thickness})
        if isinstance(self.conformal, str):
            raise ValueError(f'Boundary(conformal={self.conformal!r}) is unsupported; '
                             'declare conformal_pec="cut_cell_floor" at run level')
        object.__setattr__(self, "lo", _normalise_token(self.lo))
        object.__setattr__(self, "hi", _normalise_token(self.hi))
        if (self.lo == "periodic") != (self.hi == "periodic"):
            raise ValueError(
                f"periodic must be symmetric on an axis; got "
                f"lo={self.lo!r} hi={self.hi!r}. Use Boundary(lo='periodic', "
                f"hi='periodic') or rename the asymmetric side."
            )
        if self.lo_thickness is not None and self.lo != "cpml":
            raise ValueError(
                f"lo_thickness is only meaningful for absorbing faces "
                f"(cpml); got lo={self.lo!r} with thickness="
                f"{self.lo_thickness}."
            )
        if self.hi_thickness is not None and self.hi != "cpml":
            raise ValueError(
                f"hi_thickness is only meaningful for absorbing faces "
                f"(cpml); got hi={self.hi!r} with thickness="
                f"{self.hi_thickness}."
            )
        for name, val in (("lo_thickness", self.lo_thickness),
                          ("hi_thickness", self.hi_thickness)):
            if val is not None and (not isinstance(val, int) or val < 0):
                raise ValueError(
                    f"{name} must be a non-negative int, got {val!r}."
                )
        if self.conformal and (self.lo != "pec" or self.hi != "pec"):
            raise ValueError(
                f"conformal=True requires both faces to be 'pec'; got "
                f"lo={self.lo!r} hi={self.hi!r}. Stage 1 conformal PEC "
                f"face-shift only applies to symmetric PEC axes."
            )

    @classmethod
    def from_string(cls, token: str) -> "Boundary":
        """Axis-shorthand constructor: symmetric Boundary(lo=t, hi=t)."""
        t = _normalise_token(token)
        return cls(lo=t, hi=t)

    def to_dict(self) -> dict:
        out = {"lo": self.lo, "hi": self.hi}
        if self.lo_thickness is not None:
            out["lo_thickness"] = self.lo_thickness
        if self.hi_thickness is not None:
            out["hi_thickness"] = self.hi_thickness
        if self.conformal:
            out["conformal"] = True
        return out

    @classmethod
    def from_dict(cls, d: dict) -> "Boundary":
        _refuse_unknown_keys(
            d, ("lo", "hi", "lo_thickness", "hi_thickness", "conformal"), "an axis boundary")
        return cls(
            lo=d["lo"], hi=d["hi"],
            lo_thickness=d.get("lo_thickness"),
            hi_thickness=d.get("hi_thickness"),
            conformal=d.get("conformal", False),
        )

    def resolved_lo_thickness(self, default: int) -> int:
        """Per-face layer count, falling back to the scalar default."""
        return self.lo_thickness if self.lo_thickness is not None else default

    def resolved_hi_thickness(self, default: int) -> int:
        return self.hi_thickness if self.hi_thickness is not None else default


_BoundaryInput = Union[str, Boundary, dict]


def _refuse_unknown_keys(d: dict, known: tuple[str, ...], what: str) -> None:
    unknown = [key for key in d if key not in known]
    if unknown:
        raise ValueError(f"{what} does not take {', '.join(map(repr, unknown))}; "
                         f"known keys: {', '.join(known)}")


def _coerce_axis(value: _BoundaryInput) -> Boundary:
    """Accept string shorthand, dict, or Boundary — return Boundary."""
    if isinstance(value, Boundary):
        return value
    if isinstance(value, dict):
        return Boundary.from_dict(value)
    if isinstance(value, str):
        return Boundary.from_string(value)
    raise TypeError(
        f"axis boundary must be a string, Boundary, or dict — got "
        f"{type(value).__name__}"
    )


@dataclass(frozen=True)
class BoundarySpec:
    """Canonical per-axis, per-face boundary description for Simulation.

    Each of ``x``, ``y``, ``z`` is a ``Boundary``. Shorthand string
    inputs on any axis expand to symmetric ``Boundary(lo=s, hi=s)``.
    """

    x: Boundary
    y: Boundary
    z: Boundary

    def __init__(self, x: _BoundaryInput, y: _BoundaryInput,
                 z: _BoundaryInput):
        object.__setattr__(self, "x", _coerce_axis(x))
        object.__setattr__(self, "y", _coerce_axis(y))
        object.__setattr__(self, "z", _coerce_axis(z))

    @classmethod
    def uniform(cls, token: str) -> "BoundarySpec":
        """All six faces use the same boundary token."""
        t = _normalise_token(token)
        b = Boundary(lo=t, hi=t)
        return cls(x=b, y=b, z=b)

    def faces(self):
        """Iterate (axis_name, 'lo'|'hi', token) tuples over the 6 faces."""
        for axis_name, boundary in (("x", self.x), ("y", self.y),
                                    ("z", self.z)):
            yield axis_name, "lo", boundary.lo
            yield axis_name, "hi", boundary.hi

    @property
    def absorber_type(self) -> str | None:
        """``"cpml"`` when a face absorbs, else None."""
        return "cpml" if self._faces_with_token("cpml") else None

    def periodic_axes(self) -> str:
        """Return the concatenated string of axis names with
        ``periodic`` on both faces (e.g. ``'xy'``)."""
        out = []
        for axis_name, boundary in (("x", self.x), ("y", self.y),
                                    ("z", self.z)):
            if boundary.lo == "periodic":
                out.append(axis_name)
        return "".join(out)

    def _faces_with_token(self, token: str) -> set[str]:
        return {
            f"{axis_name}_{side}"
            for axis_name, side, tok in self.faces()
            if tok == token
        }

    def pec_faces(self) -> set[str]:
        """Face labels (``"z_lo"`` …) set to ``pec``. Legacy view."""
        return self._faces_with_token("pec")

    def pmc_faces(self) -> set[str]:
        """Face labels set to ``pmc``."""
        return self._faces_with_token("pmc")

    def conformal_faces(self) -> set[str]:
        """Face labels on an axis whose ``Boundary.conformal`` is True.

        An axis with ``conformal=True`` contributes both faces (the flag
        is per-axis; both lo and hi are PEC by validation). Used by
        ``Simulation._assemble_materials`` to decide which boundary-face
        PEC walls should be promoted into ``pec_shapes`` half-spaces and
        routed through the existing Dey-Mittra path."""
        out: set[str] = set()
        for axis_name, boundary in (("x", self.x), ("y", self.y),
                                    ("z", self.z)):
            if boundary.conformal:
                out.add(f"{axis_name}_lo")
                out.add(f"{axis_name}_hi")
        return out

    def to_dict(self) -> dict:
        return {
            "x": self.x.to_dict(),
            "y": self.y.to_dict(),
            "z": self.z.to_dict(),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "BoundarySpec":
        _refuse_unknown_keys(d, ("x", "y", "z"), "a boundary")
        return cls(x=d["x"], y=d["y"], z=d["z"])


def normalize_boundary(obj: _BoundaryInput | BoundarySpec | None,
                       default: str = "cpml") -> BoundarySpec:
    """Accept any legal boundary input and return a canonical
    ``BoundarySpec``.

    ``None`` -> ``BoundarySpec.uniform(default)``.
    ``str``  -> ``BoundarySpec.uniform(str)``.
    ``BoundarySpec`` -> returned as-is.
    ``dict`` -> ``BoundarySpec.from_dict``.
    """
    if obj is None:
        return BoundarySpec.uniform(default)
    if isinstance(obj, BoundarySpec):
        return obj
    if isinstance(obj, str):
        return BoundarySpec.uniform(obj)
    if isinstance(obj, dict):
        return BoundarySpec.from_dict(obj)
    raise TypeError(
        f"cannot normalize boundary input of type {type(obj).__name__}; "
        f"expected BoundarySpec, str, dict, or None."
    )
