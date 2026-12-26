"""Mesh lines of the exported openEMS script, and the coordinates that must lie on them."""
from __future__ import annotations

from dataclasses import replace
from typing import Any

UNIT_M = 1.0e-3

LINE_TOL_REL = 1.0e-9


def mm(value_m: float) -> float:
    return float(value_m) / UNIT_M


def on_mesh_lines(item: Any, lines_mm: dict[str, tuple[float, ...]], dx_m: float) -> Any:
    """Give a corner coordinate within rounding of a mesh line that line's exact value.

    openEMS releases that compare a primitive's box with the mesh exactly drop
    the metal edges of a corner one rounding step off its line. ``item`` is a
    plan with ``start_mm`` and ``stop_mm``; ``lines_mm`` are the final lines.
    """
    tol = LINE_TOL_REL * mm(dx_m)

    def corner(values: tuple[float, ...]) -> tuple[float, ...]:
        nearest = [min(lines_mm[axis], key=lambda line: abs(line - value)) for axis, value in zip("xyz", values)]
        return tuple(line if abs(line - value) <= tol else value for line, value in zip(nearest, values))

    return replace(item, start_mm=corner(item.start_mm), stop_mm=corner(item.stop_mm))
