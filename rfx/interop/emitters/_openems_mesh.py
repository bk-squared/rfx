"""Mesh lines of the exported openEMS script, and the coordinates that must lie on them."""
from __future__ import annotations

from dataclasses import replace
from typing import Any

UNIT_M = 1.0e-3

LINE_TOL_REL = 1.0e-9


def mm(value_m: float) -> float:
    return float(value_m) / UNIT_M


def axis_lines_mm(
    n_cells: int, pad_lo: int, pad_hi: int, dx_m: float
) -> tuple[float, ...]:
    """Mesh lines for one axis, in mm, spanning the pads as well as the domain.

    **D1 — the highest-severity divergence.**  rfx's grid is
    ``n_cells + 1 + pad_lo + pad_hi`` nodes and user coordinates are
    ``(idx - pad_lo) * dx``, i.e. index 0 lies *outside* the user domain.
    openEMS's ``PML_<N>`` instead consumes ``N`` cells of whatever mesh it is
    given.  So the emitted mesh runs from ``-pad_lo * dx`` to
    ``(n_cells + pad_hi) * dx`` and the declared ``PML_<N>`` eats exactly the
    added margin, leaving ``[0, n_cells*dx]`` as the clear region — the same
    clear volume rfx simulates.  Meshing only ``[0, L]`` (what the repo's
    hand-written comparators do) buries ``pad * dx`` of the structure in the
    absorber at each absorbing face.
    """
    return tuple(
        mm(index * dx_m) for index in range(-pad_lo, n_cells + pad_hi + 1)
    )


def pin(
    lines_mm: tuple[float, ...], required_mm: float, dx_m: float
) -> tuple[tuple[float, ...], bool]:
    """Guarantee *required_mm* is exactly a mesh line (D5).

    openEMS drops an excitation whose edges fall between mesh lines — it logs
    "Unused primitive", ``uf_inc`` stays 0 and every S value comes back NaN.
    One committed fixture records a whole wasted solver run to that cause.
    Port coordinates are snapped the way ``Grid.position_to_index`` snaps them
    so this is normally a no-op assertion; the return flag says whether a line
    actually had to be inserted, which would mean the mesh is no longer the
    uniform mesh rfx used.
    """
    tol = LINE_TOL_REL * mm(dx_m)
    best = min(range(len(lines_mm)), key=lambda i: abs(lines_mm[i] - required_mm))
    if abs(lines_mm[best] - required_mm) <= tol:
        if lines_mm[best] != required_mm:
            patched = list(lines_mm)
            patched[best] = required_mm
            return tuple(patched), False
        return lines_mm, False
    merged = tuple(sorted(set(lines_mm) | {required_mm}))
    return merged, True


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
