"""Bodies that are drawn as one shape and solved as their pieces."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import groupby
from typing import TYPE_CHECKING

from rfx.geometry.via import Via

if TYPE_CHECKING:
    from rfx.api import Simulation
    from rfx.api._spec import _GeometryEntry
    from rfx.geometry.csg import Shape


@dataclass(frozen=True)
class PieceEntry:
    """One piece of a composite conductor in the geometry list. ``part_of`` is the entry as drawn."""

    shape: Shape
    material_name: str
    part_of: _GeometryEntry


def geometry_entries(sim: Simulation, shape: Shape, material_name: str) -> list[_GeometryEntry] | list[PieceEntry]:
    """Return the entries one ``add(shape)`` call registers.

    A metal ``Via`` registers its barrel and each pad, so every reader of the
    geometry list decides volume or sheet for each of them, as for a drawn
    ``Box``. A 2-D model keeps the pieces its plane cuts.
    """
    from rfx.api._spec import _GeometryEntry
    from rfx.model.materials import assembled_as_pec

    whole = _GeometryEntry(shape=shape, material_name=material_name)
    if not isinstance(shape, Via) or not assembled_as_pec(sim, whole):
        return [whole]
    pieces = [piece for piece, _ in shape.to_shapes()]
    if sim._mode != "3d":
        from rfx.geometry.cross_section import on_plane
        pieces = [piece for piece in pieces if on_plane(piece, 0.0, sim._dx or 2 * shape.drill_radius)]
    return [PieceEntry(piece, material_name, whole) for piece in pieces] or [whole]


def drawn_entry(entry: _GeometryEntry | PieceEntry) -> _GeometryEntry:
    """Return what the caller added, for an entry that may be one piece of it."""
    return getattr(entry, "part_of", entry)


def drawn_groups(sim: Simulation) -> list[list[_GeometryEntry | PieceEntry]]:
    """Group the geometry list by ``add()`` call, in the order of the calls."""
    return [list(group) for _, group in groupby(sim._geometry, key=lambda entry: id(drawn_entry(entry)))]


def drawn_entries(sim: Simulation) -> list[_GeometryEntry]:
    """Return one entry for each ``add()`` call."""
    return [drawn_entry(group[0]) for group in drawn_groups(sim)]
