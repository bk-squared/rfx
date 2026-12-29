"""Bodies that are drawn as one shape and solved as their pieces."""

from __future__ import annotations

from copy import copy
from dataclasses import InitVar, dataclass, replace
from itertools import groupby
from typing import TYPE_CHECKING

from rfx.geometry.via import Via

if TYPE_CHECKING:
    from rfx.api import Simulation
    from rfx.api._spec import _GeometryEntry
    from rfx.geometry.csg import Shape


@dataclass(frozen=True)
class PieceEntry:
    """One piece of a composite conductor in the geometry list.

    ``part`` names the piece, ``part_of`` is the entry as drawn. ``given`` is
    the caller's object; it is no field, so nothing but its identity is read.
    """

    shape: Shape
    material_name: str
    part: str
    part_of: _GeometryEntry
    given: InitVar[Shape | None] = None

    def __post_init__(self, given: Shape | None) -> None:
        object.__setattr__(self, "_given", given)


def _as_drawn(via: Via) -> Via:
    """Copy *via*, so that a later change of the caller's object reaches neither its pieces nor its export."""
    kept = copy(via)
    kept.center, kept.layers = tuple(via.center), [tuple(pair) for pair in via.layers]
    return kept


def geometry_entries(sim: Simulation, shape: Shape, material_name: str,
                     given: Shape | None = None) -> list[_GeometryEntry] | list[PieceEntry]:
    """Return the entries one ``add(shape)`` call registers.

    A metal ``Via`` registers its barrel and each pad, so every reader of the
    geometry list decides volume or sheet for each of them, as for a drawn
    ``Box``. A 2-D model keeps the pieces its plane cuts. ``given`` is the
    caller's object where ``shape`` is already a copy of it.
    """
    from rfx.api._spec import _GeometryEntry
    from rfx.model.materials import assembled_as_pec

    entry = _GeometryEntry(shape=shape, material_name=material_name)
    if given is not None:
        object.__setattr__(entry, "_given", given)
    if not isinstance(shape, Via) or not assembled_as_pec(sim, entry):
        return [entry]
    whole = replace(entry, shape=_as_drawn(shape))
    barrel, *pads = (piece for piece, _ in whole.shape.to_shapes())
    pieces = [("barrel", barrel), *((f"pad[{i}]", pad) for i, pad in enumerate(pads))]
    if sim._mode != "3d":
        from rfx.geometry.cross_section import on_plane
        pieces = [(part, piece) for part, piece in pieces
                  if on_plane(piece, 0.0, sim._dx or 2 * shape.drill_radius)]
    source = shape if given is None else given
    return [PieceEntry(piece, material_name, part, whole, source) for part, piece in pieces] or [entry]


def rebuild_pieces(sim: Simulation) -> None:
    """Register each drawn shape again whose material became metal or stopped being one.

    The ports that end on it end on its new entries.
    """
    entries: list = []
    moved: dict = {}
    for group in drawn_groups(sim):
        drawn = drawn_entry(group[0])
        again = geometry_entries(sim, drawn.shape, drawn.material_name, getattr(group[0], "_given", None))
        if isinstance(again[0], PieceEntry) != isinstance(group[0], PieceEntry):
            moved.update((id(entry), again) for entry in group)
            group = again
        entries.extend(group)
    if not moved:
        return
    sim._geometry = entries

    def ends(port):
        refs = {id(entry): replace(ref, entry=entry) for ref in port.terminates
                for entry in moved.get(id(ref.entry), [ref.entry])}
        return tuple(refs.values())

    for name in ("_ports", "_msl_ports", "_coaxial_ports"):
        setattr(sim, name, [
            port if not port.terminates else
            port._replace(terminates=ends(port)) if hasattr(port, "_replace") else
            replace(port, terminates=ends(port)) for port in getattr(sim, name)])


def is_shape_of(entry: _GeometryEntry | PieceEntry, shape: object) -> bool:
    """Whether *shape* is the object the caller added, or the entry's own copy of it."""
    return drawn_entry(entry).shape is shape or (shape is not None and getattr(entry, "_given", None) is shape)


def added_object(entry: _GeometryEntry | PieceEntry) -> object:
    """Return the object that the caller gave to ``add()``, also where the entry holds a copy or one piece of it."""
    given = getattr(entry, "_given", None)
    return drawn_entry(entry).shape if given is None else given


def drawn_entry(entry: _GeometryEntry | PieceEntry) -> _GeometryEntry:
    """Return what the caller added, for an entry that may be one piece of it."""
    return getattr(entry, "part_of", entry)


def drawn_groups(sim: Simulation) -> list[list[_GeometryEntry | PieceEntry]]:
    """Group the geometry list by ``add()`` call, in the order of the calls."""
    return [list(group) for _, group in groupby(getattr(sim, "_geometry", ()), key=lambda entry: id(drawn_entry(entry)))]


def drawn_entries(sim: Simulation) -> list[_GeometryEntry]:
    """Return one entry for each ``add()`` call."""
    return [drawn_entry(group[0]) for group in drawn_groups(sim)]


def add_numbers(sim: Simulation) -> list[int]:
    """Return, for each entry of the geometry list, the number of its ``add()`` call from 0."""
    return [number for number, group in enumerate(drawn_groups(sim)) for _ in group]


def entry_labels(sim: Simulation) -> list[str]:
    """Name each entry of the geometry list after its ``add()`` call.

    ``geometry[n]`` is the shape of the n-th call, counted from 0. A piece adds
    its part: ``geometry[n].barrel``, ``geometry[n].pad[0]`` from the bottom up.
    """
    return [f"geometry[{number}]" + (f".{entry.part}" if isinstance(entry, PieceEntry) else "")
            for number, group in enumerate(drawn_groups(sim)) for entry in group]


def labels_by_id(sim: Simulation) -> dict[int, str]:
    """Map the ``id`` of each entry of the geometry list and of each thin conductor to its label."""
    names = {id(entry): label for label, entry in zip(entry_labels(sim), sim._geometry)}
    names.update({id(entry): f"thin_conductor[{i}]" for i, entry in enumerate(sim._thin_conductors)})
    return names
