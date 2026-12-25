"""Place openEMS's magnetic walls on the faces where rfx has them.

openEMS sets the tangential magnetic field to zero halfway between the two
outermost mesh lines. rfx reflects it about the outermost line itself. The
exported mesh therefore straddles each ``pmc`` face: its outermost line gives
way to one line half a cell outside the face and one half a cell inside it.
"""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Any

from rfx.interop._errors import _refuse
from rfx.interop.emitters._openems_mesh import LINE_TOL_REL

_AXES = ("x", "y", "z")


def _wall(lines: tuple[float, ...], side: int) -> tuple[float, float, float]:
    """The face, the line half a cell inside it and the one half a cell outside, in mm."""
    face, inner = (lines[-1], lines[-2]) if side else (lines[0], lines[1])
    half = (inner - face) / 2
    return face, face + half, face - half


def _straddled(lines: tuple[float, ...], sides: list[int]) -> tuple[float, ...]:
    kept = lines[1 if 0 in sides else 0:-1 if 1 in sides else None]
    added = [line for side in sides for line in _wall(lines, side)[1:]]
    tol = LINE_TOL_REL * abs(lines[1] - lines[0])
    merged: list[float] = []
    for line in sorted((*kept, *added)):
        if not merged or line - merged[-1] > tol:
            merged.append(line)
    return tuple(merged)


def _geometry(item: Any, axis: int, side: int, wall: tuple[float, float, float], tol: float) -> Any:
    face, first, outer = wall
    inward = -1. if side else 1.
    ends = [item.start_mm[axis], item.stop_mm[axis]]
    depth = [inward * (end - face) for end in ends]
    half = abs(first - face)
    name = f"{_AXES[axis]}-{'hi' if side else 'lo'}"
    if item.kind == "cylinder" and item.start_mm[axis] == item.stop_mm[axis]:
        if item.is_metal and abs(depth[0]) <= tol and item.radius_mm < half - tol:
            raise _refuse(f"geometry[{item.index}] on the magnetic wall {name}",
                          "the metal is thinner than half a cell there, and openEMS has no mesh line "
                          "on the wall that could carry it. Model both halves of the structure")
        return item
    if item.is_metal and max(depth) >= -tol and min(depth) <= tol and max(depth) < half - tol:
        raise _refuse(f"geometry[{item.index}] on the magnetic wall {name}",
                      "the metal ends within half a cell of the wall, and openEMS has no mesh line "
                      "on the wall that could carry it. Model both halves of the structure")
    if min(depth) <= tol < max(depth):
        ends[depth.index(min(depth))] = outer
        corners = [list(item.start_mm), list(item.stop_mm)]
        corners[0][axis], corners[1][axis] = ends
        return replace(item, start_mm=tuple(corners[0]), stop_mm=tuple(corners[1]))
    return item


def _port(port: Any, axis: int, side: int, wall: tuple[float, float, float], tol: float) -> tuple[Any, int]:
    face, first, _ = wall
    inward = -1. if side else 1.
    depth = [inward * (corner[axis] - face) for corner in (port.start_mm, port.stop_mm)]
    if min(depth) > tol:
        return port, 1
    name = f"{_AXES[axis]}-{'hi' if side else 'lo'}"
    if port.family == "msl":
        raise _refuse(f"{port.label} on the magnetic wall {name}",
                      "openEMS's MSLPort integrates over the whole strip, and no exported half of a "
                      "strip has been checked. Model both halves of the line")
    if port.exc_dir == axis:
        raise _refuse(f"{port.label} on the magnetic wall {name}",
                      "the port drives the field normal to the wall, which is zero on it. "
                      "Turn the port or move it into the domain")
    corners = [list(port.start_mm), list(port.stop_mm)]
    corners[0][axis] = corners[1][axis] = first
    return replace(port, impedance=2 * port.impedance,
                   start_mm=tuple(corners[0]), stop_mm=tuple(corners[1])), 2


def _smallest_step(lines: dict[str, tuple[float, ...]]) -> float:
    return 1 / math.sqrt(sum(1 / min(b - a for a, b in zip(line, line[1:])) ** 2 for line in lines.values()))


def magnetic_walls(lines, strings, geometry, ports):
    """Return the mesh, geometry and ports with every magnetic wall on its rfx face.

    The fourth value is the factor by which the smaller cells shorten the time
    step, and the last one holds the notes for the header of the script.
    """
    sides = {axis: [side for side, end in enumerate(("lo", "hi")) if strings[f"{axis}_{end}"] == "PMC"]
             for axis in _AXES}
    if not any(sides.values()):
        return lines, geometry, ports, 1., []
    counts = [1] * len(ports)
    for a, axis in enumerate(_AXES):
        tol = LINE_TOL_REL * abs(lines[axis][1] - lines[axis][0])
        for side in sides[axis]:
            wall = _wall(lines[axis], side)
            geometry = tuple(_geometry(item, a, side, wall, tol) for item in geometry)
            moved = [_port(port, a, side, wall, tol) for port in ports]
            ports = tuple(port for port, _ in moved)
            counts = [count * factor for count, (_, factor) in zip(counts, moved)]
    if len(set(counts)) > 1:
        raise _refuse("ports on and off a magnetic wall in one design",
                      "a port on the wall stands for the whole symmetric port in rfx, but openEMS drives "
                      "half of it. The transmission to a port off the wall would differ by the square "
                      "root of two. Model both halves of the structure")
    straddled = {axis: _straddled(lines[axis], sides[axis]) for axis in _AXES}
    faces = ", ".join(f"{axis}-{('lo', 'hi')[side]}" for axis in _AXES for side in sides[axis])
    notes = [f"[D17] Magnetic wall at {faces}: openEMS puts it halfway between the two outermost mesh "
             "lines, so the outermost line is replaced by two lines half a cell to either side of the "
             "face. What touches the face is drawn to the new end of the mesh. The half cells shorten "
             "openEMS's time step."]
    if counts and counts[0] > 1:
        notes.append(f"[D17] The ports lie on a magnetic wall. rfx's port there describes the whole "
                     f"symmetric port, and this script holds 1/{counts[0]} of it, so the port sits half a "
                     f"cell inside the face with {counts[0]} times the declared impedance. "
                     "The S-parameters keep their meaning.")
    return straddled, geometry, ports, _smallest_step(lines) / _smallest_step(straddled), notes
