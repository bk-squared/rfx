"""One declared scene, one known change of it, two runs, one comparison.

A scene is a ``Simulation`` or its design document. A change rewrites the
document, and knows how the results of the changed scene map back to the first::

    pair = run_pair(scene, turn("yzx"), n_steps=200)
    assert_same(pair)

``turn``, ``mirror``, ``shift``, ``scale_drive`` and ``swap`` must leave the mapped
results as they were. ``leaf`` changes one declared input, so a result must move::

    assert_moved(run_pair(scene, leaf("geometry[0].shape.params.radius")), at_least=1e-3)

``run=`` replaces ``sim.run``: any function of a ``Simulation`` that returns a
result, an array or a mapping of arrays. An entry that a change has no rule for
raises :class:`Unmapped` with the path of the entry. Callers that continue must report the untested path and reason.

Positions. A point entry sits on the edge or face its component names, half a cell
beyond the nearest node along a displaced axis. ``mirror`` keeps that place: a
declared node ``z`` of an ``ez`` probe becomes ``L - z - dz``, a declared half node
``L - z``.

Bars, in float32. A probe record may differ by ``RECORD_ULPS`` ULP of the peak for each
time step, counted over at least ``RECORD_STEPS`` steps because the rounding builds up
while the pulse passes and then stays: the same three changes of a 300-step scene read
the same 1.1e-4 or less of the peak after 6000 steps. The bar therefore never exceeds
``RECORD_CAP`` of the peak, however long the record. A quantity summed over the record
(S-parameter, plane, flux, far field, cross-section) may differ by ``SUMMED_BAR`` of its
peak. Measured on honest scenes of 150 to 600 steps, in the same ULP for each step: an
axis exchange reaches 3.7, a mirror 3.6 (most records stay bit for bit), a shift 2.1, a
drive scaled by -3 5.1 and a swap 4.1. No summed quantity moves by more than 7e-6.
"""

from __future__ import annotations

from collections import Counter
from copy import deepcopy
from dataclasses import dataclass
from decimal import Decimal
from typing import Any, Callable, Iterator, NamedTuple

import numpy as np

from rfx.boundaries.spec import BoundarySpec
from rfx.farfield import compute_far_field
from rfx.interop import design_to_dict, simulation_from_design
from rfx.interop._design import _non_portable
from rfx.interop._design_comparison import _equal
from rfx.model.coax_stamp import _FACE_CONFIG
from rfx.model.graded_grid import _nearest_on_line
from rfx.probes.probes import flux_spectrum
from rfx.rcs import RCSResult

AXES = "xyz"
ULP = 2.0 ** -23
RECORD_ULPS = 9
RECORD_STEPS = 300
RECORD_CAP = 1e-3
SUMMED_BAR = 1e-4
ETA_0 = 376.730313668
MARGIN = 256

DISPLACED = {"ex": "x", "ey": "y", "ez": "z", "hx": "yz", "hy": "xz", "hz": "xy"}
FAR_DIRECTIONS = np.array([[.36, .48, .8], [-.48, .64, .6], [.8, -.36, .48], [-.6, -.64, .48],
                           [.48, .6, -.64], [-.64, .48, -.6], [.6, -.8, 0.], [0., .6, -.8]])


class Unmapped(ValueError):
    """The change has no rule for a declared entry. The message names it."""


def text(path: tuple) -> str:
    """Write a leaf path as ``observables.probes[0].position[2]``."""
    out = ""
    for key in path:
        out += f"[{key}]" if isinstance(key, int) else f".{key}" if out else str(key)
    return out


def exact(value) -> Decimal:
    return Decimal(repr(float(value)))


def number(value: Decimal) -> float:
    return float(value) + 0.0


class Lattice:
    """Node line of each axis of a document, in exact decimal metres."""

    def __init__(self, document: dict):
        mesh, extent = document["mesh"], document["domain"]["extent"]
        self.flat = document["domain"]["mode"] != "3d"
        self.graded = [mesh[f"d{a}_profile"] is not None for a in AXES]
        self.periodic = [document["boundary"]["spec"][a]["lo"] == "periodic" for a in AXES]
        self.dx, self.length, self.cells, self.fault = exact(mesh["dx"]), [], [], []
        for axis, name in enumerate(AXES):
            profile, fault = mesh[f"d{name}_profile"], None
            if profile is not None:
                cells = [exact(v) for v in profile["values"]]
                length = sum(cells)
            else:
                length = exact(extent[axis])
                count = max(1, int((length / self.dx).to_integral_value()))
                cells = [self.dx] * count
                if abs(length - count * self.dx) > self.dx * Decimal("1e-6"):
                    fault = (f"domain.extent[{axis}]: {number(length)} m is not a whole number of "
                             f"{number(self.dx)} m cells, so the high face lies on no node")
            self.cells.append(cells)
            self.length.append(length)
            self.fault.append(fault)
        self._lines = [self._line(cells) for cells in self.cells]

    @staticmethod
    def _line(cells):
        padded = cells[:1] * MARGIN + cells + cells[-1:] * MARGIN
        nodes = [-MARGIN * cells[0]]
        for width in padded:
            nodes.append(nodes[-1] + width)
        return nodes, np.array(nodes, dtype=float), np.array(padded, dtype=float)

    def admit(self, axis: int) -> None:
        if self.flat and axis == 2:
            raise Unmapped("domain.mode: a 2-D scene has one cell along z, so z cannot be changed")
        if self.fault[axis]:
            raise Unmapped(self.fault[axis])

    def count(self, axis: int) -> int:
        return len(self.cells[axis])

    def at(self, axis: int, node: int) -> Decimal:
        return self._lines[axis][0][node + MARGIN]

    def node(self, axis: int, x: Decimal) -> int:
        """Nearest node, a tie going to the lower one: the solver's own rule."""
        _, nodes, cells = self._lines[axis]
        return _nearest_on_line(nodes, cells, float(x)) - MARGIN


def reversed_direction(direction: str) -> str:
    return ("-" if direction[0] == "+" else "+") + direction[1:]


def _permutation_sign(order) -> int:
    return round(float(np.linalg.det(np.eye(3)[list(order)])))


class Change:
    """A rewrite of a design document and the way its results map back."""

    name = "change"
    drive_factor = 1.0
    maps_everything = True

    def document(self, document: dict) -> dict:
        """Return the changed document. The input stays as it is."""
        raise NotImplementedError

    def inverse(self) -> "Change":
        raise Unmapped(f"{self.name}: no inverse is defined")

    def record_factors(self, document: dict) -> list[tuple[int, float]]:
        """``(probe, factor)`` pairs: first record = factor * changed record."""
        return [(i, 1.0) for i in range(len(document["observables"]["probes"]))]

    def plane(self, entry: dict, first, second, lattice):
        """Return both plane arrays ``(frequency, u, v)`` in the first scene's frame."""
        return first, second

    def port_signs(self, document: dict) -> list[float]:
        excitations = document["excitations"]
        return [1.0 for family in PORTS for _ in excitations[family]]

    def flux_factor(self, entry: dict) -> float:
        return 1.0

    def directions(self, unit: np.ndarray) -> np.ndarray:
        """Far-field directions of the changed scene for those of the first."""
        return unit

    def far_vectors(self, field: np.ndarray, unit, freqs, lattice) -> np.ndarray:
        """Map far-field vectors ``(frequency, direction, xyz)`` back."""
        return field / self.drive_factor

    def point(self, point, lattice, target) -> tuple:
        """Map one node of the first scene."""
        return tuple(point)


PORTS = ("lumped_ports", "msl_ports", "waveguide_ports", "coaxial_ports")
DRIVES = ("soft_sources", "lumped_ports", "msl_ports", "coaxial_ports")


@dataclass(frozen=True)
class Motion(Change):
    """An isometry of the lattice: axes exchanged, mirrored, or moved by whole cells.

    New axis ``i`` holds old axis ``source[i]``. ``flipped`` and ``moved`` name old axes.
    """

    source: tuple[int, int, int] = (0, 1, 2)
    flipped: int | None = None
    moved: tuple[int, int] | None = None

    @property
    def name(self):
        if self.flipped is not None:
            return f"mirror({AXES[self.flipped]!r})"
        if self.moved is not None:
            return f"shift({AXES[self.moved[0]]!r}, {self.moved[1]})"
        return f"turn({''.join(AXES[a] for a in self.source)!r})"

    def inverse(self):
        moved = self.moved and (self.moved[0], -self.moved[1])
        return Motion(tuple(self.source.index(a) for a in range(3)), self.flipped, moved)

    @property
    def determinant(self):
        return _permutation_sign(self.source) * (1 if self.flipped is None else -1)

    def axis(self, name: str) -> str:
        return AXES[self.source.index(AXES.index(name))]

    def component(self, name: str) -> str:
        return name[0] + self.axis(name[1])

    def sign(self, component: str) -> int:
        """Sign of a field component: E is a polar vector, H an axial one."""
        own = -1 if self.flipped == AXES.index(component[1]) else 1
        return own if component[0] == "e" else own * self.determinant

    def direction(self, name: str) -> str:
        turned = name[0] + self.axis(name[1])
        return reversed_direction(turned) if self.flipped == AXES.index(name[1]) else turned

    def crossed(self, normal: int) -> bool:
        """Whether the two in-plane axes change their order."""
        first, second = (self.source.index(a) for a in range(3) if a != normal)
        return first > second

    def in_plane(self, normal: int, values):
        return list(values)[::-1] if self.crossed(normal) else list(values)

    def triple(self, values):
        return [values[a] for a in self.source]

    def document(self, document):
        return _MovedDocument(self, document).build()

    def point(self, point, lattice, target):
        moved = [number(_place(self, lattice, target, a, exact(x), False, "point"))
                 for a, x in enumerate(point)]
        return tuple(self.triple(moved))

    def record_factors(self, document):
        return [(i, float(self.sign(p["component"])))
                for i, p in enumerate(document["observables"]["probes"])]

    def port_signs(self, document):
        excitations = document["excitations"]
        return ([float(self.sign(p["component"])) for p in excitations["lumped_ports"]]
                + [1.0 for _ in excitations["msl_ports"]]
                + [float(self.mode_sign(p)) for p in excitations["waveguide_ports"]]
                + [1.0 for _ in excitations["coaxial_ports"]])

    def mode_sign(self, port: dict) -> int:
        """Sign of the port's own mode template against the moved field.

        TE templates are ``(-n cos sin, m sin cos)`` on the ascending in-plane axes,
        TM templates ``(m cos sin, n sin cos)``.
        """
        normal = AXES.index(port["direction"][1])
        out = -1 if port["mode_type"] == "TE" and self.crossed(normal) else 1
        if self.flipped is not None and self.flipped != normal:
            order = port["mode"][[a for a in range(3) if a != normal].index(self.flipped)]
            out *= (-1) ** (order + 1)
        return out

    def flux_factor(self, entry):
        return -1.0 if self.flipped == AXES.index(entry["axis"]) else 1.0

    def plane(self, entry, first, second, lattice):
        normal = AXES.index(entry["axis"])
        old = [a for a in range(3) if a != normal]
        first, second = np.asarray(first), np.asarray(second)
        if self.crossed(normal):
            second = second.swapaxes(-1, -2)
        if first.shape != second.shape:
            return first, second
        for place, a in zip((-2, -1), old):
            if self.moved and self.moved[0] == a:
                second = np.roll(second, -self.moved[1], place)
            if self.flipped == a:
                second = np.flip(second, place)
                displaced = AXES[a] in DISPLACED[entry["component"]]
                if lattice.periodic[a] and not displaced:
                    second = np.roll(second, 1, place)
                elif displaced and not lattice.periodic[a]:
                    second = np.roll(second, -1, place)
                    keep = np.arange(first.shape[place] - 1)
                    first, second = (np.take(v, keep, place) for v in (first, second))
        return first, second * self.sign(entry["component"])

    def directions(self, unit):
        out = np.array(unit)
        if self.flipped is not None:
            out[:, self.flipped] *= -1
        return out[:, list(self.source)]

    def far_vectors(self, field, unit, freqs, lattice):
        out = np.empty_like(field)
        out[..., list(self.source)] = field
        if self.flipped is not None:
            out[..., self.flipped] *= -1
        travel = np.zeros(len(unit))
        if self.flipped is not None:
            travel = -unit[:, self.flipped] * float(lattice.length[self.flipped])
        if self.moved is not None:
            travel = unit[:, self.moved[0]] * float(self.moved[1] * lattice.cells[self.moved[0]][0])
        phase = np.exp(-2j * np.pi / 299_792_458.0 * np.outer(freqs, travel))
        return out * phase[..., None]


def _place(motion, old, new, axis, x, displaced, where):
    """Move one coordinate of old axis ``axis``. The sampled place moves with it."""
    if motion.moved and motion.moved[0] == axis:
        length = old.length[axis]
        out = x + motion.moved[1] * old.cells[axis][0]
        return out - length if out > length else out + length if out < 0 else out
    if motion.flipped != axis:
        return x
    count, node, periodic = old.count(axis), old.node(axis, x), old.periodic[axis]
    if displaced and node == count and not periodic:
        raise Unmapped(f"{where}: {number(x)} m names no edge along {AXES[axis]}, the high face has none; "
                       f"declare {number(x - old.cells[axis][-1] / 2)} m")
    goal = count - 1 - node if displaced else count - node
    plain = old.length[axis] - x
    reached = new.node(axis, plain) - goal
    if reached % count == 0 if periodic else reached == 0:
        return plain
    return new.at(axis, goal) + x - old.at(axis, node)


class _MovedDocument:
    """Rewrite every section of one document under a :class:`Motion`."""

    def __init__(self, motion: Motion, document: dict):
        self.motion, self.first, self.old = motion, document, Lattice(document)
        self.out = deepcopy(document)
        if self.old.flat and motion.source[2] != 2:
            self.old.admit(2)
        if motion.flipped is not None:
            self.old.admit(motion.flipped)
        if motion.moved:
            self.old.admit(motion.moved[0])
            if not self.old.periodic[motion.moved[0]]:
                name = AXES[motion.moved[0]]
                raise Unmapped(f"boundary.spec.{name}: a shift needs a periodic axis")
            if len(set(self.old.cells[motion.moved[0]])) > 1:
                raise Unmapped(f"mesh.d{AXES[motion.moved[0]]}_profile: a shift needs equal cells")

    def build(self) -> dict:
        document = self.out
        _known(document, {"schema", "rfx_version", "solver", "materials", "material_library"},
               {"domain", "mesh", "boundary", "geometry", "thin_conductors", "pinned_sheets",
                "excitations", "observables", "refinement", "non_portable"}, "design document")
        self._mesh()
        self._boundary()
        self.new = Lattice(document)
        for section, key in (("geometry", "geometry"), ("thin_conductors", "thin_conductors")):
            for i, entry in enumerate(document[section]):
                entry["shape"] = self._shape(entry["shape"], f"{key}[{i}].shape")
        for i, sheet in enumerate(document["pinned_sheets"]):
            self._pinned(sheet, f"pinned_sheets[{i}]")
        for section in ("excitations", "observables"):
            for family, entries in document[section].items():
                rule = getattr(self, "_" + family, None)
                if rule is None:
                    if entries:
                        raise Unmapped(f"{section}.{family}: no rule for this family")
                    continue
                if isinstance(entries, list):
                    for i, entry in enumerate(entries):
                        rule(entry, f"{section}.{family}[{i}]")
                elif entries is not None:
                    rule(entries, f"{section}.{family}")
        if document["refinement"] is not None:
            self._refinement(document["refinement"], "refinement")
        document["non_portable"] = _non_portable(document)
        return document

    def _mesh(self):
        document, motion = self.out, self.motion
        _known(document["domain"], {"freq_max", "mode"}, {"extent"}, "domain")
        _known(document["mesh"], {"dx"}, {f"d{a}_profile" for a in AXES}, "mesh")
        profiles = [document["mesh"][f"d{a}_profile"] for a in AXES]
        if motion.flipped is not None and profiles[motion.flipped] is not None:
            profiles[motion.flipped]["values"].reverse()
        document["domain"]["extent"] = motion.triple(document["domain"]["extent"])
        for axis, profile in enumerate(motion.triple(profiles)):
            document["mesh"][f"d{AXES[axis]}_profile"] = profile
            if profile is not None and axis < 2:
                document["domain"]["extent"][axis] = float(np.sum(profile["values"]))

    def _boundary(self):
        boundary, motion = self.out["boundary"], self.motion
        _known(boundary, {"faces_declared"}, {"spec", "legacy"}, "boundary")
        faces = [boundary["spec"][a] for a in AXES]
        for face, name in zip(faces, AXES):
            _known(face, {"conformal"}, {"lo", "hi", "lo_thickness", "hi_thickness"}, f"boundary.spec.{name}")
        if motion.flipped is not None:
            swap = {"lo": "hi", "hi": "lo", "lo_thickness": "hi_thickness", "hi_thickness": "lo_thickness"}
            faces[motion.flipped] = {swap.get(k, k): v for k, v in faces[motion.flipped].items()}
        boundary["spec"] = dict(zip(AXES, motion.triple(faces)))
        legacy = boundary["legacy"]
        _known(legacy, {"boundary", "cpml_layers", "cpml_kappa_max"}, {"pec_faces", "periodic_axes"},
               "boundary.legacy")
        legacy["pec_faces"] = sorted(self._face(name) for name in legacy["pec_faces"])
        legacy["periodic_axes"] = "".join(sorted(motion.axis(a) for a in legacy["periodic_axes"]))

    def _face(self, name):
        axis, side = name.split("_")
        if self.motion.flipped == AXES.index(axis):
            side = {"lo": "hi", "hi": "lo"}[side]
        return f"{self.motion.axis(axis)}_{side}"

    def _x(self, axis, value, where, displaced=False):
        return number(_place(self.motion, self.old, self.new, axis, exact(value), displaced, where))

    def _point(self, entry, where, component=None):
        displaced = DISPLACED[component] if component else ""
        entry["position"] = self.motion.triple(
            [self._x(a, x, f"{where}.position[{a}]", AXES[a] in displaced)
             for a, x in enumerate(entry["position"])])

    def _span(self, axis, lo, hi, where, *, solid=False):
        """Move an interval. A sheet moves as a node plane."""
        motion = self.motion
        if lo == hi:
            return (self._x(axis, lo, where),) * 2
        lo, hi = exact(lo), exact(hi)
        if motion.moved and motion.moved[0] == axis:
            length, step = self.old.length[axis], motion.moved[1] * self.old.cells[axis][0]
            lo, hi = lo + step, hi + step
            if lo >= length:
                lo, hi = lo - length, hi - length
            elif hi <= 0:
                lo, hi = lo + length, hi + length
            if not solid and (lo < 0 or hi > length):
                raise Unmapped(f"{where}: the shifted interval crosses the seam of the periodic axis")
        elif motion.flipped == axis:
            for end in (lo, hi):
                near = self.old.node(axis, end)
                if (0 < end < self.old.length[axis]
                        and self.new.node(axis, self.old.length[axis] - end) != self.old.count(axis) - near):
                    raise Unmapped(f"{where}: {number(end)} m lies half way between two nodes, where the "
                                   "rounding rule picks the lower one on both sides of the mirror")
            lo, hi = self.old.length[axis] - hi, self.old.length[axis] - lo
        return number(lo), number(hi)

    def _corners(self, entry, where, *, solid=False):
        spans = [self._span(a, lo, hi, f"{where}[{a}]", solid=solid)
                 for a, (lo, hi) in enumerate(zip(entry["corner_lo"], entry["corner_hi"]))]
        for key, values in zip(("corner_lo", "corner_hi"), zip(*spans)):
            entry[key] = self.motion.triple(values)

    def _centre(self, centre, half):
        """Move a body by its centre, back into the period when all of it has left."""
        motion, out = self.motion, list(centre)
        for a, x in enumerate(centre):
            if motion.flipped == a:
                out[a] = number(self.old.length[a] - exact(x))
            elif motion.moved and motion.moved[0] == a:
                length, place = self.old.length[a], exact(x) + motion.moved[1] * self.old.cells[a][0]
                reach = exact(half[a])
                out[a] = number(place - length if place - reach >= length
                                else place + length if place + reach <= 0 else place)
        return out

    def _shape(self, shape, where):
        _known(shape, set(), {"kind", "params"}, where)
        rule = getattr(self, "_shape_" + shape["kind"], None)
        if rule is None:
            raise Unmapped(f"{where}.kind: no rule for a {shape['kind']!r}")
        rule(shape["params"], f"{where}.params")
        return shape

    def _shape_box(self, box, where):
        _known(box, set(), {"corner_lo", "corner_hi"}, where)
        self._corners(box, where, solid=True)

    def _shape_oriented_box(self, box, where):
        _known(box, set(), {"center", "size", "rotation"}, where)
        rotation = np.array(box["rotation"], dtype=float)
        half = np.abs(rotation) @ np.array(box["size"], dtype=float) / 2
        box["center"] = self.motion.triple(self._centre(box["center"], half))
        if self.motion.flipped is not None:
            rotation[self.motion.flipped] *= -1
        rotation = rotation[list(self.motion.source)]
        if self.motion.determinant < 0:
            rotation[:, 2] *= -1
        box["rotation"] = (rotation + 0.0).tolist()

    def _shape_cylinder(self, rod, where):
        _known(rod, {"radius", "height"}, {"center", "axis"}, where)
        half = [rod["height"] / 2 if a == rod["axis"] else rod["radius"] for a in AXES]
        rod["center"] = self.motion.triple(self._centre(rod["center"], half))
        rod["axis"] = self.motion.axis(rod["axis"])

    def _shape_sphere(self, ball, where):
        _known(ball, {"radius"}, {"center"}, where)
        ball["center"] = self.motion.triple(self._centre(ball["center"], [ball["radius"]] * 3))

    def _shape_polyline_wire(self, wire, where):
        _known(wire, {"radius"}, {"points"}, where)
        points = np.array(wire["points"], dtype=float)
        spans = [self._span(a, points[:, a].min(), points[:, a].max(), f"{where}.points", solid=False)
                 for a in range(3)]
        for point in wire["points"]:
            for a in range(3):
                if self.motion.flipped == a:
                    point[a] = self._x(a, point[a], f"{where}.points")
                elif self.motion.moved and self.motion.moved[0] == a:
                    point[a] = number(exact(point[a]) + exact(spans[a][0]) - exact(points[:, a].min()))
            point[:] = self.motion.triple(point)

    def _upright(self, where):
        if self.motion.axis("z") != "z":
            raise Unmapped(f"{where}: this entry always stands along z, so z cannot be exchanged")

    def _shape_via(self, via, where):
        _known(via, {"drill_radius", "pad_radius", "material"}, {"center", "layers"}, where)
        self._upright(where)
        low, high = min(lo for lo, _ in via["layers"]), max(hi for _, hi in via["layers"])
        centre = self._centre([*via["center"], (low + high) / 2], [via["pad_radius"]] * 2 + [(high - low) / 2])
        via["center"] = self.motion.triple(centre)[:2]
        layers = [list(self._span(2, lo, hi, f"{where}.layers", solid=True)) for lo, hi in via["layers"]]
        via["layers"] = layers[::-1] if self.motion.flipped == 2 else layers

    def _shape_curved_patch(self, patch, where):
        _known(patch, {"length", "width", "radius"}, {"center", "axis"}, where)
        self._upright(where)
        if self.motion.flipped == 2:
            raise Unmapped(f"{where}: a curved patch always bends towards +z, so z cannot be mirrored")
        half = [patch["length"] / 2 if a == patch["axis"] else patch["width"] / 2 for a in "xy"]
        patch["center"] = self.motion.triple(self._centre(patch["center"], half + [0.0]))
        patch["axis"] = self.motion.axis(patch["axis"])

    def _pinned(self, sheet, where):
        _known(sheet, {"sigma_bulk", "thickness", "eps_r", "surface_impedance_f0", "name"},
               {"normal_axis", "plane_index", "i_range", "j_range"}, where)
        motion, normal = self.motion, sheet["normal_axis"]
        old = [a for a in range(3) if a != normal]
        spans = {normal: [sheet["plane_index"]] * 2, old[0]: sheet["i_range"], old[1]: sheet["j_range"]}
        for axis, (lo, hi) in spans.items():
            count = self.old.count(axis)
            if motion.flipped == axis:
                spans[axis] = [count - hi, count - lo]
            if motion.moved and motion.moved[0] == axis:
                step = motion.moved[1] if axis != normal else (lo + motion.moved[1]) % count - lo
                if axis != normal and (lo + step < 0 or hi + step > count):
                    raise Unmapped(f"{where}: the shifted sheet crosses the seam of the periodic axis")
                spans[axis] = [lo + step, hi + step]
        sheet["plane_index"] = spans[normal][0]
        sheet["i_range"], sheet["j_range"] = (list(v) for v in motion.in_plane(normal, [spans[a] for a in old]))
        sheet["normal_axis"] = motion.source.index(normal)

    def _drive(self, waveform, factor, where):
        if waveform is not None:
            _amplify(waveform, factor, where)

    def _soft_sources(self, entry, where):
        _known(entry, {"allow_in_absorber", "amplitude_kind"}, {"position", "component", "waveform"}, where)
        self._drive(entry["waveform"], self.motion.sign(entry["component"]), where)
        self._point(entry, where, entry["component"])
        entry["component"] = self.motion.component(entry["component"])

    def _probes(self, entry, where):
        _known(entry, {"allow_in_absorber"}, {"position", "component"}, where)
        self._point(entry, where, entry["component"])
        entry["component"] = self.motion.component(entry["component"])

    def _lumped_ports(self, entry, where):
        _known(entry, {"allow_in_absorber", "terminates", "impedance", "radius", "excite", "reference_plane_cells"},
               {"position", "component", "waveform", "extent", "direction"}, where)
        self._drive(entry["waveform"], self.motion.sign(entry["component"]), where)
        if entry["direction"] is not None:
            entry["direction"] = self.motion.direction(entry["direction"])
            if entry["direction"][1] == "z":
                raise Unmapped(f"{where}.direction: add_port takes +x, -x, +y or -y, not {entry['direction']}")
        if entry["extent"] is None:
            self._point(entry, where, entry["component"])
        else:
            along = AXES.index(entry["component"][1])
            low = entry["position"][along]
            span = self._span(along, low, number(exact(low) + exact(entry["extent"])), f"{where}.extent")
            place = [self._x(a, x, f"{where}.position[{a}]") for a, x in enumerate(entry["position"])]
            place[along] = span[0]
            entry["position"] = self.motion.triple(place)
        entry["component"] = self.motion.component(entry["component"])

    def _msl_ports(self, entry, where):
        _known(entry, {"terminates", "name", "width", "height", "impedance", "waveform", "excite", "n_probe_offset",
                       "n_probe_spacing", "n_probes", "mode", "eps_r_sub"}, {"position", "direction"}, where)
        self._upright(f"{where}.direction")
        if self.motion.flipped == 2:
            raise Unmapped(f"{where}.position[2]: the substrate always lies below the trace, "
                           "so z cannot be mirrored")
        entry["direction"] = self.motion.direction(entry["direction"])
        self._point(entry, where)

    def _waveguide_ports(self, entry, where):
        ranges = {f"{a}_range" for a in AXES}
        planes = {"x_position", "reference_plane", "probe_plane"}
        _known(entry, {"name", "mode_type", "freqs", "n_freqs", "f0", "bandwidth", "probe_offset", "ref_offset",
                       "calibration_preset", "n_modes", "waveform", "mode_profile", "incident_table_tol"},
               ranges | planes | {"mode", "direction", "amplitude"}, where)
        motion, normal = self.motion, AXES.index(entry["direction"][1])
        if motion.flipped == normal and None not in (entry["reference_plane"], entry["probe_plane"]):
            raise Unmapped(f"{where}.probe_plane: the builder wants probe_plane >= reference_plane in every "
                           "direction, so a pair of planes cannot be mirrored along the guide")
        entry["amplitude"] *= motion.mode_sign(entry)
        for key in planes:
            if entry[key] is not None:
                entry[key] = self._x(normal, entry[key], f"{where}.{key}")
        spans = [entry[f"{a}_range"] and list(self._span(i, *entry[f"{a}_range"], f"{where}.{a}_range"))
                 for i, a in enumerate(AXES)]
        for axis, span in zip(AXES, motion.triple(spans)):
            entry[f"{axis}_range"] = span
        entry["mode"] = motion.in_plane(normal, entry["mode"])
        entry["direction"] = motion.direction(entry["direction"])

    def _coaxial_ports(self, entry, where):
        _known(entry, {"freq_min", "layout_tolerance", "terminates", "pin_length", "pin_radius", "outer_radius",
                       "impedance", "excitation"}, {"position", "face"}, where)
        names = {(axis, sense): face for face, (axis, sense, _) in _FACE_CONFIG.items()}
        axis, sense, _ = _FACE_CONFIG[entry["face"]]
        if self.motion.flipped == AXES.index(axis):
            sense = -sense
        entry["face"] = names[self.motion.axis(axis), sense]
        self._point(entry, where)

    def _floquet_ports(self, entry, where):
        _known(entry, {"name", "polarization", "n_modes", "freqs", "n_freqs", "f0", "bandwidth"},
               {"position", "axis", "scan_theta", "scan_phi", "amplitude"}, where)
        motion, normal = self.motion, AXES.index(entry["axis"])
        if entry["scan_theta"] != 0:
            raise Unmapped(f"{where}.scan_theta: only a broadside port is mapped")
        launched = {"te": {"x": "ey", "y": "ex", "z": "ex"}, "tm": {"x": "ez", "y": "ez", "z": "ey"}}
        launched = launched[entry["polarization"]]
        if motion.component(launched[entry["axis"]]) != launched[motion.axis(entry["axis"])]:
            raise Unmapped(f"{where}.polarization: a port on {motion.axis(entry['axis'])} launches "
                           f"{launched[motion.axis(entry['axis'])]}, not the turned "
                           f"{motion.component(launched[entry['axis']])}")
        entry["amplitude"] *= motion.sign(launched[entry["axis"]])
        entry["position"] = self._x(normal, entry["position"], f"{where}.position")
        entry["axis"] = motion.axis(entry["axis"])

    def _tfsf(self, entry, where):
        _known(entry, {"f0", "bandwidth", "margin", "waveform", "method", "closed_box", "direction_tol_deg",
                       "max_component", "angle_deg", "theta_deg", "phi_deg"},
               {"amplitude", "polarization", "direction"}, where)
        if self.motion.axis("x") != "x":
            raise Unmapped(f"{where}.direction: a plane wave is launched along x only")
        for key in ("angle_deg", "theta_deg", "phi_deg"):
            if entry[key] != 0:
                raise Unmapped(f"{where}.{key}: only normal incidence is mapped")
        if entry["polarization"] not in ("ey", "ez"):
            raise Unmapped(f"{where}.polarization: only ey and ez are mapped, not {entry['polarization']!r}")
        entry["amplitude"] *= self.motion.sign(entry["polarization"])
        entry["polarization"] = self.motion.component(entry["polarization"])
        entry["direction"] = self.motion.direction(entry["direction"])

    def _lumped_rlc(self, entry, where):
        _known(entry, {"R", "L", "C", "topology"}, {"position", "component"}, where)
        self._point(entry, where, entry["component"])
        entry["component"] = self.motion.component(entry["component"])

    def _dft_planes(self, entry, where):
        _known(entry, {"name", "freqs", "n_freqs"}, {"axis", "coordinate", "component", "region"}, where)
        normal = AXES.index(entry["axis"])
        if entry["region"] is not None:
            if self.motion.flipped not in (None, normal) or (self.motion.moved and self.motion.moved[0] != normal):
                raise Unmapped(f"{where}.region: a crop counts array nodes with the absorber, which the "
                               "document does not state; drop the crop")
            low, high = self.motion.in_plane(normal, (entry["region"][:2], entry["region"][2:]))
            entry["region"] = [*low, *high]
        entry["coordinate"] = self._x(normal, entry["coordinate"], f"{where}.coordinate",
                                      entry["axis"] in DISPLACED[entry["component"]])
        entry["axis"] = self.motion.axis(entry["axis"])
        entry["component"] = self.motion.component(entry["component"])

    def _flux_monitors(self, entry, where):
        _known(entry, {"name", "freqs", "n_freqs", "dft_window", "dft_window_alpha"},
               {"axis", "coordinate", "size", "center"}, where)
        normal = AXES.index(entry["axis"])
        old = [a for a in range(3) if a != normal]
        if entry["size"] is not None:
            centre = entry["center"] or [number(self.old.length[a] / 2) for a in old]
            spans = [self._span(a, c - s / 2, c + s / 2, f"{where}.center")
                     for a, c, s in zip(old, centre, entry["size"])]
            if entry["center"] is not None or self.motion.moved:
                centre = [number((exact(lo) + exact(hi)) / 2) for lo, hi in spans]
                entry["center"] = self.motion.in_plane(normal, centre)
            entry["size"] = self.motion.in_plane(normal, entry["size"])
        elif entry["center"] is not None:
            centre = [self._x(a, c, f"{where}.center") for a, c in zip(old, entry["center"])]
            entry["center"] = self.motion.in_plane(normal, centre)
        entry["coordinate"] = self._x(normal, entry["coordinate"], f"{where}.coordinate")
        entry["axis"] = self.motion.axis(entry["axis"])

    def _ntff(self, entry, where):
        _known(entry, {"freqs"}, {"corner_lo", "corner_hi"}, where)
        self._corners(entry, where)

    def _current_moments(self, entry, where):
        _known(entry, {"block_size", "freqs", "order", "off_cells"},
               {"corner_lo", "corner_hi", "margin_cells"}, where)
        self._upright(where)
        if self.motion.flipped in (0, 1):
            raise Unmapped(f"{where}.off_cells: the blocks are counted from the low corner, "
                           "so a mirrored slab has other blocks")
        self._corners(entry, where)
        entry["margin_cells"] = self.motion.triple(entry["margin_cells"])

    def _refinement(self, entry, where):
        _known(entry, {"ratio", "xy_margin", "tau", "validation", "topology"}, {"z_range"}, where)
        self._upright(f"{where}.z_range")
        entry["z_range"] = list(self._span(2, *entry["z_range"], f"{where}.z_range"))


def _known(entry: dict, kept: set, handled: set, where: str) -> None:
    unknown = set(entry) - kept - handled
    if unknown:
        raise Unmapped(f"{where}.{sorted(unknown)[0]}: this tool has no rule for the entry")


def _amplify(waveform: dict, factor: float, where: str) -> None:
    if "amplitude" not in waveform["params"]:
        raise Unmapped(f"{where}.waveform: a {waveform['kind']!r} has no amplitude")
    waveform["params"]["amplitude"] *= factor


def _admit_linear(document: dict, what: str) -> None:
    for name, material in document["materials"].items():
        if material["chi3"] != 0:
            raise Unmapped(f"materials.{name}.chi3: a Kerr material is not linear, so {what} does not hold")


@dataclass(frozen=True)
class DriveScale(Change):
    drive_factor: float = 1.0

    @property
    def name(self):
        return f"scale_drive({self.drive_factor:g})"

    def inverse(self):
        return DriveScale(1 / self.drive_factor)

    def document(self, document):
        _admit_linear(document, "scaling")
        out, driven = deepcopy(document), 0
        excitations = out["excitations"]
        _known(excitations, {"lumped_rlc", "coaxial_matched_loads", "coaxial_open_terminations",
                             "coaxial_pec_end_caps"}, {*DRIVES, "waveguide_ports", "floquet_ports", "tfsf"},
               "excitations")
        for family in DRIVES:
            for i, entry in enumerate(excitations[family]):
                waveform = entry["excitation" if family == "coaxial_ports" else "waveform"]
                if waveform is not None:
                    _amplify(waveform, self.drive_factor, f"excitations.{family}[{i}]")
                    driven += 1
        waves = [*excitations["waveguide_ports"], *excitations["floquet_ports"]]
        for entry in waves + ([excitations["tfsf"]] if excitations["tfsf"] else []):
            entry["amplitude"] *= self.drive_factor
            driven += 1
        if not driven:
            raise Unmapped("excitations: the scene has no drive to scale")
        return out

    def record_factors(self, document):
        return [(i, 1 / self.drive_factor) for i in range(len(document["observables"]["probes"]))]

    def plane(self, entry, first, second, lattice):
        return first, np.asarray(second) / self.drive_factor

    def flux_factor(self, entry):
        return self.drive_factor ** -2


@dataclass(frozen=True)
class Swap(Change):
    """Exchange a point current and a point E probe: reciprocity."""

    source: int = 0
    probe: int = 0
    maps_everything = False

    @property
    def name(self):
        return f"swap({self.source}, {self.probe})"

    def inverse(self):
        return self

    def document(self, document):
        _admit_linear(document, "reciprocity")
        out = deepcopy(document)
        excitations = out["excitations"]
        others = sum(len(excitations[f]) for f in (*DRIVES, "waveguide_ports", "floquet_ports"))
        if others != 1 or excitations["tfsf"] or not excitations["soft_sources"]:
            raise Unmapped("excitations: reciprocity needs exactly one drive, a point source")
        if self.source or self.probe not in range(len(out["observables"]["probes"])):
            raise Unmapped(f"{self.name}: the scene has no such source or probe")
        source, probe = excitations["soft_sources"][self.source], out["observables"]["probes"][self.probe]
        if source["amplitude_kind"] != "current":
            raise Unmapped(f"excitations.soft_sources[{self.source}].amplitude_kind: only a current moment "
                           "is reciprocal to a field")
        if probe["component"][0] != "e":
            raise Unmapped(f"observables.probes[{self.probe}].component: an H probe needs a magnetic source")
        for key in ("position", "component", "allow_in_absorber"):
            source[key], probe[key] = probe[key], source[key]
        return out

    def record_factors(self, document):
        return [(self.probe, 1.0)]


@dataclass(frozen=True)
class Leaf(Change):
    """One declared input takes another valid value."""

    path: str = ""

    @property
    def name(self):
        return f"leaf({self.path!r})"

    def document(self, document):
        return change_leaf(document, self.path)


def turn(order: str) -> Motion:
    """Exchange axes: ``turn("yzx")`` puts the old y on x, z on y and x on z."""
    if sorted(order) != list(AXES):
        raise ValueError(f"turn takes an order of the letters x, y and z, got {order!r}")
    return Motion(source=tuple(AXES.index(a) for a in order))


TURNS = tuple(turn(order) for order in ("xzy", "yxz", "yzx", "zxy", "zyx"))


def mirror(axis: str) -> Motion:
    """Map ``x`` to ``L - x`` along one axis."""
    return Motion(flipped=AXES.index(axis))


def shift(axis: str, cells: int) -> Motion:
    """Move everything by whole cells along a periodic axis."""
    return Motion(moved=(AXES.index(axis), int(cells)))


def scale_drive(factor: float) -> DriveScale:
    """Multiply the amplitude of every source, port and plane wave."""
    return DriveScale(float(factor))


def swap(source: int = 0, probe: int = 0) -> Swap:
    """Exchange a point current source and a point E probe."""
    return Swap(source, probe)


def leaf(path: str) -> Leaf:
    """Give one declared input another valid value."""
    return Leaf(path)


def leaves(document: Any) -> Iterator[tuple[str, Any]]:
    """Yield ``(path, value)`` for every leaf of a document."""
    for path, value in _walk(document, ()):
        yield text(path), value


def _walk(node, path):
    items = node.items() if isinstance(node, dict) else enumerate(node) if isinstance(node, list) else None
    if not items or not node:
        yield path, node
        return
    for key, value in items:
        yield from _walk(value, (*path, key))


DERIVED = {"schema", "rfx_version", "non_portable", "material_library", "coaxial_matched_loads",
           "coaxial_open_terminations", "coaxial_pec_end_caps"}
FIXED = {
    "domain.mode": "a 2-D mode drops an axis of the whole scene",
    "solver.solver": "yee is the only solver",
    "container": "the container of an array is no physical input",
    "dtype": "the dtype of an array is no physical input",
    "kind": "another kind takes other parameters",
    "name": "a label is no physical input",
    "rotation": "one entry of a rotation matrix cannot move alone",
    "terminates": "a conductor reference is an index into the geometry",
}
LENGTHS = {"corner_lo", "corner_hi", "center", "size", "position", "points", "layers", "coordinate", "x_position",
           "reference_plane", "probe_plane", "x_range", "y_range", "z_range", "extent", "radius", "height",
           "length", "width", "pin_length", "pin_radius", "outer_radius", "drill_radius", "pad_radius",
           "block_size", "xy_margin"}
CHOICES = {
    "component": ("ex", "ey", "ez", "hx", "hy", "hz"),
    "polarization": ("ey", "ez", "te", "tm", "s", "p"),
    "direction": ("+x", "-x", "+y", "-y", "+z", "-z"),
    "axis": ("x", "y", "z"),
    "face": tuple(_FACE_CONFIG),
    "amplitude_kind": ("current", "field"),
    "topology": ("series", "parallel", "overlap_z_slab", "stage2_disjoint_3d"),
    "validation": ("research", "off", "production"),
    "waveform": ("differentiated_gaussian", "modulated_gaussian"),
    "mode": ("laplace", "uniform", "eigenmode"),
    "mode_type": ("TE", "TM"),
    "mode_profile": ("analytic", "discrete"),
    "method": ("bloch", "methodB"),
    "calibration_preset": ("measured", "source_to_probe"),
    "dft_window": ("rect", "tukey", "hann"),
    "snap": ("strict", "declared"),
    "interface_eps": ("sampled", "dual_average"),
    "pec_occupancy_model": ("edge_keep", "kottke"),
    "precision": ("float32", "mixed"),
    "lo": ("pec", "cpml", "pmc"),
    "hi": ("pec", "cpml", "pmc"),
}


def change_leaf(document: dict, path: str) -> dict:
    """Return the document with another valid value at ``path``, or raise why there is none.

    A value is valid when ``simulation_from_design`` accepts the changed document.
    """
    keys = {text(p): p for p, _ in _walk(document, ())}.get(path)
    if keys is None:
        raise Unmapped(f"{path}: the document has no such leaf")
    value = document
    for key in keys:
        value = value[key]
    names = [k for k in keys if isinstance(k, str)]
    if DERIVED & set(names):
        raise Unmapped(f"{path}: derived by the exporter, no input")
    if value is None or value == [] or value == {}:
        raise Unmapped(f"{path}: not set in this scene; set it to cover it")
    fixed = FIXED.get(path) or FIXED.get(names[-1])
    if fixed:
        raise Unmapped(f"{path}: {fixed}")
    if names[:2] == ["boundary", "legacy"] and names[-1] not in ("cpml_layers", "cpml_kappa_max"):
        raise Unmapped(f"{path}: a view of boundary.spec, change the face there")
    said = "no other value is known"
    for other in _other_values(document, names, value):
        out = deepcopy(document)
        node = out
        for key in keys[:-1]:
            node = node[key]
        if names == ["thin_conductors", "shape", "params", "corner_lo"]:
            upper = document["thin_conductors"][keys[1]]["shape"]["params"]["corner_hi"]
            if other > upper[keys[-1]]:
                said = "the lower film corner would exceed the upper corner"
                continue
        node[keys[-1]] = other
        _settle(out, names)
        try:
            simulation_from_design(out)
            return out
        except (ValueError, TypeError, NotImplementedError) as refusal:
            said = str(refusal).splitlines()[0]
    raise Unmapped(f"{path}: {said}")


def _other_values(document, names, value):
    last = names[-1]
    if isinstance(value, bool):
        return [not value]
    if isinstance(value, str):
        if last == "material_name":
            known = [*document["materials"], "pec", "vacuum"]
            return [n for n in known if n != value]
        if names[:2] == ["boundary", "spec"] and last in ("lo", "hi") and value == "pec":
            if document["boundary"]["legacy"]["cpml_layers"] == 0:
                return ["pmc"]
        return [c for c in CHOICES.get(last, ()) if c != value]
    if isinstance(value, int):
        return [value + 1, value - 1, value + 2]
    if last in LENGTHS or names == ["domain", "extent"]:
        cell = float(document["mesh"]["dx"])
        return [number(exact(value) + exact(cell) * k) for k in (1, -1, 2)]
    if names == ["mesh", "dx"]:
        return [value / 2]
    if last == "values" and names[0] == "mesh":
        return [value * 1.04]
    if value == 0:
        return [.1, 1.0, 1e-12]
    return [float(np.float32(value * k)) if last == "values" else value * k for k in (1.25, .8)]


def _settle(document, names):
    """Bring the parts of a document that follow the changed leaf in line with it."""
    if names[0] == "mesh":
        for axis, name in enumerate(AXES):
            profile = document["mesh"][f"d{name}_profile"]
            if profile is not None:
                document["domain"]["extent"][axis] = float(np.sum(profile["values"]))
    if names[:2] == ["boundary", "spec"]:
        legacy = document["boundary"]["legacy"]
        try:
            spec = BoundarySpec.from_dict(document["boundary"]["spec"])
        except ValueError as refusal:
            raise Unmapped(f"boundary.spec.{names[2]}: {refusal}") from refusal
        legacy["boundary"] = spec.absorber_type or "pec"
        legacy["pec_faces"] = sorted(spec.pec_faces())
        legacy["periodic_axes"] = spec.periodic_axes()
        if spec.absorber_type is None:
            legacy["cpml_layers"] = 0
    if names[-1] == "excite":
        for family in ("lumped_ports", "msl_ports"):
            for entry in document["excitations"][family]:
                if not entry["excite"]:
                    entry["waveform"] = None
    document["non_portable"] = _non_portable(document)


def same_document(first, second, tolerance: float = 1e-12) -> bool:
    """Structural equality; numbers may differ by the rounding of one float64 sum."""
    if isinstance(first, dict) and isinstance(second, dict):
        return set(first) == set(second) and all(same_document(first[k], second[k], tolerance) for k in first)
    if isinstance(first, (list, tuple)) and isinstance(second, (list, tuple)):
        return len(first) == len(second) and all(same_document(a, b, tolerance) for a, b in zip(first, second))
    if isinstance(first, float) and isinstance(second, (int, float)) and not isinstance(second, bool):
        return abs(first - second) <= tolerance * max(abs(first), abs(second))
    return _equal(first, second)


class Side(NamedTuple):
    """One scene of a pair with its result and its preflight finding codes."""

    document: dict
    sim: Any
    result: Any
    codes: Counter


class Pair(NamedTuple):
    change: Change
    first: Side
    second: Side


def finding_codes(sim) -> Counter:
    """Count the preflight findings of a scene by severity and code."""
    return Counter(f"{issue.severity}:{issue.code}" for issue in sim.preflight())


def run_pair(scene: Any, change: Change, *, run: Callable[[Any], Any] | None = None, **options) -> Pair:
    """Run a scene and the changed scene. ``options`` go to ``sim.run``.

    A refusal keeps its own type, with a note that says which scene raised it.
    """
    if run is None:
        def run(sim):
            return sim.run(**options)
    elif options:
        raise TypeError(f"run= takes no further options, got {sorted(options)}")
    documents = {"first": scene if isinstance(scene, dict) else design_to_dict(scene)}
    documents["changed"] = change.document(documents["first"])
    sides = []
    for label, document in documents.items():
        try:
            sim = scene if document is not scene and label == "first" else simulation_from_design(document)
            sides.append(Side(document, sim, run(sim), finding_codes(sim)))
        except Exception as refusal:
            refusal.add_note(f"raised by the {label} scene of {change.name}")
            raise
    return Pair(change, *sides)


def _gap(name: str, first, second, scale: float | None = None) -> float:
    """Largest difference over ``scale``, by default the peak of the first array."""
    first, second = np.asarray(first), np.asarray(second)
    if first.shape != second.shape:
        return float("inf")
    if not (np.isfinite(first).all() and np.isfinite(second).all()):
        raise ValueError(f"{name}: a result is not finite")
    if not (first.any() or second.any()):
        raise ValueError(f"{name}: both results are zero everywhere, so comparing them shows nothing")
    step, peak = float(np.abs(first - second).max()), scale or float(np.abs(first).max())
    return step / peak if peak else float("inf")


def _apparent_power(monitor) -> float:
    """Sum of ``|E||H|`` over the plane at its strongest frequency, the scale of a net flux."""
    sizes = {name: np.abs(np.asarray(getattr(monitor, name))) for name in ("e1_dft", "e2_dft", "h1_dft", "h2_dft")}
    sizes["h1_dft"] = -sizes["h1_dft"]
    return float(np.max(np.asarray(flux_spectrum(monitor._replace(**sizes), exact_f64=True))))


def _far_field(side: Side, unit: np.ndarray) -> np.ndarray:
    """Cartesian far-field vectors ``(frequency, direction, xyz)``."""
    theta, phi = np.arccos(unit[:, 2]), np.arctan2(unit[:, 1], unit[:, 0])
    far = compute_far_field(side.result.ntff_data, side.result.ntff_box, side.result.grid, theta, phi)
    place = np.arange(len(unit))
    e_theta, e_phi = (np.asarray(v)[:, place, place] for v in (far.E_theta, far.E_phi))
    theta_hat = np.stack([np.cos(theta) * np.cos(phi), np.cos(theta) * np.sin(phi), -np.sin(theta)], -1)
    phi_hat = np.stack([-np.sin(phi), np.cos(phi), np.zeros_like(phi)], -1)
    return e_theta[..., None] * theta_hat + e_phi[..., None] * phi_hat


def _cross_section(side: Side, unit, reference) -> np.ndarray:
    from rfx.measurement.scattering import scattering_response

    theta, phi = np.arccos(unit[:, 2]), np.arctan2(unit[:, 1], unit[:, 0])
    grid = side.result.grid
    reference = tuple(grid.node_of(a, grid.index_of(a, x)) for a, x in zip(AXES, reference))
    response = scattering_response(side.sim, side.result, theta, phi, reference)
    place = np.arange(len(unit))
    return np.asarray(response.rcs.rcs_linear)[:, place, place]


def _plain_arrays(result) -> dict[str, np.ndarray] | None:
    if isinstance(result, dict):
        arrays = {str(k): np.asarray(v) for k, v in result.items()}
        if len(arrays) != len(result):
            raise ValueError(f"result: two of the names {list(result)} read the same")
        return arrays
    if isinstance(result, RCSResult):
        return {"rcs": np.asarray(result.rcs_linear)}
    if hasattr(result, "shape") or isinstance(result, (int, float, complex, list)):
        return {"value": np.asarray(result)}
    return None


class Gaps(dict):
    """Largest difference of each result over its peak.

    ``codes`` is the number of preflight findings only one of the scenes has. It stays
    0 for ``leaf`` and ``swap``, which may change the findings.
    """

    codes = 0


def _judged(out: Gaps, name: str, values) -> bool:
    """Whether both scenes hold this result in one shape. If not, it is infinitely far apart."""
    if all(value is None for value in values):
        return False
    alike = all(value is not None for value in values) and np.shape(values[0]) == np.shape(values[1])
    if not alike:
        out[name] = float("inf")
    return alike


def _entries(results, family: str, name: str) -> list:
    return [(getattr(result, family, None) or {}).get(name) for result in results]


def compare(pair: Pair) -> Gaps:
    """Map the changed results back and return each largest difference over its peak.

    Keys: ``record.e``, ``record.h`` (probe records), ``s_params``, ``plane.<name>``,
    ``flux.<name>``, ``far_field`` and ``rcs``. All probe records share one peak, the
    largest of E and 377 ohm times H. A flux is judged by the sum of |E||H| over its
    plane. Arrays of a custom ``run`` keep their name and are compared as they are.
    Shapes are compared before anything is mapped: a result of another shape, or one that
    only one of the scenes has, is infinitely far apart. A result that is zero in both
    scenes, or not finite, raises ``ValueError``: such a scene can show nothing.
    """
    change, first, second = pair
    a, b, document = first.result, second.result, first.document
    lattice, out = Lattice(document), Gaps()
    arrays = [_plain_arrays(result) or {} for result in (a, b)]
    for name in {**arrays[0], **arrays[1]}:
        values = [found.get(name) for found in arrays]
        if _judged(out, name, values):
            out[name] = _gap(name, *values)
    records = [None if r is None or not np.size(r) else np.asarray(r)
               for r in (getattr(result, "time_series", None) for result in (a, b))]
    if _judged(out, "record", records):
        probes = document["observables"]["probes"]
        if records[0].shape[1:] != (len(probes),):
            raise Unmapped(f"time_series: shape {records[0].shape} for {len(probes)} probes in the document")
        rows = [(i, factor, ETA_0 if probes[i]["component"][0] == "h" else 1.0)
                for i, factor in change.record_factors(document)]
        here, there = (r.astype(np.result_type(r, np.float64)) for r in records)
        scale = max(unit * float(np.abs(here[:, i]).max()) for i, _, unit in rows)
        for kind, wanted in (("record.e", 1.0), ("record.h", ETA_0)):
            index, factor = ([row[k] for row in rows if row[2] == wanted] for k in (0, 1))
            if index:
                out[kind] = _gap(kind, here[:, index] * wanted,
                                 there[:, index] * np.array(factor) * wanted, scale)
    if change.maps_everything:
        out.codes = sum(((first.codes - second.codes) + (second.codes - first.codes)).values())
        _compare_spectra(pair, lattice, out)
    if not out:
        raise Unmapped(f"result: nothing to compare in a {type(a).__name__}")
    return out


def _compare_spectra(pair: Pair, lattice: Lattice, out: Gaps) -> None:
    """Add the results that are summed over the record."""
    change, first, second = pair
    results, document = (first.result, second.result), first.document
    matrices = [next((v for v in (getattr(r, "s_params", None), getattr(r, "S", None)) if v is not None), None)
                for r in results]
    if _judged(out, "s_params", matrices):
        signs, ports = np.array(change.port_signs(document)), np.shape(matrices[0])[:2]
        if ports != (len(signs),) * 2:
            raise Unmapped(f"s_params: {ports} ports in the result, {len(signs)} in the document")
        out["s_params"] = _gap("s_params", matrices[0], np.asarray(matrices[1]) * np.outer(signs, signs)[..., None])
    for entry in document["observables"]["dft_planes"]:
        name, planes = f"plane.{entry['name']}", _entries(results, "dft_planes", entry["name"])
        if _judged(out, name, [None if p is None else 0 for p in planes]):
            out[name] = _gap(name, *change.plane(entry, *(p.accumulator for p in planes), lattice))
    for entry in document["observables"]["flux_monitors"]:
        name, monitors = f"flux.{entry['name']}", _entries(results, "flux_monitors", entry["name"])
        flux = [None if m is None else np.asarray(flux_spectrum(m, exact_f64=True)) for m in monitors]
        if _judged(out, name, flux):
            out[name] = _gap(name, flux[0], flux[1] * change.flux_factor(entry), _apparent_power(monitors[0]))
    moved = change.directions(FAR_DIRECTIONS)
    fields = [None if getattr(side.result, "ntff_data", None) is None else _far_field(side, unit)
              for side, unit in ((first, FAR_DIRECTIONS), (second, moved))]
    if _judged(out, "far_field", fields):
        freqs = np.asarray(first.result.ntff_box.freqs, dtype=float)
        out["far_field"] = _gap("far_field", fields[0], change.far_vectors(fields[1], FAR_DIRECTIONS, freqs, lattice))
        if (document["excitations"]["tfsf"] or {}).get("closed_box"):
            centre = [number(lattice.at(i, lattice.count(i) // 2)) for i in range(3)]
            moved_centre = change.point(centre, lattice, Lattice(second.document))
            out["rcs"] = _gap("rcs", _cross_section(first, FAR_DIRECTIONS, centre),
                              _cross_section(second, moved, moved_centre))


def assert_same(pair: Pair, *, record_ulps: float = RECORD_ULPS, summed: float = SUMMED_BAR,
                preflight: bool = True) -> Gaps:
    """Fail when a mapped result, or with ``preflight`` a finding code, differs. Return the differences.

    A probe record may differ by ``record_ulps`` float32 ULP of the peak for each time
    step, but never by more than ``RECORD_CAP`` of it. A quantity summed over the record,
    and every array of a custom ``run``, may differ by ``summed`` of its peak.
    """
    found = compare(pair)
    records = getattr(pair.first.result, "time_series", None)
    record = min(RECORD_CAP, record_ulps * ULP * max(0 if records is None else len(records), RECORD_STEPS))
    custom = _plain_arrays(pair.first.result) or {}
    bars = {name: record if name.startswith("record.") and name not in custom else summed for name in found}
    wrong = [f"{name} by {gap:.3g} of its peak (bar {bars[name]:.3g})"
             for name, gap in found.items() if not gap <= bars[name]]
    if preflight and found.codes:
        codes = {k: (pair.first.codes[k], pair.second.codes[k]) for k in pair.first.codes | pair.second.codes
                 if pair.first.codes[k] != pair.second.codes[k]}
        wrong.append(f"the preflight codes (first, changed) {codes}")
    assert not wrong, f"{pair.change.name} changes " + ", ".join(wrong)
    return found


def assert_moved(pair: Pair, *names: str, at_least: float) -> Gaps:
    """Fail when none of the named results, or of all results, moves."""
    found = compare(pair)
    read = {name: found[name] for name in names or found}
    assert max(read.values()) >= at_least, (
        f"{pair.change.name} moves no result by {at_least:.3g} of its peak: "
        + ", ".join(f"{name} {gap:.3g}" for name, gap in read.items()))
    return found

