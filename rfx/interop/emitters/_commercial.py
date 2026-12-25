"""Shared vocabulary of the CST and HFSS emitters: reading, plan records, header, run record.

``cst.py`` and ``hfss.py`` project the same ``rfx-design-ir/v2`` document.
``_commercial_plan.plan_document`` reads it once into the tool-neutral
``CommercialPlan`` defined here, in millimetres (every length is the
document's metres times 1e3); each tool module then applies its own limits and
syntax. Nothing is defaulted: a key the document lacks is a refusal, and a
construct a tool cannot carry exactly is a refusal that names the construct
and the reason.

``PEC_SIGMA_THRESHOLD``, ``Reader.mapping``, ``Reader.listing``, ``Reader.get``,
``ident`` and ``wrap`` copy the openEMS emitter's ``PEC_SIGMA_THRESHOLD``,
``_require_mapping``, ``_require_list``, ``_get``, ``_ident`` and ``_wrap``; the
refusal text names the target tool instead of openEMS.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import textwrap
from dataclasses import dataclass
from typing import Any, Sequence

from rfx.interop._errors import UnsupportedDesignFeature

SCHEMA = "rfx-design-ir/v2"
PEC_SIGMA_THRESHOLD = 1.0e6
MM_PER_M = 1.0e3
C0 = 299792458.0
TOL_MM = 1.0e-6
AXES = ("x", "y", "z")
FACES = ("xmin", "xmax", "ymin", "ymax", "zmin", "zmax")

_COAX_STAMP = (
    "rfx stamps its own coaxial line (pin, PTFE eps_r 2.1, 1 mm shell) into the "
    "material arrays at assembly (rfx.model.coax_stamp), on its own grid; the "
    "document records the port, not that line, and this emitter does not "
    "rebuild the stamp as geometry"
)
REFUSED_EXCITATIONS = {
    "soft_sources": (
        "a soft source (add_source) drives one field component with no port "
        "impedance; neither tool has a port-free source that gives the same "
        "excitation and S-free observables"
    ),
    "coaxial_ports": _COAX_STAMP,
    "coaxial_matched_loads": _COAX_STAMP,
    "coaxial_open_terminations": _COAX_STAMP,
    "coaxial_pec_end_caps": _COAX_STAMP,
    "floquet_ports": (
        "a Floquet port needs the tool's unit-cell boundary with the scan "
        "phase; the CST unit-cell and Floquet-port properties and the HFSS "
        "master/slave and Floquet-port arguments were not confirmed from "
        "vendor documentation"
    ),
    "lumped_rlc": (
        "rfx's lumped RLC is a sub-cell update on one Yee edge with its own "
        "topology; the CST LumpedElement and HFSS lumped-RLC properties, "
        "including the unit PyAEDT 1.4 takes a capacitance in, were not "
        "confirmed from vendor documentation, so no mapping is shown exact"
    ),
}
REFUSED_OBSERVABLES = {
    "probes": (
        "a point probe samples one E component on an rfx Yee edge in time; the "
        "tool's probe samples its own mesh with a normalization that was not "
        "confirmed from vendor documentation, so the two are not the same quantity"
    ),
    "dft_planes": (
        "a DFT plane records rfx's per-cell field on a plane; the tool's field "
        "monitor samples its own mesh, and its export normalization was not "
        "confirmed from vendor documentation"
    ),
    "flux_monitors": (
        "a flux monitor integrates rfx's discrete Poynting flux through a "
        "plane; the CST and HFSS power-flow quantities through a plane were "
        "not confirmed from vendor documentation"
    ),
}


def mm(value_m: float) -> float:
    return float(value_m) * MM_PER_M


def mm3(values_m: Sequence[float]) -> tuple[float, float, float]:
    return (mm(values_m[0]), mm(values_m[1]), mm(values_m[2]))


def triple(values: Sequence[float]) -> tuple[float, float, float]:
    """The first three values as a three-tuple, unchanged."""
    x, y, z = values[0], values[1], values[2]
    return (x, y, z)


def ident(prefix: str, name: str, used: set[str]) -> str:
    """A tool object name that is unique and safe in generated source."""
    base = "".join(ch if (ch.isalnum() or ch == "_") else "_" for ch in str(name))
    if not base:
        base = "unnamed"
    candidate = f"{prefix}_{base}"
    suffix = 1
    while candidate in used:
        suffix += 1
        candidate = f"{prefix}_{base}_{suffix}"
    used.add(candidate)
    return candidate


def face_name(axis: int, side: int) -> str:
    return f"{AXES[axis]}{'min' if side == 0 else 'max'}"


def wrap(text: str, prefix: str, width: int = 78) -> list[str]:
    return textwrap.wrap(
        " ".join(text.split()),
        width=width,
        initial_indent=prefix,
        subsequent_indent=prefix,
    ) or [prefix.rstrip()]


def document_sha256(document: dict) -> str:
    """sha256 of the document as compact, key-sorted JSON (NaN refused)."""
    text = json.dumps(document, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class Reader:
    """Read a design document and refuse in one tool's name."""

    def __init__(self, tool: str) -> None:
        self.tool = tool

    def refuse(self, construct: str, reason: str) -> UnsupportedDesignFeature:
        return UnsupportedDesignFeature(
            f"{self.tool} emitter cannot project {construct}: {reason}"
        )

    def mapping(self, value: Any, what: str) -> dict:
        if not isinstance(value, dict):
            raise self.refuse(
                what, f"expected a mapping in the design document, got {type(value).__name__}"
            )
        return value

    def listing(self, value: Any, what: str) -> list:
        if not isinstance(value, list):
            raise self.refuse(
                what, f"expected a list in the design document, got {type(value).__name__}"
            )
        return value

    def get(self, payload: dict, key: str, what: str) -> Any:
        if key not in payload:
            raise self.refuse(
                f"{what}.{key}",
                "the key is absent from the design document; the document was not "
                "produced by rfx.interop.design_to_dict at this schema version",
            )
        return payload[key]

    def finite(self, value: Any, what: str) -> float:
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise self.refuse(what, f"expected a finite number, got {value!r}")
        return float(value)

    def number(self, payload: dict, key: str, what: str) -> float:
        return self.finite(self.get(payload, key, what), f"{what}.{key}")

    def optional_number(self, payload: dict, key: str, what: str) -> float | None:
        value = self.get(payload, key, what)
        return None if value is None else self.finite(value, f"{what}.{key}")

    def integer(self, payload: dict, key: str, what: str) -> int:
        value = self.get(payload, key, what)
        if isinstance(value, bool) or not isinstance(value, int):
            raise self.refuse(f"{what}.{key}", f"expected an integer, got {value!r}")
        return value

    def text(self, payload: dict, key: str, what: str) -> str:
        value = self.get(payload, key, what)
        if not isinstance(value, str):
            raise self.refuse(f"{what}.{key}", f"expected text, got {value!r}")
        return value

    def flag(self, payload: dict, key: str, what: str) -> bool:
        value = self.get(payload, key, what)
        if not isinstance(value, bool):
            raise self.refuse(f"{what}.{key}", f"expected a bool, got {value!r}")
        return value

    def vector(self, payload: dict, key: str, what: str, n: int) -> tuple[float, ...]:
        value = self.listing(self.get(payload, key, what), f"{what}.{key}")
        if len(value) != n:
            raise self.refuse(f"{what}.{key}", f"expected {n} numbers, got {len(value)}")
        return tuple(self.finite(v, f"{what}.{key}") for v in value)

    def index_pair(self, payload: dict, key: str, what: str) -> tuple[int, int]:
        value = self.listing(self.get(payload, key, what), f"{what}.{key}")
        if len(value) != 2 or any(isinstance(v, bool) or not isinstance(v, int) for v in value):
            raise self.refuse(f"{what}.{key}", f"expected two integers, got {value!r}")
        return int(value[0]), int(value[1])

    def array(self, value: Any, what: str) -> tuple[float, ...]:
        payload = self.mapping(value, what)
        values = self.listing(self.get(payload, "values", what), f"{what}.values")
        return tuple(self.finite(v, f"{what}.values") for v in values)


@dataclass(frozen=True)
class MaterialPlan:
    name: str
    ident: str
    is_pec: bool
    eps_r: float
    mu_r: float
    sigma: float
    drude: tuple[float, float] | None = None


@dataclass(frozen=True)
class SolidPlan:
    """A solid in mm. ``shape`` is the rfx geometry object in metres it was read from, which rfx's
    own realization rules sample; ``wall`` marks rfx's conformal PEC walls."""

    ident: str
    source: str
    order: int
    kind: str
    material: str
    is_pec: bool
    lo: tuple[float, float, float]
    hi: tuple[float, float, float]
    center: tuple[float, float, float] | None = None
    radius: float | None = None
    height: float | None = None
    axis: int | None = None
    owners: tuple[str, ...] = ()
    wall: bool = False
    shape: Any = dataclasses.field(default=None, compare=False, repr=False)


@dataclass(frozen=True)
class SheetPlan:
    """A sheet in mm on its declared plane. ``shape`` is the rfx geometry object it was read from,
    where there is one; a via pad keeps its whole ``Via``, which rfx realizes on its cell centres.
    ``dc_film`` marks a lossy film, which rfx folds onto its node plane by cell coverage; a resistive
    sheet without it is a Leontovich sheet on the edges a PEC sheet would take."""

    ident: str
    source: str
    normal: int
    lo: tuple[float, float, float]
    hi: tuple[float, float, float]
    resistance_ohm: float | None = None
    rule: str = "PEC sheet"
    shape: Any = dataclasses.field(default=None, compare=False, repr=False)
    dc_film: bool = False

    def corners(self) -> list[list[float]]:
        """The four corners in order around the rectangle."""
        u, v = [a for a in range(3) if a != self.normal]
        out = []
        for cu, cv in ((self.lo[u], self.lo[v]), (self.hi[u], self.lo[v]),
                       (self.hi[u], self.hi[v]), (self.lo[u], self.hi[v])):
            point = [0.0, 0.0, 0.0]
            point[self.normal] = self.lo[self.normal]
            point[u] = cu
            point[v] = cv
            out.append(point)
        return out


@dataclass(frozen=True)
class PortPlan:
    number: int
    name: str
    family: str
    excite: bool
    impedance_ohm: float | None
    start: tuple[float, float, float] | None = None
    stop: tuple[float, float, float] | None = None
    width_axis: int | None = None
    width: float | None = None
    face: str | None = None
    rect_lo: tuple[float, float, float] | None = None
    rect_hi: tuple[float, float, float] | None = None
    deembed: float = 0.0
    line_start: tuple[float, float, float] | None = None
    line_stop: tuple[float, float, float] | None = None
    mode: str | None = None
    reference_mm: float | None = None

    def sheet(self) -> SheetPlan:
        """The port's rectangle: lumped, one cell wide between the endpoints; wave, the face rectangle."""
        if self.family == "lumped":
            start, stop, width_axis, width = self.start, self.stop, self.width_axis, self.width
            assert start is not None and stop is not None and width_axis is not None and width is not None
            axis = next(a for a in range(3) if start[a] != stop[a])
            lo = list(start)
            hi = list(start)
            lo[axis] = min(start[axis], stop[axis])
            hi[axis] = max(start[axis], stop[axis])
            lo[width_axis] -= width / 2.0
            hi[width_axis] += width / 2.0
            normal = next(a for a in range(3) if a not in (axis, width_axis))
            return SheetPlan(self.name, self.name, normal, triple(lo), triple(hi))
        face, rect_lo, rect_hi = self.face, self.rect_lo, self.rect_hi
        assert face is not None and rect_lo is not None and rect_hi is not None
        normal = AXES.index(face[0])
        return SheetPlan(self.name, self.name, normal, rect_lo, rect_hi)


@dataclass(frozen=True)
class FarFieldPlan:
    lo: tuple[float, float, float]
    hi: tuple[float, float, float]
    freqs_hz: tuple[float, ...]


@dataclass(frozen=True)
class CommercialPlan:
    """The tool-neutral projection; every length in mm."""

    tool: str
    schema: str
    rfx_version: str
    document_sha256: str
    domain: tuple[float, float, float]
    faces: dict[str, str]
    materials: dict[str, MaterialPlan]
    solids: tuple[SolidPlan, ...]
    sheets: tuple[SheetPlan, ...]
    ports: tuple[PortPlan, ...]
    farfield: FarFieldPlan | None
    band_hz: tuple[float, float] | None
    clearance: dict[str, float]
    solver: dict[str, Any]
    approximations: tuple[str, ...]
    not_carried: tuple[str, ...]
    non_portable: tuple[Any, ...]
    report_freqs_hz: tuple[float, ...] | None = None

    @property
    def family(self) -> str | None:
        return self.ports[0].family if self.ports else None

    def absorbing_faces(self) -> tuple[str, ...]:
        return tuple(f for f in FACES if self.faces[f] == "absorbing")


class Notes:
    """What the plan approximates and what rfx carries that the tool does not."""

    def __init__(self) -> None:
        self.approx: list[str] = []
        self.not_carried: list[str] = []


class Mesh:
    """rfx's interior node lines: node i at i*dx, or the profile's cumulative sum."""

    def __init__(self, rd: Reader, doc: dict, domain_m: Sequence[float]) -> None:
        mesh = rd.mapping(rd.get(doc, "mesh", "document"), "mesh")
        self.rd = rd
        self.domain_m = tuple(domain_m)
        self.dx = rd.optional_number(mesh, "dx", "mesh")
        self.profiles: list[tuple[float, ...] | None] = []
        for key in ("dx_profile", "dy_profile", "dz_profile"):
            payload = rd.get(mesh, key, "mesh")
            self.profiles.append(None if payload is None else rd.array(payload, f"mesh.{key}"))

    def _nodes(self, axis: int) -> list[float]:
        out = [0.0]
        profile = self.profiles[axis]
        assert profile is not None
        for cell in profile:
            out.append(out[-1] + cell)
        return out

    def _uniform(self, what: str) -> float:
        if self.dx is None or self.dx <= 0.0:
            raise self.rd.refuse(
                what, "mesh.dx is null, so the rfx node this position snaps to cannot be computed"
            )
        return self.dx

    def index(self, axis: int, value_m: float, what: str) -> int:
        if self.profiles[axis] is not None:
            nodes = self._nodes(axis)
            return min(range(len(nodes)), key=lambda i: abs(nodes[i] - value_m))
        from rfx._internal._grid_metric import nearest_uniform_index
        return int(nearest_uniform_index(value_m / self._uniform(what)))

    def sheet_plane(self, axis: int, value_m: float, what: str) -> int:
        """rfx's node plane for a sheet's mid-plane: on a profile axis its tie band sends a half-cell tie lower."""
        if self.profiles[axis] is None:
            return self.index(axis, value_m, what)
        import numpy as np
        from rfx._internal._grid_metric import nearest_node_index
        from rfx.geometry.rasterize_grid import _local_cell
        nodes = np.asarray(self._nodes(axis))
        local = _local_cell(nodes, np.asarray(self.profiles[axis]), value_m)
        return int(nearest_node_index(nodes, value_m, local))

    def node(self, axis: int, index: int, what: str) -> float:
        if self.profiles[axis] is not None:
            nodes = self._nodes(axis)
            if not 0 <= index < len(nodes):
                raise self.rd.refuse(what, f"node {index} on {AXES[axis]} is outside rfx's node lines")
            return nodes[index]
        value = index * self._uniform(what)
        if value < -TOL_MM / MM_PER_M or value > self.domain_m[axis] + TOL_MM / MM_PER_M:
            raise self.rd.refuse(what, f"node {index} on {AXES[axis]} lies outside the domain")
        return value

    def snap(self, axis: int, value_m: float, what: str) -> float:
        return self.node(axis, self.index(axis, value_m, what), what)

    def cell(self, axis: int, index: int) -> float | None:
        """The size in metres of cell *index* (node index to index+1) along *axis*, or None off the grid."""
        profile = self.profiles[axis]
        if profile is not None:
            return profile[index] if 0 <= index < len(profile) else None
        if self.dx is None or index < 0 or (index + 1) * self.dx > self.domain_m[axis] + TOL_MM / MM_PER_M:
            return None
        return self.dx


def inside(lo: Sequence[float], hi: Sequence[float], domain: Sequence[float]) -> bool:
    return all(lo[a] >= -TOL_MM and hi[a] <= domain[a] + TOL_MM for a in range(3))


def _overlap(a: SolidPlan, b: SolidPlan) -> bool:
    return all(min(a.hi[k], b.hi[k]) - max(a.lo[k], b.lo[k]) > TOL_MM for k in range(3))


def _in_round(b: SolidPlan, point: Sequence[float]) -> bool:
    """True where *point* lies in the cylinder or sphere *b*."""
    center, radius, axis, height = b.center, b.radius, b.axis, b.height
    assert center is not None and radius is not None
    if b.kind == "sphere":
        return sum((point[k] - center[k]) ** 2 for k in range(3)) <= (radius + TOL_MM) ** 2
    assert axis is not None and height is not None
    radial = sum((point[k] - center[k]) ** 2 for k in range(3) if k != axis)
    return abs(point[axis] - center[axis]) <= height / 2.0 + TOL_MM and radial <= (radius + TOL_MM) ** 2


def _contains(b: SolidPlan, a: SolidPlan) -> bool:
    """True where b holds all of a, each pair by an exact test.

    A box b holds a when it holds a's bounding box. In a round b: a box by
    its eight corners (b is convex); a sphere in a sphere by the centre
    distance; a cylinder in a sphere by its two rim circles, which hold its
    farthest points; a sphere, or a cylinder along b's axis, in a cylinder by
    its disc across the axis and its span along it; a cylinder across b's
    axis by its eight bounding-box corners, exact there because its shadow on
    b's disc plane is that rectangle and its span along b's axis that interval.
    """
    if b.kind == "box":
        return all(b.lo[k] <= a.lo[k] + TOL_MM and a.hi[k] <= b.hi[k] + TOL_MM for k in range(3))
    if a.kind == "box" or (a.kind == "cylinder" and b.kind == "cylinder" and a.axis != b.axis):
        return all(_in_round(b, (x, y, z)) for x in (a.lo[0], a.hi[0])
                   for y in (a.lo[1], a.hi[1]) for z in (a.lo[2], a.hi[2]))
    ca, ra, cb, rb = a.center, a.radius, b.center, b.radius
    assert ca is not None and ra is not None and cb is not None and rb is not None
    if b.kind == "sphere":
        if a.kind == "sphere":
            return math.dist(ca, cb) + ra <= rb + TOL_MM
        ax, ha = a.axis, a.height
        assert ax is not None and ha is not None
        across = math.sqrt(sum((ca[k] - cb[k]) ** 2 for k in range(3) if k != ax))
        return all((ca[ax] + side * ha / 2.0 - cb[ax]) ** 2 + (across + ra) ** 2 <= (rb + TOL_MM) ** 2
                   for side in (-1.0, 1.0))
    bx, hb = b.axis, b.height
    assert bx is not None and hb is not None
    across = math.sqrt(sum((ca[k] - cb[k]) ** 2 for k in range(3) if k != bx))
    along = ra if a.height is None else a.height / 2.0
    return across + ra <= rb + TOL_MM and abs(ca[bx] - cb[bx]) + along <= hb / 2.0 + TOL_MM


def _owns(b: SolidPlan, a: SolidPlan) -> bool:
    """True where b takes a's overlap in rfx's painting order."""
    if a is b:
        return False
    if a.is_pec:
        return b.is_pec and b.order > a.order
    return b.is_pec or b.order > a.order


def own_solids(solids: Sequence[SolidPlan], notes: Notes) -> tuple[SolidPlan, ...]:
    """Drop solids another solid owns whole; give every other solid the idents that own its overlap."""
    dropped: set[str] = set()
    for a in solids:
        for b in solids:
            if _owns(b, a) and _contains(b, a):
                dropped.add(a.ident)
                notes.approx.append(
                    f"{a.source}: lies wholly inside {b.source}, which owns it in "
                    "rfx's painting order, so it is not built"
                )
                break
    out = []
    for a in solids:
        if a.ident in dropped:
            continue
        owners = tuple(
            b.ident for b in solids
            if b.ident not in dropped and _owns(b, a) and _overlap(a, b)
        )
        out.append(dataclasses.replace(a, owners=owners))
    return tuple(out)


def linear_samples(freqs: Sequence[float], lo: float, hi: float, limit: int = 20001) -> int | None:
    """Smallest N with every freq on linspace(lo, hi, N), to 1e-6 of a step."""
    if hi <= lo:
        return None
    for count in range(2, limit + 1):
        step = (hi - lo) / (count - 1)
        if all(abs((f - lo) / step - round((f - lo) / step)) <= 1.0e-6 for f in freqs):
            return count
    return None


def clearance_lines(plan: CommercialPlan, low_hz: float) -> list[str]:
    """Distance from the structure's bounding box to each absorbing face, in mm and wavelengths."""
    out = []
    wavelength = C0 / low_hz * MM_PER_M
    for face in plan.absorbing_faces():
        if face in plan.clearance:
            gap = plan.clearance[face]
            out.append(f"{face}: {gap!r} mm = {gap / wavelength:.3f} wavelengths at {low_hz!r} Hz")
        else:
            out.append(f"{face}: no structure; the whole domain is clear")
    return out


def header(plan: CommercialPlan, *, emitter: str, target: str, scope: Sequence[tuple[str, str]],
           settings: Sequence[str], approximations: Sequence[str]) -> str:
    def clean(line: str) -> str:
        return line.replace("\\", "/").replace('"""', "'''")

    lines = [
        '"""GENERATED BY rfx — DO NOT EDIT BY HAND.',
        "",
        f"emitter          : {emitter}",
        f"source rfx       : {plan.rfx_version}",
        f"design IR schema : {plan.schema}",
        f"document sha256  : {plan.document_sha256}",
        f"target           : {target}",
        "units            : mm (every length is the document's metres times 1e3)",
        "",
        "SAME MODEL, DIFFERENT NUMBERS",
    ]
    lines.extend(wrap(
        "The model is rfx's: the same shapes, materials, ports, boundaries and "
        "band. The numbers are the tool's own: rfx's grid is not carried, and the "
        "items below differ by construction.", "  "))
    lines.extend(wrap(
        "Built as declared: solids, thin conductors, PEC sheets and the domain "
        "extent. rfx realizes these on its grid (dielectric boxes by cell centre, "
        "PEC faces on node planes up to half a cell from the declaration, sheets "
        "on their nearest node plane with in-plane edges up to a cell from the "
        "declaration), a difference that shrinks as rfx's mesh converges. Taken "
        "from rfx's realized nodes: lumped-port endpoints, the microstrip feed "
        "plane, waveguide source and reference planes, and pinned sheets. A "
        "lumped-port end moves to the declared face of the one conductor that "
        "rfx joins to its node (a PEC cell centre beyond the node, or a PEC or "
        "resistive sheet rfx puts on it); run(conformal_pec=True) and "
        "run(subpixel_smoothing='kottke_pec') are run arguments the document "
        "does not record, and under them rfx weights PEC, or releases the edges "
        "its Kottke tensor leaves open, so this end rule is not rfx's. Formed as "
        "rfx forms them: the conformal PEC walls at the waveguide ports' ranges.", "  "))
    for label, text in scope:
        lines.append(f"  {label}:")
        lines.extend(wrap(text, "      "))
    lines.extend(["", "SETTINGS"])
    for text in settings:
        lines.extend(wrap(text, "  "))
    for title, items in (("NOT CARRIED (listed, not refused: the tool meshes and steps on its own)",
                          plan.not_carried), ("APPROXIMATIONS APPLIED", approximations)):
        lines.extend(["", title])
        for index, note in enumerate(items, start=1):
            body = wrap(note, "       ")
            lines.append(f"  [{index:2d}] {body[0].lstrip()}")
            lines.extend(body[1:])
    lines.append('"""')
    return "\n".join(clean(line) for line in lines)


def port_records(plan: CommercialPlan) -> list[dict[str, Any]]:
    out = []
    for port in plan.ports:
        if port.family == "waveguide":
            normalization = f"{port.mode} modal power waves, no renormalization (generalized S)"
        else:
            normalization = f"renormalized to {port.impedance_ohm!r} ohm"
        out.append({
            "number": port.number, "name": port.name, "family": port.family,
            "rfx_excite": port.excite, "mode": port.mode, "normalization": normalization,
            "face": port.face, "deembed_mm": port.deembed, "reference_plane_mm": port.reference_mm,
            "start_mm": port.start, "stop_mm": port.stop,
        })
    return out


def run_record(plan: CommercialPlan, emitter: str, approximations: Sequence[str]) -> dict[str, Any]:
    return {
        "emitter": emitter,
        "document_sha256": plan.document_sha256,
        "document_hash_rule": "sha256 of json.dumps(document, sort_keys=True, separators=(',', ':'))",
        "rfx_version": plan.rfx_version,
        "schema": plan.schema,
        "length_unit": "mm",
        "ports": port_records(plan),
        "approximations": list(approximations),
        "not_carried": list(plan.not_carried),
        "non_portable": list(plan.non_portable),
    }
