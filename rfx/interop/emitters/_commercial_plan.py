"""Read an ``rfx-design-ir/v2`` document into the tool-neutral ``CommercialPlan``.

``plan_document(document, tool)`` applies the refusals the CST and HFSS
emitters share and records, item by item, what it approximates and what rfx
carries that the tool does not (its grid, absorber depth, solver controls).
An entry of the document that nothing here reads is refused by its path
(``rfx.interop._read_ledger``).

Shape ownership follows rfx's painting order (``rfx.model.materials``):
non-PEC shapes paint in declaration order, a later one overwriting an earlier
one where they overlap; PEC shapes (resolved conductivity at or above
``PEC_SIGMA_THRESHOLD``) form one union that no dielectric overwrites. The plan
records, for every solid, the solids that own its overlap
(``_commercial.own_solids``), and each tool removes that overlap by boolean
subtraction. On a conformal boundary axis rfx moves its PEC walls to the
waveguide ports' range on that axis; ``_conformal_walls`` builds them as PEC
bricks. The ports are read in ``_commercial_ports``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from rfx.interop._read_ledger import ReadLedger
from rfx.interop.emitters._commercial import (
    AXES,
    PEC_SIGMA_THRESHOLD,
    REFUSED_OBSERVABLES,
    SCHEMA,
    TOL_MM,
    CommercialPlan,
    FarFieldPlan,
    MaterialPlan,
    Mesh,
    Notes,
    Reader,
    SheetPlan,
    SolidPlan,
    document_sha256,
    face_name,
    ident,
    inside,
    mm,
    mm3,
    own_solids,
    triple,
)
from rfx.interop.emitters._commercial_ports import plan_ports

_ABSORBING = ("cpml", "upml")
_RESTATED = {
    "boundary.legacy.boundary": "boundary.spec names the kind of every face",
    "non_portable": "remarks derived from the other sections, and the plan repeats them",
}


@dataclass(frozen=True)
class _Entry:
    index: int
    kind: str
    params: dict
    material: str


def _note_mesh(mesh: Mesh, notes: Notes) -> None:
    notes.not_carried.append(
        f"mesh.dx = {mesh.dx!r} m: rfx's cell size; the tool meshes the same "
        "geometry on its own (same model, different numbers)"
    )
    for axis, profile in enumerate(mesh.profiles):
        if profile is not None:
            notes.not_carried.append(
                f"mesh.d{AXES[axis]}_profile ({len(profile)} cells, graded): rfx's "
                "graded mesh is not carried; positions are read on its node lines "
                "where rfx snaps them"
            )


def _note_solver(rd: Reader, doc: dict, notes: Notes) -> dict[str, Any]:
    solver = rd.mapping(rd.get(doc, "solver", "document"), "solver")
    for key in sorted(solver):
        notes.not_carried.append(
            f"solver.{key} = {solver[key]!r}: an rfx time-stepping or "
            "rasterization control; the tool's own solver decides it"
        )
    return dict(solver)


def _plan_faces(rd: Reader, doc: dict, notes: Notes) -> dict[str, str]:
    from rfx.boundaries.depths import resolve_face_depths

    boundary = rd.mapping(rd.get(doc, "boundary", "document"), "boundary")
    spec = rd.mapping(rd.get(boundary, "spec", "boundary"), "boundary.spec")
    legacy = rd.mapping(rd.get(boundary, "legacy", "boundary"), "boundary.legacy")
    cpml_layers = rd.integer(legacy, "cpml_layers", "boundary.legacy")
    kappa = rd.number(legacy, "cpml_kappa_max", "boundary.legacy")
    periodic_axes = rd.text(legacy, "periodic_axes", "boundary.legacy")
    pec_faces = rd.listing(rd.get(legacy, "pec_faces", "boundary.legacy"), "boundary.legacy.pec_faces")
    payloads = [rd.mapping(rd.get(spec, name, "boundary.spec"), f"boundary.spec.{name}") for name in AXES]
    tokens = {f"{name}_{key}": p.get(key) for name, p in zip(AXES, payloads) for key in ("lo", "hi")}
    if periodic_axes or "periodic" in tokens.values():
        raise rd.refuse(
            f"periodic boundary (axes {periodic_axes!r}, spec {tokens})",
            "the tool property that pairs two faces with zero phase was not "
            "confirmed from vendor documentation, so periodicity is not shown exact",
        )
    stray = sorted(f for f in pec_faces if tokens.get(f) != "pec")
    if stray:
        raise rd.refuse(
            f"boundary.legacy.pec_faces {stray}",
            "the legacy PEC faces name faces the spec does not declare PEC, so "
            "which wall the design means is ambiguous",
        )
    try:
        depths = {r.name: r.realized for r in resolve_face_depths(spec, budget=cpml_layers)}
    except (KeyError, TypeError, ValueError) as exc:
        raise rd.refuse("boundary.spec", f"rfx rejects the face depths: {exc}") from exc
    faces: dict[str, str] = {}
    for axis, (name, payload) in enumerate(zip(AXES, payloads)):
        for side, key in enumerate(("lo", "hi")):
            token = rd.get(payload, key, f"boundary.spec.{name}")
            face = face_name(axis, side)
            if token == "pec":
                faces[face] = "pec"
            elif token == "pmc":
                faces[face] = "pmc"
            elif token in _ABSORBING:
                layers = depths.get(f"{name}_{key}", 0)
                if layers <= 0:
                    raise rd.refuse(
                        f"absorbing face {face} with {layers} layers",
                        "an absorber of zero thickness leaves the face neither "
                        "open nor closed, so no tool boundary is the same",
                    )
                faces[face] = "absorbing"
                notes.not_carried.append(
                    f"{token} on {face}: {layers} rfx layers outside the domain "
                    f"(cpml_kappa_max = {kappa!r}); the tool's own absorber "
                    "starts at the same face"
                )
            else:
                raise rd.refuse(f"boundary token {token!r} on face {face}", "unknown token")
    return faces


def _drude(rd: Reader, name: str, poles: Any) -> tuple[float, float]:
    what = f"materials.{name}.lorentz_poles"
    poles = rd.listing(poles, what)
    if len(poles) != 1:
        raise rd.refuse(
            f"material {name!r} with {len(poles)} Lorentz/Drude poles",
            "only a single Drude term has a tool model of the same form; a sum "
            "of poles would need the tool's general-order fit, which changes the form",
        )
    pole = rd.mapping(poles[0], f"{what}[0]")
    if isinstance(rd.get(pole, "kappa", f"{what}[0]"), dict):
        raise rd.refuse(
            f"material {name!r} with a RelativeStrength pole",
            "a density-scaled strength is an rfx parameterization with no tool counterpart",
        )
    omega_0 = rd.number(pole, "omega_0", f"{what}[0]")
    delta = rd.number(pole, "delta", f"{what}[0]")
    kappa = rd.number(pole, "kappa", f"{what}[0]")
    if omega_0 != 0.0:
        raise rd.refuse(
            f"material {name!r} with a Lorentz resonance (omega_0 = {omega_0!r} rad/s)",
            "CST's Lorentz coefficients were not confirmed from vendor documentation and "
            "PyAEDT exposes no Lorentz material model, so the form is not shown "
            "the same; only omega_0 = 0 (Drude) is mapped, and only where the tool has it",
        )
    if kappa <= 0.0 or delta < 0.0:
        raise rd.refuse(
            f"material {name!r} Drude pole with kappa={kappa!r}, delta={delta!r}",
            "a plasma term needs kappa > 0 and delta >= 0",
        )
    return (math.sqrt(kappa), 2.0 * delta)


def _plan_materials(rd: Reader, doc: dict, used: set[str], notes: Notes) -> dict[str, MaterialPlan]:
    registered = rd.mapping(rd.get(doc, "materials", "document"), "materials")
    library = rd.mapping(rd.get(doc, "material_library", "document"), "material_library")
    overlap = sorted(set(registered) & set(library))
    if overlap:
        raise rd.refuse(
            f"materials {overlap}",
            "the same name appears in both 'materials' and 'material_library', "
            "so which value applies is ambiguous",
        )
    unused = sorted(set(registered) - used)
    if unused:
        notes.not_carried.append(
            f"materials {unused}: registered but painted by no geometry entry; "
            "neither model contains them"
        )
    taken: set[str] = set()
    plans: dict[str, MaterialPlan] = {}
    for name in sorted(used):
        if name not in registered and name not in library:
            raise rd.refuse(
                f"material {name!r}",
                "a geometry entry names it, but the document records it in "
                "neither 'materials' nor 'material_library'",
            )
        what = f"materials.{name}"
        payload = rd.mapping(registered.get(name, library.get(name)), what)
        sigma = rd.number(payload, "sigma", what)
        eps_r = rd.number(payload, "eps_r", what)
        mu_r = rd.number(payload, "mu_r", what)
        chi3 = rd.number(payload, "chi3", what)
        debye = rd.get(payload, "debye_poles", what)
        lorentz = rd.get(payload, "lorentz_poles", what)
        if chi3 != 0.0:
            raise rd.refuse(f"material {name!r} with chi3={chi3!r}",
                            "this emitter cannot represent the Kerr response")
        if debye:
            raise rd.refuse(f"material {name!r} with Debye poles",
                            "this emitter cannot represent Debye relaxation")
        is_pec = sigma >= PEC_SIGMA_THRESHOLD
        if is_pec and lorentz:
            raise rd.refuse(f"material {name!r} with Lorentz or Drude poles",
                            "a perfect conductor cannot carry the dispersive response")
        drude = _drude(rd, name, lorentz) if lorentz else None
        plans[name] = MaterialPlan(
            name=name, ident=ident("rfx", name, taken), is_pec=is_pec,
            eps_r=eps_r, mu_r=mu_r, sigma=sigma, drude=drude,
        )
    return plans


def _read_geometry(rd: Reader, doc: dict) -> list[_Entry]:
    out = []
    for index, raw in enumerate(rd.listing(rd.get(doc, "geometry", "document"), "geometry")):
        what = f"geometry[{index}]"
        entry = rd.mapping(raw, what)
        shape = rd.mapping(rd.get(entry, "shape", what), f"{what}.shape")
        kind = rd.text(shape, "kind", f"{what}.shape")
        params = rd.mapping(rd.get(shape, "params", f"{what}.shape"), f"{what}.shape.params")
        out.append(_Entry(index, kind, params, rd.text(entry, "material_name", what)))
    return out


def _box(rd: Reader, what: str, order: int, mat: MaterialPlan, lo, hi, domain,
         names: set[str], solids: list, sheets: list, notes: Notes, shape: Any = None) -> None:
    if any(hi[a] < lo[a] for a in range(3)):
        raise rd.refuse(f"{what} box", "corner_hi lies below corner_lo")
    zero = [a for a in range(3) if hi[a] - lo[a] <= TOL_MM]
    clo = tuple(max(lo[a], 0.0) for a in range(3))
    chi = tuple(min(hi[a], domain[a]) for a in range(3))
    if any(chi[a] < clo[a] - TOL_MM or (a not in zero and chi[a] - clo[a] <= TOL_MM) for a in range(3)):
        notes.approx.append(
            f"{what}: lies outside the domain (in or beyond rfx's absorber pad); "
            "the tool's space ends at the domain face, so it is not built"
        )
        return
    if (clo, chi) != (tuple(lo), tuple(hi)):
        notes.approx.append(
            f"{what}: clipped to the domain, {list(lo)}..{list(hi)} mm becomes "
            f"{list(clo)}..{list(chi)} mm; the rest lies in rfx's absorber pad"
        )
    if not zero:
        solids.append(SolidPlan(
            ident=ident("rfx", f"g{order}", names), source=what, order=order, kind="box",
            material=mat.name, is_pec=mat.is_pec, lo=clo, hi=chi, shape=shape,
        ))
        return
    if len(zero) > 1:
        raise rd.refuse(
            f"{what} box with zero extent on {len(zero)} axes",
            "a line or point of metal is rfx's sub-cell wire class; neither tool builds a zero-radius wire",
        )
    if not mat.is_pec:
        raise rd.refuse(
            f"{what} zero-thickness box of non-PEC material {mat.name!r}",
            "rfx paints no cell of a zero-thickness dielectric and refuses it at assembly",
        )
    sheets.append(SheetPlan(ident("rfx", f"g{order}_sheet", names), what, zero[0], clo, chi, shape=shape))


def _round_solid(rd: Reader, what: str, e: _Entry, mat: MaterialPlan, domain,
                 names: set[str], solids: list) -> None:
    from rfx.geometry.csg import Cylinder, Sphere

    where = f"{what}.shape.params"
    center_m = triple(rd.vector(e.params, "center", where, 3))
    radius_m = rd.number(e.params, "radius", where)
    center = mm3(center_m)
    radius = mm(radius_m)
    height = None
    axis = None
    half = [radius, radius, radius]
    shape: Any = Sphere(center=center_m, radius=radius_m)
    if e.kind == "cylinder":
        height_m = rd.number(e.params, "height", where)
        height = mm(height_m)
        axis_name = rd.text(e.params, "axis", where)
        if axis_name not in AXES:
            raise rd.refuse(f"{what} cylinder axis {axis_name!r}", "expected 'x', 'y' or 'z'")
        axis = AXES.index(axis_name)
        half[axis] = height / 2.0
        shape = Cylinder(center=center_m, radius=radius_m, height=height_m, axis=axis_name)
    if radius <= 0.0 or (height is not None and height <= 0.0):
        raise rd.refuse(f"{what} {e.kind}", "a zero radius or height builds no solid")
    lo = triple([center[a] - half[a] for a in range(3)])
    hi = triple([center[a] + half[a] for a in range(3)])
    if not inside(lo, hi, domain):
        raise rd.refuse(
            f"{what} {e.kind} crossing the domain face",
            "rfx keeps only the part inside its grid; building that part needs a "
            "boolean intersection with the domain, which this emitter does not emit",
        )
    solids.append(SolidPlan(
        ident=ident("rfx", f"g{e.index}", names), source=what, order=e.index, kind=e.kind,
        material=mat.name, is_pec=mat.is_pec, lo=lo, hi=hi, center=center,
        radius=radius, height=height, axis=axis, shape=shape,
    ))


def _via(rd: Reader, what: str, e: _Entry, mat: MaterialPlan, domain, names: set[str],
         solids: list, sheets: list, notes: Notes) -> None:
    from rfx.geometry.via import Via

    where = f"{what}.shape.params"
    center_m = rd.vector(e.params, "center", where, 2)
    drill_m = rd.number(e.params, "drill_radius", where)
    pad_m = rd.number(e.params, "pad_radius", where)
    cx, cy = (mm(v) for v in center_m)
    drill = mm(drill_m)
    pad = mm(pad_m)
    layers_m = [rd.vector({"layer": layer}, "layer", f"{where}.layers", 2)
                for layer in rd.listing(rd.get(e.params, "layers", where), f"{where}.layers")]
    layers = [tuple(mm(z) for z in pair) for pair in layers_m]
    own = rd.text(e.params, "material", where)
    if own != e.material:
        raise rd.refuse(
            f"{what} via material {own!r} painted as {e.material!r}",
            "rfx paints the via with the geometry entry's material while the via "
            "records another, so which one the design means is ambiguous",
        )
    if not mat.is_pec or not layers:
        raise rd.refuse(
            f"{what} via of material {e.material!r}",
            "the via's pads are zero-thickness boxes, which rfx realizes only as PEC sheets",
        )
    try:
        via = Via(center=(center_m[0], center_m[1]), drill_radius=drill_m, pad_radius=pad_m,
                  layers=[(z0, z1) for z0, z1 in layers_m], material=own)
    except ValueError as exc:
        raise rd.refuse(f"{what} via", f"rfx rejects it: {exc}") from exc
    z_min = min(z for z, _ in layers)
    z_max = max(z for _, z in layers)
    _box(rd, what, e.index, mat, (cx - drill, cy - drill, z_min), (cx + drill, cy + drill, z_max),
         domain, names, solids, sheets, notes, via)
    for z in sorted({z for pair in layers for z in pair}):
        _box(rd, f"{what} pad at z={z!r} mm", e.index, mat, (cx - pad, cy - pad, z),
             (cx + pad, cy + pad, z), domain, names, solids, sheets, notes, via)
    notes.approx.append(
        f"{what}: built from rfx's own decomposition (Via.to_shapes): a square "
        "barrel of side 2*drill_radius and a square PEC pad of side 2*pad_radius "
        "at each layer boundary; rfx rasterizes their union on its cell centres"
    )


def _plan_geometry(rd: Reader, entries: list[_Entry], materials: dict[str, MaterialPlan],
                   domain, names: set[str], notes: Notes):
    from rfx.geometry.csg import Box

    solids: list[SolidPlan] = []
    sheets: list[SheetPlan] = []
    for e in entries:
        what = f"geometry[{e.index}]"
        mat = materials[e.material]
        if e.kind == "box":
            lo = triple(rd.vector(e.params, "corner_lo", f"{what}.shape.params", 3))
            hi = triple(rd.vector(e.params, "corner_hi", f"{what}.shape.params", 3))
            _box(rd, what, e.index, mat, mm3(lo), mm3(hi), domain, names, solids, sheets, notes, Box(lo, hi))
        elif e.kind in ("cylinder", "sphere"):
            _round_solid(rd, what, e, mat, domain, names, solids)
        elif e.kind == "via":
            _via(rd, what, e, mat, domain, names, solids, sheets, notes)
        elif e.kind == "curved_patch":
            raise rd.refuse(f"{what} curved_patch", "a freeform surface needs a CAD file: no STEP writer yet")
        elif e.kind == "oriented_box":
            raise rd.refuse(
                f"{what} oriented_box",
                "an arbitrary rotation needs the tool's rotation convention "
                "(axis order, centre, sign); it was not confirmed from vendor documentation, "
                "and the CAD route has no STEP writer yet",
            )
        elif e.kind == "polyline_wire":
            raise rd.refuse(
                f"{what} polyline_wire",
                "rfx realizes it as a sub-cell thin wire; a swept round wire with "
                "joints needs the CAD route, and there is no STEP writer yet",
            )
        else:
            raise rd.refuse(f"{what} shape kind {e.kind!r}", "unknown shape kind")
    return solids, sheets


def _thin_sheet(rd: Reader, what: str, entry: dict, domain, names: set[str], k: int,
                notes: Notes) -> SheetPlan:
    from rfx.core.yee import MU_0

    shape = rd.mapping(rd.get(entry, "shape", what), f"{what}.shape")
    kind = rd.text(shape, "kind", f"{what}.shape")
    params = rd.mapping(rd.get(shape, "params", f"{what}.shape"), f"{what}.shape.params")
    if kind != "box":
        raise rd.refuse(
            f"{what} on a {kind} shape",
            "only a box footprint is built as a sheet; rfx folds other shapes cell by cell on its grid",
        )
    lo = mm3(rd.vector(params, "corner_lo", f"{what}.shape.params", 3))
    hi = mm3(rd.vector(params, "corner_hi", f"{what}.shape.params", 3))
    sigma = rd.number(entry, "sigma_bulk", what)
    thickness = rd.number(entry, "thickness", what)
    eps_r = rd.number(entry, "eps_r", what)
    f0 = rd.optional_number(entry, "surface_impedance_f0", what)
    extents = [hi[a] - lo[a] for a in range(3)]
    normal = min(range(3), key=lambda a: extents[a])
    others = [a for a in range(3) if a != normal]
    if extents[normal] < 0.0 or any(extents[a] <= TOL_MM for a in others):
        raise rd.refuse(f"{what} footprint", "the box is not a sheet with area")
    plane = 0.5 * (lo[normal] + hi[normal])
    if not -TOL_MM <= plane <= domain[normal] + TOL_MM:
        raise rd.refuse(f"{what} plane at {plane!r} mm", "the sheet lies outside the domain")
    if extents[normal] > TOL_MM:
        notes.approx.append(
            f"{what}: the box is {extents[normal]!r} mm thick along {AXES[normal]}; "
            "rfx realizes it on one node plane of its grid, the tool as a "
            f"zero-thickness sheet at the mid-plane {plane!r} mm"
        )
    slo = [max(lo[a], 0.0) for a in range(3)]
    shi = [min(hi[a], domain[a]) for a in range(3)]
    slo[normal] = shi[normal] = plane
    if any(shi[a] - slo[a] <= TOL_MM for a in others):
        raise rd.refuse(f"{what} footprint", "the sheet lies outside the domain")
    if any(slo[a] != lo[a] or shi[a] != hi[a] for a in others):
        notes.approx.append(
            f"{what}: footprint clipped to the domain, {list(lo)}..{list(hi)} mm "
            f"becomes {slo}..{shi} mm; the rest lies in rfx's absorber pad"
        )
    name = ident("rfx", f"tc{k}", names)
    if f0 is None and sigma >= PEC_SIGMA_THRESHOLD:
        return SheetPlan(name, what, normal, triple(slo), triple(shi))
    if eps_r != 1.0:
        raise rd.refuse(
            f"{what} with eps_r={eps_r!r}",
            "rfx's lossy film carries a dielectric in its cell; a zero-thickness resistive sheet has none",
        )
    if sigma <= 0.0 or (f0 is None and thickness <= 0.0) or (f0 is not None and f0 <= 0.0):
        raise rd.refuse(what, f"sigma_bulk={sigma!r}, thickness={thickness!r}, f0={f0!r} define no sheet resistance")
    if f0 is None:
        rs = 1.0 / (sigma * thickness)
        rule = (f"Rs = 1/(sigma_bulk*thickness) = 1/({sigma!r}*{thickness!r}) = {rs!r} ohm/sq, "
                "frequency-flat, as rfx's penetrable one-cell film")
    else:
        rs = math.sqrt(math.pi * f0 * MU_0 / sigma)
        rule = (f"Rs0 = sqrt(pi*f0*mu0/sigma_bulk) at f0 = {f0!r} Hz = {rs!r} ohm/sq, "
                "held frequency-flat as rfx holds it; a thick conductor's Rs grows as sqrt(f), "
                "and neither model carries that")
    notes.approx.append(
        f"{what}: {rule}. rfx folds sigma_bulk*thickness/dx into the one cell "
        "the film occupies; the tool's sheet has zero thickness. They agree "
        "while that cell is electrically thin."
    )
    return SheetPlan(name, what, normal, triple(slo), triple(shi), rs, rule, dc_film=f0 is None)


def _plan_thin_conductors(rd: Reader, doc: dict, domain, names: set[str], notes: Notes) -> list[SheetPlan]:
    items = rd.listing(rd.get(doc, "thin_conductors", "document"), "thin_conductors")
    return [_thin_sheet(rd, f"thin_conductors[{k}]", rd.mapping(raw, f"thin_conductors[{k}]"),
                        domain, names, k, notes) for k, raw in enumerate(items)]


def _plan_pinned_sheets(rd: Reader, doc: dict, mesh: Mesh, names: set[str]) -> list[SheetPlan]:
    out = []
    items = rd.listing(rd.get(doc, "pinned_sheets", "document"), "pinned_sheets")
    for k, raw in enumerate(items):
        what = f"pinned_sheets[{k}]"
        entry = rd.mapping(raw, what)
        normal = rd.integer(entry, "normal_axis", what)
        plane_index = rd.integer(entry, "plane_index", what)
        i_range = rd.index_pair(entry, "i_range", what)
        j_range = rd.index_pair(entry, "j_range", what)
        sigma = rd.number(entry, "sigma_bulk", what)
        rd.number(entry, "thickness", what)
        rd.number(entry, "eps_r", what)
        f0 = rd.optional_number(entry, "surface_impedance_f0", what)
        label = rd.get(entry, "name", what)
        if normal not in (0, 1, 2):
            raise rd.refuse(f"{what}.normal_axis = {normal!r}", "expected 0, 1 or 2")
        if sigma < PEC_SIGMA_THRESHOLD or f0 is not None:
            raise rd.refuse(
                f"{what} lossy pinned sheet",
                "rfx realizes only the PEC pinned sheet (sigma_bulk >= 1e6, no "
                "surface_impedance_f0); a lossy one is not a design rfx runs",
            )
        lo = [0.0, 0.0, 0.0]
        hi = [0.0, 0.0, 0.0]
        lo[normal] = hi[normal] = mm(mesh.node(normal, plane_index, what))
        for axis, (i0, i1) in zip([a for a in range(3) if a != normal], (i_range, j_range)):
            if i1 <= i0:
                raise rd.refuse(f"{what} node range {(i0, i1)}", "the inclusive range has no area")
            lo[axis] = mm(mesh.node(axis, i0, what))
            hi[axis] = mm(mesh.node(axis, i1, what))
        name = label if isinstance(label, str) and label else f"pinned{k}"
        out.append(SheetPlan(
            ident("rfx", name, names), what, normal, triple(lo), triple(hi),
            rule="PEC sheet on rfx's interior node lines (node i at i*dx, or the profile's cumulative sum)",
        ))
    return out


def _conformal_walls(rd: Reader, doc: dict, mesh: Mesh, domain, order: int, names: set[str],
                     notes: Notes) -> tuple[list[SolidPlan], dict[int, tuple[float, float]]]:
    """rfx's conformal PEC walls as bricks, formed as ``rfx.model.materials.assemble_cells`` forms them.

    On a conformal axis rfx starts from the domain faces, narrows the walls to
    every waveguide port's range on that axis (ports along the axis excepted),
    and fills the space outside with PEC half-spaces 100 domains wide; each
    brick keeps rfx's half-space as its ``shape``.
    """
    from rfx.geometry.csg import Box

    big = max(mesh.domain_m) * 100.0
    boundary = rd.mapping(rd.get(doc, "boundary", "document"), "boundary")
    spec = rd.mapping(rd.get(boundary, "spec", "boundary"), "boundary.spec")
    ex = rd.mapping(rd.get(doc, "excitations", "document"), "excitations")
    guides = rd.listing(rd.get(ex, "waveguide_ports", "excitations"), "excitations.waveguide_ports")
    walls: dict[int, tuple[float, float]] = {}
    solids: list[SolidPlan] = []
    for axis, name in enumerate(AXES):
        if not rd.mapping(rd.get(spec, name, "boundary.spec"), f"boundary.spec.{name}").get("conformal", False):
            continue
        if any(p is not None for p in mesh.profiles) or rd.get(doc, "refinement", "document") is not None:
            raise rd.refuse(
                f"boundary.spec.{name}.conformal on a graded or refined mesh",
                "rfx forms its conformal walls only on a uniform grid "
                "(rfx.model.materials.assemble_cells), and its conformal treatment "
                "does not reach the non-uniform or subgrid paths, so the walls rfx "
                "builds here are not determined",
            )
        lo, hi = 0.0, domain[axis]
        lo_m, hi_m = 0.0, float(mesh.domain_m[axis])
        for k, raw in enumerate(guides):
            what = f"excitations.waveguide_ports[{k}]"
            entry = rd.mapping(raw, what)
            if rd.text(entry, "direction", what)[1:] == name or rd.get(entry, f"{name}_range", what) is None:
                continue
            r0, r1 = rd.vector(entry, f"{name}_range", what, 2)
            lo, hi = max(lo, mm(r0)), min(hi, mm(r1))
            lo_m, hi_m = max(lo_m, r0), min(hi_m, r1)
        if hi - lo <= TOL_MM:
            raise rd.refuse(
                f"boundary.spec.{name}.conformal",
                f"the waveguide ports' {name}_range leave no guide between rfx's "
                f"conformal walls ({lo!r} to {hi!r} mm)",
            )
        walls[axis] = (lo, hi)
        for side, (w0, w1) in (("lo", (0.0, lo)), ("hi", (hi, domain[axis]))):
            if w1 - w0 <= TOL_MM:
                continue
            blo, bhi = [0.0, 0.0, 0.0], list(domain)
            blo[axis], bhi[axis] = w0, w1
            space_lo, space_hi = [-big] * 3, [big] * 3
            if side == "lo":
                space_hi[axis] = lo_m
            else:
                space_lo[axis] = hi_m
            solids.append(SolidPlan(
                ident=ident("rfx", f"conformal_{name}_{side}", names),
                source=f"boundary.spec.{name}.conformal ({side} wall)", order=order + len(solids),
                kind="box", material="pec", is_pec=True, lo=triple(blo), hi=triple(bhi),
                wall=True, shape=Box(triple(space_lo), triple(space_hi)),
            ))
        where = ("on the domain faces, as the tool's are" if lo <= TOL_MM and hi >= domain[axis] - TOL_MM
                 else f"at {name} = {lo!r} and {hi!r} mm across the whole domain, the "
                 f"waveguide ports' {name}_range; the tool builds PEC bricks outside them")
        notes.approx.append(
            f"boundary.spec.{name}.conformal = True: rfx keeps its electric walls "
            f"{where} (rfx.model.materials.assemble_cells). rfx realizes them and "
            "every PEC shape with Dey-Mittra conformal weights; the tool meshes the "
            "declared faces on its own"
        )
    return solids, walls


def _plan_observables(rd: Reader, doc: dict, faces, notes: Notes) -> FarFieldPlan | None:
    obs = rd.mapping(rd.get(doc, "observables", "document"), "observables")
    for key, reason in REFUSED_OBSERVABLES.items():
        if rd.listing(rd.get(obs, key, "observables"), f"observables.{key}"):
            raise rd.refuse(f"observables.{key}", reason)
    if obs.get("current_moments") is not None:
        raise rd.refuse("observables.current_moments", "current moments are an rfx-only far-field decomposition")
    ntff = rd.get(obs, "ntff", "observables")
    if ntff is None:
        return None
    ntff = rd.mapping(ntff, "observables.ntff")
    lo = mm3(rd.vector(ntff, "corner_lo", "observables.ntff", 3))
    hi = mm3(rd.vector(ntff, "corner_hi", "observables.ntff", 3))
    freqs = rd.array(rd.get(ntff, "freqs", "observables.ntff"), "observables.ntff.freqs")
    if not freqs or min(freqs) <= 0.0:
        raise rd.refuse("observables.ntff.freqs", "a far field needs positive frequencies")
    if "absorbing" not in faces.values():
        raise rd.refuse("observables.ntff", "a far field needs an open face; every face is closed")
    notes.approx.append(
        f"far field: rfx integrates on its NTFF box {list(lo)}..{list(hi)} mm; the "
        "tool integrates on its own surface around the model. The same far field "
        "in the limit, a different discretization."
    )
    return FarFieldPlan(lo=lo, hi=hi, freqs_hz=tuple(sorted(set(freqs))))


def _clearance(domain, solids, sheets) -> dict[str, float]:
    """Gap from the structure's bounding box to each face; rfx's conformal walls are boundary, not structure."""
    boxes = [(s.lo, s.hi) for s in solids if not s.wall] + [(s.lo, s.hi) for s in sheets]
    if not boxes:
        return {}
    lo = [min(b[0][a] for b in boxes) for a in range(3)]
    hi = [max(b[1][a] for b in boxes) for a in range(3)]
    out = {}
    for a in range(3):
        out[face_name(a, 0)] = lo[a]
        out[face_name(a, 1)] = domain[a] - hi[a]
    return out


def plan_document(document: Any, tool: str) -> CommercialPlan:
    """Read *document* into the tool-neutral plan, refusing in *tool*'s name."""
    rd = Reader(tool)
    ledger = ReadLedger(rd.mapping(document, "document"), target=f"{tool} emitter", restated=_RESTATED,
                        not_carried={})
    doc = ledger.document
    notes = Notes()
    schema = rd.text(doc, "schema", "document")
    if schema != SCHEMA:
        raise rd.refuse(f"schema {schema!r}", f"this emitter reads {SCHEMA} only")
    rfx_version = str(rd.get(doc, "rfx_version", "document"))
    domain_payload = rd.mapping(rd.get(doc, "domain", "document"), "domain")
    mode = rd.text(domain_payload, "mode", "domain")
    if mode != "3d":
        raise rd.refuse(f"domain.mode {mode!r}", "a 2-D rfx run has no thickness to build in a 3-D tool")
    extent_m = rd.vector(domain_payload, "extent", "domain", 3)
    if min(extent_m) <= 0.0:
        raise rd.refuse(f"domain.extent {list(extent_m)}", "the domain has no volume")
    freq_max = rd.number(domain_payload, "freq_max", "domain")
    notes.not_carried.append(
        f"domain.freq_max = {freq_max!r} Hz: rfx's mesh input, and the top of the "
        "grid a waveguide port without freqs reports on; otherwise the band comes "
        "from the ports' waveforms or freqs_hz"
    )
    domain = mm3(extent_m)
    mesh = Mesh(rd, doc, extent_m)
    _note_mesh(mesh, notes)
    solver = _note_solver(rd, doc, notes)
    faces = _plan_faces(rd, doc, notes)
    names: set[str] = {"rfx_domain"}
    entries = _read_geometry(rd, doc)
    materials = _plan_materials(rd, doc, {e.material for e in entries}, notes)
    declared, sheets = _plan_geometry(rd, entries, materials, domain, names, notes)
    bricks, walls = _conformal_walls(rd, doc, mesh, domain, len(entries), names, notes)
    solids = own_solids(declared + bricks, notes)
    sheets += _plan_thin_conductors(rd, doc, domain, names, notes)
    sheets += _plan_pinned_sheets(rd, doc, mesh, names)
    ports, band, report = plan_ports(rd, doc, mesh, domain, faces, solids, sheets, walls, freq_max, notes)
    farfield = _plan_observables(rd, doc, faces, notes)
    refinement = rd.get(doc, "refinement", "document")
    if refinement is not None:
        notes.not_carried.append(
            f"refinement = {refinement!r}: rfx's subgrid; the tool refines its own mesh"
        )
    non_portable = tuple(rd.listing(rd.get(doc, "non_portable", "document"), "non_portable"))
    notes.not_carried.extend(ledger.close())
    return CommercialPlan(
        tool=tool, schema=schema, rfx_version=rfx_version, document_sha256=document_sha256(document),
        domain=domain, faces=faces, materials=materials, solids=solids, sheets=tuple(sheets),
        ports=ports, farfield=farfield, band_hz=band, clearance=_clearance(domain, solids, sheets),
        solver=solver, approximations=tuple(notes.approx), not_carried=tuple(notes.not_carried),
        non_portable=non_portable, report_freqs_hz=report,
    )
