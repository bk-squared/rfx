"""Project a ``rfx-design-ir/v2`` design document onto a runnable Meep script.

``emit_meep_script(document)`` is text in, text out: it takes no ``Simulation``
and runs no solver.  The returned string is a self-contained Python script that
builds the design with Meep's Python interface (``import meep as mp``), runs it
for a fixed number of steps and writes the observables to JSON.

What maps one to one
--------------------
Meep's length unit ``a`` is a whole number ``resolution`` of rfx cells, so a
Meep pixel is rfx's ``dx``.  The Meep cell is the realized rfx grid with its
absorber pads.  Meep lays an axis of N pixels from floor(N/2) pixels below
``geometry_center``, so the centre is the low wall plus floor(N/2) pixels, not
the midpoint when N is odd; that puts rfx's origin at Meep's origin, so a
Meep coordinate is rfx metres over ``a`` and the two Yee lattices coincide
(both store E on cell edges and H on cell faces).  ``Courant = 0.99/sqrt(3)``
gives rfx's time step.  PEC faces are Meep's metallic cell walls, absorbing
faces are ``mp.PML`` layers over the pads, periodic axes are ``k_point = 0``.
Materials map ``eps_r``, ``mu_r``, ``chi3``, conductivity, PEC by conductivity
and Lorentz/Drude poles; shapes map Box, OrientedBox, Cylinder and Sphere,
a Box as the Block of the cells rfx realizes for it and continued through the
absorber pads as rfx fills them (``_meep_lattice`` asks rfx's own functions).
Merged blocks supply the assembled Yee coefficients with Meep averaging disabled.
A soft current source is an ``mp.Source`` whose ``mp.CustomSource`` carries
rfx's own waveform in closed form, half a step later because Meep samples the
current at ``(n + 1/2) dt`` where rfx samples ``n dt``; point probes, flux
planes and the NTFF box map to a per-step field record, ``add_flux`` and
``add_near2far``.

Everything else raises :class:`~rfx.interop.UnsupportedDesignFeature` naming
the construct and the reason, and every approximation of a mapped item is
itemised in the generated header.  So does a design that rfx's ``run()``
refuses when it builds the grid, prepares the solve and admits its dispatch,
with rfx's reason: rfx's importer rebuilds it, ``sim._build_grid()`` judges its
wall axes and must give the emitter's lattice, ``solve_conductors`` runs rfx's
assembly (a Sphere or Cylinder smaller than a cell, a PEC shape thinner than
one), its dead-source check (a soft source on a PEC wall or body) and the
realization verdict under the document's ``snap``, and ``sim._dispatch_plan``
admits the run with ``run()``'s defaults (an NTFF box in a domain with a
reflecting face is refused).  Under ``snap='strict'``, the default,
that refuses a wall axis or a PEC volume whose realized extent misses the
declared one by more than 1 %; under ``snap='declared'`` rfx accepts it with a
warning, and the emitted walls and Blocks are the cells rfx realizes.  rfx's
preflight, whose error findings ``run()`` raises unless ``skip_preflight=True``,
is not run.  A generated script that runs shows that the projection is executable; it is not
evidence that Meep and rfx agree.

Status: **provisional**.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

from rfx.boundaries.serialization import with_declared_names
from rfx.core.yee import EPS_0, MU_0
from rfx.grid import C0
from rfx.interop.emitters._meep_edges import _Medium, _Object, combine_terms, realize_yee, susceptibility
from rfx.interop.emitters._meep_lattice import (
    BoxEntry, realize_boxes, realized_grid, refuse_what_rfx_refuses, yee_point,
)
from rfx.interop.emitters._meep_lattice import refuse as _refuse
from rfx.interop.emitters._meep_script import render_meep_script
from rfx.interop.emitters.openems import PEC_SIGMA_THRESHOLD
from rfx.stepping.step_count import steps_for_periods

__all__ = [
    "MEEP_EMITTER_VERSION",
    "MeepPlan",
    "emit_meep_script",
    "plan_meep_projection",
]

MEEP_EMITTER_VERSION = "rfx-meep-emitter/v1"

COURANT = 0.99 / math.sqrt(3.0)

FIELD_UNIT_V_PER_M = 1.0

Z0_OHM = MU_0 * C0

DEFAULT_NUM_PERIODS = 60.0

_TOL = 1.0e-9
_AXES = ("x", "y", "z")
_SIDES = ("lo", "hi")
_E_AXIS = {"ex": 0, "ey": 1, "ez": 2}
_H_AXIS = {"hx": 0, "hy": 1, "hz": 2}
_TOP_KEYS = (
    "schema", "rfx_version", "domain", "mesh", "boundary", "solver", "materials",
    "material_library", "geometry", "thin_conductors", "pinned_sheets", "excitations",
    "observables", "refinement", "non_portable",
)
_REFUSED_EXCITATIONS = (
    ("lumped_ports", "add_port(...) (lumped or wire port)",
     "Meep has no lumped or wire port: its sources are currents with no reference impedance and no V/I "
     "wave decomposition, so the rfx port load and its S-parameters have no Meep counterpart"),
    ("msl_ports", "add_msl_port(...)",
     "Meep has no microstrip port; an eigenmode source on a quasi-TEM line launches a different field, "
     "and rfx's MSL port extraction has no Meep counterpart"),
    ("waveguide_ports", "add_waveguide_port(...)",
     "rfx realizes the guide walls itself (a full-aperture port keeps PEC transverse walls where the "
     "document declares cpml), injects rfx's own discrete-grid or analytic mode profile by an H+E plane "
     "source and reports S at planes partly given in cells (probe_offset, ref_offset); mp.EigenModeSource "
     "needs a band index that (m, n, TE/TM) fixes only when no other mode shares its cutoff on the "
     "realized aperture. None of this is established here, so no mode-coefficient S-parameter is emitted"),
    ("coaxial_ports", "add_coaxial_port(...)",
     "Meep has no coaxial port, and rfx's coaxial launcher and its terminations are rfx-only models"),
    ("coaxial_matched_loads", "add_coaxial_matched_load(...)",
     "the builder was removed from rfx with the coaxial S-matrix lane it served, and Meep has no coaxial load"),
    ("coaxial_open_terminations", "add_coaxial_open_termination(...)",
     "the builder was removed from rfx with the coaxial S-matrix lane it served, and Meep has no coaxial open end"),
    ("coaxial_pec_end_caps", "add_coaxial_pec_end_cap(...)",
     "the builder was removed from rfx with the coaxial S-matrix lane it served, and Meep has no coaxial end cap"),
    ("floquet_ports", "add_floquet_port(...)",
     "a Floquet port needs Bloch phases from scan angles and rfx's modal extraction; Meep's diffracted "
     "planewave sources and mode coefficients are a different extraction with no verified mapping"),
    ("lumped_rlc", "add_lumped_rlc(...)",
     "rfx's R/L/C is a sub-cell ADE stamp on one Yee edge; Meep has no lumped element"),
)
_WAVEFORMS = {
    "gaussian_pulse": ("f0", "bandwidth", "amplitude", "cutoff"),
    "modulated_gaussian": ("f0", "bandwidth", "amplitude", "cutoff"),
    "cw_source": ("f0", "amplitude", "ramp_steps"),
}



@dataclass(frozen=True)
class _Source:
    label: str
    component: str
    center: tuple[float, float, float]
    kind: str
    params: tuple[tuple[str, float], ...]
    amplitude: float


@dataclass(frozen=True)
class _Region:
    name: str
    center: tuple[float, float, float]
    size: tuple[float, float, float]
    axis: str
    weight: float
    freqs_hz: tuple[float, ...]


@dataclass(frozen=True)
class _Probe:
    name: str
    component: str
    point: tuple[float, float, float]


@dataclass(frozen=True)
class MeepPlan:
    """Reviewable projection of a design document onto Meep constructs.

    Every length is in Meep units (``unit_m`` metres), every frequency of a
    medium in units of c/a; ``freqs_hz`` of a region and the waveform
    ``params`` of a source stay in rfx's SI units and the script converts
    Meep's time to seconds.  A source's ``amplitude`` is Meep's current per
    A*m of rfx's current moment.  ``cell_pixels`` plus one node on every
    non-periodic axis is the rfx ``Grid.shape``. ``objects`` holds the realized
    input shapes. ``geometry`` holds the ordered primitives sent to Meep,
    including periodic images and Yee corrections.
    """

    rfx_version: str
    schema: str
    dx_m: float
    unit_m: float
    resolution: int
    n_cells: tuple[int, int, int]
    pad_lo: tuple[int, int, int]
    pad_hi: tuple[int, int, int]
    periodic_axes: str
    cell_size: tuple[float, float, float]
    geometry_center: tuple[float, float, float]
    courant: float
    dt_s: float
    pml: tuple[tuple[str, str, float], ...]
    k_point: tuple[float, float, float] | None
    media: tuple[_Medium, ...]
    objects: tuple[_Object, ...]
    geometry: tuple[_Object, ...]
    sources: tuple[_Source, ...]
    probes: tuple[_Probe, ...]
    fluxes: tuple[_Region, ...]
    near2far: tuple[_Region, ...]
    n_timesteps: int
    approximations: tuple[str, ...]

    @property
    def cell_pixels(self) -> tuple[int, int, int]:
        """Pixels per axis, pads included."""
        x, y, z = (lo + n + hi for lo, n, hi in zip(self.pad_lo, self.n_cells, self.pad_hi))
        return x, y, z



def _keys(payload: Any, what: str, required: Sequence[str], optional: Sequence[str] = ()) -> dict:
    if not isinstance(payload, dict):
        raise _refuse(what, f"expected a mapping in the design document, got {type(payload).__name__}")
    missing = sorted(set(required) - set(payload))
    unknown = sorted(set(payload) - set(required) - set(optional))
    if missing or unknown:
        raise _refuse(what, f"missing keys {missing}, unknown keys {unknown}; this emitter reads every key "
                            "of rfx-design-ir/v2 and refuses one it does not know rather than skip it")
    return payload


def _list(value: Any, what: str) -> list:
    if not isinstance(value, list):
        raise _refuse(what, f"expected a list in the design document, got {type(value).__name__}")
    return value


def _num(value: Any, what: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise _refuse(what, f"expected a finite number, got {value!r}")
    return float(value)


def _vec(value: Any, what: str, n: int = 3) -> tuple[float, ...]:
    items = _list(value, what)
    if len(items) != n:
        raise _refuse(what, f"expected {n} numbers, got {len(items)}")
    return tuple(_num(item, what) for item in items)


def _array(payload: Any, what: str) -> tuple[float, ...]:
    record = _keys(payload, what, ("container", "values"), ("dtype",))
    return tuple(_num(v, f"{what}.values") for v in _list(record["values"], f"{what}.values"))


def _ident(prefix: str, name: str, used: set[str]) -> str:
    base = "".join(ch if (ch.isalnum() or ch == "_") else "_" for ch in str(name)) or "unnamed"
    candidate, suffix = f"{prefix}_{base}", 1
    while candidate in used:
        suffix += 1
        candidate = f"{prefix}_{base}_{suffix}"
    used.add(candidate)
    return candidate


def _node(value_m: float, dx_m: float) -> int:
    from rfx._internal._grid_metric import nearest_uniform_index
    return int(nearest_uniform_index(value_m / dx_m))



def _unit(dx_m: float, unit_m: float | None) -> tuple[float, int, str]:
    """``(a, resolution, rule)`` with ``a = resolution * dx`` exactly."""
    if unit_m is not None:
        ratio = _num(unit_m, "unit_m") / dx_m
        count = round(ratio)
        if count < 1 or abs(ratio - count) > _TOL * count:
            raise _refuse(f"unit_m={unit_m!r} at dx={dx_m!r} m",
                          "a Meep pixel is a/resolution with a whole resolution, so the unit must be a whole "
                          "number of rfx cells (to 1e-9) for the pixel to be rfx's dx")
        return count * dx_m, count, f"unit_m={unit_m!r} m passed to the emitter"
    for exponent in range(math.ceil(math.log10(dx_m) - _TOL), 1):
        ratio = 10.0 ** exponent / dx_m
        count = round(ratio)
        if count >= 1 and abs(ratio - count) <= _TOL * count:
            return count * dx_m, count, f"the smallest power of ten metres holding a whole number of cells (1e{exponent} m)"
    return dx_m, 1, "dx itself, because no power of ten metres up to 1 m holds a whole number of cells"


def _plan_boundary(document: dict, extent: Sequence[float], dx_m: float, freq_max: float
                   ) -> tuple[dict, dict, tuple, str, list[str], Any, bool]:
    """Face tokens, pads, cell counts, periodic axes, notes, the rfx ``Grid`` and rfx's conductor-continuation gate."""
    from rfx.boundaries.depths import resolve_face_depths
    from rfx.grid import domain_cells

    section = _keys(document["boundary"], "boundary", ("spec", "legacy"), ("faces_declared",))
    spec = _keys(section["spec"], "boundary.spec", _AXES)
    legacy = _keys(section["legacy"], "boundary.legacy",
                   ("boundary", "cpml_layers", "cpml_kappa_max", "pec_faces", "periodic_axes"))
    tokens: dict[str, str] = {}
    for axis in _AXES:
        faces = _keys(spec[axis], f"boundary.spec.{axis}", _SIDES, ("lo_thickness", "hi_thickness", "conformal"))
        if faces.get("conformal", False):
            raise _refuse(f"boundary.spec.{axis}.conformal",
                          "conformal=True selects rfx's Dey-Mittra PEC face shift; Meep has no conformal "
                          "wall, and a staircased face would be a different structure")
        for side in _SIDES:
            token = faces[side]
            if token == "pmc":
                raise _refuse(f"the pmc face {axis}_{side}",
                              "Meep's cell walls are metallic or Bloch-periodic; a magnetic wall exists only as "
                              "an odd mirror symmetry through the cell centre with a source and structure "
                              "symmetric about it, which this emitter does not establish")
            if token not in ("pec", "periodic", "cpml"):
                raise _refuse(f"boundary token {token!r} on face {axis}_{side}", "unknown token")
            tokens[f"{axis}_{side}"] = token
        if (tokens[f"{axis}_lo"] == "periodic") != (tokens[f"{axis}_hi"] == "periodic"):
            raise _refuse(f"boundary.spec.{axis} with one periodic face",
                          "a period needs both faces of the axis; Meep's Bloch walls come in pairs")
    periodic = "".join(axis for axis in _AXES if tokens[f"{axis}_lo"] == "periodic")
    if not isinstance(legacy["periodic_axes"], str) or sorted(legacy["periodic_axes"]) != sorted(periodic):
        raise _refuse(f"boundary.legacy.periodic_axes={legacy['periodic_axes']!r}",
                      f"boundary.spec makes {periodic!r} periodic, so the two views describe different boundaries")
    pec = {face for face, token in tokens.items() if token == "pec"}
    legacy_pec = set(_list(legacy["pec_faces"], "boundary.legacy.pec_faces"))
    if not legacy_pec <= pec:
        raise _refuse(f"boundary.legacy.pec_faces={sorted(legacy_pec)}",
                      f"boundary.spec makes only {sorted(pec)} PEC; the legacy view names a face it does not")
    if not isinstance(legacy["boundary"], str):
        raise _refuse("boundary.legacy.boundary", f"expected a token string, got {legacy['boundary']!r}")
    cpml_layers = int(_num(legacy["cpml_layers"], "boundary.legacy.cpml_layers"))
    kappa_max = _num(legacy["cpml_kappa_max"], "boundary.legacy.cpml_kappa_max")
    records = resolve_face_depths(spec, budget=cpml_layers, periodic_axes=periodic)
    pads = {record.name: int(record.realized) for record in records}
    for face, token in tokens.items():
        if token == "cpml" and pads[face] <= 0:
            raise _refuse(f"the absorbing face {face} with {pads[face]} layers",
                          "a zero-thickness absorber has no mp.PML counterpart, and a metallic wall would close an "
                          "open face")
        if periodic and face[0] not in periodic and token != "cpml":
            raise _refuse(f"the {token} face {face} beside the periodic axes {periodic!r}",
                          "once k_point is set Meep makes every wall that carries no PML Bloch-periodic, so a "
                          "wall on a non-periodic axis cannot be expressed")
    n_cells = tuple(int(n) for n in domain_cells(extent, dx_m, records))
    grid = realized_grid(freq_max=freq_max, extent=extent, dx_m=dx_m, records=records, budget=cpml_layers,
                         periodic=periodic)
    notes = [f"[boundary] boundary.spec sets every face; boundary.legacy.boundary={legacy['boundary']!r} is the "
             "constructor's scalar view, and the legacy pec_faces and periodic_axes agree with the spec."]
    if "cpml" in tokens.values():
        notes.append(
            "[absorber] rfx CPML faces become mp.PML layers of thickness pad*dx over the "
            "same pad cells rfx adds outside the domain (pads " + ", ".join(
                f"{face}={pads[face]}" for face in sorted(pads) if tokens[face] == "cpml")
            + "). The absorber is not the same: rfx's grading, sigma_max and alpha are hard-coded in rfx, "
            "Meep's PML is its quadratic profile with R_asymptotic=1e-15, and cpml_kappa_max="
            f"{kappa_max!r} is not carried (Meep's mean_stretch stays 1).")
    if pec:
        notes.append("[walls] PEC faces " + ", ".join(sorted(pec)) + " are Meep's metallic cell walls, with "
                     "tangential E zero on the boundary node plane as in rfx.")
    if periodic:
        notes.append(f"[periodic] axes {periodic!r} are periodic with zero Bloch phase: k_point=Vector3(0,0,0) "
                     "and a period of n_cells*dx on each. The geometry includes images on those axes only, "
                     "with full-period Blocks extended past the seam and ensure_periodicity=False.")
    continue_conductors = legacy["boundary"] == "cpml" and cpml_layers > 0
    return tokens, pads, n_cells, periodic, notes, grid, continue_conductors



def _plan_media(document: dict, used: set[str], unit_m: float) -> tuple[dict[str, _Medium], list[str]]:
    registered = document["materials"]
    library = document["material_library"]
    if not isinstance(registered, dict) or not isinstance(library, dict):
        raise _refuse("materials / material_library", "expected two mappings of name to material")
    overlap = set(registered) & set(library)
    if overlap:
        raise _refuse(f"materials {sorted(overlap)}",
                      "the same name is in both 'materials' and 'material_library', so which applies is ambiguous")
    media: dict[str, _Medium] = {}
    idents: set[str] = set()
    for name in sorted(used):
        what = f"materials.{name}"
        if name not in registered and name not in library:
            raise _refuse(f"the material {name!r}", "it is in neither 'materials' nor 'material_library'")
        payload = _keys(registered.get(name, library.get(name)), what,
                        ("eps_r", "sigma", "mu_r", "chi3", "debye_poles", "lorentz_poles"), ("chi3_zero_given",))
        sigma = _num(payload["sigma"], f"{what}.sigma")
        chi3 = _num(payload["chi3"], f"{what}.chi3")
        if payload["debye_poles"]:
            raise _refuse(f"material {name!r} with Debye poles",
                          "Meep has no exact susceptibility for a Debye relaxation")
        poles = _list(payload["lorentz_poles"] or [], f"{what}.lorentz_poles")
        if sigma >= PEC_SIGMA_THRESHOLD:
            if poles or chi3 != 0.0:
                setting = f"chi3={chi3!r}" if chi3 != 0.0 else "Lorentz or Drude poles"
                raise _refuse(f"material {name!r} with {setting}",
                              "mp.metal cannot carry the material's susceptibility")
            media[name] = _Medium(name, _ident("metal", name, idents), True)
            continue
        eps_r, mu_r = _num(payload["eps_r"], f"{what}.eps_r"), _num(payload["mu_r"], f"{what}.mu_r")
        if sigma != 0.0 and (poles or chi3 != 0.0):
            raise _refuse(f"material {name!r} with sigma={sigma!r} and poles or chi3",
                          "Meep's D_conductivity would also multiply the pole or Kerr response")
        if eps_r <= 0.0 or mu_r <= 0.0:
            raise _refuse(f"material {name!r} with eps_r={eps_r!r}, mu_r={mu_r!r}",
                          "a non-positive eps_r or mu_r is not a stable medium in either solver")
        susceptibilities: list[tuple[str, float, float, float]] = []
        for index, entry in enumerate(poles):
            pole = _keys(entry, f"{what}.lorentz_poles[{index}]", ("omega_0", "delta", "kappa"))
            if isinstance(pole["kappa"], dict):
                raise _refuse(f"{what}.lorentz_poles[{index}].kappa", "a RelativeStrength record is not a concrete "
                              "strength; export it with its SI value")
            omega_0, delta, kappa = (_num(pole[key], f"{what}.lorentz_poles[{index}].{key}")
                                     for key in ("omega_0", "delta", "kappa"))
            if omega_0 < 0.0 or (omega_0 == 0.0 and kappa <= 0.0):
                raise _refuse(f"{what}.lorentz_poles[{index}] with omega_0={omega_0!r}, kappa={kappa!r}",
                              "a Drude pole needs kappa = omega_p**2 > 0 and a Lorentz pole omega_0 > 0")
            susceptibilities.append(susceptibility(omega_0, delta, kappa, unit_m))
        media[name] = _Medium(
            name, _ident("mat", name, idents), False, epsilon=eps_r, mu=mu_r,
            d_conductivity=sigma * (unit_m / (C0 * EPS_0)) / eps_r,
            e_chi3=chi3 * FIELD_UNIT_V_PER_M ** 2, susceptibilities=combine_terms(dict.fromkeys(susceptibilities)))
    notes: list[str] = []
    unused = sorted((set(registered) | set(library)) - used)
    if unused:
        notes.append("[materials] registered but painted by no geometry entry, so not emitted: " + ", ".join(unused))
    return media, notes



def _positive(values: Sequence[float], what: str) -> None:
    if any(v <= 0.0 for v in values):
        raise _refuse(f"{what} with a zero or negative size {tuple(values)!r}",
                      "a shape with no volume is a sheet, and Meep needs at least one pixel of material")


def _shape_bounds(kind: str, params: dict, what: str) -> tuple[dict, tuple, tuple]:
    if kind == "box":
        p = _keys(params, what, ("corner_lo", "corner_hi"))
        lo, hi = _vec(p["corner_lo"], f"{what}.corner_lo"), _vec(p["corner_hi"], f"{what}.corner_hi")
        return {"lo": lo, "hi": hi}, lo, hi
    if kind == "oriented_box":
        p = _keys(params, what, ("center", "size", "rotation"))
        center, size = _vec(p["center"], f"{what}.center"), _vec(p["size"], f"{what}.size")
        _positive(size, what)
        rows = [_vec(row, f"{what}.rotation") for row in _list(p["rotation"], f"{what}.rotation")]
        if len(rows) != 3:
            raise _refuse(f"{what}.rotation", "expected a 3x3 matrix")
        columns = tuple(tuple(rows[r][c] for r in range(3)) for c in range(3))
        half = [sum(abs(rows[r][c]) * size[c] / 2.0 for c in range(3)) for r in range(3)]
        return ({"center": center, "size": size, "axes": columns},
                tuple(center[i] - half[i] for i in range(3)), tuple(center[i] + half[i] for i in range(3)))
    if kind == "cylinder":
        p = _keys(params, what, ("center", "radius", "height", "axis"))
        center, radius, height = _vec(p["center"], f"{what}.center"), _num(p["radius"], what), _num(p["height"], what)
        _positive((radius, height), what)
        if p["axis"] not in _AXES:
            raise _refuse(f"{what}.axis={p['axis']!r}", "the cylinder axis must be one of x, y, z")
        ax = _AXES.index(p["axis"])
        reach = [height / 2.0 if i == ax else radius for i in range(3)]
        return ({"center": center, "radius": radius, "height": height, "axis": ax},
                tuple(c - h for c, h in zip(center, reach)), tuple(c + h for c, h in zip(center, reach)))
    if kind == "sphere":
        p = _keys(params, what, ("center", "radius"))
        center, radius = _vec(p["center"], f"{what}.center"), _num(p["radius"], what)
        _positive((radius,), what)
        return ({"center": center, "radius": radius},
                tuple(c - radius for c in center), tuple(c + radius for c in center))
    raise _refuse(f"{what[:-7]} shape kind {kind!r}",
                  "Meep has Block, Cylinder and Sphere (Prism and Wedge besides), but rfx's "
                  "via stack and curved patch are rfx rasterisation models with no "
                  "one-to-one Meep primitive. Supported here: box, oriented_box, cylinder, sphere")


def _clear_of_faces(kind: str, lo: Sequence[float], hi: Sequence[float], what: str, *, tokens: dict,
                    n_cells: tuple, dx_m: float) -> None:
    """Refuse a non-Box shape where rfx's sampling of it has no Meep primitive."""
    for i, axis in enumerate(_AXES):
        length = n_cells[i] * dx_m
        for side in _SIDES:
            face = f"{axis}_{side}"
            if tokens[face] == "periodic" and (lo[i] < -_TOL * dx_m if side == "lo" else hi[i] > length + _TOL * dx_m):
                raise _refuse(f"{what} crossing the periodic face {face}",
                              f"rfx samples this {kind}'s periodic images at its own sample points (periodic_mask), "
                              "and the images are mapped exactly only for a Box, whose cells are one run per axis")
            if tokens[face] == "cpml" and ((lo[i] < dx_m) if side == "lo" else (hi[i] > (n_cells[i] - 1) * dx_m)):
                raise _refuse(f"{what} {kind} near the absorbing face {face}",
                              "rfx copies the outermost interior layer through the absorber pad, and the "
                              "extrusion of this shape's boundary cross-section is no Meep primitive")


def _plan_geometry(document: dict, media: dict[str, _Medium], *, grid: Any, unit_m: float, tokens: dict,
                   n_cells: tuple, continue_conductors: bool) -> tuple[tuple[_Object, ...], list[str]]:
    """Paint list in rfx ownership order, each Box as a Block of the cells rfx realizes.

    rfx paints dielectrics last-write-wins and lays every PEC material on top
    as a union mask, so Meep (later objects win) gets the dielectrics in paint
    order followed by the metals in paint order.  A Box becomes the Block of
    exactly the cells rfx realizes for it, continued through the absorber pads
    as rfx fills them (:func:`~rfx.interop.emitters._meep_lattice.realize_boxes`
    says how, and refuses a Box rfx refuses or pads no ordered Block list
    paints).  Any other shape is emitted as declared, and refused where it
    crosses a periodic face or comes within a cell of an absorbing face.
    """
    dx_m = float(grid.dx)
    entries: list[BoxEntry] = []
    shapes: list[tuple[int, str, dict, _Medium]] = []
    for index, entry in enumerate(_list(document["geometry"], "geometry")):
        what = f"geometry[{index}]"
        payload = _keys(entry, what, ("shape", "material_name"))
        shape = _keys(payload["shape"], f"{what}.shape", ("kind", "params"))
        medium = media.get(payload["material_name"]) if isinstance(payload["material_name"], str) else None
        if medium is None:
            raise _refuse(f"{what}.material_name={payload['material_name']!r}", "expected a registered material name")
        if shape["kind"] == "polyline_wire":
            from rfx.interop.emitters._wire import wire_cylinders
            for segment in wire_cylinders(shape["params"], what, _refuse):
                params, lo, hi = _shape_bounds("cylinder", segment, what)
                _clear_of_faces("cylinder", lo, hi, what, tokens=tokens, n_cells=n_cells, dx_m=dx_m)
                shapes.append((index, "cylinder", params, medium))
            continue
        params, lo, hi = _shape_bounds(shape["kind"], shape["params"], f"{what}.shape.params")
        if shape["kind"] == "box":
            if any(h - low <= 0.0 for low, h in zip(lo, hi)):
                raise _refuse(f"{what} zero-thickness box",
                              "rfx realizes a zero-thickness box as a PEC sheet with no cell volume, and Meep needs "
                              "at least one pixel of material")
            entries.append(BoxEntry(index, what, medium.name, (lo[0], lo[1], lo[2]), (hi[0], hi[1], hi[2]),
                                    medium.is_metal, (medium.epsilon, medium.mu, medium.d_conductivity),
                                    (medium.e_chi3, medium.susceptibilities)))
        else:
            _clear_of_faces(shape["kind"], lo, hi, what, tokens=tokens, n_cells=n_cells, dx_m=dx_m)
        shapes.append((index, shape["kind"], params, medium))
    blocks, notes = realize_boxes(grid, entries, continue_conductors=continue_conductors)
    if any(e["shape"]["kind"] == "polyline_wire" for e in document["geometry"]):
        notes.append("Wire segments use the declared radius. Refine Meep to resolve their diameter. "
                     "Meep does not use the Yee filament correction.")
    dielectrics: list[_Object] = []
    metals: list[_Object] = []
    for index, kind, params, medium in shapes:
        meep = {key: tuple(v / unit_m for v in value) if key in ("center", "size") else value
                for key, value in params.items()}
        if kind == "box":
            block = blocks[index]
            cx, cy, cz = ((a + b) / 2.0 / unit_m for a, b in zip(block.lo, block.hi))
            sx, sy, sz = ((b - a) / unit_m for a, b in zip(block.lo, block.hi))
            plan = _Object(index, "block", medium.ident, medium.is_metal, (cx, cy, cz),
                           size=(sx, sy, sz), continued=block.continued)
        elif kind == "oriented_box":
            plan = _Object(index, "block", medium.ident, medium.is_metal, meep["center"], size=meep["size"],
                           axes=params["axes"])
        elif kind == "cylinder":
            unit = [1.0 if i == params["axis"] else 0.0 for i in range(3)]
            plan = _Object(index, "cylinder", medium.ident, medium.is_metal, meep["center"],
                           axes=((unit[0], unit[1], unit[2]),), radius=params["radius"] / unit_m,
                           height=params["height"] / unit_m)
        else:
            plan = _Object(index, "sphere", medium.ident, medium.is_metal, meep["center"],
                           radius=params["radius"] / unit_m)
        (metals if medium.is_metal else dielectrics).append(plan)
    return tuple(dielectrics + metals), notes


def _point(grid: Any, payload: dict, component: str, what: str, unit_m: float
           ) -> tuple[tuple[float, float, float], list[str]]:
    """rfx's Yee entry for a source or probe, and the snap note when the declaration moved."""
    point, shifts = yee_point(grid, _vec(payload["position"], f"{what}.position"), component, what=what,
                              unit_m=unit_m, allow_in_absorber=bool(payload.get("allow_in_absorber", False)))
    return point, [f"{what} snapped to the rfx node: " + "; ".join(shifts)] if shifts else []


def _plan_sources(excitations: dict, *, grid: Any, unit_m: float) -> tuple[tuple[_Source, ...], list[str]]:
    plans: list[_Source] = []
    notes: list[str] = []
    for index, entry in enumerate(_list(excitations["soft_sources"], "excitations.soft_sources")):
        what = f"excitations.soft_sources[{index}]"
        payload = _keys(entry, what, ("position", "component", "waveform", "amplitude_kind"), ("allow_in_absorber",))
        component = payload["component"]
        if component not in _E_AXIS:
            raise _refuse(f"{what} component {component!r}", "rfx's soft source drives ex, ey or ez")
        if payload["amplitude_kind"] != "current":
            raise _refuse(f"{what} amplitude_kind={payload['amplitude_kind']!r}",
                          "'field' adds the waveform to E each step, which is a current only through dV/Cb, a "
                          "factor of rfx's time step and of the edge material at the source; 'current' (a current "
                          "moment in A*m) is Meep's own convention and maps exactly")
        kind, params = _waveform(payload["waveform"], f"{what}.waveform")
        point, snapped = _point(grid, payload, component, what, unit_m)
        notes += snapped
        plans.append(_Source(f"source_{index}", component, point, kind, params,
                             -Z0_OHM / (FIELD_UNIT_V_PER_M * unit_m ** 2)))
    return tuple(plans), notes


def _waveform(payload: Any, what: str) -> tuple[str, tuple[tuple[str, float], ...]]:
    """rfx's waveform kind and parameters, refused where the script's closed form would not be rfx's waveform."""
    waveform = _keys(payload, what, ("kind", "params"))
    kind = waveform["kind"]
    if not isinstance(kind, str) or kind not in _WAVEFORMS:
        raise _refuse(f"{what} kind {kind!r}",
                      "the design document records gaussian_pulse, modulated_gaussian and cw_source, and the "
                      "emitted script writes out exactly these, as rfx defines them; another kind has no closed form")
    fields = _keys(waveform["params"], f"{what}.params", _WAVEFORMS[kind])
    values = {name: _num(fields[name], f"{what}.params.{name}") for name in _WAVEFORMS[kind]}
    if kind != "cw_source" and not (values["f0"] > 0.0 and values["bandwidth"] > 0.0):
        raise _refuse(f"{what} f0={values['f0']!r}, bandwidth={values['bandwidth']!r}",
                      "rfx's tau = 1/(f0*bandwidth*pi) needs both positive")
    if kind == "gaussian_pulse" and not values["cutoff"] >= 2.5:
        raise _refuse(f"{what} GaussianPulse cutoff={values['cutoff']!r}",
                      "rfx refuses a cutoff below 2.5 (its charge-free onset would change the pulse by more than "
                      "2 %), so the document does not run in rfx")
    if kind == "cw_source":
        if not values["ramp_steps"].is_integer():
            raise _refuse(f"{what} ramp_steps={fields['ramp_steps']!r}",
                          "rfx's CWSource ramp_steps is a whole number of cycles")
        values["ramp_steps"] = int(values["ramp_steps"])
    return kind, tuple((name, values[name]) for name in _WAVEFORMS[kind])



def _plan_observables(observables: dict, *, freq_max: float, extent: Sequence[float], grid: Any, unit_m: float,
                      n_cells: tuple, box: tuple, periodic: str) -> tuple[tuple, tuple, tuple, list[str]]:
    from rfx.measurement import default_frequency_grid

    dx_m = float(grid.dx)
    probes: list[_Probe] = []
    fluxes: list[_Region] = []
    regions: list[_Region] = []
    notes: list[str] = []
    for index, entry in enumerate(_list(observables["probes"], "observables.probes")):
        what = f"observables.probes[{index}]"
        payload = _keys(entry, what, ("position", "component"), ("allow_in_absorber", "edge_voltage"))
        component = payload["component"]
        if payload.get("edge_voltage"):
            notes.append(f"{what} reads an edge voltage per cell length in rfx; the script records the field there, "
                         "which is the same number unless conformal metal shortens the edge")
        if component not in _E_AXIS and component not in _H_AXIS:
            raise _refuse(f"{what} component {component!r}", "a point probe records one of ex, ey, ez, hx, hy, hz")
        point, snapped = _point(grid, payload, component, what, unit_m)
        notes += snapped
        probes.append(_Probe(f"probe_{index}_{component}", component, point))
    cell = [(b - a) for a, b in zip(*box)]
    names: set[str] = set()
    for index, entry in enumerate(_list(observables["flux_monitors"], "observables.flux_monitors")):
        what = f"observables.flux_monitors[{index}]"
        payload = _keys(entry, what, ("name", "axis", "coordinate", "freqs", "n_freqs", "size", "center",
                                      "dft_window", "dft_window_alpha"))
        if str(payload["name"]) in names:
            raise _refuse(f"{what} name {payload['name']!r}",
                          "an earlier flux monitor has this name, and the script keys its flux records by name, so "
                          "one record would overwrite the other")
        names.add(str(payload["name"]))
        if payload["axis"] not in _AXES:
            raise _refuse(f"{what} axis {payload['axis']!r}", "the plane normal must be x, y or z")
        if payload["dft_window"] != "rect":
            raise _refuse(f"{what} dft_window={payload['dft_window']!r}",
                          "Meep's DFT has no time window; a windowed rfx spectrum is a different estimate")
        _num(payload["dft_window_alpha"], f"{what}.dft_window_alpha")
        axis = _AXES.index(payload["axis"])
        if payload["freqs"] is None:
            freqs = tuple(float(f) for f in default_frequency_grid(freq_max, int(_num(payload["n_freqs"], what))))
        else:
            freqs = _array(payload["freqs"], f"{what}.freqs")
        center = [0.0, 0.0, 0.0]
        size = [0.0, 0.0, 0.0]
        center[axis] = _node(_num(payload["coordinate"], f"{what}.coordinate"), dx_m) * dx_m / unit_m
        tangential = [i for i in range(3) if i != axis]
        if payload["size"] is None:
            for i in tangential:
                center[i], size[i] = (box[0][i] + box[1][i]) / 2.0, cell[i]
            notes.append(f"[flux] {payload['name']!r} has size=None, rfx's full allocated plane, absorber pads "
                         "included; the Meep region spans the whole cell the same way.")
        else:
            sizes = _vec(payload["size"], f"{what}.size", 2)
            centers: tuple[float | None, ...] = ((None, None) if payload["center"] is None
                                                 else _vec(payload["center"], f"{what}.center", 2))
            for n, i in enumerate(tangential):
                given = centers[n]
                mid = float(extent[i]) / 2.0 if given is None else given
                lo = min(max(_node(mid - sizes[n] / 2.0, dx_m), 0), n_cells[i])
                hi = min(max(_node(mid + sizes[n] / 2.0, dx_m), 0), n_cells[i])
                if hi <= lo:
                    raise _refuse(f"{what} window", "the window resolves to no interior cell")
                center[i], size[i] = (lo + hi) * dx_m / 2.0 / unit_m, (hi - lo) * dx_m / unit_m
        fluxes.append(_Region(str(payload["name"]), (center[0], center[1], center[2]), (size[0], size[1], size[2]),
                              payload["axis"], 1.0, freqs))
    ntff = observables["ntff"]
    if ntff is not None:
        record = _keys(ntff, "observables.ntff", ("corner_lo", "corner_hi", "freqs"))
        if periodic:
            raise _refuse("add_ntff_box(...) with periodic axes",
                          "Meep's periodic near-to-far sum (nperiods) is not rfx's NTFF on a periodic cell")
        lo = [_node(v, dx_m) * dx_m / unit_m for v in _vec(record["corner_lo"], "observables.ntff.corner_lo")]
        hi = [_node(v, dx_m) * dx_m / unit_m for v in _vec(record["corner_hi"], "observables.ntff.corner_hi")]
        if any(b <= a for a, b in zip(lo, hi)):
            raise _refuse("observables.ntff", "the box snaps to zero thickness on an axis")
        freqs = _array(record["freqs"], "observables.ntff.freqs")
        for axis in range(3):
            for side, weight in (("lo", -1.0), ("hi", 1.0)):
                center = [(a + b) / 2.0 for a, b in zip(lo, hi)]
                center[axis] = lo[axis] if side == "lo" else hi[axis]
                size = [b - a for a, b in zip(lo, hi)]
                size[axis] = 0.0
                regions.append(_Region(f"ntff_{_AXES[axis]}_{side}", (center[0], center[1], center[2]),
                                       (size[0], size[1], size[2]), _AXES[axis], weight, freqs))
        notes.append("[near2far] the NTFF box faces snap to rfx nodes and become six Near2FarRegions with outward "
                     "weights. The script writes get_farfield at radius_m from the box centre in every requested "
                     "direction, under the key ex_ey_ez_hx_hy_hz_meep_units: Meep's field units and Meep's "
                     "exp(-i w t) convention, the full fields of its free-space Green's function at that distance, "
                     "so the exp(ikR)/R factor is included. rfx's NTFF uses exp(+j w t) (conjugate phasors), "
                     "face-centre collocation and its own quadrature, and casts the frequencies to float32.")
    return tuple(probes), tuple(fluxes), tuple(regions), notes



def plan_meep_projection(
    document: dict,
    *,
    n_timesteps: int | None = None,
    num_periods: float | None = None,
    unit_m: float | None = None,
) -> MeepPlan:
    """Reviewable projection plan for *document*; see :func:`emit_meep_script`.

    The emitted geometry includes explicit periodic images and merged blocks
    for rfx's E edges and H faces, and turns Meep's own averaging off. A
    NumPy replay checks the paint order.
    """
    if not isinstance(document, dict):
        raise _refuse("document", f"expected a mapping, got {type(document).__name__}")
    document = with_declared_names(document)
    schema = document.get("schema")
    if schema != "rfx-design-ir/v2":
        raise _refuse(f"design document schema {schema!r}",
                      "this emitter reads rfx-design-ir/v2 only; another schema may spell fields differently")
    _keys(document, "document", _TOP_KEYS)
    if document["refinement"] is not None:
        raise _refuse("add_refinement(...) (SBP-SAT subgrid)",
                      "Meep has one uniform resolution per cell and no subgrid, so the refined region has no "
                      "counterpart")
    if _list(document["thin_conductors"], "thin_conductors"):
        raise _refuse("add_thin_conductor(...)",
                      "a thin conductor has zero thickness in the lattice (a sub-cell sheet model), and Meep needs "
                      "at least one pixel of material; a one-pixel slab would be a different conductor")
    if _list(document["pinned_sheets"], "pinned_sheets"):
        raise _refuse("add_pinned_sheet(...)",
                      "a pinned sheet is a zero-thickness conductor on rfx lattice indices, and Meep needs at least "
                      "one pixel of material")

    domain = _keys(document["domain"], "domain", ("freq_max", "extent", "mode"))
    if domain["mode"] != "3d":
        raise _refuse(f"mode={domain['mode']!r}",
                      "rfx's 2-D modes rasterise the design on rfx's own slab plane and component set; their "
                      "mapping onto Meep's z-invariant 2-D cell is not established here")
    freq_max = _num(domain["freq_max"], "domain.freq_max")
    extent = _vec(domain["extent"], "domain.extent")
    mesh = _keys(document["mesh"], "mesh", ("dx", "dx_profile", "dy_profile", "dz_profile"))
    if mesh["dx"] is None:
        raise _refuse("a design with dx=None (auto-mesh)",
                      "the auto-mesh resolves inside run(), so the document carries no mesh; pass dx= explicitly")
    dx_m = _num(mesh["dx"], "mesh.dx")
    if dx_m <= 0.0:
        raise _refuse(f"dx={dx_m!r}", "the mesh step must be positive")
    for profile in ("dx_profile", "dy_profile", "dz_profile"):
        if mesh[profile] is not None:
            raise _refuse(f"non-uniform mesh profile {profile}",
                          "Meep has one scalar resolution and no graded mesh; a profile must be re-meshed, never "
                          "averaged to a scalar")

    solver = _keys(document["solver"], "solver",
                   ("precision", "solver", "stencil_order", "interface_eps", "dt_pin", "dt_min_cell"),
                   ("snap", "pec_occupancy_model", "adi_cfl_factor"))
    if solver["solver"] != "yee" or "adi_cfl_factor" in solver:
        raise _refuse(f"solver={solver['solver']!r}", "Meep is an explicit Yee solver; another time integrator "
                      "would be a different numerical scheme")
    if int(_num(solver["stencil_order"], "solver.stencil_order")) != 2:
        raise _refuse(f"stencil_order={solver['stencil_order']!r}",
                      "the (2,4) stencil is rfx-specific; Meep is second order, with a different dispersion relation")
    if solver["interface_eps"] != "sampled":
        raise _refuse(f"interface_eps={solver['interface_eps']!r}",
                      "the rfx non-uniform dual-cell interface rule has no Meep counterpart")
    if solver["dt_pin"] is not None:
        raise _refuse('Simulation(dt=...) (a pinned step)',
                      'on a uniform mesh rfx admits a pin only for conformal_pec="cut_cell_floor", a cut-cell PEC '
                      'model Meep does not have')
    if solver["dt_min_cell"] is not None:
        raise _refuse(f"dt_min_cell={solver['dt_min_cell']!r}",
                      "a minimum-cell floor changes rfx's time step, which this projection keeps equal to the uniform "
                      "3-D step it gives Meep")

    unit, resolution, unit_rule = _unit(dx_m, unit_m)
    tokens, pads, n_cells, periodic, notes, grid, continue_conductors = _plan_boundary(document, extent, dx_m, freq_max)
    pad_lo = tuple(pads[f"{axis}_lo"] for axis in _AXES)
    pad_hi = tuple(pads[f"{axis}_hi"] for axis in _AXES)
    box = (tuple(-p * dx_m / unit for p in pad_lo),
           tuple((n + p) * dx_m / unit for n, p in zip(n_cells, pad_hi)))

    excitations = _keys(document["excitations"], "excitations",
                        ("soft_sources", "tfsf") + tuple(key for key, _, _ in _REFUSED_EXCITATIONS))
    for key, construct, reason in _REFUSED_EXCITATIONS:
        if _list(excitations[key], f"excitations.{key}"):
            raise _refuse(construct, reason)
    if excitations["tfsf"] is not None:
        raise _refuse("add_tfsf_source(...)",
                      "rfx's TFSF is a 1-D auxiliary-grid plane wave with its margin in cells; Meep has no TFSF "
                      "box, and a planewave current sheet is a different excitation")
    sources, source_notes = _plan_sources(excitations, grid=grid, unit_m=unit)
    if not sources:
        raise _refuse("a design with no soft source",
                      "with every port family refused, nothing would excite the fields")

    observables = _keys(document["observables"], "observables",
                        ("probes", "dft_planes", "flux_monitors", "ntff"), ("current_moments",))
    if _list(observables["dft_planes"], "observables.dft_planes"):
        raise _refuse("add_dft_plane_probe(...)",
                      "rfx's plane probe records one raw Yee component on its own index crop; Meep's dft fields "
                      "interpolate to voxel centres unless yee_grid=True, and the crop is in array indices")
    if observables.get("current_moments") is not None:
        raise _refuse("add_current_moment_monitor(...)",
                      "the monitor reduces rfx's own Yee-edge current to block moments in the time loop; Meep "
                      "computes nothing like it")
    probes, fluxes, near2far, observable_notes = _plan_observables(
        observables, freq_max=freq_max, extent=extent, grid=grid, unit_m=unit, n_cells=n_cells, box=box,
        periodic=periodic)
    if not (probes or fluxes or near2far):
        raise _refuse("a design with no probe, flux monitor or NTFF box", "the run would measure nothing")

    geometry = _list(document["geometry"], "geometry")
    used: set[str] = {str(entry["material_name"]) for entry in geometry
                      if isinstance(entry, dict) and isinstance(entry.get("material_name"), str)}
    media, media_notes = _plan_media(document, used, unit)
    objects, geometry_notes = _plan_geometry(document, media, grid=grid, unit_m=unit, tokens=tokens,
                                             n_cells=n_cells, continue_conductors=continue_conductors)

    portable = {"boundary", "solver"}
    marked: list[str] = []
    for index, entry in enumerate(_list(document["non_portable"], "non_portable")):
        note = _keys(entry, f"non_portable[{index}]", ("path", "reason"))
        if note["path"] not in portable:
            raise _refuse(f"non_portable path {note['path']!r}",
                          "the document marks this section rfx-only and the emitter has no handling for it")
        marked.append(f"[non_portable] the document marks {note['path']!r} rfx-specific ({note['reason']}); "
                      "this emitter read that section key by key as itemised here.")

    if n_timesteps is not None and num_periods is not None:
        raise _refuse("both n_timesteps= and num_periods=", "they are two spellings of one run length; pass one")
    dt_s = COURANT * dx_m / C0
    if n_timesteps is not None:
        steps, run_rule = int(n_timesteps), f"n_timesteps={int(n_timesteps)} passed to the emitter"
    else:
        periods = DEFAULT_NUM_PERIODS if num_periods is None else float(num_periods)
        steps = steps_for_periods(dt_s, freq_max, periods)
        run_rule = f"num_periods={periods!r} at freq_max={freq_max:.6e} Hz (rfx's steps_for_periods at the same dt)"
    if steps <= 0:
        raise _refuse(f"a run of {steps} steps", "the step count must be positive")
    model = refuse_what_rfx_refuses(document, grid)
    declared = tuple(media[name] for name in sorted(media))
    emitted, geometry, block_count = realize_yee(model, objects, declared, unit, FIELD_UNIT_V_PER_M)

    layers = tuple((face[0], face[2:], pads[face] * dx_m / unit) for face in sorted(pads)
                   if tokens[face] == "cpml")
    notes = [
        f"[units] a = {unit!r} m = {resolution} * dx, chosen as {unit_rule}; resolution = a/dx = {resolution}, so "
        f"a Meep pixel is rfx's dx = {dx_m!r} m. Lengths are metres/a, frequencies f*a/c in c/a, times t*c/a in "
        f"a/c. Fields are in units of {FIELD_UNIT_V_PER_M!r} V/m (E) and of that over Z0 (H).",
        "[grid] the cell is the realized rfx grid: per axis (pad_lo, n_cells, pad_hi) = " + ", ".join(
            f"{axis}:({pad_lo[i]}, {n_cells[i]}, {pad_hi[i]})" for i, axis in enumerate(_AXES))
        + f"; the clear extent is {tuple(n * dx_m for n in n_cells)} m for the declared {extent} m (walls round "
        "to whole cells). Meep lays an axis of N pixels from floor(N/2) pixels below geometry_center, so "
        "geometry_center is the low wall plus floor(N/2) pixels (half a pixel below the midpoint when N is odd); "
        "that puts rfx's origin on Meep's lattice, so both Yee lattices share their nodes.",
        f"[time step] Courant = 0.99/sqrt(3) = {COURANT!r} makes Meep's dt = Courant*dx/c = {dt_s!r} s, rfx's "
        "uniform 3-D step.",
        *notes,
        *media_notes,
        "[materials] E uses the four-cell means of eps_r, sigma and chi3, and the occupied fraction of each pole. "
        "H uses the harmonic mean of the two mu_r values. "
        "eps_r -> epsilon, mu_r -> mu, chi3 -> E_chi3 in the field unit above, "
        "sigma -> D_conductivity = sigma*a/(c*eps0*eps_r), sigma >= the PEC threshold -> mp.metal, "
        "Lorentz pole -> LorentzianSusceptibility("
        "frequency=omega_0/2pi, gamma=2*delta/2pi, sigma=kappa/omega_0^2), Drude pole -> DrudeSusceptibility("
        "frequency=omega_p/2pi, gamma=2*delta/2pi, sigma=1). Frequencies are in c/a. "
        "rfx's e^{+jwt} and Meep's e^{-iwt} give "
        "conjugate eps(w), the same medium. The Kerr and pole updates are each solver's own discretisation.",
        f"[averaging] eps_averaging=False. {block_count} correction blocks give Meep rfx's E and H values "
        "at object surfaces and other Yee points where the painted medium differs.",
        "[paint order] Dielectrics, corrections, then metal. Where a metal primitive would change a free edge "
        "or a magnetic face, metal blocks preserve the PEC edge mask. "
        "run(subpixel_smoothing=...) is absent from the document. "
        f"pec_occupancy_model={solver.get('pec_occupancy_model', 'edge_keep')!r} controls "
        "forward(pec_occupancy_override=...) and has no effect on declared metal.",
        *geometry_notes,
        "[source] each soft current source is an mp.Source at its rfx Ex/Ey/Ez edge carrying rfx's own waveform: "
        "mp.CustomSource(src_func=source_current(kind, params)), where rfx_waveform in this script is rfx's "
        "GaussianPulse (the charge-free differentiated Gaussian with its near-start series and 50-tau clips), "
        "ModulatedGaussian or CWSource written out in closed form. rfx adds E += Cb*I(n*dt)/dV after the E update "
        "of step n (I in A*m sampled at t = n*dt, Cb = (dt/eps0)/(eps_r + sigma*dt/(2*eps0)), dV = dx^3); Meep's "
        "update of step n subtracts D -= dt*cndinv*J with J sampled at (n + 1/2)*dt (calc_sources(time() + dt/2) "
        "before step_source). So src_func(t) = I((t - dt/2)*a/c), a half-step shift with dt = Courant/resolution "
        f"in a/c, and amplitude = -Z0/(field unit * a^2) = {-Z0_OHM / (FIELD_UNIT_V_PER_M * unit ** 2)!r} per A*m: "
        "Meep multiplies a point source's amplitude by resolution^3 (one over the pixel volume dV) and its E is "
        "D/eps, so both add the same Cb*I/dV and a positive rfx current raises E in both; on a conducting or "
        "dispersive edge both enter the current where they enter curl H. start_time=0 and end_time=1e20 (Meep's "
        "never): rfx samples its waveform over the whole run with no end truncation, and the same step count ends "
        "both. The script evaluates the waveform in float64; rfx samples it at its precision (float32 by default).",
        *source_notes,
        "[probes] each point probe records its component at its exact rfx Yee location after every step, as rfx "
        "does; H samples lie half a step before E in both leapfrogs.",
        "[flux] add_flux at the rfx node plane, the rfx window snapped to cell edges, with decimation_factor=1 so "
        "the DFT sums every step as rfx's does. Meep's flux interpolates E and H to voxel centres with its own "
        "edge weights, and its DFT normalisation and units are Meep's: compare flux ratios, not absolute flux.",
        *observable_notes,
        f"[run length] {steps} steps from {run_rule}. Run control is a run() argument, not design state; with the "
        "same dt the same step count is the same record length. The script carries no settling witness.",
        f"[precision] rfx precision={solver['precision']!r}; Meep computes in its build's floating point. snap="
        f"{solver.get('snap', 'strict')!r} is rfx's admission rule on declared sizes, applied here as run() applies "
        "it when it builds the grid and prepares the solve: under 'strict' a design rfx refuses, such as a wall axis "
        "or a PEC volume whose realized extent misses the declared one by more than 1 %, is refused with rfx's "
        "reason; under 'declared' rfx accepts it with a warning, and the walls and Blocks above are the cells rfx "
        "realizes. The realized cell counts above are what both solvers grid.",
        "[allow_in_absorber] the flag only admits a probe or source inside rfx's pad; it changes no field.",
    ]
    notes += marked
    return MeepPlan(
        rfx_version=str(document["rfx_version"]), schema=schema, dx_m=dx_m, unit_m=unit, resolution=resolution,
        n_cells=n_cells, pad_lo=pad_lo, pad_hi=pad_hi, periodic_axes=periodic,
        cell_size=tuple(b - a for a, b in zip(*box)),
        geometry_center=tuple(a + ((lo + n + hi) // 2) / resolution
                              for a, lo, n, hi in zip(box[0], pad_lo, n_cells, pad_hi)),
        courant=COURANT, dt_s=dt_s, pml=layers, k_point=(0.0, 0.0, 0.0) if periodic else None,
        media=emitted, objects=objects, geometry=geometry,
        sources=sources, probes=probes,
        fluxes=fluxes, near2far=near2far, n_timesteps=steps,
        approximations=tuple(notes))



def emit_meep_script(
    document: dict,
    *,
    n_timesteps: int | None = None,
    num_periods: float | None = None,
    unit_m: float | None = None,
) -> str:
    """Project a ``rfx-design-ir/v2`` document onto a runnable Meep script.

    Emission rebuilds the design with rfx's importer, builds rfx's grid and
    prepares rfx's solve once, as ``run()`` does before stepping: one eager
    assembly of the material arrays on the grid.  rfx's builder, assembly
    and realization warnings are raised again here.

    Parameters
    ----------
    document
        A document from :func:`rfx.interop.design_to_dict`.
    n_timesteps, num_periods
        Run length, not design state; pass at most one.  The default is
        ``DEFAULT_NUM_PERIODS`` periods of ``freq_max`` at rfx's time step.
    unit_m
        Meep's length unit in metres; it must hold a whole number of cells.
        By default the smallest power of ten metres that does, else ``dx``.

    Returns
    -------
    str
        A self-contained Python script; running it needs Meep and numpy.
        Meep's own averaging is off: blocks carry rfx's realized E and H
        values at interfaces and where the painted medium differs. The
        exporter checks the last object at each Yee point, including
        periodic seams and absorber pads.

    Raises
    ------
    UnsupportedDesignFeature
        For every construct without a one-to-one Meep counterpart, naming it
        and the reason, and for a design that rfx's ``run()`` refuses when it
        builds the grid, prepares the solve or admits its dispatch. Export
        also applies rfx's cell Courant check.
    """
    plan = plan_meep_projection(document, n_timesteps=n_timesteps, num_periods=num_periods, unit_m=unit_m)
    return render_meep_script(plan, MEEP_EMITTER_VERSION)
