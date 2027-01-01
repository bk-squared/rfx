"""Project a ``rfx-design-ir/v2`` design document onto an HFSS (PyAEDT) model script.

``emit_hfss_script(document)`` is text in, text out: it needs no AEDT, no
licence and no ``Simulation``. The returned script uses PyAEDT 1.4.0
(``ansys.aedt.core.Hfss``) to attach to a running AEDT 2026 R1 session
(host and port from ``--host``/``--port`` or ``HFSS_AEDT_HOST``/
``HFSS_AEDT_PORT``), builds the model, solves one driven-modal setup, exports
the S-matrix as ``s_parameters.sNp`` (real/imaginary) and each port's far field
as ``.ffd``, writes ``run.json`` and releases the session without closing AEDT.

Mapped one to one
    lengths in mm (metres times 1e3); ``pec`` faces as PerfectE, ``pmc`` as
    PerfectH; eps_r, mu_r and sigma as permittivity, permeability and
    conductivity; conductivity at or above 1e6 S/m as HFSS's pec; boxes,
    cylinders and spheres as native solids; PEC sheets as covered rectangles
    with PerfectE; lumped and wire ports as lumped ports with their
    integration line between rfx's realized nodes, along +component; rfx's
    conformal walls as PEC boxes, with no radiation boundary on their
    footprint on an open face; the band as the setup's sweep; ``freqs_hz``
    as a discrete sweep.

Approximated, each listed in the script's header
    CPML faces as a radiation boundary (first-order ABC) on the same
    faces; waveguide and microstrip ports as wave ports on the domain face
    behind them, de-embedded to rfx's reference plane; the NTFF box as an
    infinite sphere at the requested frequencies; rfx's grid and solver
    controls are not carried.

Refused, with the reason in the raise
    Drude and Lorentz poles (PyAEDT exposes no model of that form); a
    conductivity between 1e5 and 1e6 S/m (HFSS does not solve inside such a
    solid by default, and the switch was not confirmed); resistive sheets (the
    impedance-sheet call was not confirmed); and everything
    ``_commercial_plan.plan_document`` refuses for both tools.
"""

from __future__ import annotations

import pprint
from dataclasses import dataclass
from typing import Any, Sequence

from rfx.interop.emitters._commercial import (
    AXES,
    FACES,
    TOL_MM,
    CommercialPlan,
    Reader,
    SheetPlan,
    clearance_lines,
    header,
    linear_samples,
    run_record,
    triple,
)
from rfx.interop.emitters._commercial_plan import plan_document

HFSS_EMITTER_VERSION = "rfx-hfss-emitter/v1"

_TARGET = "Ansys Electronics Desktop 2026 R1 (HFSS driven modal) through PyAEDT 1.4.0"
_SOLVE_INSIDE_LIMIT = 1.0e5
_SWEEP_TYPES = ("Interpolating", "Fast", "Discrete")
_FACE_BOUNDARY = {"absorbing": "radiation", "pec": "pec", "pmc": "pmc"}


@dataclass(frozen=True)
class HFSSTile:
    """A rectangle on a domain face that carries that face's boundary."""

    name: str
    kind: str
    points: tuple[tuple[float, float, float], ...]


@dataclass(frozen=True)
class HFSSPlan:
    common: CommercialPlan
    materials: tuple[dict[str, Any], ...]
    tiles: tuple[HFSSTile, ...]
    approximations: tuple[str, ...]


def plan_hfss_projection(document: Any) -> HFSSPlan:
    """Plan the HFSS model for *document*; raise ``UnsupportedDesignFeature`` on anything not carried."""
    rd = Reader("HFSS")
    common = plan_document(document, "HFSS")
    materials = []
    for m in sorted(common.materials.values(), key=lambda item: item.name):
        if m.is_pec:
            continue
        if m.drude is not None:
            raise rd.refuse(
                f"material {m.name!r} with a Drude pole",
                "PyAEDT 1.4 exposes no Drude material model (its material fits "
                "are of other forms), so the form is not the same",
            )
        if m.sigma >= _SOLVE_INSIDE_LIMIT:
            raise rd.refuse(
                f"material {m.name!r} with sigma={m.sigma!r} S/m",
                "rfx solves inside it as a lossy dielectric (below its 1e6 S/m PEC "
                "threshold); HFSS by default does not solve inside a solid above "
                "1e5 S/m, and the PyAEDT switch for that was not confirmed from vendor documentation",
            )
        materials.append({
            "name": m.ident, "permittivity": m.eps_r, "permeability": m.mu_r, "conductivity": m.sigma,
        })
    for sheet in common.sheets:
        if sheet.resistance_ohm is not None:
            raise rd.refuse(
                f"{sheet.source} resistive sheet ({sheet.rule})",
                "the PyAEDT impedance-boundary call on a sheet inside the model "
                "was not confirmed from vendor documentation, nor that HFSS treats it as a "
                "two-sided resistive sheet",
            )
    approx = list(common.approximations)
    if common.absorbing_faces():
        approx.append(
            "absorber: HFSS's radiation boundary is a first-order absorbing "
            "boundary condition; its reflection grows at oblique incidence and "
            "close to radiators, where rfx's CPML absorbs better"
        )
    for port in common.ports:
        if port.family == "lumped":
            width_axis = port.width_axis
            assert width_axis is not None
            approx.append(
                f"lumped port {port.number}: HFSS lumped port on a rectangle "
                f"{port.width!r} mm wide along {AXES[width_axis]} (one rfx cell) "
                "spanning the two endpoints, integration line start to stop"
            )
        else:
            approx.append(
                f"port {port.number}: HFSS de-embeds {port.deembed!r} mm with a "
                "positive deembed distance, read as moving the reference plane "
                "into the model (observed usage; PyAEDT documents only the unit)"
            )
    return HFSSPlan(common=common, materials=tuple(materials), tiles=_tiles(common), approximations=tuple(approx))


def _tiles(common: CommercialPlan) -> tuple[HFSSTile, ...]:
    """Each domain face's boundary as rectangles cut around its port sheets, around metal sheets that lie in an
    absorbing or magnetic face, and, on an absorbing face, around the footprint of rfx's conformal PEC walls. HFSS
    keeps one boundary per rectangle, so one over metal would hide it."""
    out = []
    for face in FACES:
        axis = AXES.index(face[0])
        u, v = [a for a in range(3) if a != axis]
        plane = 0.0 if face.endswith("min") else common.domain[axis]
        holes = [(h.lo, h.hi) for h in (p.sheet() for p in common.ports if p.face == face)]
        if common.faces[face] == "absorbing":
            holes += [(s.lo, s.hi) for s in common.solids
                      if s.wall and s.lo[axis] - TOL_MM <= plane <= s.hi[axis] + TOL_MM]
        if common.faces[face] != "pec":
            holes += [(s.lo, s.hi) for s in common.sheets if s.normal == axis and abs(s.lo[axis] - plane) <= TOL_MM]
        cuts_u = sorted({0.0, common.domain[u]} | {h[0][u] for h in holes} | {h[1][u] for h in holes})
        cuts_v = sorted({0.0, common.domain[v]} | {h[0][v] for h in holes} | {h[1][v] for h in holes})
        count = 0
        for u0, u1 in zip(cuts_u, cuts_u[1:]):
            for v0, v1 in zip(cuts_v, cuts_v[1:]):
                if u1 - u0 <= TOL_MM or v1 - v0 <= TOL_MM:
                    continue
                mu, mv = 0.5 * (u0 + u1), 0.5 * (v0 + v1)
                if any(h[0][u] <= mu <= h[1][u] and h[0][v] <= mv <= h[1][v] for h in holes):
                    continue
                lo = [0.0, 0.0, 0.0]
                hi = [0.0, 0.0, 0.0]
                lo[axis] = hi[axis] = plane
                lo[u], hi[u], lo[v], hi[v] = u0, u1, v0, v1
                sheet = SheetPlan(f"rfxbnd_{face}_{count}", face, axis, triple(lo), triple(hi))
                out.append(HFSSTile(sheet.ident, _FACE_BOUNDARY[common.faces[face]],
                                    tuple(triple(p) for p in sheet.corners())))
                count += 1
    return tuple(out)


def _solids(common: CommercialPlan) -> list[dict[str, Any]]:
    out = []
    for s in common.solids:
        material = "pec" if s.is_pec else common.materials[s.material].ident
        item: dict[str, Any] = {"name": s.ident, "kind": s.kind, "material": material, "source": s.source}
        center, axis, height = s.center, s.axis, s.height
        if s.kind == "box":
            item.update(origin=list(s.lo), sizes=[s.hi[a] - s.lo[a] for a in range(3)])
        elif s.kind == "cylinder":
            assert center is not None and axis is not None and height is not None
            base = list(center)
            base[axis] -= height / 2.0
            item.update(axis="XYZ"[axis], base=base, radius=s.radius, height=height)
        else:
            assert center is not None
            item.update(center=list(center), radius=s.radius)
        out.append(item)
    return out


def _ports(common: CommercialPlan) -> list[dict[str, Any]]:
    out = []
    for p in common.ports:
        line_start, line_stop = p.line_start, p.line_stop
        assert line_start is not None and line_stop is not None
        out.append({
            "family": p.family, "name": p.name, "sheet": f"{p.name}_sheet",
            "points": [list(c) for c in p.sheet().corners()],
            "line": [list(line_start), list(line_stop)],
            "impedance": 50.0 if p.impedance_ohm is None else p.impedance_ohm,
            "renormalize": p.family != "waveguide", "deembed": p.deembed, "mode": p.mode,
        })
    return out


def _sweep(rd: Reader, common: CommercialPlan, freqs_hz, sweep_points: int | None, sweep_type: str):
    if sweep_type not in _SWEEP_TYPES:
        raise rd.refuse(f"sweep_type={sweep_type!r}", f"expected one of {_SWEEP_TYPES}")
    if freqs_hz is not None:
        requested = sorted({rd.finite(float(f), "freqs_hz") for f in freqs_hz})
        if not requested or requested[0] <= 0.0:
            raise rd.refuse("freqs_hz", "expected positive frequencies in Hz")
        return {"name": "rfx_points", "kind": "discrete", "freqs_ghz": [f / 1.0e9 for f in requested],
                "freqs_hz": requested}, requested[-1]
    if common.band_hz is None:
        raise rd.refuse(
            "the frequency band",
            "no excited port carries a Gaussian waveform and no waveguide port "
            "defines a report grid to set it; pass freqs_hz",
        )
    lo, hi = common.band_hz
    report = common.report_freqs_hz
    on_report = None if report is None else linear_samples(report, lo, hi)
    points = int(sweep_points) if sweep_points is not None else on_report or 201
    if points < 2 or hi <= lo:
        raise rd.refuse("the sweep", f"band {lo!r}..{hi!r} Hz with {points!r} points is no sweep")
    basis = ("sweep_points" if sweep_points is not None else
             "rfx's waveguide report grid lies on these points" if on_report is not None else
             "default" if report is None else "rfx's waveguide report grid lies on no linear grid of this range")
    return {"name": "rfx_sweep", "kind": sweep_type.lower(), "sweep_type": sweep_type,
            "start_ghz": lo / 1.0e9, "stop_ghz": hi / 1.0e9, "points": points, "points_basis": basis,
            "frequency_range_hz": [lo, hi], "rfx_report_freqs_hz": None if report is None else list(report)}, hi


def emit_hfss_script(
    document: Any,
    *,
    freqs_hz: Sequence[float] | None = None,
    sweep_points: int | None = None,
    sweep_type: str = "Interpolating",
    adaptive_freq_hz: float | None = None,
    max_passes: int = 20,
    max_delta_s: float = 0.02,
    farfield_step_deg: float = 5.0,
) -> str:
    """Return a PyAEDT 1.4 script that builds, solves and exports *document* in HFSS.

    ``freqs_hz`` (Hz) makes the S sweep discrete at exactly those points.
    Without it, waveguide ports report on rfx's own grid (their ``freqs``,
    else linspace(freq_max/10, freq_max, n_freqs)) and other ports on the band
    of the excited ports' waveforms (f0 -/+ bandwidth*f0), as a ``sweep_type``
    sweep of ``sweep_points`` points (by default the count that puts rfx's
    grid on the sweep, else 201). The
    mesh adapts at ``adaptive_freq_hz`` (default: the highest frequency asked
    for) until max |dS| <= ``max_delta_s`` or ``max_passes`` passes.
    """
    rd = Reader("HFSS")
    plan = plan_hfss_projection(document)
    common = plan.common
    if not common.ports:
        raise rd.refuse(
            "a design with no port",
            "the script's results are the S-matrix and per-port far fields; with no port HFSS excites nothing",
        )
    sweep, top = _sweep(rd, common, freqs_hz, sweep_points, sweep_type)
    farfield = None
    if common.farfield is not None:
        top = max(top, max(common.farfield.freqs_hz))
        farfield = {
            "sweep": "rfx_farfield", "sphere": "rfx_sphere",
            "freqs_hz": list(common.farfield.freqs_hz),
            "freqs_ghz": [f / 1.0e9 for f in common.farfield.freqs_hz],
            "step_deg": float(farfield_step_deg),
            "angular_grid": f"theta 0..180 deg, phi 0..360 deg, step {farfield_step_deg!r} deg (infinite sphere)",
            "origin": "global origin (0, 0, 0) mm, the rfx domain corner; the rfx NTFF box is not used",
            "phase_convention": "HFSS's exp(+j omega t), not confirmed from vendor documentation",
            "source": "export_element_pattern: each port alone at 1 W incident, 0 deg, the others "
                      "matched (PyAEDT's element-pattern convention, not confirmed from vendor documentation)",
            "sweep_kind": "discrete single points, fields saved",
            "ntff_box_mm": [list(common.farfield.lo), list(common.farfield.hi)],
        }
    adapt = float(adaptive_freq_hz) if adaptive_freq_hz is not None else top
    setup = {"name": "Setup", "frequency_ghz": adapt / 1.0e9, "max_passes": int(max_passes),
             "max_delta_s": float(max_delta_s)}
    record = run_record(common, HFSS_EMITTER_VERSION, plan.approximations)
    record.update({
        "tool": _TARGET, "sweep": sweep, "setup": setup, "far_field_request": farfield,
        "touchstone_request": {
            "file": f"s_parameters.s{len(common.ports)}p", "format": "RI (real, imaginary)",
            "frequency_unit": "as the option line states",
            "port_order": [p.name for p in common.ports],
            "reference": "per port, as the port records state (lumped and microstrip: "
                         "renormalized to their impedance; waveguide: modal power waves)",
        },
    })
    explicit = "freqs_hz" in sweep
    low = sweep["freqs_hz"][0] if explicit else sweep["frequency_range_hz"][0]
    scope = [
        ("meshing", f"HFSS adaptive tetrahedral mesh refined at {adapt!r} Hz until max |dS| <= "
                    f"{max_delta_s!r} or {int(max_passes)} passes; rfx's grid is not carried."),
        ("port model", _port_model(common)),
        ("absorber", "HFSS radiation boundary on the faces rfx absorbs ("
                     + (", ".join(common.absorbing_faces()) or "none")
                     + "); rfx uses CPML layers outside the same faces. Clearance from the "
                     "structure's bounding box: " + ("; ".join(clearance_lines(common, low)) or "no open face")
                     + ". rfx's absorber pads continue the outermost cells' material, so a structure "
                     "reaching an open face runs on into rfx's absorber; HFSS's first-order radiation "
                     "boundary on a face cut by a dielectric is not that continuation."),
        ("solver method", "HFSS frequency-domain FEM (driven modal), sweep " + sweep["kind"]
                          + "; rfx: Yee FDTD in time on its grid, S by DFT."),
        ("interface treatment", "tetrahedra conform to every material boundary (no averaging); rfx: "
                                f"interface_eps={common.solver.get('interface_eps')!r}, "
                                f"snap={common.solver.get('snap')!r}, "
                                f"pec_occupancy_model={common.solver.get('pec_occupancy_model')!r}."),
    ]
    if explicit:
        sweep_text = f"S sweep '{sweep['name']}': discrete, solved at each of {sweep['freqs_hz']} Hz"
    else:
        method = "solves each point" if sweep["kind"] == "discrete" else "fits S between solved points"
        sweep_text = (f"S sweep '{sweep['name']}': {sweep['sweep_type']} over {sweep['frequency_range_hz']} Hz, "
                      f"{sweep['points']} points ({sweep['points_basis']}). HFSS {method}.")
    settings = [
        sweep_text,
        f"Touchstone: s_parameters.s{len(common.ports)}p, RI, port order "
        + ", ".join(f"{p.number}={p.name}" for p in common.ports) + ". The option line carries one "
        "R, which does not describe per-port references (wave ports on a waveguide give "
        "generalized S referred to their modes); run.json records each port's reference.",
    ]
    if farfield is not None:
        settings.append(f"far field: discrete sweep 'rfx_farfield' at {farfield['freqs_hz']} Hz with fields, "
                        f"infinite sphere step {farfield_step_deg!r} deg, one .ffd per port")
    head = header(common, emitter=HFSS_EMITTER_VERSION, target=_TARGET, scope=scope,
                  settings=settings, approximations=plan.approximations)
    data = {
        "MATERIALS": list(plan.materials), "DOMAIN": list(common.domain), "SOLIDS": _solids(common),
        "SUBTRACTIONS": [(s.ident, list(s.owners)) for s in common.solids if s.owners],
        "PEC_SHEETS": [{"name": s.ident, "source": s.source, "points": s.corners()} for s in common.sheets],
        "TILES": [{"name": t.name, "kind": t.kind, "points": [list(p) for p in t.points]} for t in plan.tiles],
        "PORTS": _ports(common), "SETUP": setup, "SWEEP": sweep, "FARFIELD": farfield,
        "TOUCHSTONE_NAME": record["touchstone_request"]["file"], "RUN_RECORD": record,
    }
    body = [head, "", "import argparse", "import json", "import os", "import sys",
            "from pathlib import Path", "", f"EMITTER_VERSION = {HFSS_EMITTER_VERSION!r}"]
    body.extend(f"{key} = {pprint.pformat(value, width=100)}" for key, value in data.items())
    return "\n".join(body) + "\n" + _RUNNER


def _port_model(common: CommercialPlan) -> str:
    if common.family == "lumped":
        return ("HFSS lumped ports on one-cell-wide rectangles between rfx's realized nodes, "
                "the integration line from the lower to the upper along +component as rfx "
                "orients every port whatever the sign of its extent (an end moves to the declared "
                "face of the one conductor rfx's staircase PEC puts in contact with its node), "
                "renormalized to each port's impedance; rfx drives one Yee edge (a wire port: a "
                "column of edges) with a source and a matched load. Every port is excited in "
                "turn; rfx's excite flags are in run.json.")
    if common.family == "waveguide":
        return ("HFSS wave ports on the domain face behind each rfx port, one mode from HFSS's "
                "2-D port solve, no renormalization (modal power waves), de-embedded to rfx's "
                "reported plane; rfx injects its mode profile at its source plane.")
    if common.family == "msl":
        return ("HFSS wave ports on the domain face behind each rfx microstrip port, 5 strip "
                "widths by 8 substrate heights, integration line ground to strip, renormalized "
                "to the port impedance and de-embedded to rfx's feed plane; rfx fits waves on "
                "its probe ladder.")
    return "no port"


_RUNNER = '''

def _arguments(argv):
    parser = argparse.ArgumentParser(description="Build, solve and export the rfx design in the runner's AEDT session.")
    parser.add_argument("--host", default=os.environ.get("HFSS_AEDT_HOST"))
    parser.add_argument("--port", type=int, default=os.environ.get("HFSS_AEDT_PORT"))
    parser.add_argument("--output-dir", default=os.environ.get("HFSS_OUTPUT_DIR", "."))
    parser.add_argument("--cores", type=int, default=4)
    args = parser.parse_args(argv)
    if not args.host or args.port is None:
        parser.error("the runner's AEDT host and port are required: --host/--port or HFSS_AEDT_HOST/HFSS_AEDT_PORT")
    return args


def _write_json(path, payload):
    path.write_text(json.dumps(payload, indent=1, sort_keys=True, default=str) + "\\n")


def _check(made, what):
    if made is None or made is False:
        raise RuntimeError("HFSS did not create " + what)
    return made


def _head(path, limit):
    lines = []
    with path.open(errors="replace") as handle:
        for line in handle:
            lines.append(line.rstrip("\\n"))
            if len(lines) >= limit:
                break
    return lines


def _sheet(app, name, points):
    return _check(app.modeler.create_polyline(points, cover_surface=True, close_surface=True, name=name), name)


def _build(app):
    app.modeler.model_units = "mm"
    for item in MATERIALS:
        material = _check(app.materials.add_material(item["name"]), item["name"])
        material.permittivity = item["permittivity"]
        material.permeability = item["permeability"]
        material.conductivity = item["conductivity"]
        material.dielectric_loss_tangent = 0.0
        material.update()
    _check(app.modeler.create_box([0.0, 0.0, 0.0], DOMAIN, name="rfx_domain", material="vacuum"), "rfx_domain")
    for item in SOLIDS:
        if item["kind"] == "box":
            made = app.modeler.create_box(item["origin"], item["sizes"], name=item["name"], material=item["material"])
        elif item["kind"] == "cylinder":
            made = app.modeler.create_cylinder(item["axis"], item["base"], item["radius"], item["height"],
                                               num_sides=0, name=item["name"], material=item["material"])
        else:
            made = app.modeler.create_sphere(item["center"], item["radius"], name=item["name"],
                                             material=item["material"])
        _check(made, item["name"])
    for blank, tools in SUBTRACTIONS:
        if not app.modeler.subtract(blank, tools, keep_originals=True):
            raise RuntimeError("HFSS did not subtract " + repr(tools) + " from " + blank)
    for item in PEC_SHEETS:
        _sheet(app, item["name"], item["points"])
    if PEC_SHEETS:
        _check(app.assign_perfecte_to_sheets([item["name"] for item in PEC_SHEETS], name="rfx_pec_sheets"),
               "rfx_pec_sheets")
    groups = {}
    for item in TILES:
        _sheet(app, item["name"], item["points"])
        groups.setdefault(item["kind"], []).append(item["name"])
    if "radiation" in groups:
        _check(app.assign_radiation_boundary_to_objects(groups["radiation"], name="rfx_radiation"), "rfx_radiation")
    if "pec" in groups:
        _check(app.assign_perfect_e(groups["pec"], name="rfx_pec_walls"), "rfx_pec_walls")
    if "pmc" in groups:
        _check(app.assign_perfect_h(groups["pmc"], name="rfx_pmc_walls"), "rfx_pmc_walls")
    for item in PORTS:
        _sheet(app, item["sheet"], item["points"])
        if item["family"] == "lumped":
            made = app.lumped_port(assignment=item["sheet"], create_port_sheet=False, integration_line=item["line"],
                                   impedance=item["impedance"], name=item["name"], renormalize=True)
        else:
            made = app.wave_port(assignment=item["sheet"], create_port_sheet=False, integration_line=item["line"],
                                 modes=1, impedance=item["impedance"], name=item["name"],
                                 renormalize=item["renormalize"], deembed=item["deembed"])
        _check(made, item["name"])


def _setup(app):
    _check(app.create_setup(name=SETUP["name"], setup_type="HFSSDriven",
                            Frequency=repr(SETUP["frequency_ghz"]) + "GHz",
                            MaximumPasses=SETUP["max_passes"], MaxDeltaS=SETUP["max_delta_s"]), SETUP["name"])
    if "freqs_hz" in SWEEP:
        made = app.create_single_point_sweep(setup=SETUP["name"], unit="GHz", freq=SWEEP["freqs_ghz"],
                                             name=SWEEP["name"], save_single_field=False, save_fields=False)
    else:
        made = app.create_linear_count_sweep(setup=SETUP["name"], unit="GHz", start_frequency=SWEEP["start_ghz"],
                                             stop_frequency=SWEEP["stop_ghz"], num_of_freq_points=SWEEP["points"],
                                             name=SWEEP["name"], save_fields=False, sweep_type=SWEEP["sweep_type"])
    _check(made, SWEEP["name"])
    if FARFIELD is not None:
        _check(app.create_single_point_sweep(setup=SETUP["name"], unit="GHz", freq=FARFIELD["freqs_ghz"],
                                             name=FARFIELD["sweep"], save_single_field=True, save_fields=True),
               FARFIELD["sweep"])
        _check(app.insert_infinite_sphere(definition="Theta-Phi", name=FARFIELD["sphere"], theta_start=0,
                                          theta_stop=180, theta_step=FARFIELD["step_deg"], phi_start=0,
                                          phi_stop=360, phi_step=FARFIELD["step_deg"], units="deg"),
               FARFIELD["sphere"])


def _touchstone(app, out):
    target = out / TOUCHSTONE_NAME
    app.osolution.ExportNetworkData("", [SETUP["name"] + ":" + SWEEP["name"]], 3, str(target), ["all"],
                                    False, 50, "S", -1, 1, 15, False, False, False)
    if not target.is_file():
        raise RuntimeError("HFSS wrote no " + TOUCHSTONE_NAME)
    lines = _head(target, 400)
    option = [line.strip() for line in lines if line.strip().startswith("#")]
    if not option or "RI" not in option[0].upper().split():
        raise RuntimeError("the Touchstone option line is not real/imaginary: " + repr(option[:1]))
    comments = [line for line in lines if line.strip().startswith("!")][:40]
    return {**RUN_RECORD["touchstone_request"], "option_line": option[0], "comments": comments}


def _far_fields(app, out):
    before = set(out.glob("*.ffd"))
    returned = app.export_element_pattern(frequencies=[repr(g) + "GHz" for g in FARFIELD["freqs_ghz"]],
                                          setup=SETUP["name"] + " : " + FARFIELD["sweep"],
                                          sphere=FARFIELD["sphere"], variations={}, element_name="far_field",
                                          output_dir=str(out))
    files = sorted(set(out.glob("*.ffd")) - before)
    if not files:
        raise RuntimeError("HFSS exported no .ffd far field: " + repr(returned))
    return {**FARFIELD, "returned": repr(returned),
            "files": {path.name: _head(path, 30) for path in files}}


def _side_export(record, key, call):
    try:
        record[key] = repr(call())
    except Exception as exc:
        record[key] = "not exported: " + repr(exc)


def main(argv=None):
    args = _arguments(argv)
    out = Path(args.output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    record_path = out / "run.json"
    record = dict(RUN_RECORD)
    record["stage"] = "attach"
    _write_json(record_path, record)
    from ansys.aedt.core import Hfss
    from ansys.aedt.core.generic.settings import settings
    settings.use_grpc_api = True
    settings.grpc_secure_mode = False
    app = None
    try:
        app = Hfss(project=str(out / "rfx_model.aedt"), design="rfx", solution_type="Modal", version="2026.1",
                   non_graphical=True, new_desktop=False, close_on_exit=False, machine=args.host,
                   port=int(args.port))
        record["stage"] = "build"
        _build(app)
        _setup(app)
        app.save_project()
        record["stage"] = "solve"
        _write_json(record_path, record)
        if not app.analyze_setup(name=SETUP["name"], cores=args.cores, tasks=1, use_auto_settings=False,
                                 blocking=True):
            raise RuntimeError("HFSS analysis of " + SETUP["name"] + " failed")
        app.save_project()
        record["stage"] = "export"
        record["touchstone"] = _touchstone(app, out)
        if FARFIELD is not None:
            record["far_field"] = _far_fields(app, out)
        _side_export(record, "convergence", lambda: app.export_convergence(
            setup=SETUP["name"], output_file=str(out / "convergence.prop")))
        _side_export(record, "mesh_stats", lambda: app.export_mesh_stats(
            setup=SETUP["name"], output_file=str(out / "mesh_stats.ms")))
        app.save_project()
        record["stage"] = "done"
    except BaseException as exc:
        record["error"] = repr(exc)
        raise
    finally:
        _write_json(record_path, record)
        if app is not None:
            app.release_desktop(close_projects=True, close_desktop=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
'''


__all__ = ["HFSS_EMITTER_VERSION", "HFSSPlan", "HFSSTile", "emit_hfss_script", "plan_hfss_projection"]
