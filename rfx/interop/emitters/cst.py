"""Project a ``rfx-design-ir/v2`` design document onto a CST Studio Suite model script.

``emit_cst_script(document)`` is text in, text out: it needs no CST, no licence
and no ``Simulation``. The returned script runs under CST Studio Suite 2026.0's
bundled Python on Linux. It opens a new Microwave Studio project, builds the
model through VBA history blocks, runs the time-domain solver, exports the
S-matrix as ``s_parameters.sNp`` (real/imaginary) and each port's far field as
``far_field_port<n>.ffs``, and writes ``run.json``.

Mapped one to one
    lengths in mm (metres times 1e3); ``pec`` faces as "electric", ``pmc`` as
    "magnetic"; eps_r, mu_r and sigma as Epsilon, Mu and Sigma; conductivity at
    or above 1e6 S/m as CST's PEC; a single Drude pole as CST's Drude model
    (EpsInfinity = eps_r, DispCoeff1Eps = sqrt(kappa) rad/s, DispCoeff2Eps =
    2*delta 1/s); boxes as bricks, cylinders as cylinders (x and y axes built
    along z and rotated 90 degrees about their centre); PEC sheets as covered
    curves of PEC; lumped and wire ports as discrete ports between rfx's realized
    nodes, along +component; rfx's conformal walls as PEC bricks; the band as
    the solver's frequency range.

Approximated, each listed in the script's header
    CPML/UPML faces as CST's open boundary at the same face; waveguide and
    microstrip ports as waveguide ports on the domain face behind them,
    de-embedded to rfx's reference plane; resistive thin conductors as ohmic
    sheets of the same frequency-flat Rs; the NTFF box as CST's broadband
    far-field monitor at the requested frequencies; rfx's grid and solver
    controls are not carried.

Refused, with the reason in the raise
    spheres (CST's Sphere properties were not confirmed from vendor
    documentation); Drude with sigma > 0 (Sigma is ignored under DispModelEps
    "Drude" in CST 2026.0, observed); and everything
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
    SolidPlan,
    clearance_lines,
    header,
    ident,
    linear_samples,
    run_record,
)
from rfx.interop.emitters._commercial_plan import plan_document

CST_EMITTER_VERSION = "rfx-cst-emitter/v1"

_TARGET = "CST Studio Suite 2026.0, bundled Python (cst.interface, cst.results), HF Time Domain"
_COMPONENT = "rfx"
_DOMAIN = "rfx_domain"
_DOMAIN_MATERIAL = "rfx__domain_vacuum"
_FARFIELD_MONITOR = "farfield (broadband)"
_OPEN = ("open", "expanded open")
_CLOSED = {"pec": "electric", "pmc": "magnetic"}


@dataclass(frozen=True)
class CSTMaterial:
    """One CST material: ``kind`` is "Normal", "Drude" or "Ohmic sheet"; values by VBA property."""

    name: str
    kind: str
    values: dict[str, float]


@dataclass(frozen=True)
class CSTPlan:
    common: CommercialPlan
    boundaries: dict[str, str]
    materials: tuple[CSTMaterial, ...]
    sheet_materials: dict[str, str]
    build_domain: bool
    auto_norm: bool
    norming_impedance: float
    full_deembedding: bool
    approximations: tuple[str, ...]


def plan_cst_projection(document: Any, *, open_boundary: str = "open") -> CSTPlan:
    """Plan the CST model for *document*; raise ``UnsupportedDesignFeature`` on anything not carried."""
    rd = Reader("CST")
    if open_boundary not in _OPEN:
        raise rd.refuse(f"open_boundary={open_boundary!r}", "expected 'open' or 'expanded open'")
    common = plan_document(document, "CST")
    approx = list(common.approximations)
    for solid in common.solids:
        if solid.kind == "sphere":
            raise rd.refuse(
                f"{solid.source} sphere",
                "CST's Sphere VBA properties were not confirmed from vendor documentation",
            )
    boundaries = {
        face: open_boundary if kind == "absorbing" else _CLOSED[kind]
        for face, kind in common.faces.items()
    }
    taken: set[str] = {_DOMAIN_MATERIAL}
    materials: list[CSTMaterial] = []
    for m in sorted(common.materials.values(), key=lambda item: item.name):
        taken.add(m.ident)
        if m.is_pec:
            continue
        if m.drude is None:
            materials.append(CSTMaterial(m.ident, "Normal", {"Epsilon": m.eps_r, "Mu": m.mu_r, "Sigma": m.sigma}))
            continue
        if m.sigma != 0.0:
            raise rd.refuse(
                f"material {m.name!r}: Drude pole with sigma={m.sigma!r} S/m",
                "Sigma is ignored under DispModelEps \"Drude\" in CST 2026.0 "
                "(observed, without a warning), so the conduction term would be lost",
            )
        omega_p, gamma = m.drude
        materials.append(CSTMaterial(m.ident, "Drude", {
            "Epsilon": m.eps_r, "Mu": m.mu_r, "EpsInfinity": m.eps_r,
            "DispCoeff1Eps": omega_p, "DispCoeff2Eps": gamma,
        }))
    sheet_materials: dict[str, str] = {}
    for sheet in common.sheets:
        if sheet.resistance_ohm is None:
            sheet_materials[sheet.ident] = "PEC"
            continue
        name = ident("rfx_rs", sheet.ident, taken)
        sheet_materials[sheet.ident] = name
        materials.append(CSTMaterial(name, "Ohmic sheet", {"R": sheet.resistance_ohm, "X": 0.0}))
    family = common.family
    auto_norm = family == "msl"
    norming = 50.0
    if auto_norm:
        impedances = sorted({p.impedance_ohm for p in common.ports if p.impedance_ohm is not None})
        if len(impedances) != 1:
            raise rd.refuse(
                f"microstrip ports with impedances {impedances}",
                "CST renormalizes every port to one NormingImpedance, while rfx "
                "renormalizes each microstrip port to its own impedance",
            )
        norming = impedances[0]
    full_deembedding = family == "msl" and any(p.deembed > TOL_MM for p in common.ports)
    build_domain = not any(_fills_domain(s, common.domain) for s in common.solids)
    if open_boundary == "expanded open" and common.absorbing_faces():
        approx.append(
            "absorber: 'expanded open' lets CST add its own space between the "
            "domain and its PML; that space is CST's choice and is not rfx's "
            "clearance, so the clearance stated below is a lower bound"
        )
    if full_deembedding:
        approx.append(
            "microstrip ports: CST de-embeds along the line with its port mode "
            "at every frequency (FullDeembedding True); rfx shifts the plane "
            "with the Kirschning-Jansen beta of the line"
        )
    return CSTPlan(
        common=common, boundaries=boundaries, materials=tuple(materials),
        sheet_materials=sheet_materials, build_domain=build_domain, auto_norm=auto_norm,
        norming_impedance=norming, full_deembedding=full_deembedding, approximations=tuple(approx),
    )


def _fills_domain(solid: SolidPlan, domain: Sequence[float]) -> bool:
    return solid.kind == "box" and all(
        abs(solid.lo[a]) <= TOL_MM and abs(solid.hi[a] - domain[a]) <= TOL_MM for a in range(3)
    )


def _q(text: Any) -> str:
    return '"' + str(text).replace('"', '""') + '"'


def _n(value: float) -> str:
    return _q(repr(float(value)))


def _pair(lo: float, hi: float) -> str:
    return f"{_n(lo)}, {_n(hi)}"


def _xyz(point: Sequence[float]) -> str:
    return ", ".join(_n(c) for c in point)


def _block(name: str, body: Sequence[str]) -> str:
    return "\n".join([f"With {name}"] + [f"    .{line}" for line in body] + ["End With"])


def _material(m: CSTMaterial, sheet_freq_ghz: float) -> str:
    v = m.values
    body = ["Reset", f"Name {_q(m.name)}", 'FrqType "all"']
    if m.kind == "Ohmic sheet":
        body += ['Type "Ohmic sheet"', f"OhmicSheetImpedance {_pair(v['R'], v['X'])}",
                 f"OhmicSheetFreq {_n(sheet_freq_ghz)}"]
    elif m.kind == "Drude":
        body += ['Type "Normal"', 'MaterialUnit "Frequency", "Hz"', f"Epsilon {_n(v['Epsilon'])}",
                 f"Mu {_n(v['Mu'])}", 'Sigma "0.0"', 'TanD "0.0"', 'DispModelEps "Drude"',
                 f"EpsInfinity {_n(v['EpsInfinity'])}", f"DispCoeff1Eps {_n(v['DispCoeff1Eps'])}",
                 f"DispCoeff2Eps {_n(v['DispCoeff2Eps'])}"]
    else:
        body += ['Type "Normal"', f"Epsilon {_n(v['Epsilon'])}", f"Mu {_n(v['Mu'])}",
                 f"Sigma {_n(v['Sigma'])}", 'TanD "0.0"', 'DispModelEps "None"']
    return _block("Material", body + ["Create"])


def _brick(name: str, material: str, lo: Sequence[float], hi: Sequence[float]) -> str:
    return _block("Brick", [
        "Reset", f"Name {_q(name)}", f"Component {_q(_COMPONENT)}", f"Material {_q(material)}",
        f"Xrange {_pair(lo[0], hi[0])}", f"Yrange {_pair(lo[1], hi[1])}",
        f"Zrange {_pair(lo[2], hi[2])}", "Create",
    ])


def _cylinder(solid: SolidPlan, material: str) -> str:
    center, height, radius = solid.center, solid.height, solid.radius
    assert center is not None and height is not None and radius is not None
    cx, cy, cz = center
    half = height / 2.0
    code = _block("Cylinder", [
        "Reset", f"Name {_q(solid.ident)}", f"Component {_q(_COMPONENT)}", f"Material {_q(material)}",
        'Axis "z"', f"OuterRadius {_n(radius)}", 'InnerRadius "0.0"', f"Xcenter {_n(cx)}",
        f"Ycenter {_n(cy)}", f"Zrange {_pair(cz - half, cz + half)}", 'Segments "0"', "Create",
    ])
    if solid.axis == 2:
        return code
    angle = ("0.0", "90.0", "0.0") if solid.axis == 0 else ("90.0", "0.0", "0.0")
    return code + "\n" + _block("Transform", [
        "Reset", f"Name {_q(_COMPONENT + ':' + solid.ident)}", 'Origin "Free"',
        f"Center {_xyz(center)}", "Angle " + ", ".join(_q(a) for a in angle),
        'MultipleObjects "False"', 'GroupObjects "False"', 'Repetitions "1"',
        'MultipleSelection "False"', 'Destination ""', 'Material ""', 'Transform "Shape", "Rotate"',
    ])


def _sheet(sheet: SheetPlan, material: str) -> str:
    curve = f"{sheet.ident}_outline"
    corners = sheet.corners()
    polygon = _block("Polygon3D", ["Reset", 'Name "rectangle"', f"Curve {_q(curve)}"]
                     + [f"Point {_xyz(p)}" for p in corners + corners[:1]] + ["Create"])
    cover = _block("CoverCurve", [
        "Reset", f"Name {_q(sheet.ident)}", f"Component {_q(_COMPONENT)}",
        f"Material {_q(material)}", f"Curve {_q(curve + ':rectangle')}", "Create",
    ])
    return f"Curve.NewCurve {_q(curve)}\n{polygon}\n{cover}"


def _port(plan: CSTPlan, port) -> str:
    if port.family == "lumped":
        return _block("DiscretePort", [
            "Reset", f'PortNumber "{port.number}"', 'Type "SParameter"',
            f"Impedance {_n(port.impedance_ohm)}", 'Voltage "1.0"', 'Current "1.0"',
            'Monitor "True"', 'Radius "0.0"', f'SetP1 "False", {_xyz(port.start)}',
            f'SetP2 "False", {_xyz(port.stop)}', 'InvertDirection "False"',
            'LocalCoordinates "False"', 'Wire ""', 'Position "end1"', "Create",
        ])
    shift = -port.deembed if port.deembed > TOL_MM else 0.0
    return _block("Port", [
        "Reset", f'PortNumber "{port.number}"', 'NumberOfModes "1"', 'AdjustPolarization "False"',
        'PolarizationAngle "0.0"', f"ReferencePlaneDistance {_n(shift)}", 'Coordinates "Free"',
        f"Orientation {_q(port.face)}", 'PortOnBound "True"', 'ClipPickedPortToBound "False"',
        f"Xrange {_pair(port.rect_lo[0], port.rect_hi[0])}",
        f"Yrange {_pair(port.rect_lo[1], port.rect_hi[1])}",
        f"Zrange {_pair(port.rect_lo[2], port.rect_hi[2])}", "Create",
    ])


def _history(plan: CSTPlan, band: tuple[float, float], samples: int, ff_samples: int | None,
             steady_state_db: float, max_pulse_widths: int, steps_per_wave: int | None) -> list[tuple[str, str]]:
    c = plan.common
    lo, hi = band
    out = [
        ("rfx: units", _block("Units", ['SetUnit "Length", "mm"', 'SetUnit "Frequency", "GHz"',
                                        'SetUnit "Time", "ns"'])),
        ("rfx: solver type", 'ChangeSolverType "HF Time Domain"'),
        ("rfx: background", _block("Background", ["ResetBackground", 'Type "Normal"', 'Epsilon "1"', 'Mu "1"']
                                   + [f'{a.upper()}{s}space "0"' for a in AXES for s in ("min", "max")])),
        ("rfx: boundaries", _block("Boundary", [f"{f[0].upper()}{f[1:]} {_q(plan.boundaries[f])}" for f in FACES]
                                   + [f'{a.upper()}symmetry "none"' for a in AXES])),
    ]
    sheet_ghz = 0.5 * (lo + hi) / 1.0e9
    for m in plan.materials:
        out.append((f"rfx: material {m.name}", _material(m, sheet_ghz)))
    if plan.build_domain:
        out.append(("rfx: domain material", _material(
            CSTMaterial(_DOMAIN_MATERIAL, "Normal", {"Epsilon": 1.0, "Mu": 1.0, "Sigma": 0.0}), sheet_ghz)))
    out.append(("rfx: component", f"Component.New {_q(_COMPONENT)}"))
    if plan.build_domain:
        out.append(("rfx: domain", _brick(_DOMAIN, _DOMAIN_MATERIAL, (0.0, 0.0, 0.0), c.domain)))
    for solid in c.solids:
        material = "PEC" if solid.is_pec else c.materials[solid.material].ident
        code = _brick(solid.ident, material, solid.lo, solid.hi) if solid.kind == "box" else _cylinder(solid, material)
        out.append((f"rfx: {solid.source}", code))
    for solid in c.solids:
        for owner in solid.owners:
            out.append((f"rfx: {solid.ident} yields to {owner}",
                        f"Solid.Insert {_q(_COMPONENT + ':' + solid.ident)}, {_q(_COMPONENT + ':' + owner)}"))
    if plan.build_domain:
        for solid in c.solids:
            out.append((f"rfx: domain yields to {solid.ident}",
                        f"Solid.Insert {_q(_COMPONENT + ':' + _DOMAIN)}, {_q(_COMPONENT + ':' + solid.ident)}"))
    for sheet in c.sheets:
        out.append((f"rfx: {sheet.source}", _sheet(sheet, plan.sheet_materials[sheet.ident])))
    for port in c.ports:
        out.append((f"rfx: port {port.number}", _port(plan, port)))
    out.append(("rfx: frequency range", f"Solver.FrequencyRange {_pair(lo / 1.0e9, hi / 1.0e9)}"))
    if steps_per_wave is not None:
        out.append(("rfx: mesh", _block("MeshSettings", [
            'SetMeshType "Hex"', f'Set "StepsPerWaveNear", "{int(steps_per_wave)}"',
            f'Set "StepsPerWaveFar", "{int(steps_per_wave)}"'])))
    if ff_samples is not None:
        out.append(("rfx: far-field monitor", _block("Monitor", [
            "Reset", f"Name {_q(_FARFIELD_MONITOR)}", 'Domain "Time"', 'Accuracy "1e-3"',
            f'FrequencySamples "{ff_samples}"', 'FieldType "Farfield"', 'TransientFarfield "False"',
            'ExportFarfieldSource "False"', "Create"])))
    out.append(("rfx: solver", _block("Solver", [
        'Method "Hexahedral"', 'CalculationType "TD-S"', 'StimulationPort "All"', 'StimulationMode "All"',
        f"SteadyStateLimit {_n(steady_state_db)}", f'NumberOfPulseWidths "{int(max_pulse_widths)}"',
        'MeshAdaption "False"', f'AutoNormImpedance "{plan.auto_norm}"',
        f"NormingImpedance {_n(plan.norming_impedance)}", 'CalculateModesOnly "False"',
        'SParaSymmetry "False"', 'StoreTDResultsInCache "False"',
        f'FullDeembedding "{plan.full_deembedding}"', 'SuperimposePLWExcitation "False"',
        'UseSensitivityAnalysis "False"', 'FrequencySampleRuleLin "Samples"',
        f'FrequencySamples "{samples}"'])))
    return [(f"{index:03d} {caption}", code) for index, (caption, code) in enumerate(out, start=1)]


def _band(rd: Reader, plan: CSTPlan, freqs_hz) -> tuple[tuple[float, float], tuple[float, ...] | None]:
    ff = plan.common.farfield.freqs_hz if plan.common.farfield is not None else ()
    requested = None
    if freqs_hz is not None:
        requested = tuple(sorted({rd.finite(float(f), "freqs_hz") for f in freqs_hz}))
        if not requested or requested[0] <= 0.0:
            raise rd.refuse("freqs_hz", "expected positive frequencies in Hz")
        points = requested + tuple(ff)
        band = (min(points), max(points))
    elif plan.common.band_hz is not None:
        band = (min((plan.common.band_hz[0],) + tuple(ff)), max((plan.common.band_hz[1],) + tuple(ff)))
    else:
        raise rd.refuse(
            "the frequency band",
            "no excited port carries a Gaussian waveform and no waveguide port "
            "defines a report grid to set it; pass freqs_hz",
        )
    if band[1] <= band[0]:
        raise rd.refuse(
            f"the single frequency {band[0]!r} Hz",
            "CST's time-domain solver needs a frequency range; pass at least two frequencies",
        )
    return band, requested


def emit_cst_script(
    document: Any,
    *,
    freqs_hz: Sequence[float] | None = None,
    open_boundary: str = "open",
    frequency_samples: int | None = None,
    steady_state_db: float = -60.0,
    max_pulse_widths: int = 200,
    steps_per_wave: int | None = None,
    farfield_step_deg: float = 5.0,
) -> str:
    """Return a CST Studio Suite 2026.0 Python script that builds, solves and exports *document*.

    ``freqs_hz`` (Hz) sets the frequencies the S-matrix must contain: CST
    solves on N linear samples over [min, max], with N the smallest count that
    puts every requested frequency on the grid. Without it, waveguide ports
    report on rfx's own grid (their ``freqs``, else linspace(freq_max/10,
    freq_max, n_freqs)), and other ports on the band of the excited ports'
    waveforms (f0 -/+ bandwidth*f0) on ``frequency_samples`` points (1001 when
    not given). The run stops at ``steady_state_db`` of energy or at
    ``max_pulse_widths``, whichever comes first.
    """
    rd = Reader("CST")
    plan = plan_cst_projection(document, open_boundary=open_boundary)
    common = plan.common
    if not common.ports:
        raise rd.refuse(
            "a design with no port",
            "the script's results are the S-matrix and per-port far fields; with no port CST stimulates nothing",
        )
    band, requested = _band(rd, plan, freqs_hz)
    report = common.report_freqs_hz
    on_report = None if report is None else linear_samples(report, band[0], band[1])
    if requested is not None:
        found = linear_samples(requested, band[0], band[1])
        if found is None:
            raise rd.refuse(
                f"freqs_hz {list(requested)}",
                "CST returns S on N linear samples over its frequency range; the "
                "requested frequencies lie on no such grid of at most 20001 points",
            )
        samples, basis = found, "the requested freqs_hz lie on this grid"
    elif frequency_samples is not None:
        samples, basis = int(frequency_samples), "frequency_samples"
    elif on_report is not None:
        samples, basis = on_report, "rfx's waveguide report grid lies on this grid"
    else:
        samples, basis = 1001, ("from the ports' waveforms" if report is None
                                else "rfx's waveguide report grid lies on no linear grid of this range")
    ff_samples = None
    if common.farfield is not None:
        ff_samples = linear_samples(common.farfield.freqs_hz, band[0], band[1])
        if ff_samples is None:
            raise rd.refuse(
                f"NTFF frequencies {list(common.farfield.freqs_hz)}",
                "CST's broadband far-field monitor samples N linear points over "
                "the frequency range; the requested frequencies lie on no such grid",
            )
    history = _history(plan, band, samples, ff_samples, steady_state_db, max_pulse_widths, steps_per_wave)
    approximations = list(plan.approximations)
    sweep = {
        "kind": "CST time-domain broadband S, N linear samples over the frequency range",
        "frequency_range_hz": list(band), "samples": samples,
        "requested_freqs_hz": None if requested is None else list(requested),
        "rfx_report_freqs_hz": None if report is None else list(report),
    }
    farfield = None
    if common.farfield is not None:
        farfield = {
            "monitor": _FARFIELD_MONITOR, "freqs_hz": list(common.farfield.freqs_hz),
            "samples": ff_samples, "frequency_range_hz": list(band), "step_deg": float(farfield_step_deg),
            "angular_grid": "theta and phi on FarfieldPlot.Step degrees, as CST writes the broadband source",
            "origin": "CST's far-field origin, as the .ffs header records it (the rfx NTFF box is not used)",
            "phase_convention": "CST's exp(+j omega t), not confirmed from vendor documentation",
            "source": "one port stimulated at a time at CST's default power; the .ffs records "
                      "radiated, accepted and stimulated power per frequency",
            "ntff_box_mm": [list(common.farfield.lo), list(common.farfield.hi)],
        }
    record = run_record(common, CST_EMITTER_VERSION, approximations)
    record.update({
        "tool": _TARGET, "sweep": sweep, "far_field_request": farfield,
        "touchstone_request": {
            "file": f"s_parameters.s{len(common.ports)}p", "format": "RI (real, imaginary)",
            "frequency_unit": "as the option line states (project unit GHz)",
            "port_order": [p.name for p in common.ports],
            "reference": ("NormingImpedance " + repr(plan.norming_impedance) + " ohm"
                          if plan.auto_norm else "each port's own impedance (Renormalize False)"),
        },
        "boundaries": plan.boundaries,
        "solver": {"steady_state_db": float(steady_state_db), "max_pulse_widths": int(max_pulse_widths),
                   "steps_per_wave": steps_per_wave, "auto_norm": plan.auto_norm,
                   "full_deembedding": plan.full_deembedding},
    })
    low = band[0] if band[0] > 0.0 else band[1]
    scope = [
        ("meshing", "CST's hexahedral mesh, generated by CST from the geometry "
                    + ("with its defaults" if steps_per_wave is None else f"at {steps_per_wave} steps per wavelength")
                    + "; rfx's grid is not carried."),
        ("port model", _port_model(common)),
        ("absorber", f"CST '{open_boundary}' (PML) on the faces rfx absorbs ("
                     + (", ".join(common.absorbing_faces()) or "none")
                     + "); rfx uses CPML/UPML layers outside the same faces. Clearance from the "
                     "structure's bounding box: " + ("; ".join(clearance_lines(common, low)) or "no open face")
                     + ". rfx's absorber pads continue the outermost cells' material, so a structure "
                     "reaching an open face runs on into rfx's absorber; CST's open boundary likewise "
                     "extends a structure that touches it into its PML."),
        ("solver method", f"CST time domain (FIT on hexahedra) with its own time step; stops at "
                          f"{steady_state_db!r} dB energy or {int(max_pulse_widths)} pulse widths. "
                          "rfx: Yee FDTD on its grid."),
        ("interface treatment", "CST's own filling of cells cut by material and PEC boundaries; rfx: "
                                f"interface_eps={common.solver.get('interface_eps')!r}, "
                                f"snap={common.solver.get('snap')!r}, "
                                f"pec_occupancy_model={common.solver.get('pec_occupancy_model')!r}."),
    ]
    settings = [
        f"frequency range: {band[0]!r} to {band[1]!r} Hz, {samples} linear S samples ({basis})",
        f"Touchstone: s_parameters.s{len(common.ports)}p, RI, port order "
        + ", ".join(f"{p.number}={p.name}" for p in common.ports) + "; reference "
        + record["touchstone_request"]["reference"] + ". The option line carries one R, which does "
        "not describe per-port references (discrete ports of unequal impedance are written "
        "without renormalization, waveguide ports are referred to their modes); run.json "
        "records each port's reference.",
    ]
    if farfield is not None:
        settings.append(f"far field: monitor '{_FARFIELD_MONITOR}', {ff_samples} samples over the range, "
                        f"requested {farfield['freqs_hz']} Hz; .ffs per port, step {farfield_step_deg!r} deg")
    head = header(common, emitter=CST_EMITTER_VERSION, target=_TARGET, scope=scope,
                  settings=settings, approximations=approximations)
    body = [head, "", "import argparse", "import json", "import os", "import sys",
            "from pathlib import Path", "", f"EMITTER_VERSION = {CST_EMITTER_VERSION!r}",
            f"TOUCHSTONE_NAME = {record['touchstone_request']['file']!r}",
            f"PORT_NUMBERS = {[p.number for p in common.ports]!r}",
            f"FARFIELD = {pprint.pformat(farfield, width=100)}",
            f"RUN_RECORD = {pprint.pformat(record, width=100)}", "", "HISTORY = ["]
    body.extend(f"    ({caption!r}, {code!r})," for caption, code in history)
    body.append("]")
    return "\n".join(body) + "\n" + _RUNNER


def _port_model(common: CommercialPlan) -> str:
    if common.family == "lumped":
        return ("CST discrete ports (an S-parameter source with its internal impedance) "
                "between rfx's realized nodes, P1 at the lower and P2 at the upper, along "
                "+component as rfx orients every port whatever the sign of its extent; an "
                "end moves to the declared face of the one conductor rfx joins to its node "
                "(a staircase PEC cell, or a PEC or resistive sheet on that node). "
                "rfx drives one Yee edge (a wire port: a column of edges) "
                "with a source and a matched load. Every port is stimulated in turn; rfx's "
                "excite flags are in run.json.")
    polarity = ("CST's port is written with AdjustPolarization False and no polarity "
                "control, so the sign of S_ij between these ports rests on CST's mode "
                "orientation.")
    if common.family == "waveguide":
        return ("CST waveguide ports on the domain face behind each rfx port, one mode "
                "from CST's 2-D port solver, power-normalized, reference plane shifted to "
                "rfx's reported plane; rfx injects its mode profile at its source plane. "
                + polarity)
    if common.family == "msl":
        return ("CST waveguide ports on the domain face behind each rfx microstrip port, "
                "5 strip widths by 8 substrate heights, quasi-TEM mode from CST's port "
                "solver, renormalized and de-embedded to rfx's feed plane; rfx fits waves "
                "on its probe ladder. " + polarity)
    return "no port"


_RUNNER = '''

def _arguments(argv):
    parser = argparse.ArgumentParser(description="Build, solve and export the rfx design in CST Studio Suite.")
    parser.add_argument("--output-dir", default=os.environ.get("CST_OUTPUT_DIR", "."))
    return parser.parse_args(argv)


def _write_json(path, payload):
    path.write_text(json.dumps(payload, indent=1, sort_keys=True, default=str) + "\\n")


def _vba_text(value):
    return '"' + str(value).replace('"', '""') + '"'


def _touchstone_vba(path):
    return "\\n".join(["Sub Main", "With TOUCHSTONE", ".Reset", ".FileName " + _vba_text(path),
                      '.ExportType "S"', '.Format "RI"', '.FrequencyRange "Full"', ".Renormalize False",
                      ".UseARResults False", ".SetNSamples 0", ".Write", "End With", "End Sub"])


def _farfield_vba(item, path, status):
    return "\\n".join(["Sub Main", "Open " + _vba_text(status) + " For Output As #1",
                      "If Not SelectTreeItem(" + _vba_text(item) + ") Then", 'Print #1, "missing"',
                      "Close #1", "Exit Sub", "End If", "With FarfieldPlot", ".Reset", '.Plottype "3D"',
                      '.SetPlotMode "Efield"', ".Step " + repr(FARFIELD["step_deg"]), ".Plot",
                      ".ASCIIExportAsBroadbandSource " + _vba_text(path), "End With",
                      'Print #1, "selected"', "Close #1", "End Sub"])


def _side(record, key, read):
    try:
        record[key] = read()
    except Exception as exc:
        record[key + "_error"] = repr(exc)


def _head(path, limit):
    lines = []
    with path.open(errors="replace") as handle:
        for line in handle:
            lines.append(line.rstrip("\\n"))
            if len(lines) >= limit:
                break
    return lines


def _export_touchstone(project, out):
    project.schematic.execute_vba_code(_touchstone_vba(out / "s_parameters"), timeout=None)
    target = out / TOUCHSTONE_NAME
    written = sorted(out.glob("s_parameters*.s" + str(len(PORT_NUMBERS)) + "p"))
    if len(written) == 1 and written[0] != target:
        written[0].rename(target)
    if not target.is_file():
        raise RuntimeError("CST wrote no " + TOUCHSTONE_NAME + "; found " + repr([p.name for p in written]))
    lines = _head(target, 400)
    option = [line.strip() for line in lines if line.strip().startswith("#")]
    if not option or "RI" not in option[0].upper().split():
        raise RuntimeError("the Touchstone option line is not real/imaginary: " + repr(option[:1]))
    comments = [line for line in lines if line.strip().startswith("!")][:40]
    return {**RUN_RECORD["touchstone_request"], "option_line": option[0], "comments": comments}


def _export_far_fields(project, out):
    files = {}
    for number in PORT_NUMBERS:
        path = out / ("far_field_port" + str(number) + ".ffs")
        status = out / ("far_field_port" + str(number) + ".status")
        state = "no status"
        for label in (str(number), str(number) + "(1)"):
            item = "Farfields" + chr(92) + FARFIELD["monitor"] + " [" + label + "]"
            project.schematic.execute_vba_code(_farfield_vba(item, path, status), timeout=None)
            state = status.read_text().strip() if status.is_file() else "no status"
            if state == "selected":
                break
        if state != "selected" or not path.is_file():
            raise RuntimeError("far field of port " + str(number) + " not exported: " + state)
        files[str(number)] = {"file": path.name, "tree_item": item, "header": _head(path, 60)}
    return {**FARFIELD, "files": files}


def main(argv=None):
    args = _arguments(argv)
    out = Path(args.output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    record_path = out / "run.json"
    record = dict(RUN_RECORD)
    record["stage"] = "launch"
    _write_json(record_path, record)
    import cst.interface
    import cst.results
    environment = project = None
    project_path = out / "rfx_model.cst"
    try:
        environment = cst.interface.DesignEnvironment.new(gui_linux=False)
        environment.set_quiet_mode(True)
        record["cst_version"] = environment.version().strip().splitlines()[-1]
        record["stage"] = "build"
        project = environment.new_mws()
        for caption, code in HISTORY:
            project.model3d.add_to_history(caption, code)
        project.save(str(project_path))
        model = project.model3d
        record["stage"] = "solve"
        _write_json(record_path, record)
        model.run_solver(timeout=None)
        _side(record, "mesh_cells", lambda: int(model.Mesh.GetNumberOfMeshCells()))
        project.save()
        record["stage"] = "export S-parameters"
        record["touchstone"] = _export_touchstone(project, out)
        if FARFIELD is not None:
            record["stage"] = "export far fields"
            record["far_field"] = _export_far_fields(project, out)
        project.save()
        project.close()
        project = None
        record["stage"] = "result tree"
        record["result_tree"] = list(cst.results.ProjectFile(str(project_path)).get_3d().get_tree_items())
        log = project_path.with_suffix("") / "Result" / "Model.log"
        record["model_log_tail"] = log.read_text(errors="replace").splitlines()[-40:] if log.is_file() else None
        record["stage"] = "done"
    except BaseException as exc:
        record["error"] = repr(exc)
        raise
    finally:
        _write_json(record_path, record)
        if project is not None:
            project.close()
        if environment is not None:
            environment.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
'''


__all__ = ["CST_EMITTER_VERSION", "CSTMaterial", "CSTPlan", "emit_cst_script", "plan_cst_projection"]
