"""Feature admission and realization of declared boundary faces.

Partial waveguide apertures retain the declared absorbers. Full-aperture ports
with an undeclared boundary keep the existing transverse electric-wall default.
Admission never changes mesh metrics.
"""
from __future__ import annotations

from rfx.errors import RfxRefusal, RfxWarning
from rfx._internal._axis_frame import Direction
from rfx._warning_origin import user_stacklevel
from rfx.model.graded_admission import host_cells

from dataclasses import replace
from rfx.model.realization_verdict import legacy_mismatch
import inspect
from pathlib import Path
import warnings
import weakref

from rfx.boundaries.depths import Kind, grid_face_depths, resolve_face_depths, simulation_face_depths
from rfx.model.operands import OPERAND_RULES, OperandKind


_WALL_AXIS_WARNED = weakref.WeakKeyDictionary()


def share_wall_warning_history(sim, diagnostic_copy):
    """An internal preflight reader represents the same Simulation warning scope."""
    _WALL_AXIS_WARNED[diagnostic_copy] = _WALL_AXIS_WARNED.setdefault(sim, set())


class WaveguideBoundaryWarning(RfxWarning):
    """An omitted boundary defaults to the waveguide's electric walls."""


def boundary_was_explicit(sim):
    return getattr(sim, "_boundary_explicit",
                   sim._boundary_model.declaration.origin != "default")


def _guide_axes(sim, extra=""):
    axes = {entry.direction[1] for entry in sim._waveguide_ports}
    axes.update(extra)
    return "".join(axis for axis in "xyz" if axis in axes) or "x"


def full_aperture(sim, entry, grid):
    """Recognize declared full ranges before comparing snapped interior bounds."""
    grid = getattr(grid, "_waveguide_aperture_grid", grid)
    for index, axis in enumerate("xyz"):
        if axis == entry.direction[1]:
            continue
        requested = getattr(entry, f"{axis}_range")
        if requested is None or (requested[0] <= 1e-9
                                  and requested[1] >= sim._domain[index] - 1e-9):
            continue
        if sim._uses_nonuniform_mesh:
            from rfx.runners.nonuniform import _range_to_slice_nu
            span, _ = _range_to_slice_nu(grid, axis, requested)
        else:
            lo, hi = [0., 0., 0.], [0., 0., 0.]
            lo[index], hi[index] = requested
            span = (grid.position_to_index(lo)[index], grid.position_to_index(hi)[index] + 1)
        bounds = (getattr(grid, f"pad_{axis}_lo"),
                  grid.shape[index] - getattr(grid, f"pad_{axis}_hi"))
        if span != bounds:
            return False
    return True


def guide_faces(sim, grid):
    zero_depth = {face.name for face in grid_face_depths(grid) if face.realized == 0}
    return frozenset(f"{axis}_{side}"
                     for entry in sim._waveguide_ports if full_aperture(sim, entry, grid)
                     for axis in "xyz" if axis != entry.direction[1]
                     for side in ("lo", "hi") if f"{axis}_{side}" in zero_depth)


def _guide_declaration(sim, faces):
    declaration = {}
    for axis in "xyz":
        if any(face.startswith(axis + "_") for face in faces):
            declaration[axis] = "pec"
        else:
            value = getattr(sim._boundary_spec, axis).to_dict()
            declaration[axis] = (value["lo"] if len(value) == 2 and value["lo"] == value["hi"]
                                 else value)
    return declaration


def _record_defaults(sim, grid):
    if sim._waveguide_ports:
        faces = guide_faces(sim, getattr(grid, "_waveguide_aperture_grid", grid))
        explicit = boundary_was_explicit(sim)
        incompatible = sorted(face.name for face in grid.boundary_depths
                              if face.name in faces and face.kind != Kind.PEC)
        state = None
        if not explicit:
            state = getattr(sim, "_boundary_default_warned", None)
            if not isinstance(state, list) or len(state) != 2 or state[1] != id(sim):
                state = [False, id(sim)]
                sim._boundary_default_warned = state
        grid._waveguide_admission = (incompatible, _guide_declaration(sim, faces), explicit, state)
    if sim._waveguide_ports and not explicit:
        grid.boundary_depths = tuple(
            replace(face, kind=Kind.PEC)
            if face.name in faces and face.realized == 0 and face.kind == Kind.ABSORBER else face
            for face in grid.boundary_depths)
    return grid


def build_grid(sim, *, extra_waveguide_axes=""):
    """Realize the declaration, preserving undeclared full-guide walls."""
    if not sim._waveguide_ports and not extra_waveguide_axes:
        grid = _build_uniform_grid(sim, "xyz")
        judge_wall_axes(sim, grid)
        return _record_defaults(sim, grid)
    port_axes = _guide_axes(sim, extra_waveguide_axes)
    declared = resolve_face_depths(sim._boundary_spec, budget=sim._cpml_layers)
    axes = {face.name[0] for face in declared if face.kind == Kind.ABSORBER}
    axes.update(port_axes)
    if sim._waveguide_ports:
        reference = _build_uniform_grid(sim, port_axes)
        admission_faces = guide_faces(sim, reference)
        if not boundary_was_explicit(sim):
            axes.difference_update(face[0] for face in admission_faces
                                   if face[0] not in port_axes)
    grid = _build_uniform_grid(sim, "".join(a for a in "xyz" if a in axes))
    if sim._waveguide_ports:
        grid._waveguide_aperture_grid = reference
    judge_wall_axes(sim, grid)
    return _record_defaults(sim, grid)


def _build_uniform_grid(sim, axes):
    """Allocate a lattice for the selected axes, without feature admission."""
    from rfx.grid import C0, Grid, _periodic_resolution, axis_kinds, fitted_walls
    sim._require_uniform_mesh("uniform grid construction")
    periodic = "".join(a for a, yes in zip("xyz", sim._periodic_flags()) if yes)
    dx = sim._dx if sim._dx is not None else C0 / sim._freq_max / 20.0
    kwargs = dict(
        freq_max=sim._freq_max, domain=sim._domain,
        cpml_layers=sim._cpml_layers,
        cpml_axes="".join(axis for axis in axes if axis not in periodic),
        mode=sim._mode, kappa_max=sim._cpml_kappa_max,
        pec_faces=sim._boundary_spec.pec_faces(),
        pmc_faces=sim._boundary_spec.pmc_faces(),
        face_layers=sim._resolve_face_layers(),
        conformal_faces=sim._boundary_spec.conformal_faces())
    depths = resolve_face_depths(
        budget=sim._cpml_layers, absorbing_axes=kwargs["cpml_axes"],
        pec_faces=kwargs["pec_faces"],
        pmc_faces=kwargs["pmc_faces"],
        periodic_axes=periodic, mode=sim._mode, face_layers=kwargs["face_layers"])
    kinds = axis_kinds(depths)
    physical = periodic.replace("z", "") if sim._mode.startswith("2d") else periodic
    dx = _periodic_resolution(
        sim._domain, physical, dx, automatic=sim._declared_mesh["_dx"] is None,
        wall_axes=fitted_walls(kinds, kwargs["conformal_faces"], sim._mode.startswith("2d")))
    grid = Grid(**kwargs, dx=dx, periodic_axes=periodic, boundary_depths=depths)
    pin = sim._dt_pin
    if pin is not None:
        import math
        ordinary = Grid.courant_dt(grid.dx, 2 if grid.is_2d else 3)
        admitted = (0.5 * ordinary, 0.25 * ordinary)
        if not any(math.isclose(float(pin), step, rel_tol=1e-9, abs_tol=0.) for step in admitted):
            raise ValueError(
                'conformal_pec="cut_cell_floor" requires dt=0.5 * Grid.courant_dt '
                f'({admitted[0]!r} s) or dt=0.25 * Grid.courant_dt ({admitted[1]!r} s) '
                f'on this realized grid; got dt={pin!r}')
        grid.dt = float(pin)
        grid._courant_conformal_floor = True  # type: ignore[attr-defined]
    return grid


def solve_wall_grid(sim, grid, conformal):
    """Keep the allocated lattice but use its end nodes for an explicit staircase."""
    if conformal is None or conformal or not getattr(grid, "conformal_wall_ends", None):
        return grid
    from copy import copy
    from rfx.errors import RfxUnsupported
    from rfx.model.realization_integrals import quantities

    grid = copy(grid)
    grid.conformal_faces = set()
    grid.conformal_wall_ends = {}
    quantities(grid, create=True)["conformal"] = False
    try:
        judge_wall_axes(sim, grid)
    except ValueError as exc:
        raise RfxUnsupported(f"conformal_pec=False would discard the cut wall. {exc}") from exc
    return grid


def judge_wall_axes(sim, grid, *, boundary_depths=None):
    """Judge the built unprofiled wall lengths where Simulation owns snap.

    Low-level grid builders have no declaration acceptance policy. Declared
    warnings are emitted once per axis/declared/solved/dx tuple on this sim.
    """
    from rfx.grid import axis_kinds, realized_cells
    from rfx.model.realization_integrals import quantities
    depths = grid_face_depths(grid) if boundary_depths is None else boundary_depths
    messages = []
    findings = []
    sim._realization_early_outcomes = {}
    judged_axes = quantities(grid, create=True)["early_domain_axes"] = set()
    for index, (axis, kind) in enumerate(axis_kinds(depths).items()):
        if kind != "wall" or (axis == "z" and sim._mode.startswith("2d")):
            continue
        if axis in getattr(grid, "periodic_axes", ""):
            continue
        if getattr(sim, f"_d{axis}_profile") is not None:
            continue
        length = float(sim._domain[index])
        if hasattr(grid, "dx_arr_f64"):
            from rfx.model.graded_grid import interior_cells
            from rfx.model.graded_admission import traced_cell_mask
            widths = (host_cells(grid, index) if traced_cell_mask(grid, index) is not None
                      else (grid.dx_arr_f64, grid.dy_arr_f64, grid.dz_f64)[index])
            cells = interior_cells(widths, getattr(grid, f"pad_{axis}_lo"),
                                   getattr(grid, f"pad_{axis}_hi"))
            n, solved = len(cells), float(sum(cells))
            cell = float(cells[0])
        else:
            span = grid.interior[index]
            n = span.stop - span.start - 1
            cell = float(host_cells(grid, axis)[span.start])
            solved = getattr(grid, "conformal_wall_ends", {}).get(axis, n * cell)
        rel = solved / length - 1
        judged_axes.add(axis)
        if not legacy_mismatch(rel, .01):
            continue
        nearest_n = realized_cells(length, cell, "wall")
        adjacent = min((length / count for count in (nearest_n - 1, nearest_n + 1) if count >= 1),
                       key=lambda spacing: abs(spacing - cell))
        messages.append(
            f"wall axis {axis!r}: declared {length * 1e3:.12g} mm, solved {solved * 1e3:.12g} mm, "
            f"rel {rel * 100:+.12g} %, {n} cells, dx={cell * 1e3:.12g} mm; "
            f"nearest dx={length / nearest_n * 1e3:.12g} mm, next dx={adjacent * 1e3:.12g} mm "
            "(both pass 1 %)")
        findings.append((axis, length, solved, cell, messages[-1]))
    if messages:
        message = "; ".join(messages) + "; set snap='declared' to accept."
        if sim._snap == "declared":
            from rfx.preflight._common import PreflightWarning
            warned = _WALL_AXIS_WARNED.setdefault(sim, set())
            for axis, length, solved, dx, text in findings:
                key = (axis, length, solved, dx)
                from rfx.model.realization_verdict import legacy_outcome, remember_legacy
                remember_legacy(sim, axis, legacy_outcome(
                    f"legacy:wall:{axis}", solved/length-1, .01,
                    text + "; accepted with snap='declared'.",
                    "wall_axis_off_node", "judge_wall_axes", loc=axis))
                if key in warned:
                    continue
                warnings.warn(PreflightWarning(
                    text + "; accepted with snap='declared'.",
                    code="wall_axis_off_node", loc=axis, source="judge_wall_axes"),
                    stacklevel=user_stacklevel())
                warned.add(key)
        else:
            raise ValueError(message)


def _warn_caller(message):
    root = Path(__file__).resolve().parents[1]
    frame = inspect.currentframe().f_back
    try:
        while frame is not None and Path(frame.f_code.co_filename).resolve().is_relative_to(root):
            frame = frame.f_back
        if frame is None:
            warnings.warn(message, WaveguideBoundaryWarning, stacklevel=2)
        else:
            warnings.warn_explicit(message, WaveguideBoundaryWarning,
                                   frame.f_code.co_filename, frame.f_lineno)
    finally:
        del frame


def admit_ntff(sim, *, lane):
    """Refuse NTFF on reflecting domain faces; periodic faces make the model one cell of an array."""
    if sim._ntff is None:
        return
    refuse_ntff_reflecting_faces(
        simulation_face_depths(sim), lane=lane)


def refuse_ntff_reflecting_faces(faces, *, lane):
    """Refuse reflecting faces from the declaration or realized run record."""
    incompatible = {}
    for face in faces:
        if face.kind in (Kind.PEC, Kind.PMC):
            incompatible[face.name] = face.kind.value.lower()
        elif face.kind == Kind.ABSORBER and face.realized == 0:
            incompatible[face.name] = "zero-depth absorber"
    if incompatible:
        descriptions = [f"{face} is {kind}" for face, kind in sorted(incompatible.items())]
        raise RfxRefusal(
            f"{lane}: an NTFF box radiates its surface currents into free space, but "
            + "; ".join(descriptions)
            + ": the far field would miss their images (a symmetry or ground plane is not "
            "reconstructed). Every face of the realized model must be absorbing: draw a "
            "finite ground plane as geometry, and note that a full-aperture waveguide port "
            "with an undeclared boundary on the uniform mesh solves its transverse faces "
            "as PEC walls; a symmetry plane is not supported "
            "with NTFF yet.")


def admit_waveguide(sim, *, lane="dispatch", edges=True):
    """Refuse undeclared guide models without changing a realized grid.
    ``edges=False`` skips the aperture-edge rule, for a request a later
    multi-device refusal ends anyway."""
    if not sim._waveguide_ports:
        return
    refuse_traced_guide_mesh(sim, lane)
    if sim._uses_nonuniform_mesh:
        _admit_graded_guide(sim, lane, edges)
        return
    grid = sim._build_realized_grid()
    faces = grid._waveguide_admission[0]
    _refuse_periodic_guide(sim, faces)
    declared = resolve_face_depths(sim._boundary_spec, budget=sim._cpml_layers)
    incompatible = sorted(face.name for face in declared
                          if face.name in faces and face.kind != Kind.PEC)
    if incompatible and boundary_was_explicit(sim):
        _refuse_guide(incompatible, _guide_declaration(sim, faces), lane)
    if incompatible and (any(getattr(grid, f"pad_{face}") for face in incompatible)
                         or any(sim._periodic_flags()["xyz".index(face[0])] for face in incompatible)):
        raise ValueError(
            f"{lane}: full-aperture waveguide defaults on {', '.join(incompatible)} "
            "would change realized transverse pads or an active periodic feature; "
            "rfx does not apply these defaults on faces with a transverse absorber pad or an "
            "active periodic axis. Remove the pad or periodic feature on those faces.")
    state = getattr(sim, "_boundary_default_warned", [False])
    if incompatible and not state[0]:
        _warn_caller("Waveguide boundary default: " + ", ".join(incompatible)
                     + " are solved as PEC electric walls.")
        state[0] = True
    if edges:
        from rfx.boundaries.waveguide_edges import refuse_bare_waveguide_edges
        refuse_bare_waveguide_edges(sim, grid, lane=lane)


def _admit_graded_guide(sim, lane, edges=True):
    grid = sim._build_realized_grid()
    faces = sorted({f"{axis}_{side}"
                    for entry in sim._waveguide_ports if full_aperture(sim, entry, grid)
                    for axis in "xyz" if axis != entry.direction[1]
                    for side in ("lo", "hi")})
    _refuse_periodic_guide(sim, faces)
    explicit = boundary_was_explicit(sim)
    if explicit is True:
        declared = resolve_face_depths(sim._boundary_spec, budget=sim._cpml_layers)
        incompatible = sorted(face.name for face in declared
                              if face.name in faces and face.kind != Kind.PEC)
        if incompatible:
            _refuse_guide(incompatible, _guide_declaration(sim, faces), lane)
    if faces and explicit is not True:
        raise ValueError(
            f"{lane}: full-aperture waveguide boundary was not declared on {', '.join(faces)}; "
            "the graded mesh keeps absorbers there, so the port would not be in a guide; "
            f"declare boundary={_guide_declaration(sim, faces)!r} (absorber on the port axis).")
    if edges:
        from rfx.boundaries.waveguide_edges import refuse_bare_waveguide_edges
        refuse_bare_waveguide_edges(sim, grid, lane=lane)


def refuse_traced_guide_mesh(sim, lane):
    """Check the waveguide deformation against the active measurement entry."""
    from rfx.core.jax_utils import is_tracer
    profiles = (sim._dx_profile, sim._dy_profile, sim._dz_profile)
    traced = [axis for axis, profile in zip("xyz", profiles) if is_tracer(profile)]
    if is_tracer(sim._dx):
        traced.insert(0, "dx")
    if not sim._waveguide_ports or not traced:
        return
    from rfx.model.waveguide_mesh import admit_traced_window
    names = ", ".join(repr(entry.name or number)
                      for number, entry in enumerate(sim._waveguide_ports))
    admit_traced_window(sim, traced,
        f"{lane}: waveguide port(s) {names} on a mesh whose {'/'.join(traced)} cell "
        "widths are traced (permittivity remains differentiable through eps_override)")


def _refuse_periodic_guide(sim, faces):
    periodic = sorted(face for face in faces if sim._periodic_flags()["xyz".index(face[0])])
    if periodic:
        raise RfxRefusal("Full-aperture waveguide requires PEC on " + ", ".join(periodic)
                         + "; the active periodic feature requires PERIODIC on those faces.")


def _refuse_guide(faces, declaration, lane):
    raise RfxRefusal(
        f"{lane}: full-aperture waveguide requires PEC on {', '.join(faces)}; "
        f"declare boundary={declaration!r} (absorber on the port axis).")


def admit_grid_waveguide(grid, ports):
    """Carry a Simulation's admission through direct low-level grid calls.

    A standalone Grid has no feature-selected allocation to rewrite. A grid
    built by Simulation retains its admission even if that Simulation dies.
    """
    record = getattr(grid, "_waveguide_admission", None)
    if record is None:
        return
    faces, declaration, explicit, state = record
    if faces and explicit:
        _refuse_guide(faces, declaration, "low-level dispatch")
    elif faces and any(getattr(grid, f"pad_{face}") or face[0] in grid.periodic_axes for face in faces):
        raise ValueError("Full-aperture waveguide defaults would change realized transverse "
                         "pads or an active periodic feature; rfx does not apply these defaults "
                         "on faces with a transverse absorber pad or an active periodic axis. "
                         "Remove the pad or periodic feature on those faces.")
    elif faces and not state[0]:
        _warn_caller("Waveguide boundary default: " + ", ".join(faces)
                     + " are solved as PEC electric walls.")
        state[0] = True


def waveguide_segment_cells(cfg, grid):
    """Half-open xyz bounds from H through the reference plane, excluding probes.

    H acts at x_index-1 for a positive launch and x_index for a negative
    launch. A declared reference includes cell centres strictly on its port
    side, also when behind the source. S extraction reads reference waves
    only; the reference shift uses the section's beta. Transverse bounds are the
    compiled aperture cell spans.
    """
    import numpy as np
    from rfx.geometry.rasterize_grid import _axis_node_positions
    axis = "xyz".index(cfg.normal_axis)
    _, h = Direction.parse(cfg.direction).launch_planes(cfg.x_index)
    endpoints = [h, cfg.x_index, cfg.ref_x]
    if cfg.segment_planes:
        nodes = np.asarray(_axis_node_positions(
            host_cells(grid, cfg.normal_axis), getattr(grid, f"pad_{cfg.normal_axis}_lo")))
        centres = nodes + np.asarray(host_cells(grid, cfg.normal_axis)) / 2
        endpoints.extend(int(np.searchsorted(centres, p, side="left") - 1)
                         if p >= nodes[cfg.x_index] else
                         int(np.searchsorted(centres, p, side="right"))
                         for p in cfg.segment_planes)
    bounds = [(cfg.u_lo, cfg.u_hi), (cfg.v_lo, cfg.v_hi)]
    bounds.insert(axis, (max(0, min(endpoints)), min(grid.shape[axis], max(endpoints) + 1)))
    return tuple(bounds)


OPERAND_RULES["waveguide_port_section"] = {
    OperandKind.EPS: "medium",
    OperandKind.SIGMA: "medium",
    OperandKind.MU: "medium",
    OperandKind.DEBYE: "medium",
    OperandKind.LORENTZ: "medium",
    OperandKind.DRUDE: "medium",
    OperandKind.CHI3: "medium",
    OperandKind.PEC_VOLUME: "medium",
    OperandKind.PEC_SHEET: "refuse",
    OperandKind.PEC_WIRE: "refuse",
    OperandKind.IMPEDANCE_SHEET: "refuse",
    OperandKind.THIN_FILM: "refuse",
    OperandKind.RLC: "refuse",
    OperandKind.PORT_STAMP: "refuse",
    OperandKind.SOURCE_STAMP: "accept",
}


def _waveguide_section_cut(cfg, bounds, record, *, pec_nodes=None):
    """Include both transverse wall nodes at an operand's recorded location.

    E components are centred along their own axis and nodal along the other
    axes. Raw node tensors are nodal on every axis; unlocated operands retain
    cell cuts. Only tangential PEC edges use the supplied normal node span.
    """
    normal = "xyz".index(cfg.normal_axis)
    component = "xyz".index(record.component) if record.family == "E" else None
    nodal = ".nodes." in record.name or ".node_smoothing." in record.name
    cut = []
    for axis, (lo, hi) in enumerate(bounds):
        if axis != normal and ((record.family == "H" and "xyz"[axis] == record.component)
                               or (component is not None and axis != component)
                               or (component is None and nodal)):
            cut.append(slice(lo, hi + 1))
        elif (axis == normal and pec_nodes is not None
              and record.name.startswith("pec_edge_masks.") and component != normal):
            cut.append(slice(*pec_nodes))
        else:
            cut.append(slice(lo, hi))
    return tuple(cut)


def _refuse_waveguide_section_thin_elements(cfg, bounds, records, wall_masks, grid):
    """Judge thin update operands, exempting only the guide's pinned walls.

    An E edge surrounded by four cells closed by PEC edges on all twelve sides represents PEC volume rather than a thin element.
    """
    import numpy as np
    from rfx._traced_check import traced_check
    from rfx.model.operands import operands_at

    rule = OPERAND_RULES["waveguide_port_section"]
    normal = "xyz".index(cfg.normal_axis)
    nodes = [cfg.x_index, cfg.ref_x]
    from rfx.model.waveguide_mesh import host_index
    nodes.extend(host_index(grid, cfg.normal_axis, p) for p in cfg.segment_planes)
    pec_nodes = (min(nodes), max(nodes) + 1)
    behind = cfg.x_index - Direction.parse(cfg.direction).sign
    edges = {r.component: r.array for r in records
             if r.name.startswith("pec_edge_masks.") and r.array.ndim == 3}
    full_edges = tuple(edges[c] for c in "xyz") if len(edges) == 3 else ()

    def interior_edges(ex, ey, ez):
        masks = [np.asarray(m, dtype=bool) for m in (ex, ey, ez)]

        def at(mask, shift):
            out = np.zeros_like(mask)
            src = tuple(slice(d, None) for d in shift)
            dst = tuple(slice(0, n - d) for n, d in zip(mask.shape, shift))
            out[dst] = mask[src]
            return out

        closed = np.ones_like(masks[0])
        for component, mask in enumerate(masks):
            others = [a for a in range(3) if a != component]
            for u in (0, 1):
                for v in (0, 1):
                    shift = [0, 0, 0]
                    shift[others[0]], shift[others[1]] = u, v
                    closed &= at(mask, shift)
        interior = []
        for component in range(3):
            others = [a for a in range(3) if a != component]
            inside = np.ones_like(closed)
            for u in (0, 1):
                for v in (0, 1):
                    lead = [slice(None)] * 3
                    tail = [slice(None)] * 3
                    for axis, d in ((others[0], u), (others[1], v)):
                        if d:
                            lead[axis], tail[axis] = slice(1, None), slice(None, -1)
                    neighbour = np.zeros_like(closed)
                    neighbour[tuple(lead)] = closed[tuple(tail)]
                    inside &= neighbour
            interior.append(inside)
        return interior

    def cut_for(record):
        return _waveguide_section_cut(cfg, bounds, record, pec_nodes=pec_nodes)

    def select(record):
        decisions = {rule[kind] for kind in record.kinds}
        if "refuse" in decisions and (
                "medium" not in decisions or record.name.startswith("pec_edge_masks.")):
            return cut_for(record)
        return None

    portions = operands_at(records, select)

    def check(*values):
        interior = interior_edges(*values[len(portions):]) if full_edges else None
        for (record, _), value in zip(portions, values):
            cut = cut_for(record)
            bad = np.asarray(value) != record.vacuum
            start = bad.ndim - 3 - record.trailing
            if record.name.startswith("pec_edge_masks."):
                component = "xyz".index(record.component)
                bad &= ~np.asarray(wall_masks[component][cut])
                if interior is not None:
                    bad &= ~interior[component][cut]
                if component != normal:
                    local = behind - cut[normal].start
                    if 0 <= local < bad.shape[start + normal]:
                        plane = [slice(None)] * bad.ndim
                        plane[start + normal] = local
                        bad[tuple(plane)] = False
                for axis in range(3):
                    if axis == "xyz".index(cfg.normal_axis) or axis == component:
                        continue
                    for node in bounds[axis]:
                        local = node - cut[axis].start
                        if 0 <= local < bad.shape[start + axis]:
                            plane = [slice(None)] * bad.ndim
                            plane[start + axis] = local
                            bad[tuple(plane)] = False
            if np.any(bad):
                first = tuple(np.argwhere(bad)[0])
                index = (tuple(int(first[start + a] + cut[a].start) for a in range(3))
                         if start >= 0 else tuple(lo for lo, _ in bounds))
                raise RfxRefusal(
                    f"Waveguide port {cfg.port_name!r}: section cells {bounds}: "
                    f"{record.label} ({record.name}) at cell {index}; "
                    "the port has no model for a thin element in its section; "
                    "draw it beyond the reference plane.")

    traced_check("waveguide port", "section thin elements", check,
                 *(cut for _, cut in portions), *full_edges, ordered=True)


def resolve_waveguide_section_medium(waveguide_ports, grid, materials, updates,
                                     localized, design_box=None):
    """Resolve one scalar lossless medium over each corrected/reference section.

    Material conductivity is checked, never the CPML profile. Geometric PEC
    edges at the aperture boundary do not constitute a PEC volume. A probe is
    judged separately: only consumers of its waves refuse a different medium.
    """
    if not waveguide_ports:
        return waveguide_ports
    import jax
    import jax.numpy as jnp
    import numpy as np
    from rfx._traced_check import traced_check
    from rfx.model.operands import _leaves, _record, realized_operands
    from rfx.model.design_box import design_box_window
    from rfx.model.waveguide_modes import PortMedium, ports_on_cut_rows, with_port_medium
    from rfx.measurement.waveguide_power import driven_waveguide_indices
    from rfx.boundaries.pec import PEC_INV_THRESHOLD, wall_edge_masks, resolve_wall_faces

    wall_faces = resolve_wall_faces(grid, tuple(a in getattr(grid, "periodic_axes", "") for a in "xyz"))[0]
    wall_masks = wall_edge_masks(grid.shape, wall_faces)

    if materials.eps_r_cells_xyz is not None or materials.sigma_cells_xyz is not None:
        raise ValueError("A waveguide section cannot use CellComponents. Use scalar cell arrays.")
    scalar = ("materials.eps_r", "materials.sigma", "materials.mu_r")
    updates_scalar = ("debye", "lorentz", "kerr_chi3", "pec_mask", "pec_occupancy")
    split = tuple(f for f in ("eps_r", "sigma", "mu_r")
                  if isinstance(getattr(materials, f), (tuple, list)))
    view = materials._replace(**{f: jnp.zeros(()) for f in split})
    records = realized_operands(grid, view, updates, localized)
    edge_records = tuple(r for r in records if r.name.startswith("pec_edge_masks."))
    other_records = tuple(r for r in records if not r.name.startswith("pec_edge_masks."))
    operands = [(r.name, r.array, r.vacuum, r.label)
                for r in records
                if (r.name in scalar and r.name.split(".", 1)[1] not in split)
                or (r.source is not None and r.name.split(".", 1)[0] in updates_scalar)]
    if getattr(materials.components, "tensor", None) is not None:
        operands.extend((r.name, r.array, None, r.label) for r in records
                        if r.name.startswith("materials.components.mu."))
    if isinstance(materials.sigma, (tuple, list)):
        operands.extend((name, array, 0, "conductivity")
                        for name, array in _leaves(materials.sigma, "materials.sigma"))
    for key in ("aniso_eps", "aniso_inv_eps"):
        value = updates.get(key)
        if value is not None:
            for name, array in _leaves(value, key):
                component = name.rsplit(".", 1)[-1]
                weights = updates.get("conformal_weights")
                if (key == "aniso_eps" and weights is not None
                        and ".nodes." not in name and component in ("0", "1", "2")):
                    weight = weights[int(component)]
                    array = array * jnp.where(weight > 0, weight, 1.0)
                operands.append((name, array, None, "anisotropic permittivity"))
    reason = ("waveguide sections require one homogeneous, isotropic, lossless, "
              "non-dispersive medium")

    def section(array, bounds, cfg, name):
        location_name = name.replace(".diagonal.", ".")
        if location_name.startswith("materials.sigma."):
            location_name = location_name.replace("materials.sigma.", "materials.components.sigma.", 1)
        record = _record(location_name, frozenset(), array, None, "")
        cut = _waveguide_section_cut(cfg, bounds, record)
        trailing = 0
        start = array.ndim - 3 - trailing
        slices = [slice(None)] * array.ndim
        offsets = [0] * array.ndim
        if start >= 0:
            for axis, span in enumerate(cut):
                offsets[start+axis] = span.start
                if array.shape[start+axis] != 1:
                    slices[start+axis] = span
        if not isinstance(array, jax.core.Tracer):
            with jax.ensure_compile_time_eval():
                return array[tuple(slices)], start, offsets
        return array[tuple(slices)], start, offsets

    def wall_edges(value, component, bounds, cfg, name):
        """Domain walls, and metal of a smoothed inverse tensor on the four sides of the section."""
        pinned = np.array(section(wall_masks[component], bounds, cfg, name)[0])
        if name.startswith("aniso_inv_eps"):
            for axis in range(3):
                if axis not in (component, "xyz".index(cfg.normal_axis)):
                    for side in (0, -1):
                        plane = (slice(None),) * axis + (side,)
                        pinned[plane] |= value[plane] < PEC_INV_THRESHOLD
        return pinned

    def wall_normals(component, bounds, cfg, name):
        """H normal to a metal wall is zero on it, whatever permeability its averaging cell holds."""
        pinned = np.zeros(grid.shape, dtype=bool)
        for face in wall_faces:
            if face[0] == "xyz"[component]:
                pinned[(slice(None),) * component + (0 if face.endswith("lo") else -1,)] = True
        return section(pinned, bounds, cfg, name)[0]

    def resolve(cfg, multimode):
        bounds = waveguide_segment_cells(cfg, grid)
        prefix = f"Waveguide port {cfg.port_name!r}: section cells {bounds}: "
        _refuse_waveguide_section_thin_elements(cfg, bounds, other_records, wall_masks, grid)
        for field in ("eps_r", "mu_r"):
            if isinstance(getattr(materials, field), (tuple, list)):
                raise ValueError(prefix + f"per-component {field} is unsupported; " + reason)
        if design_box is not None:
            write, _, _, _ = design_box_window(design_box.bounds, grid.shape)
            if all(max(lo, write[2*a]) < min(hi, write[2*a+1])
                   for a, (lo, hi) in enumerate(bounds)):
                raise ValueError(prefix + f"design_box update window {write} intersects; " + reason)
        portions = [section(array, bounds, cfg, name) for name, array, _, _ in operands]
        arrays = [p[0] for p in portions]
        traced = any(isinstance(x, jax.core.Tracer) for x in arrays)

        def judge(*values):
            scalars = {}
            for (name, _, vacuum, label), value, (_, start, offsets) in zip(operands, values, portions):
                host = np.asarray(value)
                if not host.size:
                    continue
                if name in ("materials.eps_r", "materials.mu_r"):
                    target = float(host.flat[0])
                    scalars[name] = target
                    bad = (host != target) | ~np.isfinite(host) | (host <= 0)
                elif name.startswith("materials.components.mu."):
                    bad = ~np.isclose(host, scalars["materials.mu_r"], rtol=2e-7, atol=0)
                    bad &= ~wall_normals(int(name.rsplit(".", 1)[-1]), bounds, cfg, name)
                elif vacuum is not None:
                    bad = host != vacuum
                else:
                    eps = scalars.get("materials.eps_r", 1.0)
                    target = 1 / eps if name.startswith("aniso_inv_eps") else eps
                    if ".nodes." in name:
                        continue
                    bad = ~np.isclose(host, target, rtol=2e-7, atol=0)
                    component = name.rsplit(".", 1)[-1]
                    if component in ("0", "1", "2") and host.ndim == 3:
                        bad &= ~wall_edges(host, int(component), bounds, cfg, name)
                if np.any(bad):
                    first = tuple(np.argwhere(bad)[0])
                    index = (tuple(int(first[start+a] + offsets[start+a]) for a in range(3))
                             if start >= 0 else tuple(lo for lo, _ in bounds))
                    raise ValueError(prefix + f"{label} ({name})={host[first]!r} at cell {index}; " + reason)
            medium = PortMedium(scalars.get("materials.eps_r", 1.), scalars.get("materials.mu_r", 1.))
            if traced and medium != cfg.medium:
                raise ValueError(prefix + "traced override over the segment cannot be judged before the run; at run time "
                                 f"it gives {medium} where the port was solved for {cfg.medium}. A batch (jax.vmap) is "
                                 "solved for the medium of its first entry; run other media one by one. Inside jax.jit or "
                                 "jax.checkpoint a port takes the medium drawn with plain numbers, and vacuum where any "
                                 "permittivity or permeability number of the model is traced: draw the medium of the run "
                                 "over it and pass what varies as eps_override or mu_r_override, or take the derivative "
                                 "outside. " + reason)
            if (multimode or cfg.multimode) and medium != PortMedium():
                raise ValueError(prefix + f"eps_r={medium.eps_r}, mu_r={medium.mu_r}: multimode filled ports are unsupported; " + reason)
            return medium

        probe_bounds = list(bounds)
        probe_bounds["xyz".index(cfg.normal_axis)] = (cfg.probe_x, cfg.probe_x + 1)
        probe_arrays = [section(array, probe_bounds, cfg, name)[0] for name, array, _, _ in operands]

        def probe_medium(medium, *values):
            matches, descriptions = True, []
            for (name, _, vacuum, label), value in zip(operands, values):
                value = np.asarray(value)
                if name == "materials.eps_r":
                    target = medium.eps_r
                elif name == "materials.mu_r" or name.startswith("materials.components.mu."):
                    target = medium.mu_r
                elif vacuum is not None:
                    target = vacuum
                else:
                    if ".nodes." in name:
                        continue
                    target = 1 / medium.eps_r if name.startswith("aniso_inv_eps") else medium.eps_r
                bad = ~np.isclose(value, target, rtol=2e-7, atol=0)
                component = name.rsplit(".", 1)[-1]
                if name.startswith("materials.components.mu."):
                    bad &= ~wall_normals(int(component), probe_bounds, cfg, name)
                if vacuum is None and name.startswith("aniso_") and component in ("0", "1", "2") and value.ndim == 3:
                    bad &= ~wall_edges(value, int(component), probe_bounds, cfg, name)
                if value.size == 0 or np.any(bad):
                    matches = False
                    descriptions.append(f"{label} ({name})={np.unique(value).tolist()}")
            return matches, "; ".join(descriptions)

        if traced:
            from rfx.errors import RfxUnsupported
            if multimode or cfg.multimode:
                raise RfxUnsupported("waveguide_port_medium_multimode_traced: use single-mode ports "
                                     "with a traced section medium")
            held = {name: value for (name, *_), value in zip(operands, arrays)
                    if name in ("materials.eps_r", "materials.mu_r")}
            if not any(isinstance(value, jax.core.Tracer) for value in held.values()):
                cfg = with_port_medium(cfg, PortMedium(*(
                    float(np.asarray(held[name]).flat[0]) if name in held else 1.
                    for name in ("materials.eps_r", "materials.mu_r"))))

            def judge_traced(*values):
                medium = judge(*values[:len(arrays)])
                if not (cfg.splits_probe_wave and driven_waveguide_indices([cfg], amplitude_field="src_amp")):
                    return
                matches, description = probe_medium(medium, *values[len(arrays):])
                if not matches:
                    raise ValueError(prefix + "traced override puts another medium at the probe plane ("
                                     + description + "); its S21 cannot be split; " + reason)
            traced_check("waveguide port", "section medium", judge_traced, *arrays, *probe_arrays, ordered=True)
            _refuse_waveguide_section_thin_elements(cfg, bounds, edge_records, wall_masks, grid)
            return cfg
        medium = judge(*arrays)
        _refuse_waveguide_section_thin_elements(cfg, bounds, edge_records, wall_masks, grid)
        cfg = with_port_medium(cfg, medium)
        matches, description = probe_medium(medium, *probe_arrays)
        return cfg._replace(probe_medium_matches=matches, probe_medium_description=description)

    from rfx.model.waveguide_medium import follow_section
    weights = updates.get("conformal_weights")
    fitted = ports_on_cut_rows([[resolve(cfg, True) for cfg in group] if isinstance(group, list)
                                else resolve(group, False) for group in waveguide_ports], weights)
    return [cfg if isinstance(cfg, list) else
            follow_section(cfg, waveguide_segment_cells(cfg, grid), materials, weights) for cfg in fitted]
