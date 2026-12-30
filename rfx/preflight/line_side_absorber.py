"""Microstrip lines that run close to a side absorber with few layers.

The near field of the strip reaches the absorber along the whole line. A thin
absorber sends part of it back into the line, so the error of S grows with the
length of the line, and |S| can exceed 1.
"""
from __future__ import annotations

from rfx.model.msl_mesh import checked_on_nominal_mesh
from rfx.preflight._common import PreflightWarning
from rfx.preflight._msl_clearance import clearance_face, trace_span
from rfx.preflight._not_judged import is_tracer_error, not_judged
from rfx.preflight._subjects import finding_subjects

LINE_SIDE_LAYERS = 12
"""Fewest layers whose S stayed within 0.01 of a deep absorber on every measured line."""
SILENT_CLEARANCE_HEIGHTS = 2.88
"""Solved strip edge to the face, in substrate heights, of the measured line drawn three heights away."""
_NAME = "preflight_line_side_absorber"


def preflight_line_side_absorber(sim, warn) -> None:
    """Name the microstrip ports whose strip lies near a side absorber that is too thin for it."""
    if not sim._msl_ports or checked_on_nominal_mesh(sim, preflight_line_side_absorber, warn):
        return
    from rfx.sources.msl_port import _msl_grid_geometry, msl_axis_roles

    layers = sim._preflight_face_layers()
    if not any(0 < count < LINE_SIDE_LAYERS for count in layers.values()):
        return
    try:
        grid = sim._build_realized_grid()
        nodes, _ = _msl_grid_geometry(grid)
        assembled = sim._msl_assemble_once()
    except (ValueError, TypeError, NotImplementedError) as exc:
        if is_tracer_error(exc):
            not_judged(None, _NAME)
        return
    near, ports = [], []
    for index, port in enumerate(sim._msl_ports):
        along, across, normal = ("xyz".index(name) for name in msl_axis_roles(port.direction)[:3])
        height, axis = float(port.height), "xyz"[across]
        trace = float(port.position[normal]) + height
        if assembled is not None:
            try:
                trace = float(sim._msl_conductor_gap(port, assembled)["trace"])
            except ValueError:
                continue
        low, high, _ = trace_span(
            grid, nodes, sim._domain, assembled, (along, across, normal), float(port.position[along]),
            trace, float(port.position[across]), float(port.width))
        for end, sign in (("lo", -1), ("hi", 1)):
            count = layers.get(f"{axis}_{end}", 0)
            if not 0 < count < LINE_SIDE_LAYERS:
                continue
            face, _ = clearance_face(grid, nodes, sim._domain, sim._dx, count, axis, across, end)
            clearance = sign * (face - (high if end == "hi" else low))
            if clearance < SILENT_CLEARANCE_HEIGHTS * height:
                near.append(f"port {port.name!r}: {clearance / height:.2f} h from face {axis}_{end} "
                            f"({count} layers)")
                if ("_msl_ports", index) not in ports:
                    ports.append(("_msl_ports", index))
    if not near:
        return
    warn.warn(PreflightWarning(
        "The strip of a microstrip line runs close to a side absorber with few layers (h is the substrate height, "
        "distances are to the solved strip edge): "
        + "; ".join(near) + ". The absorber returns part of the strip's near field to the line. The error of S grows "
        "with the length of the line and with a finer mesh, and |S| can exceed 1; a longer record does not remove it. "
        "Measured on a straight 50 ohm line (eps_r 3.66, strip drawn 1 h from the faces, 5 cells per h, 0.5 to 5 GHz): "
        "8 layers change S by 0.004, 0.011 and 0.029 at 32, 64 and 128 h between the ports, 12 layers by 0.005 at "
        f"128 h, against 16 layers. Use at least {LINE_SIDE_LAYERS} layers on these faces (cpml_layers), and the default "
        "16 on a long line whose |S| must not exceed 1, or keep the solved strip edge 3 h or more away from them.",
        **finding_subjects(sim, objects=tuple(ports)),
        code="line_beside_thin_absorber", source=_NAME), stacklevel=3)
