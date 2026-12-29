"""Tell the user what loss a surface-impedance sheet of a metal has, where it ends inside the domain."""
from __future__ import annotations

from rfx.core.jax_utils import is_tracer
from rfx.geometry.csg import Box
from rfx.materials.thin_conductor import sheet_bounds, sheet_normal_axis
from rfx.preflight._common import PreflightWarning
from rfx.preflight._not_judged import not_judged
from rfx.preflight._subjects import finding_subjects

CODE = "sheet_strip_loss"
MAX_LISTED = 5
SOURCE = "warn_sheet_strip_loss"


def ends_inside(sim, shape):
    """Whether a flat shape leaves a part of its plane free inside the domain. None where a traced length decides."""
    lo, hi = sheet_bounds(shape)
    if type(shape) is not Box or lo is None or hi is None:
        return True
    if any(is_tracer(v) for ends in (lo, hi, sim._domain) for v in ends):
        return None
    normal, slack = sheet_normal_axis(lo, hi), 1e-6
    for a, axis in enumerate("xyz"):
        low, high, end = min(float(lo[a]), float(hi[a])), max(float(lo[a]), float(hi[a])), float(sim._domain[a])
        full = (high - low >= (1 - slack) * end if axis in sim._boundary_spec.periodic_axes()
                else low <= slack * end and high >= (1 - slack) * end)
        if a != normal and not full:
            return True
    return False


def warn_sheet_strip_loss(sim, warn) -> None:
    """Report surface-impedance sheets of a metal that do not fill their plane.

    Whether the field lies on one side of a sheet, which the model gets right, or on both is a matter of the solution
    and not of the drawing. The line states both cases and names every sheet that can be the second.
    """
    named = []
    for index, conductor in enumerate(getattr(sim, "_thin_conductors", ())):
        sigma = conductor.sigma_bulk
        if conductor.surface_impedance_f0 is None or not is_tracer(sigma) and float(sigma) < sim._PEC_SIGMA_THRESHOLD:
            continue
        inside = ends_inside(sim, conductor.shape)
        if inside is None:
            not_judged(None, SOURCE)
        elif inside:
            named.append((index, conductor))
    if not named:
        return
    listed = ", ".join(f"thin_conductor[{i}]" for i, _ in named[:MAX_LISTED])
    more = f" and {len(named) - MAX_LISTED} more" if len(named) > MAX_LISTED else ""
    warn.warn(PreflightWarning(
        f"surface_impedance_f0 on {listed}{more}: the sheet has the resistance of one metal face. That is right where "
        "the field lies on one side of it, as on a ground plane. A strip carries current on both faces, and its sheet "
        "has no thickness that spreads the current at the edges: for microstrip 0.1 to 1 mm wide its conductor loss "
        "reads 1.4 to 4.2 times that of a copper foil, by the mesh. For the loss of a line, draw the strip as a PEC Box "
        "of its thickness with add_wall_loss(shape=...); such metal must not reach into an absorber.",
        code=CODE, severity="warning", source=SOURCE,
        **finding_subjects(sim, objects=tuple(conductor for _, conductor in named))))
