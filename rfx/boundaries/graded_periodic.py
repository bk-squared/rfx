"""Specific periodic refusals of the single-device graded runner."""
from rfx.core.jax_utils import is_tracer
from rfx.errors import RfxRefusal, RfxUnsupported


def refuse_traced_period(sim):
    """Name a traced profile along a periodic axis before the mesh is built from it."""
    for axis in sim._periodic_axes or "":
        if is_tracer(getattr(sim, f"_d{axis}_profile")):
            raise RfxUnsupported(
                f"A traced d{axis}_profile along the periodic axis {axis!r} is not implemented. "
                f"Give d{axis}_profile as plain numbers, which may differ along the axis, and trace the "
                "cells of another axis or a value of the model")


def admit_graded_periodic(sim):
    """Keep unsupported periodic declarations from reaching a time step."""
    axes = sim._periodic_axes or ""
    if not axes:
        return
    if sim._interface_eps == "dual_average":
        raise NotImplementedError(
            f"interface_eps='dual_average' with graded periodic axes {axes!r} "
            "is not implemented; use the default interface_eps on a periodic axis")
    if sim._tfsf is not None:
        if set(axes) != {"y", "z"}:
            raise NotImplementedError(
                f"A plane wave with only {axes!r} periodic on the graded mesh is not "
                "implemented; declare both y and z periodic")
        ends = sim._boundary_spec.x
        near, far = (ends.lo, ends.hi) if sim._tfsf.direction == "+x" else (ends.hi, ends.lo)
        if near != "cpml" or far not in ("cpml", "pec", "pmc"):
            raise RfxRefusal(
                f"A plane wave with x faces {ends.lo!r} and {ends.hi!r} needs CPML on the source side "
                "and CPML, PEC or PMC at the far end.")
    refuse_traced_period(sim)


def admit_periodic_s_lane(sim):
    """Raise the one-device lane's own periodic refusal before an S request is admitted."""
    if sim._periodic_axes and sim._refinement is not None:
        from rfx.runners._admission import admit
        admit(sim, "run_subgridded")
    elif sim._uses_nonuniform_mesh:
        admit_graded_periodic(sim)
