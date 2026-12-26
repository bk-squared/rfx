"""Specific periodic refusals of the single-device graded runner."""
import numpy as np

from rfx.core.jax_utils import is_tracer
from rfx.errors import RfxRefusal, RfxUnsupported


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
    for axis in axes:
        profile = getattr(sim, f"_d{axis}_profile")
        if profile is not None and (is_tracer(profile) or not np.all(
                np.asarray(profile) == np.asarray(profile)[0])):
            raise RfxUnsupported(
                f"Graded periodic axis {axis!r} requires a constant profile; "
                "use a constant spacing along a periodic axis")


def admit_periodic_s_lane(sim):
    """Raise the one-device lane's own periodic refusal before an S request is admitted."""
    if sim._periodic_axes and sim._refinement is not None:
        from rfx.runners._admission import admit
        admit(sim, "run_subgridded")
    elif sim._uses_nonuniform_mesh:
        admit_graded_periodic(sim)
