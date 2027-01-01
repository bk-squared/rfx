"""How an optimizer writes its design into a run: in the whole grid, or in a design box whose record is smaller."""
import warnings

from rfx.api._ad_memory_types import ADMemoryUnavailable
from rfx.errors import DesignBoxRefusal

NOT_CARRIED = (
    ("_waveguide_ports", "waveguide ports"), ("_msl_ports", "microstrip ports"), ("_coaxial_ports", "coaxial ports"),
    ("_floquet_ports", "Floquet ports"), ("_tfsf", "a plane-wave source"), ("_thin_conductors", "thin conductors"),
    ("_pinned_sheets", "pinned sheets"), ("_current_moments", "a current-moment monitor"),
    ("_refinement", "a refined region"))


class DesignRoute:
    """``method`` is "box" or "full"; ``reason`` says why the whole grid is used."""

    def __init__(self, method, reason=""):
        self.method, self.reason = method, reason

    def solve(self, full, box):
        """The result of the chosen path. Only the box's own refusal, raised in setup, changes the path, once.

        A refused box is not the run of the user, so its warnings are dropped. Those of a box that ran are given on,
        with one registry, so that the caller's filter shows equal ones once as in a run on the whole grid.
        """
        if self.method == "box":
            with warnings.catch_warnings(record=True) as raised:
                warnings.simplefilter("always")
                try:
                    result = box()
                except DesignBoxRefusal as refusal:
                    self.method, self.reason = "full", str(refusal)
            if self.method == "box":
                shown: dict = {}
                for w in raised:
                    warnings.warn_explicit(w.message, w.category, w.filename, w.lineno, registry=shown, source=w.source)
                return result
        return full()


def choose_design_route(sim, grid, region, nodes, n_steps, *, requested, design="permittivity", settings=(),
                        poles=False):
    """Use the box where it computes the same model and its record is not estimated to be larger.

    The box keeps the drawn permittivity everywhere but in its own update. ``NOT_CARRIED`` lists the declarations
    that read the permittivity elsewhere, or that no comparison with the whole-grid design covers. ``settings``
    names the options of the caller that ask for another record than the box keeps.
    """
    if requested not in ("full", "auto"):
        raise ValueError(f"design_method must be 'full' or 'auto', got {requested!r}")
    if requested == "full":
        return DesignRoute("full", "requested")
    reason = _not_carried(sim, grid, region, nodes, settings, poles)
    return DesignRoute("full", reason) if reason else _smaller_record(sim, region, n_steps, design)


def _not_carried(sim, grid, region, nodes, settings, poles):
    if settings:
        return f"the caller set {', '.join(settings)}"
    if sim._uses_nonuniform_mesh:
        return "a graded mesh"
    if any(sim._periodic_flags()):
        return "a periodic axis"
    found = [text for name, text in NOT_CARRIED if getattr(sim, name)]
    if any(port.reference_plane_cells is not None for port in sim._ports):
        found.append("a port with a reference plane")
    if sim._boundary_spec.conformal_faces():
        found.append("conformal walls")
    if sim._stencil_order != 2:
        found.append("the fourth-order stencil")
    if poles:
        found.append("a material with poles or a Kerr coefficient")
    if found:
        return "the model has " + ", ".join(found)
    if tuple(v for axis in nodes for v in (axis.start, axis.stop)) != sim._design_box_bounds_from_corners(grid, region):
        return "the design has other cells than its region, after a filter or at the absorber"
    return ""


def _smaller_record(sim, region, n_steps, design):
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            full = sim.estimate_ad_memory(n_steps, design=design).ad_full_gb
            box = sim.estimate_ad_memory(n_steps, design=design, design_box=region, checkpoint=False).ad_full_gb
    except ADMemoryUnavailable as error:
        cause = error.__cause__
        return DesignRoute("full", str(cause) if isinstance(cause, DesignBoxRefusal) else f"no memory estimate: {error}")
    if box > full:
        return DesignRoute("full", f"the box is estimated to need {box:.2f} GB, the whole grid {full:.2f} GB")
    return DesignRoute("box")
