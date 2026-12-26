"""Smoothing option conflicts and declaration-level advisories."""

import warnings
from weakref import WeakSet

from rfx._warning_origin import user_stacklevel
from rfx.core.jax_utils import is_tracer
from rfx.errors import ConfigurationWarning, RfxUnsupported
from rfx.geometry.csg import Cylinder, Sphere
from rfx.model.smoothing_admission import admit_full_tensor

_warned_kottke_pec = WeakSet()


def warn_kottke_pec_volume(sim, subpixel_smoothing):
    """Warn once per declaration, on the host even under an outer JAX trace."""
    if subpixel_smoothing != "kottke_pec" or sim in _warned_kottke_pec:
        return
    from rfx.geometry.rasterize_grid import _box_zero_axes
    from rfx.model.materials import assembled_as_pec

    message = None
    for entry in sim._geometry:
        if not assembled_as_pec(sim, entry):
            continue
        shape = entry.shape
        lo, hi = getattr(shape, "corner_lo", None), getattr(shape, "corner_hi", None)
        if lo is not None and hi is not None and _box_zero_axes(lo, hi):
            continue
        if getattr(shape, "points", None) is not None and shape.radius == 0:
            continue
        message = (
            "subpixel_smoothing='kottke_pec' with a PEC volume is "
            "experimental, not recommended for metal; see known limitations, "
            '"A metal face resting on a dielectric between grid nodes"'
        )
        if isinstance(shape, Sphere) or (
            isinstance(shape, Cylinder)
            and (is_tracer(shape.height) or float(shape.height) > 0)
            and (is_tracer(shape.radius) or float(shape.radius) > 0)
        ):
            kind = "Sphere" if isinstance(shape, Sphere) else "Cylinder"
            message = (
                f"subpixel_smoothing='kottke_pec' on the closed curved PEC {kind} "
                f"'{entry.material_name}': on a PEC sphere at ka 6 with cells of λ/20 "
                "the extinction missed Mie by 20–51 % (the staircase by 13–14 %), "
                "and a late field of 3–5 % of the peak stayed after the pulse. "
                "Use subpixel_smoothing=False (the staircase), or judge the result "
                "over three refinements; see known limitations, "
                '"Subpixel smoothing with "kottke_pec" leaves a late field around '
                'a closed curved metal body".'
            )
            break
    if message is not None:
        warnings.warn(message, ConfigurationWarning, stacklevel=user_stacklevel())
        _warned_kottke_pec.add(sim)


def _require_nonuniform_mode(mode):
    if not mode or mode in (True, "full_tensor"):
        return
    raise RfxUnsupported(
        f"subpixel_smoothing={mode!r} is not supported on the non-uniform mesh path. "
        "Use False, True or 'full_tensor', or drop the dx/dy/dz profile.")


def refuse_forward_smoothing(sim, *, subpixel_smoothing,
                             eps_override, pec_occupancy, design_occupancy):
    """Admit smoothing only on forward lanes that carry the tensor."""
    if subpixel_smoothing and isinstance(eps_override, (tuple, list)):
        raise RfxUnsupported("subpixel_smoothing cannot take CellComponents or a sequence for "
                             "eps_override. Omit smoothing and use rfx.CellComponents.")
    admit_full_tensor(sim, subpixel_smoothing)
    from rfx.model.tensor_operands import refuse_full_tensor_conformal
    faces = sim._boundary_spec.conformal_faces()
    refuse_full_tensor_conformal(subpixel_smoothing, bool(faces), faces)
    if not subpixel_smoothing:
        return
    if sim._uses_nonuniform_mesh:
        _require_nonuniform_mode(subpixel_smoothing)
    refuse_smoothing_overrides(subpixel_smoothing=subpixel_smoothing,
        eps_override=eps_override, pec_occupancy=pec_occupancy,
        design_occupancy=design_occupancy)


def refuse_nonuniform_smoothing(sim, **options):
    """Apply the shared tensor admission and material-override fences."""
    _require_nonuniform_mode(options['subpixel_smoothing'])
    admit_full_tensor(sim, options['subpixel_smoothing'])
    refuse_smoothing_overrides(**options)


def refuse_smoothing_overrides(*, subpixel_smoothing, eps_override=None, sigma_override=None,
                               pec_occupancy=None, design_occupancy=None):
    """Reject cell overrides that conflict with the smoothed edge materials."""
    if not subpixel_smoothing:
        return
    if eps_override is not None:
        raise RfxUnsupported(
            "subpixel_smoothing builds the permittivity tensor from declared shapes; "
            "eps_override would not reach the solve. Omit smoothing or eps_override.")
    if subpixel_smoothing == "full_tensor" and sigma_override is not None:
        raise RfxUnsupported(
            "subpixel_smoothing='full_tensor' cannot combine with sigma_override: "
            "a cell array has no material fill fractions. Declare sigma on each material "
            "or omit full_tensor smoothing.")
    if pec_occupancy is not None or design_occupancy is not None:
        raise RfxUnsupported(
            "subpixel_smoothing cannot combine with pec_occupancy / design_occupancy: "
            "they supply a second inverse-permittivity operator.")
