"""Admission for the single-device full permittivity tensor."""

from rfx.errors import RfxUnsupported

FULL_TENSOR_MESSAGE = (
    "subpixel_smoothing='full_tensor' is supported on a single-device Yee mesh only; "
    "True gives the diagonal (first-order) smoothing on this path"
)

TRACED_SIGMA_GEOMETRY = (
    "subpixel_smoothing='full_tensor' with a traced conductivity (sigma) and a traced shape "
    "coordinate or mesh is refused: the edge fractions that weight the conductivity are built "
    "from concrete geometry. Trace one of the two at a time."
)

OPTION_WORDS = {
    "subpixel_smoothing": ("full_tensor", "kottke_pec"),
    "conformal_pec": ("cut_cell_floor",),
}


def admit_option_word(option, value):
    """Normalize flags to Python bool, preserve None and known words, refuse other values."""
    words = OPTION_WORDS[option]
    if value in (False, True):
        return bool(value)
    if value is None or value in words:
        return value
    raise RfxUnsupported(
        f"{option}={value!r} is not a known value. Use one of False, True, "
        + ", ".join(repr(word) for word in words) + ".")


def _traced_materials(sim, attribute):
    """Names of placed materials with a traced value for the given property."""
    from rfx.core.jax_utils import is_tracer
    used = {entry.material_name for entry in getattr(sim, "_geometry", ())}
    return [name for name, spec in getattr(sim, "_materials", {}).items()
            if name in used and is_tracer(getattr(spec, attribute, None))]


def _traced_coordinates(sim):
    """Materials of dielectric entries with a traced shape coordinate, and whether a dielectric Box is present."""
    from rfx.core.jax_utils import is_tracer
    from rfx.geometry.box_content import is_exact_box
    from rfx.geometry.smoothing import _shape_parameters
    from rfx.model.materials import assembled_as_pec
    placed = getattr(sim, "_geometry", ())
    traced = {e.material_name for e in placed if any(is_tracer(p) for p in _shape_parameters(e.shape))}
    if traced.intersection(_traced_materials(sim, "sigma")):
        from rfx._traced_inputs import SIGMA_ROUTES
        raise RfxUnsupported(f"{TRACED_SIGMA_GEOMETRY} {SIGMA_ROUTES}")
    entries = [e for e in placed if not assembled_as_pec(sim, e)]
    names = dict.fromkeys(e.material_name for e in entries if e.material_name in traced)
    return list(names), any(is_exact_box(e.shape) for e in entries)


def admit_full_tensor(sim, value, *, distributed=False, devices=None, unsupported=False):
    """Refuse a consumer that cannot carry every node-tensor coupling.

    A traced permittivity is refused: under ``jax.jit`` / ``jax.grad``
    the node-tensor build classifies cell fractions in float32, so a face on
    grid nodes is solved as a different model than the concrete float64
    build. A traced conductivity scales edge fractions built at concrete
    geometry and permittivity.
    A traced shape coordinate is refused when a dielectric Box is in the
    scene: the exact box content is scoped on concrete coordinates.
    """
    admit_option_word("subpixel_smoothing", value)
    if value != "full_tensor":
        return
    if (unsupported or distributed or (devices is not None and len(devices) > 1)
            or sim._solver != "yee"
            or sim._refinement is not None):
        raise NotImplementedError(FULL_TENSOR_MESSAGE)
    traced = _traced_materials(sim, "eps_r")
    if traced:
        raise RfxUnsupported(
            "subpixel_smoothing='full_tensor' with a traced permittivity (material(s) "
            + ", ".join(repr(n) for n in traced) + ") is refused: the full-tensor "
            "build under jax.jit / jax.grad classifies grid-aligned faces in float32 and "
            "solves a different model from the concrete run. Use subpixel_smoothing=True "
            "or 'kottke_pec' for a gradient over eps_r; see docs/guides/known_limitations.md, "
            "full-tensor smoothing at box edges.")
    traced, beside_box = _traced_coordinates(sim)
    if traced and beside_box:
        from rfx.geometry.box_content import traced_coordinate_message
        raise RfxUnsupported(traced_coordinate_message(traced))
    if traced and _traced_materials(sim, "sigma"):
        raise RfxUnsupported(TRACED_SIGMA_GEOMETRY)
