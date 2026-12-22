"""Refusal of dielectrics that subpixel smoothing has no surface for."""
from rfx.errors import RfxUnsupported
from rfx.geometry.smoothing import _get_sdf_fn


def refuse_unsmoothable_dielectrics(pairs):
    """Refuse a declared dielectric that subpixel smoothing cannot place (#3633).

    Called where a ``Simulation``'s declarations become smoothing operands. A
    shape with no signed distance function gives smoothing no surface: the bare
    builders paint its cell-centre mask at each E component's own index, half a
    cell off along that component's two transverse axes.
    """
    for shape, _ in pairs:
        if _get_sdf_fn(shape) is None:
            declared = getattr(shape, "declared", shape)
            raise RfxUnsupported(
                f"subpixel smoothing cannot place the dielectric {type(declared).__name__}: it has "
                "no signed distance function, so smoothing has no surface for it, and its cell "
                "staircase would sit half a cell off on each E component. Use "
                "subpixel_smoothing=False for this scene, or declare the body as a Box, Sphere "
                "or Cylinder; see docs/guides/known_limitations.md, \"Subpixel smoothing refuses "
                "a dielectric shape with no signed distance\".")
