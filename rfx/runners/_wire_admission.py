"""Lanes whose update cannot carry the radius of a thin PEC wire."""
from __future__ import annotations

from rfx.core.jax_utils import is_tracer
from rfx.errors import RfxUnsupported


def refuse_wire_radius(sim, lane: str) -> None:
    """The radius corrects pairs of E and H edges of the second-order Yee update, which only that update holds."""
    if (lane != "run_subgridded" and getattr(sim, "_solver", "yee") == "yee"
            and getattr(sim, "_stencil_order", 2) == 2):
        return
    if _has_radius_wire(sim):
        raise RfxUnsupported("PEC PolylineWire radius requires second-order Yee without subgridding or ADI")


def refuse_wire_overrides(sim, options):
    """Cell overrides cannot preserve the contour weights or the wire end contacts."""
    for name in ("pec_occupancy_override", "pec_mask_override"):
        if options.get(name) is not None and _has_radius_wire(sim):
            raise RfxUnsupported(
                f"PEC PolylineWire radius cannot be combined with {name}. "
                "Declare the metal as PEC geometry or use radius=0.")


def _has_radius_wire(sim):
    from rfx.runners._admission import _pec_kind, _pec_shapes, _wire_lattice

    for shape in _pec_shapes(sim):
        radius = getattr(shape, "radius", None)
        if getattr(shape, "points", None) is None or is_tracer(radius) or not radius:
            continue
        lattice = _wire_lattice(sim)
        if lattice is None or _pec_kind(sim, shape, lattice) == "pec_wire":
            return True
    return False
