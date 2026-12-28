"""The extent of wires that are solved as filaments with a radius below the cell."""

import numpy as np


def radius_wire_bounds(sim):
    """Centre-line bounds by shape id; the surface of such a wire is not on the mesh."""
    bounds: dict = {}
    if not any(hasattr(e.shape, "points") and getattr(e.shape, "radius", None) is not None
               for e in sim._geometry):
        return bounds
    ctx = sim._campaign_ctx()
    if ctx.error is None:
        for entry in ctx.pec_entries():
            if entry.kind == "wire" and entry.wire.radius:
                points = np.asarray(entry.shape.points)
                bounds[id(entry.shape)] = (points.min(axis=0), points.max(axis=0))
    return bounds
