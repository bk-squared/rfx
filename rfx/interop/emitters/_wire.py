"""Project a physical wire as a path or as round, axial segments."""

from rfx.interop._shapes import shape_from_dict
from rfx.interop._errors import UnsupportedDesignFeature


def wire_path(params, what, refuse):
    try:
        wire = shape_from_dict({"kind": "polyline_wire", "params": params})
    except UnsupportedDesignFeature as error:
        raise refuse(f"{what} polyline_wire", str(error)) from error
    if wire.radius <= 0:
        raise refuse(f"{what} polyline_wire radius", "a lattice filament has no physical radius to export")
    if len(wire.points) < 2:
        raise refuse(f"{what} polyline_wire", "a wire needs at least two points")
    return wire


def wire_cylinders(params, what, refuse):
    wire = wire_path(params, what, refuse)
    for start, stop in zip(wire.points, wire.points[1:]):
        axes = [a for a in range(3) if start[a] != stop[a]]
        if len(axes) != 1:
            raise refuse(f"{what} polyline_wire radius", "round segments require distinct axis-aligned endpoints")
        axis = axes[0]
        yield dict(center=[(x+y)/2 for x, y in zip(start, stop)], axis="xyz"[axis],
                   radius=wire.radius, height=abs(stop[axis] - start[axis]))
