"""S requests that drive a port beside a magnetic wall on which another port stands.

A port on a magnetic wall is the whole port: its wave is that of the whole
model. A port beside the wall is one of two mirror images, and driving it drives
its image too. Its column then holds the sum of both images' responses, twice
the S of the whole structure where the two are alike. The column of a port on
the wall is right for both kinds.
"""

from __future__ import annotations

from rfx.boundaries.pmc import magnetic_image_faces


def _host_grid(sim):
    from rfx.model.graded_grid import NonUniformGrid, host_nominal_grid
    grid = sim._build_realized_grid()
    return host_nominal_grid(grid) if isinstance(grid, NonUniformGrid) else grid


def _impedance_port_walls(grid, faces, entry):
    from rfx._internal._grid_metric import field_index
    node = field_index(grid, entry.position, entry.component)
    along = "xyz".index(entry.component[1])
    return frozenset(
        face for face in faces for axis in ["xyz".index(face[0])]
        if axis != along and node[axis] == (0 if face.endswith("lo") else grid.shape[axis] - 1))


def _microstrip_walls(grid, entry):
    from rfx.sources.msl_port import msl_axis_roles, msl_half_strip, msl_port_from_entry
    end = msl_half_strip(grid, msl_port_from_entry(entry))
    return frozenset() if end is None else frozenset([f"{msl_axis_roles(entry.direction)[1]}_{end}"])


def drive_beside_a_port_wall(sim, *, pins=True, strips=True, driven_only=False):
    """Why an S request over the named kinds of port has no whole-model S, or None.

    ``driven_only`` reads S from the declared drives; otherwise every port is
    driven in turn. A port on one of two opposite walls occurs once per period of
    the images, so it stands on both.
    """
    ports = [p for p in sim._ports if p.is_port] if pins else []
    lines = list(sim._msl_ports) if strips else []
    if not sim._boundary_spec.pmc_faces() or len(ports) + len(lines) < 2:
        return None
    grid = _host_grid(sim)
    faces = magnetic_image_faces(sim._boundary_spec.pmc_faces(), grid.shape, sim._periodic_flags())
    walls = [("port at ({:g}, {:g}, {:g}) m".format(*map(float, p.position)),
              _impedance_port_walls(grid, faces, p), p.excite) for p in ports]
    walls += [(f"MSL port {p.name!r}", _microstrip_walls(grid, p), p.excite) for p in lines]
    for label, own, excite in walls:
        for other, theirs, _ in walls:
            missing = sorted(face for face in theirs if face[0] not in {f[0] for f in own})
            if missing and (excite or not driven_only):
                return (
                    f"this S request drives the {label} beside the magnetic wall {missing[0]} on which the {other} "
                    "stands. Its mirror image is driven with it, so its S column would add the responses to both. "
                    "Solve the whole structure without the wall"
                    + (", or drive only a port on the wall." if driven_only else "."))
    return None
