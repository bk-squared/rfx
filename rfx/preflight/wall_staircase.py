"""Preflight notices of wall loss on shapes the mesh draws as a staircase."""
import numpy as np

from rfx.core.jax_utils import is_tracer
from rfx.core.yee import MU_0
from rfx.geometry.composite import drawn_entry
from rfx.geometry.csg import OrientedBox
from rfx.model.stair_area import along_the_mesh, states_normals
from rfx.preflight._common import PreflightWarning
from rfx.preflight._subjects import finding_subjects

THIN_AGAINST_THE_CELL = 0.1
UNEQUAL_CELLS = 1.2


def _across(stairs):
    """The largest ratio of two cells across one of the stairs, and the smallest cell across any of them."""
    normals, small, large = stairs
    slanted = normals > OrientedBox.orthogonality_tolerance
    ratio = np.where(slanted, large, 0.).max(axis=1) / np.where(slanted, small, np.inf).min(axis=1)
    return ratio.max(), small[slanted].min()


def warn_wall_staircase(sim, warn) -> None:
    """Report coated shapes whose drawn surface is not known, and stairs whose loss the drawn area does not settle."""
    def report(shapes, text):
        kinds = ", ".join(sorted({type(shape).__name__ for shape in shapes}))
        warn.warn(PreflightWarning(
            f"add_wall_loss on {kinds} {text}", code="wall_loss_staircase", severity="warning",
            source="warn_wall_staircase", **finding_subjects(sim, objects=tuple(shapes))))

    unknown, corrected = {}, []
    slanted = any(states_normals(e.shape) and not along_the_mesh(e.shape) for e in sim._geometry)
    for wall in getattr(sim, "_wall_losses", ()):
        pieces = [] if wall.shape is None else [e.shape for e in sim._geometry if drawn_entry(e).shape is wall.shape]
        if any(not states_normals(piece) for piece in pieces):
            if not all(map(along_the_mesh, pieces)):
                unknown[id(wall.shape)] = wall.shape
        elif pieces and slanted:
            corrected.append(wall)
    root = sim._campaign_ctx().bind_realization() if corrected else None
    if root is not None:
        from rfx.model.wall_loss import slanted_stairs
        for wall, (stairs, mixed) in zip(corrected, slanted_stairs(sim, root, [wall.shape for wall in corrected])):
            if mixed:
                report([wall.shape], (
                    "has cells at its open surface that metal of a shape without stated normals takes or adjoins. On "
                    "this mesh all of it keeps the loss of the mesh's stairs, which tends to 4/pi times that of the "
                    "drawn surface for a round rod as the cells shrink. Once a cell lies between that metal and the "
                    "cells at the open surface, this body has the loss of the drawn surface. Draw the other metal from "
                    "Cylinder, Sphere, PolylineWire, Box, OrientedBox or MeshShape directly, or keep it two cells "
                    "away from this surface. MeshShape uses the normals of the imported triangles."))
            if stairs is None or mixed:
                continue
            ratio, cell = _across(stairs)
            if not (is_tracer(wall.f0) or is_tracer(wall.sigma_bulk)):
                omega_mu = 2 * np.pi * float(wall.f0) * MU_0
                share = np.sqrt(omega_mu / (2 * float(wall.sigma_bulk))) / (omega_mu * cell)
                if share > THIN_AGAINST_THE_CELL:
                    report([wall.shape], (
                        f"has a surface resistance of {share:.2g} times omega mu0 times the smallest cell across its "
                        f"stairs at f0 = {float(wall.f0) / 1e9:.4g} GHz. Above {THIN_AGAINST_THE_CELL:g} at the "
                        "frequency of the fields, the current leaves the corners of the mesh's stairs and the loss "
                        "reads too low, by about 1 % at 0.1 and 4 % at 0.2 for a round wire. Use larger cells for "
                        "this resistance."))
            if ratio > UNEQUAL_CELLS:
                report([wall.shape], (
                    f"has slanted faces on cells whose sizes differ by a factor of {ratio:.2g} between the axes. The "
                    "loss then depends on the direction of the current along the stairs, on finer cells of the same "
                    "shape too: it reads up to 4 % too high at a factor of 1.2, 10 % at 1.5 and 20 % at 2 on the worst "
                    "slanted plane calculated, and no limit is known. Use cells of equal size across the metal."))
    if unknown:
        report(unknown.values(), (
            "uses staircase faces, and the shape does not state its own normals. Where its surface is curved or "
            "slanted, refining does not bring the loss to that of the drawn surface: it tends to 4/pi times it for a "
            "round rod, 1.5 times for a sphere and up to 1.73 times for a plane on equal cells. Draw it from "
            "Cylinder, Sphere, PolylineWire, OrientedBox or MeshShape directly, or check loss and Q against an "
            "independent reference for the same shape and mode. MeshShape uses the normals of the imported triangles."))
