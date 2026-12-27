"""Preflight notice of wall loss on shapes the mesh draws as a staircase."""
import numpy as np

from rfx.geometry.csg import Box, OrientedBox
from rfx.preflight._common import PreflightWarning
from rfx.preflight._subjects import finding_subjects


def warn_wall_staircase(sim, warn) -> None:
    """Report coated shapes whose faces are not known to follow grid axes."""
    affected = {}
    for wall in getattr(sim, "_wall_losses", ()):
        shape = wall.shape
        if shape is None or type(shape) is Box:
            continue
        if type(shape) is OrientedBox:
            rotation = np.abs(np.asarray(shape.rotation))
            if np.allclose(rotation, np.rint(rotation), rtol=0.,
                           atol=OrientedBox.orthogonality_tolerance):
                continue
        affected[id(shape)] = shape
    if not affected:
        return
    kinds = ", ".join(sorted({type(shape).__name__ for shape in affected.values()}))
    warn.warn(PreflightWarning(
        f"add_wall_loss on {kinds} uses staircase faces. For curved or slanted "
        "surfaces, the loss stays too large on any mesh, 1.2 times for a round "
        "rod and up to 1.26 times seen, so refining does not cure it. Check "
        "against an independent reference for the same shape and mode before "
        "using loss or Q.",
        code="wall_loss_staircase", severity="warning", source="warn_wall_staircase",
        **finding_subjects(sim, objects=tuple(affected.values())),
    ))
