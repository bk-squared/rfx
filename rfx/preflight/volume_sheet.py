"""Compare coincident drawn Box faces with realized sheet edge spans."""

import numpy as np

from rfx._internal._grid_metric import node_tie_tol
from rfx.geometry.composite import entry_labels
from rfx.geometry.coverage import box_axis_volume
from rfx.geometry.csg import Box
from rfx.geometry.rasterize_grid import volume_domain_faces
from rfx.preflight._common import PreflightWarning
from rfx.preflight._subjects import finding_subjects


def warn_volume_sheet_edge_mismatch(warnings, ctx, sheets):
    """Warn on equal drawn spans whose realized node spans differ."""
    volumes = [(f"{label} ({entry.material_name})", entry)
               for label, entry in zip(entry_labels(ctx.sim), ctx.sim._geometry)
               if isinstance(entry.shape, Box) and
               all(h > l for l, h in zip(entry.shape.corner_lo, entry.shape.corner_hi))]
    faces = volume_domain_faces(ctx.grid) or (None,) * 3
    for sheet in sheets:
        if sheet.sheet is None or sheet.lo is None:
            continue
        normal = int(sheet.sheet.normal_axis)
        plane = float(sheet.lo[normal] + sheet.hi[normal]) / 2
        for label, entry in volumes:
            volume = entry.shape
            tol = node_tie_tol(plane, ctx.spacings[normal])
            if not any(abs(plane - face[normal]) <= np.max(tol)
                       for face in (volume.corner_lo, volume.corner_hi)):
                continue
            tangents = tuple(a for a in range(3) if a != normal)
            if any(sheet.hi[a] < volume.corner_lo[a] or sheet.lo[a] > volume.corner_hi[a]
                   for a in tangents):
                continue
            for position, axis in enumerate(tangents):
                nodes, images = np.asarray(ctx.nodes[axis]), 1
                if 'xyz'[axis] in getattr(ctx.grid, 'periodic_axes', ''):
                    period = float(ctx.grid.domain[axis])
                    line = nodes[:ctx.grid.shape[axis]]
                    first = int(np.floor(max(sheet.lo[axis], -period) / period))
                    images = int(np.ceil(min(sheet.hi[axis], 2 * period) / period)) - first
                    images = max(images, 1)
                    nodes = np.append(np.concatenate([line + (first + m) * period for m in range(images)]),
                                      line[0] + (first + images) * period)
                widths = np.diff(nodes)
                if not len(widths):
                    continue
                tie = float(np.max(node_tie_tol(sheet.lo[axis], widths)))
                if (abs(sheet.lo[axis] - volume.corner_lo[axis]) > tie or
                        abs(sheet.hi[axis] - volume.corner_hi[axis]) > tie):
                    continue
                cells = np.flatnonzero(box_axis_volume(
                    (nodes[:-1] + nodes[1:]) / 2, volume.corner_lo[axis],
                    volume.corner_hi[axis], widths, faces[axis]))
                edges = np.asarray(sheet.sheet.edge_u if position == 0 else sheet.sheet.edge_v).any(
                    axis=1 if position == 0 else 0)
                if 'xyz'[axis] in getattr(ctx.grid, 'periodic_axes', ''):
                    middle = (nodes[:-1] + nodes[1:]) / 2
                    edges = np.resize(edges, ctx.grid.shape[axis] * images) & (
                        middle > sheet.lo[axis] - widths / 2) & (middle < sheet.hi[axis] + widths / 2)
                indices = np.flatnonzero(edges)
                if not len(cells) or not len(indices):
                    continue
                solid = nodes[[cells[0], cells[-1] + 1]]
                planar = nodes[[indices[0], indices[-1] + 1]]
                if np.max(np.abs(solid - planar)) <= tie:
                    continue
                difference = ((solid[1] - solid[0]) - (planar[1] - planar[0])) / np.mean(widths[cells])
                warnings.warn(PreflightWarning(
                    f"{sheet.label} ({sheet.name}) and {label}, axis {'xyz'[axis]}: "
                    f"realized volume face span [{solid[0]*1e3:.6g}, {solid[1]*1e3:.6g}] mm "
                    f"versus sheet edge span [{planar[0]*1e3:.6g}, {planar[1]*1e3:.6g}] mm; "
                    f"difference {difference:.6g} cells. Draw on nodes, or build profiles "
                    "with edge_aware_profiles to align the spans.",
                    code="volume_sheet_edge_mismatch", severity="warning",
                    **finding_subjects(ctx, objects=(entry, sheet)),
                    loc=sheet.label, source="warn_volume_sheet_edge_mismatch"))
