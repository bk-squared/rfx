"""CAD mesh import — a ``Shape`` backed by a watertight triangle mesh.

``MeshShape`` lets users bring geometry drawn in CAD (STL/OBJ/PLY, and STEP/STP)
straight into the solver instead of re-modelling it with CSG primitives. It implements
the ``Shape`` protocol (``mask_on_coords`` + ``bounding_box``) by point-in-mesh
containment at each grid cell centre — exactly how the analytic primitives (``Sphere``
etc.) decide occupancy, so an imported mesh rasterises to the Yee grid identically
(staircase + optional subpixel smoothing, unchanged — no body-fitted meshing).

``trimesh`` is an OPTIONAL dependency (``pip install 'rfx-fdtd[cad]'``), lazy-imported
so rfx core never hard-depends on a CAD stack. STEP/STP loads through the lightweight
``cascadio`` OpenCASCADE backend (also in the ``cad`` extra) — rfx keeps no native STEP
kernel; STEP assemblies are concatenated into one occupancy body. (Convert STEP→STL in
your CAD tool if you prefer not to install the backend.)

Discipline notes:
- ``scale`` is REQUIRED (no unit guessing). STL/OBJ/PLY are unitless (mm → ``scale=1e-3``);
  STEP carries units and cascadio converts to metres on load, so STEP uses ``scale=1.0``.
- Watertightness is validated at load with a HARD error: a leaky/non-manifold mesh
  gives an inconsistent inside/outside test and would silently produce a wrong
  occupancy mask.

A sample exactly on an axis-aligned face of a watertight mesh resolves by the half-open ``[lo, hi)`` convention of ``Box``:
inside on a lower face, outside on an upper face.
"""
from __future__ import annotations

from functools import cached_property
from typing import TYPE_CHECKING

import numpy as np
import jax.numpy as jnp

from rfx._internal._grid_metric import at_or_above_face

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator, Sequence
    from pathlib import Path

    from rfx.grid import Grid
    from rfx.model.graded_grid import NonUniformGrid

    _ProjectedRows = Iterator[list[tuple[float | jnp.ndarray, float | jnp.ndarray]]]


_TIE_BREAK_EPS_M = 1e-12
_D1 = np.array([1.0, np.sqrt(2.0) / 2.0, np.sqrt(3.0) / 3.0])
_D1 = _D1 / np.linalg.norm(_D1)
_D2 = np.array([np.sqrt(3.0) / 3.0, 1.0, np.sqrt(2.0) / 2.0])
_D2 = _D2 / np.linalg.norm(_D2)


def _crossing_parity(intersector, origins, direction):
    """True where a ray from ``origins`` along ``direction`` crosses the mesh
    an odd number of times, counting only STRICT ``t > 0`` crossings computed
    here (not trimesh's 1-um-slack forward test)."""
    dirs = np.tile(direction, (len(origins), 1))
    loc, index_ray, _tri = intersector.intersects_location(
        origins, dirs, multiple_hits=True)
    if len(index_ray) == 0:
        return np.zeros(len(origins), dtype=bool)
    t = np.einsum("ij,j->i", loc - origins[index_ray], direction)
    hits = np.bincount(index_ray[t > 0.0], minlength=len(origins))
    return (hits % 2) == 1


def _contains_deterministic(intersector, pts):
    """Point-in-mesh for (n, 3) ``pts`` — see the block above."""
    origins = pts + _TIE_BREAK_EPS_M * _D1
    fwd = _crossing_parity(intersector, origins, _D1)
    bwd = _crossing_parity(intersector, origins, -_D1)
    inside = fwd
    disagree = fwd != bwd
    if disagree.any():
        o2 = origins[disagree] + _TIE_BREAK_EPS_M * _D2
        inside = inside.copy()
        inside[disagree] = _crossing_parity(intersector, o2, _D2)
    return inside


def _require_trimesh():
    try:
        import trimesh  # noqa: F401
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "MeshShape requires the optional 'cad' dependency (trimesh). "
            "Install it with:  pip install 'rfx-fdtd[cad]'"
        ) from exc
    return trimesh


class MeshShape:
    """Occupancy ``Shape`` backed by a watertight triangle mesh (point-in-mesh).

    Construct from a file with :meth:`from_file` (the common path) or wrap an
    already-loaded ``trimesh.Trimesh`` directly with ``MeshShape(mesh)``.

    Parameters
    ----------
    mesh : trimesh.Trimesh
        An already-loaded, already-scaled/positioned watertight mesh (metres).
    validate : bool, default True
        Raise ``ValueError`` if the mesh is not watertight.
    """

    def __init__(self, mesh, *, validate: bool = True):
        _require_trimesh()
        self._is_watertight = bool(getattr(mesh, "is_watertight", False))
        if validate and not self._is_watertight:
            raise ValueError(
                "MeshShape requires a watertight mesh — the given mesh has holes or "
                "non-manifold edges, so the inside/outside test is undefined and the "
                "occupancy mask would be wrong. Repair it in your CAD tool (or "
                "trimesh.repair) before import."
            )
        self._mesh = mesh
        self._mask_cache: dict = {}
        self._ray = None

    @cached_property
    def _shell_winding(self) -> bool:
        from rfx.geometry._mesh_scanline import use_shell_winding
        return use_shell_winding(self._mesh)

    def _intersector(self):
        """Pinned double-precision ray engine (built once, reused).

        Explicitly ``ray_triangle`` rather than ``mesh.ray``: with an embree
        backend installed ``mesh.ray`` would silently switch to a FLOAT32
        engine whose ulp at board coordinates (~3e-11 m at 400 um) swallows
        the 1e-12 m tie-break nudge, reopening the boundary coin flip."""
        if self._ray is None:
            _require_trimesh()
            from trimesh.ray import ray_triangle
            self._ray = ray_triangle.RayMeshIntersector(self._mesh)
        return self._ray

    @classmethod
    def from_file(
        cls,
        path: str | Path,
        *,
        scale: float,
        translate: Sequence[float] | np.ndarray | jnp.ndarray = (0.0, 0.0, 0.0),
    ) -> "MeshShape":
        """Load a mesh/CAD file and return a validated ``MeshShape``.

        Supported: **STL / OBJ / PLY** (native trimesh) and **STEP / STP** (via the optional
        ``cascadio`` OpenCASCADE backend, part of the ``cad`` extra; no native STEP kernel in rfx).
        STEP assemblies of several solids are
        concatenated into one occupancy body.

        Parameters
        ----------
        path : str
            Mesh/CAD file; the extension selects the loader.
        scale : float
            REQUIRED (no unit guessing). Multiplies the LOADED vertex units to metres:

            - STL/OBJ/PLY are UNITLESS (as authored) ⇒ pass your unit→m, e.g. mm ``scale=1e-3``.
            - STEP/STP carry units; cascadio converts them to METRES on load, so the loaded mesh
              is already in metres ⇒ ``scale=1.0`` (unless deliberately rescaling).
        translate : tuple[float, float, float]
            Rigid offset in metres applied AFTER scaling. Default origin.
        """
        trimesh = _require_trimesh()
        if scale is None or not np.isfinite(scale) or scale <= 0:
            raise ValueError(f"MeshShape.from_file needs a positive finite scale=, got {scale!r}")
        ext = str(path).lower().rsplit(".", 1)[-1]
        if ext in ("step", "stp"):
            try:
                import cascadio  # noqa: F401
            except ImportError as exc:
                raise ImportError(
                    "STEP import needs the optional 'cascadio' OpenCASCADE backend "
                    "(included in `pip install 'rfx-fdtd[cad]'`). Or convert the STEP to STL "
                    "in your CAD tool and import that."
                ) from exc
        loaded = trimesh.load(path)
        if isinstance(loaded, trimesh.Scene):
            if len(loaded.geometry) == 0:
                raise ValueError(f"{path!r} loaded no geometry.")
            mesh = (loaded.to_geometry() if hasattr(loaded, "to_geometry")
                    else loaded.dump(concatenate=True))
        else:
            mesh = loaded
        if getattr(mesh, "faces", None) is None or len(mesh.faces) == 0:
            raise ValueError(f"{path!r} loaded no triangle faces — not a usable mesh.")
        mesh.merge_vertices()
        mesh.apply_scale(float(scale))
        mesh.apply_translation(np.asarray(translate, dtype=np.float64))
        return cls(mesh)

    def bounding_box(self) -> tuple[tuple[float, float, float],
                                    tuple[float, float, float]]:
        raw = self._mesh.bounds
        try:
            bounds = np.asarray(raw, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            try:
                shape = np.shape(raw)
            except (TypeError, ValueError):
                raise ValueError("MeshShape.bounds must have shape (2, 3), got ragged bounds") from exc
            if shape == (2, 3):
                raise
            raise ValueError(f"MeshShape.bounds must have shape (2, 3), got {shape}") from exc
        if bounds.shape != (2, 3):
            raise ValueError(f"MeshShape.bounds must have shape (2, 3), got {bounds.shape}")
        lo, hi = bounds
        return ((float(lo[0]), float(lo[1]), float(lo[2])),
                (float(hi[0]), float(hi[1]), float(hi[2])))

    def min_feature_size(self) -> float:
        """Thinnest bounding-box extent (metres) — a tessellation-INDEPENDENT proxy for the
        smallest resolvable dimension (e.g. a thin wall/plate thickness), used by the preflight
        under-resolution advisory. Deliberately NOT the shortest triangle edge: that tracks mesh
        DENSITY, not geometry, so a finely-tessellated smooth surface would cry wolf even when the
        part is well resolved."""
        lo, hi = self.bounding_box()
        return float(min(hi[i] - lo[i] for i in range(3)))

    @cached_property
    def _planes(self):
        """All axis-aligned triangle planes, including interior steps and cavities."""
        triangles = np.asarray(self._mesh.triangles)
        return tuple(np.unique(t[np.all(t == t[:, :1], axis=1), 0])
                     for t in triangles.transpose(2, 0, 1))

    def _scan_line(self, axis, line, width):
        """Move a ray origin just far enough to own every tied flat face."""
        from rfx.geometry.rasterize_grid import axis_cell_sizes

        planes = self._planes[axis]
        nudged = line + _TIE_BREAK_EPS_M * _D1[axis]
        if not len(planes):
            return nudged
        if width is None:
            width = np.abs(axis_cell_sizes(line)) if len(line) > 1 else 0.
        low = np.searchsorted(planes, line, side="right")
        high = np.full_like(low, len(planes))
        while np.any(low < high):
            mid = (low + high) // 2
            owned = at_or_above_face(line, planes[np.minimum(mid, len(planes) - 1)], width)
            low = np.where((low < high) & owned, mid + 1, low)
            high = np.where(owned, high, mid)
        last = np.where(low > 0, planes[low - 1], -np.inf)
        next_plane = planes[np.minimum(low, len(planes) - 1)]
        return np.where((low < len(planes)) & (nudged >= next_plane),
                        np.maximum(line, last), np.maximum(nudged, last))

    def _unsampled_intervals(self, centres):
        """Yield a missed solid or void per axis, witnessed between two samples.

        Axis-aligned faces suggest probe locations. Only opposite occupancy at
        both neighbouring centres establishes a miss on the same line.
        """
        from copy import copy

        if not self._is_watertight:
            return
        lo, hi = self.bounding_box()
        cropped = [line[(line >= lo[i]) & (line <= hi[i])]
                   for i, line in enumerate(centres)]
        for axis, line in enumerate(centres):
            planes = self._planes[axis]
            ranks = np.searchsorted(self._scan_line(axis, line, None), planes)
            gaps = np.flatnonzero((ranks[1:] == ranks[:-1]) & (ranks[:-1] > 0)
                                  & (ranks[:-1] < len(line))
                                  & (np.diff(planes) > 2 * _TIE_BREAK_EPS_M))
            transverse = [i for i in range(3) if i != axis]
            area = len(cropped[transverse[0]]) * len(cropped[transverse[1]])
            if not area or not len(gaps):
                continue
            batch = max(1, 1_000_000 // (3 * area))
            found = set()
            sample = copy(self)
            for first in range(0, len(gaps), batch):
                indices = gaps[first:first + batch]
                right = ranks[indices]
                mid = (planes[indices] + planes[indices + 1]) * 0.5
                valid = (line[right - 1] < mid) & (mid < line[right])
                if not valid.any():
                    continue
                right, mid = right[valid], mid[valid]
                section = cropped.copy()
                section[axis] = np.concatenate((line[right - 1], mid, line[right]))
                sample._mask_cache = {}
                mask = np.asarray(sample.mask_on_coords(*section))
                left, centre, last = np.split(np.moveaxis(mask, axis, 0), 3)
                missed = (left == last) & (left != centre)
                for kind, hits in (("solid", missed & centre), ("void", missed & ~centre)):
                    if kind in found or not hits.any():
                        continue
                    i, j, k = np.unravel_index(hits.argmax(), hits.shape)
                    where = [0.] * 3
                    where[axis] = mid[i]
                    where[transverse[0]] = cropped[transverse[0]][j]
                    where[transverse[1]] = cropped[transverse[1]][k]
                    found.add(kind)
                    yield axis, kind, where, line[right[i] - 1], line[right[i]]
                if len(found) == 2:
                    break

    def _projected_triangles(self, normal_axis):
        tangents = [a for a in range(3) if a != normal_axis]
        return np.asarray(self._mesh.triangles, dtype=float)[:, :, tangents]

    def projected_segments_on_plane(
        self,
        normal_axis: int | np.integer,
        u_coords: Iterable[float] | jnp.ndarray,
        v_coords: Iterable[float] | jnp.ndarray,
    ) -> tuple[_ProjectedRows, _ProjectedRows]:
        """Return merged intervals of the projected mesh on each Yee line."""
        triangles = self._projected_triangles(normal_axis)

        def intervals(lines, tris):
            low, high = tris[:, :, 1].min(axis=1), tris[:, :, 1].max(axis=1)
            for line in lines:
                tol = 16 * np.finfo(float).eps * max(abs(line), np.max(np.abs(tris)), 1e-30)
                hits = []
                for tri in tris[(low <= line + tol) & (high >= line - tol)]:
                    points = []
                    for first, last in zip(tri, np.roll(tri, -1, axis=0)):
                        a, b = first[1] - line, last[1] - line
                        if abs(a) <= tol:
                            points.append(first[0])
                        if (a < -tol and b > tol) or (b < -tol and a > tol):
                            points.append(first[0] + a / (a - b) * (last[0] - first[0]))
                    if points:
                        hits.append((min(points), max(points)))
                merged: list[tuple[float, float]] = []
                for lo, hi in sorted(hits):
                    if merged and lo <= merged[-1][1] + tol:
                        merged[-1] = (merged[-1][0], max(hi, merged[-1][1]))
                    else:
                        merged.append((lo, hi))
                yield merged

        return intervals(v_coords, triangles), intervals(u_coords, triangles[:, :, ::-1])

    def projected_edge_coverage(
        self,
        normal_axis: int | np.integer,
        u_coords: np.ndarray | jnp.ndarray,
        v_coords: np.ndarray | jnp.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Mark edges with their whole length in the projected mesh."""
        from rfx._internal._grid_metric import node_tie_tol

        def cover(nodes, intervals):
            left, right = nodes[:-1], nodes[1:]
            widths = right - left
            tolerance = node_tie_tol(left, widths, nodes.dtype)
            covered = []
            for row in intervals:
                length = np.zeros_like(widths)
                for lo, hi in row:
                    length += np.maximum(0., np.minimum(right, hi) - np.maximum(left, lo))
                covered.append(length >= widths - tolerance)
            return np.asarray(covered, dtype=bool).T

        along_u, along_v = self.projected_segments_on_plane(normal_axis, u_coords, v_coords)
        return cover(u_coords, along_u), cover(v_coords, along_v).T

    def footprint_area(self, normal_axis: int | np.integer) -> float:
        """Integrate projected interval unions exactly between topology changes.

        Vertices and every segment intersection partition the scan axis into
        slabs where the union length is linear. Midpoint quadrature is exact
        on each slab, including disconnected components and interior holes.
        """
        triangles = self._projected_triangles(normal_axis)
        sides = np.roll(triangles, -1, axis=1) - triangles
        def cross(a, b):
            """Return the signed planar cross product."""
            return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]

        triangles = triangles[np.abs(cross(sides[:, 0], sides[:, 1])) > 0]
        if not len(triangles):
            return 0.0
        starts = triangles.reshape(-1, 2)
        vectors = (np.roll(triangles, -1, axis=1) - triangles).reshape(-1, 2)
        breaks = list(starts[:, 1])
        for i, (origin, direction) in enumerate(zip(starts, vectors)):
            others = vectors[i + 1:]
            delta = starts[i + 1:] - origin
            denominator = cross(direction, others)
            valid = denominator != 0
            t = np.divide(cross(delta, others), denominator,
                          out=np.zeros_like(denominator), where=valid)
            u = np.divide(cross(delta, direction), denominator,
                          out=np.zeros_like(denominator), where=valid)
            hit = valid & (t > 0) & (t < 1) & (u > 0) & (u < 1)
            breaks.extend(origin[1] + t[hit] * direction[1])
        breaks = np.unique(breaks)
        mids = 0.5 * (breaks[:-1] + breaks[1:])
        intervals, _ = self.projected_segments_on_plane(normal_axis, [], mids)
        lengths = np.asarray([sum(hi - lo for lo, hi in row) for row in intervals])
        return float(np.dot(np.diff(breaks), lengths))

    def mask_on_coords(
        self,
        x: Sequence[float] | np.ndarray | jnp.ndarray,
        y: Sequence[float] | np.ndarray | jnp.ndarray,
        z: Sequence[float] | np.ndarray | jnp.ndarray,
    ) -> jnp.ndarray:
        """(Nx, Ny, Nz) bool occupancy at cell centres via point-in-mesh containment.

        A single watertight shell uses scanline parity. Multiple shells use
        nonzero winding so overlapping solids add and reversed inner shells
        form cavities. Intersections between opposite windings raise. With
        ``validate=False``, non-watertight meshes retain the legacy oblique-ray
        path; their occupancy is direction-dependent and mathematically undefined.

        Host-side only: rasterisation uses NumPy, so this cannot be
        traced/jitted or used as a differentiable mesh — a traced coordinate raises a clear
        error rather than a cryptic JAX array-conversion failure."""
        return self._mask_on_cells((x, y, z), (None,) * 3)

    def _mask_on_cells(self, lines, widths):
        from rfx.core.jax_utils import is_tracer
        if any(is_tracer(c) for c in (*lines, *widths)):
            raise NotImplementedError(
                "MeshShape rasterises host-side via trimesh point-in-mesh containment; it "
                "cannot be traced/jitted or used as a differentiable mesh. Rasterise eagerly "
                "(run()/forward() without an outer jax.jit over geometry), or use a CSG "
                "primitive (Box/Sphere/Cylinder) for gradient / mesh-as-DoF work."
            )
        lines = tuple(np.asarray(c, dtype=np.float64).ravel() for c in lines)
        if self._is_watertight:
            lines = tuple(self._scan_line(a, line, widths[a]) for a, line in enumerate(lines))
        x, y, z = lines
        key = tuple(c.tobytes() for c in lines)
        cached = self._mask_cache.get(key)
        if cached is not None:
            return cached

        nx, ny, nz = x.size, y.size, z.size
        out = np.zeros((nx, ny, nz), dtype=bool)

        eps = _TIE_BREAK_EPS_M
        (lox, loy, loz), (hix, hiy, hiz) = self.bounding_box()
        ix = np.where((x >= lox - eps) & (x <= hix + eps))[0]
        iy = np.where((y >= loy - eps) & (y <= hiy + eps))[0]
        iz = np.where((z >= loz - eps) & (z <= hiz + eps))[0]
        if ix.size and iy.size and iz.size:
            if self._is_watertight:
                from rfx.geometry._mesh_scanline import scanline_mask
                inside = scanline_mask(
                    self._mesh.triangles, x[ix], y[iy], z[iz],
                    winding=self._shell_winding)
            else:
                X, Y, Z = np.meshgrid(x[ix], y[iy], z[iz], indexing="ij")
                pts = np.column_stack([X.ravel(), Y.ravel(), Z.ravel()])
                inside = np.asarray(
                    _contains_deterministic(self._intersector(), pts)
                ).reshape(ix.size, iy.size, iz.size)
            out[np.ix_(ix, iy, iz)] = inside

        result = jnp.asarray(out)
        self._mask_cache[key] = result
        return result

    def mask(self, grid: Grid | NonUniformGrid) -> jnp.ndarray:
        from rfx.geometry.csg import _periodic_grid_mask
        return _periodic_grid_mask(self, grid)
