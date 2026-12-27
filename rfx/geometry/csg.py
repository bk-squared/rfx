"""Constructive Solid Geometry (CSG) primitives.

Defines geometric shapes and boolean operations that produce material arrays
from geometric descriptions. All shapes operate on grid coordinates.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

import numpy as np
import jax
import jax.numpy as jnp

from rfx.core.jax_utils import host_value, is_tracer
from rfx.errors import RfxUnsupported
from rfx._internal._grid_metric import half_open_volume_mask, round_volume_mask, surface_tie_tol
from rfx.grid import Grid

if TYPE_CHECKING:
    from collections.abc import Sequence

    from rfx.model.graded_grid import NonUniformGrid


class Shape(Protocol):
    """Protocol for CSG shapes — must implement mask and mask_on_coords."""

    def mask(self, grid: Grid) -> jnp.ndarray:
        """Return boolean mask (True inside shape) on the given grid."""
        ...

    def mask_on_coords(
        self,
        x: jnp.ndarray,
        y: jnp.ndarray,
        z: jnp.ndarray,
    ) -> jnp.ndarray:
        """Evaluate shape occupancy on explicit 1D coordinate arrays.

        Coordinates are **node** positions, and each shape defines its own
        boundary rule; :class:`Box` is half-open ``[lo, hi)``, which makes a
        drawn extent realize one cell shorter at the ``hi`` face. See the
        :class:`Box` docstring before drawing a PEC obstacle to a nominal
        physical dimension.

        Parameters
        ----------
        x, y, z : 1D arrays of physical coordinates (metres)

        Returns
        -------
        (Nx, Ny, Nz) boolean array — True inside the shape.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not implement mask_on_coords(). "
            f"This shape cannot be used on nonuniform or subgridded meshes."
        )

    def bounding_box(self) -> tuple[tuple[float, float, float],
                                     tuple[float, float, float]]:
        """Return (corner_lo, corner_hi) axis-aligned bounding box."""
        raise NotImplementedError(
            f"{type(self).__name__} does not implement bounding_box()."
        )


def _grid_coords(grid: Grid | NonUniformGrid):
    """Extract the grid's own per-axis physical node coordinates.

    HOST float64, exact and independent of ``jax_enable_x64``. This
    used to be ``(jnp.arange(n) - pad) * dx`` in JAX's default dtype, so
    under x64=0 every node was the double-rounded ``f32(f32(i)*f32(dx))``,
    ~1e-10 m off the exact value — enough to flip the documented half-open
    ``[lo, hi)`` inclusion at node-aligned faces and change realized cells
    by whole node planes between x64 settings. The shared NU provider uses
    the exact per-cell spine (or traced arithmetic for a traced profile).
    Constant axes retain the original ``(i - pad) * dx`` formula bit for bit.
    """
    from rfx.geometry.rasterize_grid import (
        coords_from_nonuniform_grid, coords_from_uniform_grid,
    )
    coords = (coords_from_nonuniform_grid(grid) if hasattr(grid, "dx_arr")
              else coords_from_uniform_grid(grid))
    return coords.x, coords.y, coords.z


def _periodic_grid_mask(shape, grid):
    from rfx._internal._periodic import periodic_mask, periodic_shape
    shape = periodic_shape(grid, shape)
    return periodic_mask(grid, shape, _grid_coords(grid))


@dataclass(frozen=True)
class Box:
    """Axis-aligned box defined by two corners (meters).

    **Rasterization convention (read before drawing a PEC obstacle).**
    On each axis the volume branch is **half-open** ``[lo, hi)`` over
    **node** coordinates: node ``j`` at ``y_j`` belongs to the box
    iff ``lo - tol(lo) <= y_j < hi - tol(hi)``, with ``node_tie_tol``
    using each face coordinate and the forward primal cell width
    and repeating the last width at the final node. The convention is
    deliberate and several paths depend on it (see ``_axis_mask`` for the
    issue history), but it has two consequences when a box is drawn to a
    nominal physical size:

    1. **The ``hi`` face contributes no cell.** A box whose corners both
       land on node planes, ``lo = i*dx`` and ``hi = k*dx``, occupies nodes
       ``i .. k-1``. Its realized extent between the first and last occupied
       node plane is therefore ``(hi - lo) - dx``, one cell short of the
       drawn extent, and the shortfall is entirely at the ``hi`` face, so a
       **single box** is also displaced by ``dx/2`` toward ``lo``. Note the
       two faces are NOT interchangeable: ``lo`` is inclusive and ``hi`` is
       exclusive. Whether that per-box displacement survives in a
       multi-object structure depends on which face of each object is the
       load-bearing one — see the facing-pair discussion below, where it
       cancels in one case and not the other.

    2. **Float arithmetic within the on-lattice band keeps the face on
       its node.** Concrete coordinates and comparisons remain host
       float64, independent of ``jax_enable_x64``. A corner drawn
       through ``m*dx``, ``lo + N*dx``, repeated addition or a graded
       cumulative sum can differ from its node by a few ULP. The shared
       band adds 16 float32 epsilons times the absolute face coordinate
       (capped at 0.0005 local widths) to 1e-9 local widths. At large
       offsets a float32 spacing can exceed the cap.

       Drawing fins to the nominal opening costs exactly one cell
       (the ``hi``-face retreat), at every aperture.

    For a **PEC obstacle** the occupied nodes are where the tangential ``E``
    is zeroed, so consequence (1) is an *electrical* dimension error, not a
    sub-cell cosmetic one. **Transverse to the propagation direction** — an
    aperture width, a guide width, anything that sets a cutoff — the
    electrical dimension is the span between the innermost ZEROED node
    planes, ``(n_open + 1) * dx``, the same measure that reproduces the
    guide's own width ``a = cells * dx`` exactly (counting open nodes alone
    would call WR-90 22.098 mm instead of 22.86 at a/30). An independent
    refit of 16 committed WR-90 single-iris configurations across two meshes
    pins the realized transverse aperture offset to within 1/20 of a cell of
    that identity (no committed record carries the refit yet, so like the longitudinal
    caution below it is a recorded observation, not a number to build on).

    **Do not carry that identity into the propagation direction.** The
    electrical *thickness* of an obstacle (an iris's extent along the guide
    axis) is not the zeroed-plane span: it is set by how the fields interact
    with the discontinuity, not by a cutoff condition. Measured on a
    single-iris geometry at four drawn thicknesses, the effective thickness
    lands consistently **between** ``t_cells * dx`` and
    ``(t_cells - 1) * dx``, so *neither* integer rule is right and the
    residual is a fixed per-face offset rather than a discretization error
    that shrinks with ``dx``. The longitudinal convention is **not settled**;
    treat it as an unknown of order half a cell, and if a comparator needs a
    thickness, make the sensitivity to that half cell part of the reported
    envelope rather than picking a rule. (No committed record carries it yet, so it is stated here as a
    caution, not as a number to build on.) This measured
    *effective* thickness is a different quantity from a cascade
    comparator's electrical-length bookkeeping — the cascade comparator
    deliberately draws ``t_c = round(t/dx) + 1`` so that ``(t_c - 1)*dx``
    conserves the cascade's total electrical length; that bookkeeping choice
    answers a different question and is not contradicted by this caution.

    **A facing pair is not symmetric under this rule, because its two
    interior faces are different kinds of corner.** For fins drawn from each
    wall inward, the lo fin's interior face is a ``hi`` corner, which
    half-openness **always** drops, so that fin always retreats one cell.
    The hi fin's interior face is a ``lo`` corner, which the banded window
    **keeps**, including float dust within the on-lattice band.
    The nominal drawing produces ``d + dx`` at every
    aperture (measured across the WR-90 table at a/30 and a/60: excess is
    uniformly one cell, asymmetric): the hi fin's lo corner, being an
    exact node value, captures its node. The on-lattice band also keeps a lo face a few
    ULP above that node from retreating. The opening is asymmetric:
    its centre sits ``dx/2`` below the guide centre.
    Shifting each interior face half a cell the *wrong* way (toward the
    metal) retreats both faces by construction, giving
    ``d + 2*dx``, centred on the guide, at every aperture — that is the drawing
    case 18's blocked revision used, and it is why re-comparing that
    revision against ``oracle(d + 2*dx)`` collapsed every row.

    In the WR-90 single-iris measurement this inflated the ``|S11|`` error
    against an analytic mode-matching oracle by 4-6x, and because it scales
    with ``dx`` it is easy to misread as first-order convergence. For a
    **resonant** structure (multi-iris filter, cavity) it shifts the
    passband rather than widening a magnitude tolerance, so it will not look
    like a discretization error at all.

    **Recipe**, two conditions, both needed:

    * Put interior corners on **cell midpoints**, ``(j + 0.5) * dx``, to make
      node ``j`` the innermost occupied plane. Every corner value in a
      one-cell-wide interval selects the same footprint (``(j*dx, (j+1)*dx]``
      for a ``hi`` corner, ``[j*dx, (j+1)*dx)`` for a ``lo`` corner), and the
      midpoint is that interval's **centre** — not merely a safe nudge away
      from the node. That is precisely why it is immune to the few-ULP
      float effects in (2), which only ever perturb a corner by a fraction of a
      cell.
    * Keep the metal depth an exact number of cells, i.e. for a symmetric
      obstacle keep ``(cells - d_cells)`` **even**. When it is odd,
      ``fin_depth = (cells - d_cells)//2`` truncates and a symmetric opening
      of that width is simply not representable on the grid: the opening is
      one cell **wider** however it is drawn. That is a representability
      limit, not a rasterization defect.

    Under both conditions the realized opening equals the nominal one
    exactly (measured, 100% of ~50k even-parity combinations). Then still
    assert the realized footprint (count the occupied node planes) against
    the intended one.

    **Odd parity is a fork, not a dead end.** Symmetric fins can only realize
    apertures whose cell count has the parity of ``cells``, so when the
    aperture you want has the wrong parity you must choose, and both options
    cost something:

    * change ``dx`` (or the aperture) so the parity works, which moves every
      other dimension on that axis; or
    * place the fins **asymmetrically** on purpose, accepting a known
      half-cell offset of the opening rather than rounding the aperture to
      the wrong parity — which would change the aperture itself, the quantity
      that sets the cutoff.

    This docstring does **not** recommend one over the other: how much the
    half-cell offset costs has not been measured here, so treat it as an
    open trade rather than a cheap escape. What is *not* optional is that the
    offset be recorded and **representable by whatever you compare against** —
    an off-centre aperture only stays a known quantity if the oracle can model
    it. If your comparator assumes a centred obstacle, an intentional offset
    silently becomes comparator error, which is the failure mode this whole
    docstring exists to prevent.

    A box thinner than one local cell takes a separate **thin-sheet**
    branch (a single node); the notes above apply to the volume branch
    only. The thin branch's node is chosen by the volume rule whenever
    that rule is decisive: a thin box whose half-open ``[lo, hi)`` window
    selects exactly one node realizes on THAT node — so a face-registered
    one-cell box lands on its ``lo``-face node deterministically, not on
    whichever side of the exact half-cell tie the last f64 ulp of
    ``(lo+hi)*0.5`` favours. Only a window with zero
    nodes (a sub-cell box straddling none) or several falls back to the
    nearest-node rule.
    """

    corner_lo: tuple[float, float, float]
    corner_hi: tuple[float, float, float]

    def footprint_area(self, normal: int) -> float:
        """Declared rectangle area transverse to the supplied normal axis."""
        return float(np.prod([self.corner_hi[a] - self.corner_lo[a]
                              for a in range(3) if a != normal]))

    def bounding_box(self) -> tuple[tuple[float, float, float],
                                    tuple[float, float, float]]:
        return (self.corner_lo, self.corner_hi)

    def _axis_masks_on_coords(self, x, y, z):
        """Occupancy on explicit node coordinates.

        Volume branch is half-open ``[lo, hi)`` per axis, so the ``hi`` face
        contributes no node and a drawn extent realizes as ``extent - dx``
        between the outermost occupied planes. See the class docstring for
        the PEC-obstacle consequences and the half-cell-offset recipe.
        """
        def _axis_mask(coords, lo, hi):
            traced = is_tracer(coords)
            xp = jnp if traced else np
            coords = (jnp.asarray(coords) if traced
                      else np.asarray(coords, dtype=np.float64))
            mid = (lo + hi) * 0.5
            extent = float(hi - lo)
            if coords.size <= 1:
                dc_local = 1e-3
                node_widths = xp.full_like(coords, dc_local)
            else:
                spacings = xp.diff(coords)
                node_widths = xp.concatenate((spacings, spacings[-1:]))
                k_mid = xp.clip(
                    xp.searchsorted(coords, mid) - 1, 0, coords.size - 2)
                im1 = xp.clip(k_mid - 1, 0, coords.size - 1)
                ip1 = xp.clip(k_mid + 1, 0, coords.size - 1)
                s_left = coords[k_mid] - coords[im1]
                s_right = coords[ip1] - coords[k_mid]
                dc_local = xp.where(
                    (s_left > 0) & (s_right > 0),
                    xp.minimum(s_left, s_right),
                    xp.maximum(s_left, s_right))
            from rfx._internal._grid_metric import nearest_node_index
            nearest_idx = nearest_node_index(coords, mid, dc_local, xp=xp)
            if traced:
                thin_mask = jnp.zeros(coords.shape, dtype=bool).at[
                    nearest_idx].set(True)
            else:
                thin_mask = np.zeros(coords.shape, dtype=bool)
                thin_mask[nearest_idx] = True
            volume_mask = half_open_volume_mask(coords, lo, hi, node_widths)
            n_vol = xp.sum(volume_mask)
            thin_mask = xp.where(n_vol == 1, volume_mask, thin_mask)
            is_thin = extent <= dc_local * 1.01
            return xp.where(is_thin, thin_mask, volume_mask)

        mx = _axis_mask(x, self.corner_lo[0], self.corner_hi[0])
        my = _axis_mask(y, self.corner_lo[1], self.corner_hi[1])
        mz = _axis_mask(z, self.corner_lo[2], self.corner_hi[2])
        return mx, my, mz

    def mask_on_coords(
        self, x: jax.Array | np.ndarray, y: jax.Array | np.ndarray,
        z: jax.Array | np.ndarray,
    ) -> jnp.ndarray:
        mx, my, mz = self._axis_masks_on_coords(x, y, z)
        return jnp.asarray(
            mx[:, None, None] & my[None, :, None] & mz[None, None, :])

    def mask(self, grid: Grid | NonUniformGrid) -> jnp.ndarray:
        return _periodic_grid_mask(self, grid)


@dataclass(frozen=True)
class OrientedBox:
    """A static solid box with explicitly oriented body axes.

    ``center`` and positive ``size`` are in metres. The columns of the
    proper orthogonal ``rotation`` matrix are the body axes in simulation
    coordinates. Inputs are copied to immutable tuples; geometry and mesh
    coordinates must be concrete. Rotation is checked in host float64 to
    32 machine epsilons, without projecting an invalid matrix onto SO(3).

    ``mask`` / ``mask_on_coords`` sample nodes, with half-open body bounds
    ``-size/2 <= rotation.T @ (point-center) < size/2``. Material assembly
    explicitly samples physical cell centres instead. This opt-in volume
    does not change :class:`Box`'s sampling convention. Subpixel smoothing,
    conformal weights and thin-conductor sheet conversion are unsupported.
    """

    orthogonality_tolerance = 32 * np.finfo(np.float64).eps

    center: tuple[float, float, float]
    size: tuple[float, float, float]
    rotation: tuple[tuple[float, float, float], ...] = (
        (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))

    def __post_init__(self):
        arrays = {}
        for name, shape in (("center", (3,)), ("size", (3,)), ("rotation", (3, 3))):
            value = getattr(self, name)
            if any(is_tracer(v) for v in jax.tree_util.tree_leaves(value)):
                raise RfxUnsupported("OrientedBox requires concrete geometry parameters")
            raw = np.asarray(value)
            if raw.shape != shape or raw.dtype.kind not in "iuf":
                raise ValueError(f"OrientedBox {name} must be a real finite array of shape {shape}")
            array = raw.astype(np.float64)
            if not np.all(np.isfinite(array)):
                raise ValueError(f"OrientedBox {name} must be finite")
            arrays[name] = array
        if np.any(arrays["size"] <= 0):
            raise ValueError("OrientedBox size must be strictly positive; it is a volume, not a sheet")
        rotation = arrays["rotation"]
        if (not np.allclose(rotation.T @ rotation, np.eye(3), rtol=0,
                            atol=self.orthogonality_tolerance)
                or np.linalg.det(rotation) <= 0):
            raise ValueError("OrientedBox rotation must be a proper orthogonal 3x3 matrix")
        for name in ("center", "size"):
            object.__setattr__(self, name, tuple(float(v) for v in arrays[name]))
        object.__setattr__(self, "rotation", tuple(tuple(float(v) for v in row) for row in rotation))

    def bounding_box(self) -> tuple[tuple[float, float, float],
                                    tuple[float, float, float]]:
        half = np.abs(np.asarray(self.rotation)) @ (np.asarray(self.size) / 2)
        center = np.asarray(self.center)
        return tuple(center - half), tuple(center + half)

    def min_feature_size(self) -> float:
        return min(self.size)

    def mask_on_coords(
        self,
        x: Sequence[float] | np.ndarray | jnp.ndarray,
        y: Sequence[float] | np.ndarray | jnp.ndarray,
        z: Sequence[float] | np.ndarray | jnp.ndarray,
    ) -> jnp.ndarray:
        if any(is_tracer(c) for c in (x, y, z)):
            raise NotImplementedError("OrientedBox requires concrete mesh coordinates")
        axes = [np.asarray(c, dtype=np.float64) for c in (x, y, z)]
        if any(c.ndim != 1 or not np.all(np.isfinite(c)) for c in axes):
            raise ValueError("OrientedBox coordinates must be finite one-dimensional arrays")
        offsets = (axes[0][:, None, None] - self.center[0],
                   axes[1][None, :, None] - self.center[1],
                   axes[2][None, None, :] - self.center[2])
        inside = np.ones(tuple(len(c) for c in axes), dtype=bool)
        for body_axis, length in enumerate(self.size):
            distance = sum(self.rotation[a][body_axis] * offsets[a] for a in range(3))
            inside &= (distance >= -length / 2) & (distance < length / 2)
        return jnp.asarray(inside)

    def mask(self, grid: Grid | NonUniformGrid) -> jnp.ndarray:
        return _periodic_grid_mask(self, grid)


def _reach(center, half):
    """Largest distance from the origin along an axis of a body with this half size."""
    largest = abs(center[0])
    traced = any(is_tracer(v) for v in (*center, half))
    for value in center[1:]:
        largest = jnp.maximum(largest, abs(value)) if traced else max(largest, abs(value))
    return largest + half


def _closed_ball(center, radius, lines, widths, axes):
    """Samples no farther than ``radius`` from ``center`` over ``axes``, with the local band of each cell where known."""
    center, radius, lines = [host_value(v) for v in center], host_value(radius), [host_value(v) for v in lines]
    widths = None if widths is None else [host_value(v) for v in widths]
    traced = any(is_tracer(v) for v in (*lines, *(widths or ())))
    xp = jnp if traced else np
    coords = [xp.asarray(lines[a], dtype=None if traced else np.float64).reshape(
        tuple(-1 if k == a else 1 for k in range(3))) for a in axes]
    offsets = [line - center[a] for line, a in zip(coords, axes)]
    if widths is None:
        band = surface_tie_tol(_reach([center[a] for a in axes], radius), *lines)
        return sum(d**2 for d in offsets) <= (radius + band)**2
    local = [xp.asarray(widths[a]).reshape(line.shape) for line, a in zip(coords, axes)]
    return round_volume_mask(coords, local, offsets, radius)


@dataclass(frozen=True)
class Cylinder:
    """Cylinder along a given axis.

    The body is closed: a sample on the round side or on either flat end is
    inside. A rod drawn from one cell centre to another therefore fills the
    cells of both, where a :class:`Box` leaves out the one on its high face.
    """

    center: tuple[float, float, float]
    radius: float
    height: float
    axis: str = "z"

    def __post_init__(self):
        if not isinstance(self.axis, str) or self.axis not in ("x", "y", "z"):
            raise ValueError(f"Cylinder axis must be 'x', 'y' or 'z', got {self.axis!r}")

    def footprint_area(self, normal: int) -> float | None:
        """Area of an axial disc; other normals do not describe this film."""
        return float(np.pi * self.radius**2) if normal == 'xyz'.index(self.axis) else None

    def bounding_box(self) -> tuple[tuple[float, float, float],
                                    tuple[float, float, float]]:
        r = self.radius
        h = self.height / 2
        cx, cy, cz = self.center
        if self.axis == "z":
            return ((cx - r, cy - r, cz - h), (cx + r, cy + r, cz + h))
        elif self.axis == "y":
            return ((cx - r, cy - h, cz - r), (cx + r, cy + h, cz + r))
        else:
            return ((cx - h, cy - r, cz - r), (cx + h, cy + r, cz + r))

    def mask_on_coords(
        self, x: jax.Array | np.ndarray, y: jax.Array | np.ndarray,
        z: jax.Array | np.ndarray,
    ) -> jnp.ndarray:
        """Whether each point lies in the closed body."""
        return self._mask_on_cells((x, y, z), None)

    def _mask_on_cells(self, lines, widths):
        """The axis and the cross-section follow one rule, each with its own band."""
        a, height = "xyz".index(self.axis), host_value(self.height)
        axial = _closed_ball(self.center, height / 2, lines, widths, [a])
        return jnp.asarray((height >= 0) & axial & _closed_ball(
            self.center, self.radius, lines, widths, [t for t in range(3) if t != a]))

    def mask(self, grid: Grid | NonUniformGrid) -> jnp.ndarray:
        return _periodic_grid_mask(self, grid)


@dataclass(frozen=True)
class Sphere:
    """Sphere defined by center and radius."""

    center: tuple[float, float, float]
    radius: float

    def bounding_box(self) -> tuple[tuple[float, float, float],
                                    tuple[float, float, float]]:
        r = self.radius
        cx, cy, cz = self.center
        return ((cx - r, cy - r, cz - r), (cx + r, cy + r, cz + r))

    def mask_on_coords(
        self, x: jax.Array | np.ndarray, y: jax.Array | np.ndarray,
        z: jax.Array | np.ndarray,
    ) -> jnp.ndarray:
        return jnp.asarray(_closed_ball(self.center, self.radius, (x, y, z), None, range(3)))

    def _mask_on_cells(self, lines, widths):
        return _closed_ball(self.center, self.radius, lines, widths, range(3))

    def mask(self, grid: Grid | NonUniformGrid) -> jnp.ndarray:
        return _periodic_grid_mask(self, grid)


@dataclass(frozen=True)
class PolylineWire:
    """Wire defined by a polyline path with constant circular cross-section.

    Voxelizes by computing the distance from each grid point to the nearest
    line segment of the polyline.  Grid points within ``radius`` of any
    segment are marked as inside.

    Parameters
    ----------
    points : tuple of tuple[float, float, float]
        Ordered vertices in metres, e.g. ((x0,y0,z0), (x1,y1,z1), ...).
    radius : float
        Wire radius in metres. For PEC realization, a positive radius must
        be at least half the smallest local cell at the vertices (a volume
        wire). Smaller positive radii refuse; refine the mesh to resolve
        the wire. Zero retains the legacy lattice filament without a
        declared physical radius.
    """

    points: tuple[tuple[float, float, float], ...]
    radius: float

    def __post_init__(self):
        from rfx._traced_inputs import admit_traced_inputs
        admit_traced_inputs("PolylineWire", {"points": self.points})

    def bounding_box(self) -> tuple[tuple[float, float, float],
                                    tuple[float, float, float]]:
        message = "PolylineWire.points must contain exactly three coordinates per point"
        try:
            pts = np.array(self.points)
        except ValueError as exc:
            raise ValueError(message) from exc
        if pts.ndim != 2 or pts.shape[1] != 3:
            raise ValueError(message)
        x0, y0, z0 = pts.min(axis=0) - self.radius
        x1, y1, z1 = pts.max(axis=0) + self.radius
        return ((float(x0), float(y0), float(z0)),
                (float(x1), float(y1), float(z1)))

    def mask_on_coords(
        self, x: jax.Array | np.ndarray, y: jax.Array | np.ndarray,
        z: jax.Array | np.ndarray,
    ) -> jnp.ndarray:
        from rfx.model.wire_mask import polyline_tube_mask
        return polyline_tube_mask(self.points, self.radius, x, y, z)

    def _mask_on_cells(self, lines, widths):
        from rfx.model.wire_mask import polyline_tube_mask
        return polyline_tube_mask(self.points, self.radius, *lines, cell_sizes=widths)

    def mask(self, grid: Grid | NonUniformGrid) -> jnp.ndarray:
        return _periodic_grid_mask(self, grid)


def _material_masks(grid, shapes):
    """Sample CSG leaves with the grid's material-cell ownership rule."""
    from rfx.geometry.rasterize_grid import (
        _material_cell_mask, cell_centres_from_nodes,
        cell_sizes_from_nonuniform_grid, cell_sizes_from_uniform_grid,
        coords_from_nonuniform_grid, coords_from_uniform_grid,
    )
    nonuniform = hasattr(grid, "dx_arr")
    coords = (coords_from_nonuniform_grid(grid) if nonuniform
              else coords_from_uniform_grid(grid))
    sizes = (cell_sizes_from_nonuniform_grid(grid) if nonuniform
             else cell_sizes_from_uniform_grid(grid))
    centres = cell_centres_from_nodes(coords, sizes)
    return tuple(_material_cell_mask(shape, coords, centres, grid=grid,
                                     cell_sizes=sizes) for shape in shapes)


def union(a: Shape, b: Shape, grid: Grid) -> jnp.ndarray:
    ma, mb = _material_masks(grid, (a, b))
    return ma | mb


def difference(a: Shape, b: Shape, grid: Grid) -> jnp.ndarray:
    ma, mb = _material_masks(grid, (a, b))
    return ma & ~mb


def intersection(a: Shape, b: Shape, grid: Grid) -> jnp.ndarray:
    ma, mb = _material_masks(grid, (a, b))
    return ma & mb


def rasterize(
    grid: Grid,
    shapes: list[tuple[Shape, float, float]],
    background_eps: float = 1.0,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Rasterize shapes onto grid, producing (eps_r, sigma) arrays.

    Material volumes are sampled at primal-cell centres. Box faces land on
    the nearest node, with half-cell ties resolving to the lower node.

    Parameters
    ----------
    grid : Grid
    shapes : list of (Shape, eps_r, sigma) tuples
        Applied in order; later shapes overwrite earlier ones.
    background_eps : float
        Background relative permittivity.

    Returns
    -------
    eps_r, sigma : jnp.ndarray
    """
    from rfx.geometry.rasterize_grid import (
        _material_cell_mask, centres_from_uniform_grid, coords_from_uniform_grid,
    )
    coords = coords_from_uniform_grid(grid)
    centres = centres_from_uniform_grid(grid)
    eps_r = jnp.full(grid.shape, background_eps, dtype=jnp.float32)
    sigma = jnp.zeros(grid.shape, dtype=jnp.float32)

    for shape, er, sig in shapes:
        m = _material_cell_mask(shape, coords, centres, grid=grid)
        eps_r = jnp.where(m, er, eps_r)
        sigma = jnp.where(m, sig, sigma)

    return eps_r, sigma


def declared_bounds(shape):
    """The shape's DECLARED bounding box, or ``None`` where it has none.

    One retrieval for every caller that asks "how far was this drawn", so the
    question is asked the same way and the same shapes are excluded from it. Two callers today: the pad continuation in
    ``rfx.geometry.smoothing.smoothed_shape_pairs`` and the assembly check in
    ``rfx.geometry.rasterize_grid.assert_declared_span_is_filled``.

    ``None`` means "this shape cannot say", not "it reaches nothing". A CSG
    union or difference has no exact declared box -- a bounding box would
    over-state its reach -- and a shape may refuse for its own reasons. Only
    ``NotImplementedError`` and ``AttributeError`` are treated that way; any
    other exception is a defect in the shape and is left to propagate rather
    than silently turned into "no opinion".
    """
    getter = getattr(shape, "bounding_box", None)
    if getter is None:
        return None
    try:
        return getter()
    except (NotImplementedError, AttributeError):
        return None
