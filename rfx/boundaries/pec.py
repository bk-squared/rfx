"""Perfect Electric Conductor (PEC): domain faces and conductor bodies.

Domain-face PEC (:func:`apply_pec`, :func:`apply_pec_faces`) keeps its own
convention (E_tan = 0 on the face plane at index 0 / N) — it is not a body.
Conductor bodies follow the lattice ownership contract:
:func:`realized_pec_edge_masks` is the one source of PEC E edges for
volumes, sheets and wires.

Electric components ``Ex``, ``Ey`` and ``Ez`` lie at ``(x_half, y_node, z_node)``, ``(x_node, y_half, z_node)`` and ``(x_node, y_node, z_half)``, respectively.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterable
    from collections.abc import Sequence
    from rfx.stepping.slab_view import SlabView, UniformSlabView
    import jax

from dataclasses import dataclass, replace

import jax.numpy as jnp
import numpy as np

from rfx.boundaries._plane_mask import (
    _ReadOnlyFlags, _PlaneArray, SheetFootprint, SparsePlaneMask,
)
from rfx.core.jax_utils import is_tracer as _is_tracer
from rfx.core.yee import _shift_bwd, _shift_fwd
from rfx.errors import DesignBoxRefusal


def apply_pec(state, axes: str = "xyz") -> object:
    """Apply PEC (E_tan = 0) at domain boundaries.

    Parameters
    ----------
    state : FDTDState
    axes : str
        Which axes to apply PEC on. Default "xyz" = all 6 faces.

    The final z row of ``Ez`` is a ghost outside the physical domain.
    """
    ex, ey, ez = state.ex, state.ey, state.ez

    if "x" in axes:
        ey = ey.at[0, :, :].set(0.0)
        ey = ey.at[-1, :, :].set(0.0)
        ez = ez.at[0, :, :].set(0.0)
        ez = ez.at[-1, :, :].set(0.0)

    if "y" in axes:
        ex = ex.at[:, 0, :].set(0.0)
        ex = ex.at[:, -1, :].set(0.0)
        ez = ez.at[:, 0, :].set(0.0)
        ez = ez.at[:, -1, :].set(0.0)

    if "z" in axes:
        ex = ex.at[:, :, 0].set(0.0)
        ex = ex.at[:, :, -1].set(0.0)
        ey = ey.at[:, :, 0].set(0.0)
        ey = ey.at[:, :, -1].set(0.0)
        ez = ez.at[:, :, -1].set(0.0)

    return state._replace(ex=ex, ey=ey, ez=ez)


_FACES = ("x_lo", "x_hi", "y_lo", "y_hi", "z_lo", "z_hi")


def resolve_wall_faces(grid, periodic, pec_axes=None):
    """The electric and magnetic wall faces of a run, from the grid's own
    boundary declaration.

    One rule for every entry point, decided per FACE, not per axis:

    * a face on a periodic axis is no wall;
    * a face in ``grid.pmc_faces`` is a magnetic wall and never an
      electric one -- zeroing E_tan on its node plane turns an open-ended
      line into a short (a port on that plane read ``|S11| = 1``);
    * a face in ``grid.pec_faces`` is an electric wall;
    * any other face (an absorber face, or a raw ``Grid`` with no
      declaration) is PEC-backed -- E_tan = 0 on the outermost node plane,
      the standard termination of a PML and the bare-box default -- unless
      the legacy ``pec_axes`` string leaves that AXIS out. ``pec_axes`` can
      only withhold that default; it can neither remove a declared PEC face
      nor put an electric wall over a magnetic one.

    Returns ``(pec_faces, pmc_faces)`` as frozensets of face labels.
    """
    declared_pec = set(getattr(grid, "pec_faces", None) or ())
    declared_pmc = set(getattr(grid, "pmc_faces", None) or ())
    pec, pmc = set(), set()
    for axis, is_periodic in zip("xyz", periodic):
        if is_periodic:
            continue
        axis_default = pec_axes is None or axis in pec_axes
        for side in ("lo", "hi"):
            face = f"{axis}_{side}"
            if face in declared_pmc:
                pmc.add(face)
            elif face in declared_pec or axis_default:
                pec.add(face)
    from rfx.boundaries.pmc import magnetic_image_faces
    return frozenset(pec), magnetic_image_faces(pmc, grid.shape, periodic)


def wall_edge_masks(shape, faces):
    """Tangential E edges zeroed by ``apply_pec_faces``, including face rims.

    The normal Ez high-z ghost row is excluded: it is storage cleanup,
    not a tangential wall edge. Absorber backings are included only when
    the caller explicitly supplies their faces; admission supplies PEC only.
    """
    masks = tuple(np.zeros(shape, dtype=bool) for _ in range(3))
    for face in faces:
        axis = "xyz".index(face[0])
        plane = [slice(None)] * 3
        plane[axis] = 0 if face.endswith("lo") else -1
        for component, mask in enumerate(masks):
            if component != axis:
                mask[tuple(plane)] = True
    return masks


def apply_pec_faces(state, faces: set[str], *, frame=None, owned=None, normal_ghost_faces=()) -> object:
    """Apply PEC (E_tan = 0) on specific boundary faces.

    Its tangential zero set is ``wall_edge_masks(state.ex.shape, faces)``;
    the extra Ez high-z ghost cleanup below is excluded from that set.
    ``frame`` maps axes to static (lo, hi) rows: a shard's x rows, or the
    physical rows of a high-padded array on any axis (the wall and the
    normal ghost then sit at ``hi - 1``). ``owned`` selects each named face's write on its row only;
    ``owned=None`` means the caller owns every named face (one device).

    Parameters
    ----------
    state : FDTDState
    faces : set of str
        Which faces to enforce PEC on.  Valid names:
        ``"x_lo"``, ``"x_hi"``, ``"y_lo"``, ``"y_hi"``,
        ``"z_lo"``, ``"z_hi"``.
    """
    from ._face_frame import apply_framed_faces, needs_face_frame

    normal_ghost_faces = normal_ghost_faces or ()
    if needs_face_frame(state.ex.shape, faces, frame, owned):
        return apply_framed_faces(state, faces, frame, owned, normal_ghost_faces)
    if not faces and not normal_ghost_faces:
        return state
    ex, ey, ez = state.ex, state.ey, state.ez

    if "x_lo" in faces:
        ey = ey.at[0, :, :].set(0.0)
        ez = ez.at[0, :, :].set(0.0)
    if "x_hi" in faces:
        ey = ey.at[-1, :, :].set(0.0)
        ez = ez.at[-1, :, :].set(0.0)
    if "y_lo" in faces:
        ex = ex.at[:, 0, :].set(0.0)
        ez = ez.at[:, 0, :].set(0.0)
    if "y_hi" in faces:
        ex = ex.at[:, -1, :].set(0.0)
        ez = ez.at[:, -1, :].set(0.0)
    if "z_lo" in faces:
        ex = ex.at[:, :, 0].set(0.0)
        ey = ey.at[:, :, 0].set(0.0)
    if "z_hi" in faces:
        ex = ex.at[:, :, -1].set(0.0)
        ey = ey.at[:, :, -1].set(0.0)
        ez = ez.at[:, :, -1].set(0.0)

    if "x_hi" in normal_ghost_faces:
        ex = ex.at[-1, :, :].set(0.0)
    if "y_hi" in normal_ghost_faces:
        ey = ey.at[:, -1, :].set(0.0)
    if "z_hi" in normal_ghost_faces:
        ez = ez.at[:, :, -1].set(0.0)

    return state._replace(ex=ex, ey=ey, ez=ez)




def _shift(arr, ax, periodic, direction, *, xp=jnp):
    """THE single spelling of the boundary convention.

    ``direction=+1`` returns ``arr[i-1]`` (backward neighbour), ``-1``
    returns ``arr[i+1]`` (forward neighbour).  Wrap (``jnp.roll``) on a
    periodic axis and on a length-1 axis (the 2-D lane's self-adjacency);
    explicit zero pad (``_shift_bwd`` / ``_shift_fwd``) otherwise — the
    same out-of-domain convention the solver's curl uses.  A hand-copied
    second neighbour rule is this repo's recurring defect; volume, sheet and wire realization all come through here.
    """
    if xp is np:
        shifted = np.roll(arr, direction, axis=ax)
        if arr.shape[ax] > 1 and not periodic[ax]:
            rim = [slice(None)] * arr.ndim
            rim[ax] = 0 if direction > 0 else -1
            shifted[tuple(rim)] = False
        return shifted
    if arr.shape[ax] == 1 or periodic[ax]:
        return jnp.roll(arr, direction, axis=ax)
    return _shift_bwd(arr, ax) if direction > 0 else _shift_fwd(arr, ax)


@dataclass(frozen=True)
class SheetSpec:
    """One PEC sheet: a node footprint on ONE plane, zero thickness (§1.3).

    ``footprint`` is a host :class:`SheetFootprint` whose boolean 3-D NODE
    view is True only on layer ``plane`` along ``normal_axis`` (the view keeps it
    interchangeable with ``SheetImpedanceSpec.mask``, so a lossy f0 sheet
    and a PEC sheet are one footprint with a different operator — the
    G4 identity by construction).  ``plane`` is a static Python int: a
    sheet's plane is never a traced quantity (the ``argmin`` cliff).  A
    sheet owns NO cell — it adds nothing to the cell mask and writes no
    material.

    ``edge_u`` and ``edge_v`` are the tangential Yee masks ordered by axis,
    with one fewer entry along the direction of each edge. Periodic input
    uses the unwrapped node plane before the edge origins are folded.
    ``drawn`` stores the transverse bounds, tolerance, and index-wrap length.
    ``joints`` holds the extra edges on this plane that join the sheet to metal it touches inside a cell.
    """
    normal_axis: int
    plane: int
    footprint: object
    name: str | None = None
    unwrapped_footprint: object | None = None
    drawn: tuple | None = None
    edge_u: np.ndarray | None = None
    edge_v: np.ndarray | None = None
    join_by_bounds: bool = True
    joints: SheetSpec | None = None

    @classmethod
    def from_node_ranges(cls, grid_shape, *, normal_axis: int, plane: int,
                         in_plane_ranges, name=None) -> "SheetSpec":
        """A sheet named by NODE INDICES instead of by metres.

        ``plane`` and ``in_plane_ranges`` are PADDED array indices — the
        indices of ``footprint`` itself. ``in_plane_ranges`` gives the two
        axes other than ``normal_axis``, in increasing axis order, as
        INCLUSIVE ``(lo, hi)`` node index pairs: ``(4, 9)`` is six node
        lines, ``4`` through ``9``.

        A conductor declared this way is mesh-independent by construction.
        A metric declaration has to be re-read on whatever node line the
        grid happens to have, so the same corner names different nodes once
        the mesh moves; these indices name the same nodes on every mesh, and
        the metal's LENGTH is then whatever the cells between those nodes
        add up to. That is what makes a moving mesh a design variable: the
        conductor is fixed on the lattice, the lattice carries the length.

        Refuses a range that spans fewer than two node lines on either
        in-plane axis: one node line carries no E edge between two adjacent
        nodes, so the metal would carry no current and vanish silently (the
        class, the same rule :func:`refuse_vaporized_sheets` applies to
        metric sheets).
        """
        a = int(normal_axis)
        if a not in (0, 1, 2):
            raise ValueError(
                f"SheetSpec.from_node_ranges: normal_axis must be 0/1/2, got "
                f"{normal_axis!r}")
        shape3 = tuple(int(v) for v in grid_shape)
        if len(shape3) != 3:
            raise ValueError(
                f"SheetSpec.from_node_ranges: grid_shape must be (nx, ny, nz), "
                f"got {grid_shape!r}")
        others = tuple(b for b in range(3) if b != a)
        ranges = tuple(in_plane_ranges)
        if len(ranges) != 2:
            raise ValueError(
                f"SheetSpec.from_node_ranges: in_plane_ranges must give the "
                f"two axes other than {'xyz'[a]} ({'xyz'[others[0]]}, "
                f"{'xyz'[others[1]]}), got {len(ranges)} range(s)")
        plane = int(plane)
        if not (0 <= plane < shape3[a]):
            raise ValueError(
                f"sheet {name!r}: plane index {plane} is outside the grid "
                f"along {'xyz'[a]} (0..{shape3[a] - 1})")
        axes = []
        for t in range(3):
            if t == a:
                m = np.zeros((shape3[t],), dtype=bool)
                m[plane] = True
                axes.append(m)
                continue
            lo, hi = (int(v) for v in ranges[others.index(t)])
            if hi < lo:
                lo, hi = hi, lo
            if hi - lo < 1:
                raise ValueError(
                    f"sheet {name!r}: the node range on {'xyz'[t]} is "
                    f"({lo}, {hi}) — a single node line, which has no E edge "
                    "between two adjacent nodes, so the metal would carry no "
                    "current and vanish silently. A sheet needs "
                    "at least two adjacent node lines on BOTH in-plane axes; "
                    "widen the range or refine the mesh.")
            if lo < 0 or hi >= shape3[t]:
                raise ValueError(
                    f"sheet {name!r}: the node range ({lo}, {hi}) on "
                    f"{'xyz'[t]} is outside the grid (0..{shape3[t] - 1}). "
                    "Indices are node indices on this grid, not metres.")
            m = np.zeros((shape3[t],), dtype=bool)
            m[lo:hi + 1] = True
            axes.append(m)
        inplane = [axes[t] for t in others]
        fp = SheetFootprint(shape3, a, plane, inplane[0][:, None] & inplane[1][None, :])
        return cls(normal_axis=a, plane=plane, footprint=fp,
                   name=name)

    def __post_init__(self):
        a = int(self.normal_axis)
        if a not in (0, 1, 2):
            raise ValueError(f"SheetSpec.normal_axis must be 0/1/2, got {self.normal_axis!r}")
        object.__setattr__(self, "normal_axis", a)
        object.__setattr__(self, "plane", int(self.plane))
        for field in ('footprint', 'unwrapped_footprint'):
            fp = getattr(self, field)
            if fp is None and field == 'unwrapped_footprint':
                continue
            if _is_tracer(fp):
                if fp.ndim != 3:
                    raise ValueError("SheetSpec.footprint must be a 3-D (nx, ny, nz) boolean array")
                if not 0 <= self.plane < fp.shape[a]:
                    raise ValueError(f"SheetSpec.plane={self.plane} is outside the array along axis {'xyz'[a]}")
                continue
            object.__setattr__(self, field, SheetFootprint.normalize(fp, a, self.plane))
        for name in ("edge_u", "edge_v"):
            data = getattr(self, name)
            if isinstance(data, np.ndarray):
                base = data
                while isinstance(base, np.ndarray):
                    base = base.base
                if not isinstance(base, bytes):
                    data = np.frombuffer(data.tobytes(), dtype=data.dtype).reshape(data.shape)
                    object.__setattr__(self, name, data)


def with_joints(sheet):
    """A sheet and, where it has joints, the sheet that holds them."""
    joints = getattr(sheet, "joints", None)
    return (sheet,) if joints is None else (sheet, joints)


def joined_footprint(sheet, periodic, *, whole_rows=False):
    """The nodes of a sheet and those its joints reach. With *whole_rows*, only end rows that are reached in full."""
    joints = getattr(sheet, "joints", None)
    if joints is None or not isinstance(sheet.footprint, SheetFootprint):
        return sheet.footprint
    own, joined = sheet.footprint.mask, joints.footprint.mask
    if whole_rows:
        reached = np.zeros_like(own)
        around = [periodic[a] for a in range(3) if a != sheet.normal_axis]
        for t in range(2):
            for by in (-1, 1):
                row = _shift(own, t, around, by, xp=np) & ~own
                reached |= row & np.all(joined | ~row, axis=1 - t, keepdims=True)
        joined = joined & reached
    return SheetFootprint(sheet.footprint.shape, sheet.normal_axis, sheet.plane, own | joined)


@dataclass(frozen=True)
class SheetGroup:
    """The PEC sheets of one declared shape, the zero-thickness Box of each, and the layout that built them."""
    parts: tuple[SheetSpec, ...]
    boxes: tuple
    layout: object = None


def metal_faces(edges, periodic):
    """Faces of the mesh with metal on all four edges, one array per normal axis, at the face's lowest corner."""
    faces = []
    for a in range(3):
        u, v = (t for t in range(3) if t != a)
        faces.append(edges[u] & _shift(edges[u], v, periodic, -1, xp=np) & edges[v] & _shift(edges[v], u, periodic, -1, xp=np))
    return tuple(faces)


def sheet_members(sheet):
    """The single sheets of a declaration's sheet product, none for ``None``."""
    if sheet is None:
        return ()
    return sheet.parts if isinstance(sheet, SheetGroup) else (sheet,)


@dataclass(frozen=True)
class WireSpec:
    """One PEC filament: the E edges of an axis-aligned lattice path (§1.4).

    ``edges`` is the ``(Mx, My, Mz)`` boolean triple naming the edges on the
    path — built by :func:`wire_path_edge_masks` from the path's node
    indices. A positive radius in metres sets the self field on neighbouring
    edges and faces. Zero keeps the unmodified lattice filament.
    """
    edges: tuple
    name: str | None = None
    radius: float = 0.0


def wire_path_edge_masks(nodes, shape):
    """E edges of the axis-aligned lattice path through ``nodes`` (§1.4).

    ``nodes`` is a sequence of integer ``(i, j, k)`` node indices; each
    consecutive pair must differ along exactly ONE axis (a diagonal
    segment raises — today such a wire silently rasterizes to nothing).
    The edge between node ``i`` and ``i+1`` along ``x`` is ``Ex[i, j, k]``,
    so a segment from ``a`` to ``b`` marks ``E_ax[min(a,b) .. max(a,b)-1]``
    — the interval BETWEEN the two indices, never the way round through
    the seam.  A wire that is meant to cross a periodic seam is drawn as
    two legs (… -> the hi rim node, then the lo rim node -> …); there is
    no periodic argument here, because a path is a list of edges the
    caller named, not a neighbour rule.
    """
    masks = [np.zeros(tuple(shape), dtype=bool) for _ in range(3)]
    pts = [tuple(int(v) for v in n) for n in nodes]
    if len(pts) < 2:
        raise ValueError("a PolylineWire filament needs at least two nodes")
    for i, (a, b) in enumerate(zip(pts[:-1], pts[1:])):
        if a == b:
            raise ValueError(
                f"PolylineWire vertices {i} and {i + 1} fall on the same node {a} of this mesh. "
                "Drop the redundant vertex or refine the mesh to separate the vertices.")
        moving = [ax for ax in range(3) if a[ax] != b[ax]]
        if len(moving) != 1:
            raise ValueError(
                f"PolylineWire segment {a} -> {b} is not axis-aligned; only "
                "axis-aligned segments are supported (lattice ownership "
                "contract, docs/public/model/conductors.mdx). Split the segment into axis-aligned legs.")
        ax = moving[0]
        lo, hi = sorted((a[ax], b[ax]))
        idx = [slice(v, v + 1) for v in a]
        idx[ax] = slice(lo, hi)
        masks[ax][tuple(idx)] = True
    return tuple(jnp.asarray(m) for m in masks)


def wire_node_footprint(wires, shape=None, *, periodic=(False, False, False)):
    """NODE mask covered by ``wires`` — both end nodes of every path edge.

    A filament owns no cell, so ``pec_mask`` cannot carry it and an
    occupancy / connectivity read (``Simulation.conductor_mask``, a
    footprint plot) that unions only cells and sheet footprints reports a
    wire-fed model as having no metal along the wire.  The node set is the
    honest cell-shaped answer for a 1-D region: edge ``c`` at index ``i``
    joins node ``i`` to node ``i+1`` along axis ``c``, so the nodes are
    ``M_c | shift_bwd(M_c)`` unioned over the three components.

    On a periodic axis the far end of edge ``n-1`` is node zero.

    ``shape`` seeds an all-False result when ``wires`` is empty; without
    it an empty list returns ``None`` rather than inventing a grid size.
    """
    out = None
    for w in wires or ():
        for c in range(3):
            m = jnp.asarray(w.edges[c], dtype=bool)
            nodes = m | _shift(m, c, periodic, +1)
            out = nodes if out is None else (out | nodes)
    if out is None and shape is not None:
        return jnp.zeros(tuple(shape), dtype=bool)
    return out


def _volume_edge_masks(cell_mask, periodic):
    """§1.2: an edge is PEC iff it is incident to an occupied cell.

    ``Mx[i,j,k] = C[i,j,k] | C[i,j-1,k] | C[i,j,k-1] | C[i,j-1,k-1]`` and
    cyclically — the four cells sharing the edge, reached by the backward
    shifts along the two axes transverse to the component.
    """
    C = cell_mask
    out = []
    for c in range(3):
        m = C
        for t in range(3):
            if t == c:
                continue
            m = m | _shift(m, t, periodic, +1)
        out.append(m)
    return tuple(out)


def _volume_occupancy_masks(occ, periodic):
    """§1.6: noisy-OR of the four incident cells, ``M = 1 - Π(1 - o_c)``.

    Same shifts as :func:`_volume_edge_masks`, applied to the OCCUPANCY
    (so the zero pad of a non-periodic axis reads "no conductor outside",
    exactly as the hard rule's ``False`` pad does — shifting ``1 - o``
    would pad with "conductor").  The pairwise noisy-OR ``a ⊕ b =
    1 - (1-a)(1-b)`` chained over the two transverse axes is the
    four-cell product; at binary occupancy it is exactly 0 or 1, so the
    result is bit-identical to the hard rule.
    """
    out = []
    for c in range(3):
        m = occ
        for t in range(3):
            if t == c:
                continue
            m = 1.0 - (1.0 - m) * (1.0 - _shift(m, t, periodic, +1))
        out.append(m)
    return tuple(out)


def _fold_sheet_nodes(mask, shape, *, edge_axis=None, xp=jnp):
    """Identify virtual endpoint nodes after enumerating physical edges."""
    if isinstance(mask, SheetFootprint):
        plane_shape = tuple(1 if a == mask.normal_axis else n for a, n in enumerate(shape))
        folded = _fold_sheet_nodes(mask.plane_view, plane_shape, edge_axis=edge_axis, xp=np)
        return SheetFootprint(tuple(shape), mask.normal_axis, mask.plane,
                              np.squeeze(folded, axis=mask.normal_axis))
    for axis, n in enumerate(shape):
        if mask.shape[axis] == n:
            continue
        first, last, middle = ([slice(None)] * 3 for _ in range(3))
        first[axis], last[axis], middle[axis] = slice(0, 1), slice(n, n + 1), slice(1, n)
        if axis == edge_axis:
            first[axis] = slice(0, n)
            mask = mask[tuple(first)]
        else:
            mask = xp.concatenate((mask[tuple(first)] | mask[tuple(last)],
                                   mask[tuple(middle)]), axis=axis)
    return mask


def nearest_images(lo, hi, points, length, xp=np):
    """The two images of a drawn interval beside each point, and which of them are nearest to it.

    Returns ``(shifts, near)`` with the image on the leading axis. A point that a footprint holds by
    rounding, or by the nearest-cell rule of a narrow strip, still belongs to the image beside it.
    """
    first = xp.floor((points - lo) / length)
    shifts = xp.stack((first, first + 1)) * length
    away = xp.maximum(xp.maximum(lo + shifts - points, points - hi - shifts), 0.)
    return shifts, away <= xp.min(away, axis=0) + 1e-9 * length


def _sheet_pair_touches(left, right, axis, periodic, *, unwrapped=False, samples=(0., 1.)):
    """Whether two drawn sheets touch where left holds one sample of a row and right holds the other.

    A periodic axis returns one decision per row, for the images nearest to the two samples, given in
    cells from the row's node: the ends of an edge, or cell centres for DC films. A sheet that goes all
    the way around has no end there and touches every other. On an unwrapped node
    plane the trailing node has no forward neighbour.
    """
    if left.drawn is None or right.drawn is None:
        return True
    from rfx.core.jax_utils import is_tracer
    from rfx.geometry.coverage import spans_period
    a, b = left.drawn[axis], right.drawn[axis]
    xp = jnp if any(is_tracer(v) for v in (*a, *b)) else np
    tol = xp.maximum(a[2], b[2])
    n = left.footprint.shape[axis]
    if not periodic[axis] or n == 1:
        return xp.maximum(b[0] - a[1], a[0] - b[1]) <= tol
    if len(a) < 4 and len(b) < 4:
        raise ValueError("periodic drawn-sheet joins require the grid domain length")
    length = a[3] if len(a) == 4 else b[3]
    extent = [1, 1, 1]
    extent[axis] = n + int(unwrapped)
    row = xp.arange(extent[axis]).reshape(extent)
    (sa, near_a), (sb, near_b) = (
        nearest_images(v[0], v[1], (row + sample) * (length / n), length, xp)
        for v, sample in zip((a, b), samples))
    sa, near_a = sa[:, None], near_a[:, None]
    gap = xp.maximum(b[0] + sb - a[1] - sa, a[0] + sa - b[1] - sb)
    around = spans_period(a[0], a[1], length) | spans_period(b[0], b[1], length)
    return xp.any(near_a & near_b & (gap <= tol), axis=(0, 1)) | around


def _sheet_entry(sp, footprint):
    """Cache a concrete plane view and occupied ranges once per realization."""
    from rfx.core.jax_utils import is_tracer
    ranges = None
    if not is_tracer(footprint):
        view = footprint.plane_view if isinstance(footprint, SheetFootprint) else np.asarray(footprint)
        if not isinstance(footprint, SheetFootprint) and isinstance(sp.plane, (int, np.integer)):
            plane = [slice(None)] * 3
            plane[sp.normal_axis] = slice(sp.plane, sp.plane + 1)
            view = view[tuple(plane)]
        ranges = []
        for t in range(3):
            indices = np.flatnonzero(view.any(axis=tuple(a for a in range(3) if a != t)))
            ranges.append((int(indices[0]), int(indices[-1])) if indices.size else (1, -1))
        ranges = tuple(ranges)
    return sp, footprint, ranges


def _sheet_ranges_can_join(left, right, normal, axis, shape, periodic):
    """Conservative occupied-index rejection, before array cross products."""
    if left is None or right is None:
        return True
    transverse = 3 - normal - axis
    if max(left[transverse][0], right[transverse][0]) > min(left[transverse][1], right[transverse][1]):
        return False
    shifts = (0, shape[axis], -shape[axis]) if periodic[axis] else (0,)
    return any(max(right[axis][0] + shift - left[axis][1],
                   left[axis][0] - right[axis][1] - shift) <= 1 for shift in shifts)


def _explicit_sheet_plane_edges(sp, nodes, tangent, periodic, *, unwrapped=False, xp=np):
    """Pad explicit tangential carriers on the physical or folded node plane."""
    if sp.edge_u is None or sp.edge_v is None:
        raise ValueError("SheetSpec requires both tangential edge masks")
    tangents = tuple(t for t in range(3) if t != sp.normal_axis)
    data = xp.asarray((sp.edge_u, sp.edge_v)[tangent], dtype=bool)
    transverse = 1 - tangent
    if (unwrapped and periodic[tangents[transverse]]
            and data.shape[transverse] == nodes.shape[transverse] - 1):
        first = [slice(None)] * 2
        first[transverse] = slice(0, 1)
        data = xp.concatenate((data, data[tuple(first)]), axis=transverse)
    if periodic[tangents[tangent]]:
        count = nodes.shape[tangent] - int(unwrapped)
        if data.shape[tangent] == count - 1:
            from rfx.geometry.coverage import periodic_sheet_edge_closure
            physical = [slice(None)] * 2
            physical[tangent] = slice(0, count)
            data = periodic_sheet_edge_closure(data, nodes[tuple(physical)], tangent, xp=xp)
    padding = [(0, 0), (0, 0)]
    padding[tangent] = (0, nodes.shape[tangent] - data.shape[tangent])
    return xp.pad(data, padding)


def _sheet_plane_edges(entries, normal, axis, periodic, *, unwrapped=False):
    """One edge rule; concrete planes and occupied ranges prune candidates.

    Concrete plane views avoid full-grid temporaries. A traced/unknown plane
    retains the full mask and pairs with every plane of this normal axis.
    """
    neighbour_periodic = (False, False, False) if unwrapped else periodic
    from rfx.core.jax_utils import is_tracer
    concrete = all(ranges is not None and isinstance(sp.plane, (int, np.integer))
                   and not any(is_tracer(v) for row in (sp.drawn or ()) if row is not None for v in row)
                   for sp, _, ranges in entries)
    xp = np if concrete else jnp
    edge = xp.zeros(entries[0][1].shape, dtype=bool)
    by_plane, unknown, previous = {}, [], []
    for sp, footprint, ranges in entries:
        plane = sp.plane if isinstance(sp.plane, (int, np.integer)) else None
        index = [slice(None)] * 3
        if concrete:
            index[normal] = slice(plane, plane + 1)
        index = tuple(index)
        view = (footprint.plane_view if concrete and isinstance(footprint, SheetFootprint)
                else footprint[index])
        shifted = None if axis == normal else _shift(view, axis, neighbour_periodic, -1, xp=xp)
        explicit = sp.edge_u is not None or sp.edge_v is not None
        if axis == normal:
            own = view
        elif explicit and view.shape[axis] == 1 and footprint.shape[axis] == 1:
            own = view
        elif explicit:
            tangents = tuple(t for t in range(3) if t != normal)
            tangent = tangents.index(axis)
            nodes = xp.any(view, axis=normal)
            own = xp.expand_dims(_explicit_sheet_plane_edges(
                sp, nodes, tangent, periodic, unwrapped=unwrapped, xp=xp), normal)
            if not concrete:
                own = own & xp.any(view, axis=tangents, keepdims=True)
        else:
            own = view & shifted
        if concrete:
            edge[index] |= own
        else:
            edge = edge | own
        candidates = previous if plane is None else by_plane.get(plane, []) + unknown
        if axis != normal and sp.join_by_bounds:
            for other, other_view, other_shifted, other_ranges in candidates:
                if not other.join_by_bounds:
                    continue
                if not _sheet_ranges_can_join(ranges, other_ranges, normal, axis,
                                              footprint.shape, neighbour_periodic):
                    continue
                forward = _sheet_pair_touches(sp, other, axis, periodic, unwrapped=unwrapped)
                if isinstance(forward, (bool, np.bool_)) and not forward:
                    continue
                reverse = (_sheet_pair_touches(other, sp, axis, periodic, unwrapped=unwrapped)
                           if periodic[axis] else forward)
                cross = (view & other_shifted & forward) | (other_view & shifted & reverse)
                if concrete:
                    edge[index] |= cross
                else:
                    edge = edge | cross
        item = (sp, view, shifted, ranges)
        previous.append(item)
        (unknown if plane is None else by_plane.setdefault(plane, [])).append(item)
    return edge


def _unwrapped_sheet_edge_masks(sheets, shape, periodic):
    """Union physical footprints before folding their endpoint nodes."""
    per_axis = {}
    for sp in sheets:
        a = sp.normal_axis
        full = sp.footprint
        if tuple(full.shape) != tuple(shape):
            raise ValueError(f"SheetSpec footprint shape {full.shape} does not match grid shape {shape}")
        if isinstance(full, SheetFootprint) and (sp.unwrapped_footprint is None
                                                or isinstance(sp.unwrapped_footprint, SheetFootprint)):
            full = _unwrapped_sheet_plane(sp, shape, periodic)
            per_axis.setdefault(a, []).append(_sheet_entry(sp, full))
            continue
        for t in range(3):
            if periodic[t] and t != a:
                first = [slice(None)] * 3
                first[t] = slice(0, 1)
                full = jnp.concatenate((full, full[tuple(first)]), axis=t)
        raw = sp.unwrapped_footprint
        if raw is not None:
            for t in range(3):
                if periodic[t] and t != a and raw.shape[t] == shape[t]:
                    first = [slice(None)] * 3
                    first[t] = slice(0, 1)
                    raw = jnp.concatenate((raw, raw[tuple(first)]), axis=t)
            if tuple(raw.shape) != tuple(full.shape):
                raise ValueError("SheetSpec unwrapped footprint does not match the periodic grid")
            full = raw & full
        per_axis.setdefault(a, []).append(_sheet_entry(sp, full))
    edge = [None, None, None]
    for a, entries in per_axis.items():
        for t in range(3):
            if t == a:
                if shape[a] != 1:
                    continue
                mask = _fold_sheet_nodes(
                    _sheet_plane_edges(entries, a, t, periodic, unwrapped=True), shape)
            else:
                mask = _sheet_plane_edges(entries, a, t, periodic, unwrapped=True)
                mask = _fold_sheet_nodes(mask, shape, edge_axis=t)
            edge[t] = mask if edge[t] is None else (edge[t] | mask)
    return edge


def sheet_sparse_edge_masks(sheet, shape, periodic):
    """Realize one concrete sheet's own edges using only its host plane, its joints included."""
    shape = tuple(shape)
    joints = None if sheet.joints is None else sheet_sparse_edge_masks(sheet.joints, shape, periodic)
    if tuple(sheet.footprint.shape) != shape:
        raise ValueError("SheetSpec footprint shape does not match grid shape")
    a, k = int(sheet.normal_axis), int(sheet.plane)
    uv = tuple(t for t in range(3) if t != a)
    extended = sheet.unwrapped_footprint is not None
    fp = _unwrapped_sheet_plane(sheet, shape, periodic) if extended else sheet.footprint
    out = []
    for c in range(3):
        if c == a:
            if shape[a] != 1:
                out.append(SparsePlaneMask.empty(shape))
                continue
            view = fp.mask
            if extended:
                plane_shape = tuple(1 if t == a else shape[t] for t in range(3))
                view = np.squeeze(_fold_sheet_nodes(fp.plane_view, plane_shape, xp=np), axis=a)
        else:
            pos = uv.index(c)
            periodic_2d = (False if extended else bool(periodic[c]),) * 2
            explicit = sheet.edge_u is not None or sheet.edge_v is not None
            if explicit and fp.shape[c] == 1:
                view = fp.mask
            elif explicit:
                view = _explicit_sheet_plane_edges(
                    sheet, fp.mask, pos, periodic, unwrapped=extended)
            else:
                view = fp.mask & _shift(fp.mask, pos, periodic_2d, -1, xp=np)
            if extended:
                for p, t in enumerate(uv):
                    n = shape[t]
                    if view.shape[p] == n:
                        continue
                    first, last, middle = ([slice(None)] * 2 for _ in range(3))
                    first[p], last[p], middle[p] = slice(0, 1), slice(n, n + 1), slice(1, n)
                    if t == c:
                        first[p] = slice(0, n)
                        view = view[tuple(first)]
                    else:
                        view = np.concatenate((view[tuple(first)] | view[tuple(last)], view[tuple(middle)]), axis=p)
        if joints is not None:
            _, on, (row, column), crop = joints[c]._parts()
            if on is not None:
                view = np.array(view)
                view[row:row + crop.shape[0], column:column + crop.shape[1]] |= crop
        out.append(SparsePlaneMask.from_plane(shape, a, k, view))
    return tuple(out)


def _unwrapped_sheet_plane(sp, shape, periodic):
    """Extend and clip only the host plane before physical edge enumeration."""
    a = sp.normal_axis
    full = sp.footprint.plane_view
    raw = None if sp.unwrapped_footprint is None else sp.unwrapped_footprint.plane_view
    extended_shape = list(shape)
    for t in range(3):
        if periodic[t] and t != a:
            first = [slice(None)] * 3
            first[t] = slice(0, 1)
            full = np.concatenate((full, full[tuple(first)]), axis=t)
            extended_shape[t] += 1
            if raw is not None and raw.shape[t] == shape[t]:
                raw = np.concatenate((raw, raw[tuple(first)]), axis=t)
    if raw is not None:
        if raw.shape != full.shape:
            raise ValueError("SheetSpec unwrapped footprint does not match the periodic grid")
        full = raw & full
    return SheetFootprint(tuple(extended_shape), a, sp.plane, np.squeeze(full, axis=a))


def _sheet_edge_masks(sheets, shape, periodic):
    """§1.3: E_t (t != normal) on the sheet plane, both end nodes in F.

    Each sheet owns its internal edges. Cross-sheet edges require touching
    drawn extents along that edge's axis; index declarations retain the
    legacy union. Full footprints isolate different normal planes.

    On a length-1 normal axis (the 2-D lane) the region has no thickness
    direction, so the "normal" component is not a through-sheet edge: it
    is PEC exactly at the footprint nodes (the closed 2-D region evaluated
    for that component's own location), and the in-plane components take
    the usual both-end-nodes rule. That is the same set the volume rule
    gives the same drawn rectangle on the 2-D lane (design note §1.3:
    "realized as a 2-D volume of its footprint").
    """
    if any(sp.unwrapped_footprint is not None for sp in sheets):
        return _unwrapped_sheet_edge_masks(sheets, shape, periodic)
    edge = [None, None, None]
    per_axis = {}
    for sp in sheets:
        fp = sp.footprint
        if tuple(fp.shape) != tuple(shape):
            raise ValueError(
                f"SheetSpec footprint shape {tuple(fp.shape)} does not match the "
                f"grid shape {tuple(shape)}")
        a = sp.normal_axis
        per_axis.setdefault(a, []).append(_sheet_entry(sp, fp))
    for a, entries in per_axis.items():
        for t in range(3):
            if t == a:
                if shape[a] == 1:
                    m = _sheet_plane_edges(entries, a, t, periodic)
                    edge[t] = m if edge[t] is None else (edge[t] | m)
                continue
            m = _sheet_plane_edges(entries, a, t, periodic)
            edge[t] = m if edge[t] is None else (edge[t] | m)
    return edge


_SHEET_X_READ_AHEAD = 1


def _slab_sheets(sheets, view, end):
    """Cut static global footprints, retaining the forward node of Ex."""
    cut = []
    for sheet in sheets:
        plane = sheet.plane
        if sheet.normal_axis == 0:
            if _is_tracer(plane):
                raise ValueError("realized_pec_edge_masks: traced sheet plane with a view")
            if not view.lo <= plane < end:
                continue
            plane -= view.lo
        eu, ev = sheet.edge_u, sheet.edge_v
        if sheet.normal_axis != 0 and eu is not None:
            eu, ev = eu[view.lo:end - 1], ev[view.lo:end]
        cut.append(replace(
            sheet, plane=plane, edge_u=eu, edge_v=ev,
            footprint=(sheet.footprint.slab(view.lo, end)
                if isinstance(sheet.footprint, SheetFootprint) else sheet.footprint[view.lo:end]),
            unwrapped_footprint=(None if sheet.unwrapped_footprint is None
                else sheet.unwrapped_footprint.slab(view.lo, end)
                if isinstance(sheet.unwrapped_footprint, SheetFootprint)
                else sheet.unwrapped_footprint[view.lo:end])))
    return cut


def realized_pec_edge_masks(cell_mask: jax.Array | np.ndarray | None, sheets: Iterable[SheetSpec] | None = (), wires: Iterable[WireSpec] | None = (),
                            periodic: Sequence[bool] = (False, False, False), *, view: SlabView | UniformSlabView | None = None) -> tuple[jax.Array, ...]:
    """The one function that turns conductor geometry into PEC E edges.

    Parameters
    ----------
    cell_mask : (nx, ny, nz) bool array or None
        Primal-cell occupancy of every PEC VOLUME (Box / Sphere / Cylinder
        via ``sim.add``, and thick ``PolylineWire``).  ``None`` when the run
        has no volume conductor.
    sheets : iterable of :class:`SheetSpec`
        PEC sheets (``add_thin_conductor`` with PEC conductivity).
    wires : iterable of :class:`WireSpec`
        PEC filaments.
    periodic : (bool, bool, bool)
        The run's per-axis periodic flags.  Callers on a periodic
        lane MUST pass their own; the default is the non-periodic
        convention.
    view : SlabView or None
        Cell rows are already local and hold every metal cell; sheet and wire specs remain global.

    Returns
    -------
    (Mx, My, Mz) boolean arrays, grid shape: True where that E component
    is zeroed.  Consequences the contract test pins: a Box drawn
    ``z_a -> z_b`` on node planes realizes walls at BOTH planes and shorts
    every normal edge between them; a 1-cell Box is a filled slab with two
    faces on every axis; a sheet is one plane with its normal edge live;
    the rule is invariant under mirror and axis permutation.
    """
    sheets = [part for sheet in (sheets or ()) for part in sheet_members(sheet)]
    sheets += [sheet.joints for sheet in sheets if sheet.joints is not None]
    wires = list(wires or ())
    if view is not None and periodic[0]:
        raise ValueError("realized_pec_edge_masks: periodic x is not supported with a view")
    if cell_mask is None:
        src = next((sp.footprint for sp in sheets), None)
        if src is None:
            src = next((w.edges[0] for w in wires), None)
        if src is None:
            raise ValueError("realized_pec_edge_masks: no cell mask, sheets or wires given")
        shape = tuple(src.shape)
    else:
        shape = tuple(cell_mask.shape)
    if view is not None and "pec_static_edge_masks" in view.globals:
        sheet_edges = view.globals["pec_static_edge_masks"]
        shape = tuple(sheet_edges[0].shape)
        wires = []
    elif view is None:
        sheet_edges = _sheet_edge_masks(sheets, shape, periodic)
    else:
        shape = (view.hi - view.lo,) + shape[1:]
        end = min(view.hi + _SHEET_X_READ_AHEAD, view.nx)
        sheet_edges = _sheet_edge_masks(
            _slab_sheets(sheets, view, end), (end - view.lo,) + shape[1:], periodic)
        sheet_edges = [None if m is None else m[:shape[0]] for m in sheet_edges]
        wires = [replace(w, edges=tuple(m[view.lo:view.hi] for m in w.edges)) for w in wires]
    if cell_mask is not None:
        out = list(_volume_edge_masks(cell_mask.astype(bool), periodic))
    else:
        out = [jnp.zeros(shape, dtype=bool) for _ in range(3)]
    for c in range(3):
        if sheet_edges[c] is not None:
            out[c] = out[c] | sheet_edges[c]
        for w in wires:
            out[c] = out[c] | w.edges[c]
    return tuple(out)


def realized_wall_planes(edge_masks: Sequence[jax.Array | np.ndarray], axis: int, *, ij: Sequence[int] | None = None, region: Sequence[slice] | None = None,
                         periodic: Sequence[bool] = (False, False, False)) -> list[int]:
    """Sorted node-plane indices along ``axis`` where a tangential wall exists.

    A plane ``k`` counts when some E component tangential to ``axis`` (the
    two components other than ``axis``) is PEC on that plane, inside the
    selection:

    * ``region`` — a tuple of three slices over the grid; ``None`` is the
      whole grid.  Any tangential edge whose index falls in the region.
    * ``ij`` — the two in-plane node indices of ONE column (in axis order,
      skipping ``axis``).  A wall counts on the column when any tangential
      edge INCIDENT to the node ``(ij, k)`` is PEC, i.e. ``E_t`` at the
      node's own index or at the backward index along ``t`` — so a node on
      the hi rim of a footprint, whose incident edges are stored at
      ``i-1``, is found.  The backward neighbour follows the run's convention: on a periodic (or
      length-1) in-plane axis the backward
      neighbour of index 0 is ``n-1``, so a wall on the seam node is
      found; on a non-periodic axis index 0 has no backward edge.

    ``periodic`` is the run's per-axis flags; callers on a periodic lane
    MUST pass their own (the default is the non-periodic convention).  It
    only affects the ``ij=`` column form — ``region=`` already scans every
    stored index.

    ``ij`` and ``region`` are exclusive.  Consumers: preflight cavity /
    guide-width checks, cv15 ``assert_realized_stack``, MSL trace
    detection, oracles.

    EVERY plane, not just the two faces.  A body three cells thick has a
    tangential wall on all four of its node planes, because the interior
    is shorted too, so this returns four indices and not two.  ``max -
    min`` is therefore the body's OUTER span and over-reads a guide or a
    cavity bounded by thick walls: a 40-cell guide inside 3-cell walls
    gives ``[0, 1, 2, 3]`` and ``[43, 44, 45]``, and ``45 - 0`` is 45, not
    40.  A consumer that wants the clear opening brackets the aperture
    between the hi plane of one wall group and the lo plane of the next
    (``_port_transverse_spans`` does, and reads 40).
    """
    if ij is not None and region is not None:
        raise ValueError("pass either ij= or region=, not both")
    tangential = [c for c in range(3) if c != axis]
    hit = None
    if ij is not None:
        i, j = (int(v) for v in ij)
        in_plane = tangential
        for t in tangential:
            m = edge_masks[t] if isinstance(edge_masks[t], SparsePlaneMask) else np.asarray(edge_masks[t], dtype=bool)
            idx: list[int | slice | None] = [None, None, None]
            idx[in_plane[0]] = i
            idx[in_plane[1]] = j
            idx[axis] = slice(None)
            col = m[tuple(idx)]
            back = list(idx)
            if back[t] - 1 >= 0:
                back[t] = back[t] - 1
                col = col | m[tuple(back)]
            elif m.shape[t] == 1:
                pass
            elif periodic[t]:
                back[t] = m.shape[t] - 1
                col = col | m[tuple(back)]
            hit = col if hit is None else (hit | col)
    else:
        sel = tuple(region) if region is not None else (slice(None),) * 3
        other = tuple(c for c in range(3) if c != axis)
        for t in tangential:
            sparse = edge_masks[t]
            if isinstance(sparse, SparsePlaneMask):
                col = np.zeros(sparse.shape[axis], dtype=bool)
                if region is None:
                    col[sparse.occupied_planes(axis)] = True
                elif sparse.normal_axis is not None:
                    ranges = [range(*sl.indices(n)) for sl, n in zip(sel, sparse.shape)]
                    a = sparse.normal_axis
                    if sparse.plane in ranges[a]:
                        coords = sparse.nonzero()
                        keep = np.ones(coords[0].size, dtype=bool)
                        for b in range(3):
                            keep &= np.array([int(i) in ranges[b] for i in coords[b]], dtype=bool)
                        col[coords[axis][keep]] = True
                hit = col if hit is None else (hit | col)
                continue
            m = np.asarray(sparse, dtype=bool)
            sub = np.zeros_like(m)
            sub[sel] = m[sel]
            col = np.any(sub, axis=other)
            hit = col if hit is None else (hit | col)
    return [int(k) for k in np.flatnonzero(hit)]


_COMPONENT_INDEX = {"ex": 0, "ey": 1, "ez": 2, "x": 0, "y": 1, "z": 2, 0: 0, 1: 1, 2: 2}


def edge_is_pec(edge_masks: Sequence[jax.Array | np.ndarray], component: str | int, i: int, j: int, k: int) -> bool:
    """True iff the E edge ``component`` at index ``(i, j, k)`` is PEC.

    ``component`` is ``"ex"``/``"ey"``/``"ez"``, ``"x"``/``"y"``/``"z"`` or
    0/1/2.  Wire-port live-cell logic (end gap, ``port_in_pec``),
    probes and sources read this instead of scanning a cell mask.
    """
    c = _COMPONENT_INDEX[component.lower() if isinstance(component, str) else int(component)]
    return bool(np.asarray(edge_masks[c])[int(i), int(j), int(k)])


def edges_are_pec(edge_masks, component, cells) -> list:
    """:func:`edge_is_pec` for a LIST of cells, with ONE host transfer.

    ``edge_is_pec`` pulls the whole component mask to the host per call,
    which the eager S-parameter loops used to pay once per wire cell per
    step.  Same rule, read once.
    """
    c = _COMPONENT_INDEX[
        component.lower() if isinstance(component, str) else int(component)]
    m = np.asarray(edge_masks[c], dtype=bool)
    return [bool(m[int(i), int(j), int(k)]) for (i, j, k) in cells]


def clear_edges(edge_masks, cells, component=None):
    """Un-zero E entries at the given cell indices (§1.9 port clearing).

    ``cells`` is either a boolean grid-shaped mask or an iterable of
    ``(i, j, k)`` index triples.  ``component`` names the ONE E component
    to release (``"ex"``/``"ey"``/``"ez"``, ``"x"``/``"y"``/``"z"`` or
    0/1/2); ``None`` releases all three.

    A port must pass its own component.  Under the ownership contract
    "live" is defined on the port's own component edge, so releasing the
    two TANGENTIAL edges at a port foot releases whatever conductor owns
    that node — a ground plane under an MSL feed, the top face of a body
    under a probe feed.  That is a hole the port never asked for, so the
    three-component form is only for callers that really mean "no
    conductor at this index".
    """
    if component is not None:
        c = _COMPONENT_INDEX[
            component.lower() if isinstance(component, str) else int(component)]
        comps = (c,)
    else:
        comps = (0, 1, 2)
    out = list(edge_masks)
    if (hasattr(cells, "shape")
            and tuple(getattr(cells, "shape", ())) == tuple(edge_masks[0].shape)):
        keep = ~jnp.asarray(cells, dtype=bool)
        for c in comps:
            out[c] = out[c] & keep
        return tuple(out)
    for (i, j, k) in cells:
        for c in comps:
            out[c] = out[c].at[int(i), int(j), int(k)].set(False)
    return tuple(out)


PEC_INV_THRESHOLD = 1e-9


def kottke_fenced_edge_masks(edge_masks, aniso_inv_eps, sheets=(), wires=(),
                             periodic=(False, False, False),
                             inv_threshold=PEC_INV_THRESHOLD):
    """§1.8 fence: under ``subpixel_smoothing="kottke_pec"`` the VOLUME's
    frozen set is the inverse-permittivity tensor's, not the ownership rule's.

    Stage 2 gives a partially filled edge a FRACTIONAL inverse permittivity —
    that fraction is the model.  Hard-zeroing such an edge because the §1.2
    ownership rule calls its cell occupied throws the subpixel result away and
    leaves a staircase.  §1.8 fences that path out of the contract, so on the
    Kottke lane an edge is applied only when

    * the tensor itself froze it (``inv < inv_threshold``) — the
      defense-in-depth re-zero that keeps float noise from accumulating in a
      fully-PEC cell — or
    * a SHEET or a WIRE owns it.  Those own no cell, so they contribute
      nothing to ``compute_inv_eps_tensor_diag`` and are invisible to the
      tensor; without this term a declared sheet would vanish on the Kottke
      lane.

    Volume edges the tensor left positive are released back to Kottke.  Port
    clearing survives: ``edge_masks`` arrives already cleared and the fence
    only removes entries.

    All-jnp and free of host-side decisions, so it also holds inside a trace.
    """
    sheets = tuple(sheets or ())
    wires = tuple(wires or ())
    shape = tuple(edge_masks[0].shape)
    if sheets or wires:
        owned = realized_pec_edge_masks(
            None, sheets=sheets, wires=wires, periodic=periodic)
    else:
        zero = jnp.zeros(shape, dtype=bool)
        owned = (zero, zero, zero)
    out = []
    for c in range(3):
        frozen = jnp.asarray(aniso_inv_eps[c]) < inv_threshold
        out.append(jnp.asarray(edge_masks[c], dtype=bool) & (frozen | owned[c]))
    return tuple(out)


def apply_pec_edges(state, edge_masks) -> object:
    """Zero E on the realized ``(Mx, My, Mz)`` edge masks."""
    mask_ex, mask_ey, mask_ez = edge_masks
    return state._replace(
        ex=state.ex * (1.0 - mask_ex.astype(state.ex.dtype)),
        ey=state.ey * (1.0 - mask_ey.astype(state.ey.dtype)),
        ez=state.ez * (1.0 - mask_ez.astype(state.ez.dtype)),
    )


def apply_pec_mask(state, pec_mask, periodic=(False, False, False),
                   sheets=()) -> object:
    """Zero E at the PEC edges realized from a cell mask (and sheets).

    Convenience wrapper: :func:`realized_pec_edge_masks` then
    :func:`apply_pec_edges`.  Step functions precompute the edge masks once
    at setup and call :func:`apply_pec_edges` directly; this wrapper is for
    tests and one-shot callers.  ``periodic`` is the run's flags.
    """
    return apply_pec_edges(
        state, realized_pec_edge_masks(pec_mask, sheets=sheets, periodic=periodic))


def undriven_h_masks(frozen, periodic, stencil_order):
    """H components whose every forward-curl E driver is frozen.

    Non-periodic forward neighbours outside the grid are the zero field
    supplied by ``_diff_fwd_o``, hence frozen. A Bloch phase preserves zero.
    """
    if stencil_order != 2:
        raise NotImplementedError(
            f"undriven_h_masks does not support stencil_order={stencil_order}; "
            "only stencil_order=2 curl drivers are modelled")

    def forward(mask, axis):
        neighbour = jnp.roll(mask, -1, axis=axis)
        if not periodic[axis]:
            edge = [slice(None)] * mask.ndim
            edge[axis] = -1
            neighbour = neighbour.at[tuple(edge)].set(True)
        return neighbour

    fx, fy, fz = frozen
    return (fz & forward(fz, 1) & fy & forward(fy, 2),
            fx & forward(fx, 2) & fz & forward(fz, 0),
            fx & forward(fx, 1) & fy & forward(fy, 0))


def apply_pec_h_mask(state, pec_mask=None, *,
                     mask_hx=None, mask_hy=None, mask_hz=None) -> object:
    """Zero H-field components inside PEC cells.

    Stage 2 unified-path companion to ``apply_pec_mask``. The Stage 2
    inverse-permittivity tensor freezes E inside PEC (inv=0 → Ca=1,
    Cb=0) but does NOT damp H, which propagates freely via 1/μ. Over
    many periods (≥30·τ at typical RF parameters), this seeds late-
    time growth and float32 NaN. Stage 1's ``sigma=1e10`` fold
    provided implicit damping for both E and H via the
    sigma-coupled curl interaction; Stage 2 needs explicit H zeroing.

    Two modes:

    1. **Single cell-center mask** (``pec_mask``): zero all three H
       components at any cell where ``pec_mask`` is True. Use this
       when the "fully PEC" set has been pre-computed (all three
       Yee-staggered E components frozen at this cell index).

    2. **Per-component mask** (``mask_hx`` / ``mask_hy`` / ``mask_hz``,
       Stage 2 step B-v2): zero each H component independently
       according to its *driver* E components in the Yee curl. ``Hx``
       at (i, j+½, k+½) is updated by ``∂Ez/∂y - ∂Ey/∂z``; if both
       Ey (at index inv_yy) and Ez (at index inv_zz) are frozen at
       this cell, Hx has no driver → safe to zero. This catches
       boundary cells where one E component (perpendicular to the
       wall) has fractional inv but the two tangential components
       are zero — the mode that the all-zero ``pec_mask`` misses.

    Pass either ``pec_mask`` or all three of ``mask_h*``; a mix is
    accepted and the masks are OR'd.

    Parameters
    ----------
    state : FDTDState
    pec_mask : (nx, ny, nz) boolean array, optional
        True where the cell-center is inside a fully-PEC region.
    mask_hx, mask_hy, mask_hz : (nx, ny, nz) boolean arrays, optional
        Per-component zero masks (Yee-stagger aware). Stage 2 step
        B-v2 derives these from ``(inv_xx==0, inv_yy==0, inv_zz==0)``
        pairwise combinations.
    """
    dtype = state.hx.dtype
    zero_hx = mask_hx
    zero_hy = mask_hy
    zero_hz = mask_hz
    if pec_mask is not None:
        zero_hx = pec_mask if zero_hx is None else (zero_hx | pec_mask)
        zero_hy = pec_mask if zero_hy is None else (zero_hy | pec_mask)
        zero_hz = pec_mask if zero_hz is None else (zero_hz | pec_mask)
    keep_hx = (1.0 - zero_hx.astype(dtype)) if zero_hx is not None else 1.0
    keep_hy = (1.0 - zero_hy.astype(dtype)) if zero_hy is not None else 1.0
    keep_hz = (1.0 - zero_hz.astype(dtype)) if zero_hz is not None else 1.0
    return state._replace(
        hx=state.hx * keep_hx,
        hy=state.hy * keep_hy,
        hz=state.hz * keep_hz,
    )


def apply_edge_keep(state, keep):
    """Multiply E by the model's published conductor edge weight.

    The weight is cast to the field's type first (a no-op at float32), so a
    half-precision field stays half precision.
    """
    return state._replace(
        ex=state.ex * keep[0].astype(state.ex.dtype),
        ey=state.ey * keep[1].astype(state.ey.dtype),
        ez=state.ez * keep[2].astype(state.ez.dtype),
    )


def apply_pec_occupancy(state, pec_occupancy, periodic=(False, False, False),
                        sheet_edge_masks=None) -> object:
    """Differentiable PEC: relaxed occupancy on the §1.2 incident rule (§1.6).

    ``pec_occupancy`` is a float CELL field in ``[0, 1]``.  Each E component
    is scaled by the product ``Π(1 - o_c)`` over its four incident cells,
    formed directly (``1 - M`` loses it to rounding near full occupancy),
    under the same shifts as the hard
    rule — so at binary occupancy this is bit-identical to
    :func:`apply_pec_mask` (pinned on a battery that includes bodies on
    faces 0 and n-1 of a non-periodic axis and the periodic seam).  Sheets
    enter as STATIC edge masks (``sheet_edge_masks = (Sx, Sy, Sz)`` from
    :func:`realized_pec_edge_masks`) OR'd in; a sheet's plane is not a
    traced quantity.
    """
    from rfx.model.occupancy import _edge_factors

    keep_x, keep_y, keep_z = _edge_factors(
        pec_occupancy, sheet_edge_masks, dtype=state.ex.dtype, periodic=periodic)
    return state._replace(ex=state.ex * keep_x, ey=state.ey * keep_y, ez=state.ez * keep_z)


def pec_occupancy_box_keep(box, design_occupancy, *, shape, dtype,
                           pec_occupancy=None,
                           periodic=(False, False, False)):
    """``(write slice, keep factors)`` for a traced occupancy in one box.

    Built ONCE, outside the time loop: the occupancy is a design variable,
    not a field, so ``1 - M`` does not change from step to step. The step
    itself is then three multiplies and three scatters over the write
    window, and what reverse-mode AD keeps per step is window-shaped —
    :func:`apply_pec_occupancy` with a traced whole-grid occupancy keeps
    three GRID-shaped arrays per step instead, because the E it multiplies
    is what the cotangent of the occupancy needs.

    Which cells the box can move, exactly: ``M`` for component ``c`` at cell
    ``p`` is the noisy-OR of ``occ`` at ``p`` and at its BACKWARD neighbours
    along the two transverse axes (:func:`_shift` with ``direction=+1``
    returns ``arr[i-1]``). So an occupancy cell ``q`` reaches ``M`` at ``q``
    and at ``q + e_t`` — one cell on the PLUS side. The write window is the
    box grown by one cell there; the computation window is grown by one cell
    on the minus side as well, because those backward neighbours are read.
    Values on the minus-side context layer are wrong (its own backward
    neighbour is outside the window and reads as the zero pad), which is why
    it is computed and not written.

    ``pec_occupancy`` is the run's own STATIC occupancy — the box cells of it
    are REPLACED by ``design_occupancy``, everything else is carried. ``None``
    means no static occupancy (an all-zero background).

    No ``sheet_edge_masks`` argument, unlike :func:`apply_pec_occupancy`: a
    declared PEC sheet or wire is hard-zeroed by :func:`apply_pec_edges`
    EARLIER in the step, so the field this window rescales is already 0 at
    those edges and the sheet term of the grid-wide max changes nothing here
    (``0 * keep == 0``).

    Periodic axes raise: the wrap makes the window's neighbours non-local, and
    no lane exercises a periodic occupancy design today.
    """
    if any(periodic):
        raise DesignBoxRefusal(
            "a design occupancy box does not support periodic axes: "
            f"periodic={tuple(bool(p) for p in periodic)}. The incident rule "
            "wraps across the seam there, so the box's one-cell window is no "
            "longer the whole set of cells its occupancy can move. Use "
            "pec_occupancy_override (the whole-grid traced occupancy).")

    i0, i1, j0, j1, k0, k1 = (int(v) for v in box)
    lo = (i0, j0, k0)
    hi = (i1, j1, k1)
    c_lo = tuple(max(v - 1, 0) for v in lo)
    c_hi = tuple(min(v + 1, n) for v, n in zip(hi, shape))
    win = tuple(slice(a, b) for a, b in zip(c_lo, c_hi))
    write = tuple(slice(a, b) for a, b in zip(lo, c_hi))
    inner = tuple(slice(a - c, b - c)
                  for a, b, c in zip(lo, c_hi, c_lo))

    from rfx.model.occupancy import _edge_factors, clip_occupancy

    if pec_occupancy is None:
        occ = jnp.zeros(tuple(b - a for a, b in zip(c_lo, c_hi)), dtype)
    else:
        occ = clip_occupancy(jnp.asarray(pec_occupancy)[win].astype(dtype))
    box_local = tuple(slice(a - c, b - c) for a, b, c in zip(lo, hi, c_lo))
    occ = occ.at[box_local].set(
        clip_occupancy(jnp.asarray(design_occupancy).astype(dtype)))

    return write, tuple(k[inner] for k in _edge_factors(occ, None, dtype=dtype, periodic=(False,) * 3))


def apply_pec_occupancy_box(state, prev, write, keep):
    """Redo the occupancy scaling on one window with a traced ``1 - M``.

    ``prev`` is the state BEFORE the grid-wide :func:`apply_pec_occupancy` of
    this timestep (or the state itself when the run has no static occupancy).
    The scaling is a pure multiply, so redoing it at the window from the
    pre-scaling field is exactly what the grid-wide call would have written
    there with the design occupancy in place — no division, nothing undone.
    Outside the window the static factor is already the right one, because
    no design cell reaches that far (:func:`pec_occupancy_box_keep`).
    """
    sl = write
    kx, ky, kz = keep
    return state._replace(
        ex=state.ex.at[sl].set(prev.ex[sl] * kx),
        ey=state.ey.at[sl].set(prev.ey[sl] * ky),
        ez=state.ez.at[sl].set(prev.ez[sl] * kz),
    )
