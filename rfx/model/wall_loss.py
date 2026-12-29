"""Lossy subsets of realized opaque PEC faces; no geometry is released."""
from dataclasses import dataclass, replace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from rfx.boundaries.pec import realized_pec_edge_masks, wall_edge_masks, _shift
from rfx.core.yee import MU_0
from rfx.errors import RfxRefusal
from rfx.geometry.composite import drawn_entry
from rfx.geometry.csg import OrientedBox
from rfx.model.graded_grid import e_node_dual_spacings
from rfx.model.stair_area import DRAWN_NORMALS, drawn_normals, stair_area


@dataclass(frozen=True)
class WallLoss:
    sigma_bulk: object
    f0: object
    shape: object = None
    faces: tuple = ()


@dataclass(frozen=True)
class WallOperator:
    mask_ex: object
    mask_ey: object
    mask_ez: object
    sigma_sheet: object
    wall_faces: frozenset
    footprint: object = None
    inner_h: tuple | None = None

    def screen_layout(self, edge_sets):
        """Drop the wall voltage on every edge that a layout array makes metal."""
        masks = [self.mask_ex, self.mask_ey, self.mask_ez]
        for _, _, _, axis, indices, values in edge_sets:
            masks[axis] = masks[axis].at[indices].min(values == 0)
        return replace(self, mask_ex=masks[0], mask_ey=masks[1], mask_ez=masks[2])


HELD_PERMEABILITY = 1e15


def hold_inner_field(materials, operator):
    """Keep the magnetic field at zero between two metal cells of a lossy solid.

    The solid's surface E is not zero, so an ordinary H update would let a field into its first cell.
    That field is an inductance mu0 * (cell width) in parallel with the surface resistance: the loss would
    fall as the metal's cells shrink, and vanish when they are thin against Rs / (omega * mu0).
    """
    held = getattr(operator, "inner_h", None)
    if held is None:
        return materials
    components = materials.components
    return materials._replace(components=replace(components, mu_update=tuple(
        jnp.where(h, jnp.asarray(HELD_PERMEABILITY, jnp.result_type(m)), m)
        for h, m in zip(held, components.mu_update))))


def _outer_row_share(face, axis, widths, periodic, unpadded):
    """Share of an E row's width that the face covers: 1 inside the face, half a cell's worth on its outer row.

    A face given as numbers instead of a mask counts each facet by its number.
    """
    def at(array, index):
        where = [slice(None)] * 3
        where[axis] = index
        return tuple(where)
    ahead, behind = face.copy(), _shift(face, axis, periodic, +1, xp=np)
    w_ahead = jnp.asarray(widths)
    w_behind = jnp.roll(w_ahead, 1)
    if not periodic[axis]:
        w_behind = w_behind.at[0].set(w_ahead[0])
        if unpadded[0]:
            behind[at(behind, 0)] = face[at(face, 0)]
        if unpadded[1]:
            ahead[at(ahead, -1)] = behind[at(behind, -1)]
    extent = [1, 1, 1]
    extent[axis] = face.shape[axis]
    w_ahead, w_behind = w_ahead.reshape(extent), w_behind.reshape(extent)
    return jnp.where((ahead == 1) & (behind == 1), 1.0, (w_ahead * ahead + w_behind * behind) / (w_ahead + w_behind))


def _open_at_ports(held, port_edges, periodic):
    """The four magnetic faces around an edge that a lumped port opens stay free, as inside a perfect metal."""
    for _, component, index in port_edges:
        c = "xyz".index(component[1])
        for a in range(3):
            if a == c or not component.startswith("e"):
                continue
            behind = list(index)
            behind[3 - a - c] -= 1
            held[a][tuple(index)] = False
            if behind[3 - a - c] >= 0 or periodic[3 - a - c]:
                held[a][tuple(behind)] = False
    return held


def refuse_wall_loss(sim, lane, reason="the wall operator is not joined to this lane"):
    """One named refusal, always including the lane and supported route."""
    if getattr(sim, "_wall_losses", ()):
        raise RfxRefusal(f"add_wall_loss: {lane}: {reason}; use uniform or graded run()/forward() with staircase PEC walls")


def admit_wall_loss(sim, lane, *, smoothing=False, conformal=False):
    if not getattr(sim, "_wall_losses", ()):
        return
    from rfx.core.jax_utils import is_tracer
    if smoothing or conformal or sim._boundary_spec.conformal_faces():
        refuse_wall_loss(sim, lane, "Kottke / conformal_pec realized solids are unsupported")
    if any(is_tracer(getattr(sim, key, None)) for key in ("_dx", "_dx_profile", "_dy_profile", "_dz_profile")):
        refuse_wall_loss(sim, lane, "traced mesh has no concrete face set")


def band_centre_diagnostics(sim, freqs, s_params):
    """Rs is frozen at f0: state, per entry, the model's Rs over the true Rs at the read band's ends."""
    entries = getattr(sim, "_wall_losses", ())
    if not entries or s_params is None or freqs is None:
        return ()
    from rfx.core.jax_utils import is_tracer
    from rfx.diagnostic_records import Diagnostic
    if is_tracer(freqs):
        return ()
    f = np.asarray(freqs, dtype=np.float64)
    f = f[f > 0]
    if not f.size:
        return ()
    lo, hi = float(f.min()), float(f.max())
    out = []
    for i, entry in enumerate(entries):
        subject = f"add_wall_loss[{i}]"
        if is_tracer(entry.f0):
            out.append(Diagnostic(
                code="wall_loss_band_centre_rs", severity="info", subject=subject,
                message=(f"{subject}: Rs is frozen at a traced f0; the model's Rs is sqrt(f0/f) times the "
                         "conductor's at each bin; the surface reactance is not modelled"),
                values={"f_lo_hz": lo, "f_hi_hz": hi}))
            continue
        f0 = float(entry.f0)
        at_lo, at_hi = float(np.sqrt(f0 / lo)), float(np.sqrt(f0 / hi))
        out.append(Diagnostic(
            code="wall_loss_band_centre_rs", severity="info", subject=subject,
            message=(f"{subject}: Rs is frozen at f0 = {f0:.6g} Hz; over the read band "
                     f"{lo:.6g}-{hi:.6g} Hz the model's Rs is sqrt(f0/f) times the conductor's, "
                     f"{at_lo:.4g} at the low end and {at_hi:.4g} at the high end; conductor loss "
                     "scales with Rs; the surface reactance is not modelled"),
            values={"f0_hz": f0, "f_lo_hz": lo, "f_hi_hz": hi,
                    "rs_ratio_at_f_lo": at_lo, "rs_ratio_at_f_hi": at_hi}))
    return tuple(out)


def _empty(shape):
    return tuple(np.zeros(shape, dtype=bool) for _ in range(3))


class _Solids:
    """The metal solids on the cells: ``seen`` holds the cells each one keeps, ``metal`` all of them, ``drawn`` their
    shapes, ``near_unstated`` the cells that shapes without stated normals take or adjoin. A later solid takes the
    cells it shares with an earlier one, as one material does from another."""

    def __init__(self, sim, root):
        self.shape, self.periodic, self.mirrors = root.grid.shape, root.periodic, sim._boundary_spec.pmc_faces()
        cells = {key: np.asarray(cells, dtype=bool) for key, cells, _, _, _ in root.assembly_entries
                 if cells is not None}
        self.drawn = [e.shape for e in sim._geometry if id(e) in cells]
        metal, self.seen = np.zeros(self.shape, dtype=bool), {}
        for key in reversed(cells):
            self.seen[key], metal = self.with_images(cells[key] & ~metal), metal | cells[key]
        self.metal = self.with_images(metal)
        unstated = np.any([np.zeros(self.shape, dtype=bool), *(
            cells[id(e)] for e in sim._geometry if id(e) in cells and type(e.shape) not in DRAWN_NORMALS)], axis=0)
        near = np.any([unstated, *(_shift(unstated, d, self.periodic, step, xp=np)
                                   for d in range(3) for step in (+1, -1))], axis=0)
        self.near_unstated = self.with_images(near)

    def with_images(self, cells):
        """Behind a high magnetic wall the ghost cells hold the image of the last cells."""
        cells = np.array(cells)
        for d, axis in enumerate("xyz"):
            if f"{axis}_hi" in self.mirrors and self.shape[d] > 1:
                ghost: list = [slice(None)] * 3
                last: list = [slice(None)] * 3
                ghost[d], last[d] = -1, -2
                cells[tuple(ghost)] = cells[tuple(last)]
        return cells

    def behind(self, cells, d):
        """The cell behind each node; behind a low magnetic wall it is the image of the first cell."""
        shifted = _shift(cells, d, self.periodic, +1, xp=np)
        if f"{'xyz'[d]}_lo" in self.mirrors:
            rim: list = [slice(None)] * 3
            rim[d] = 0
            shifted[tuple(rim)] = cells[tuple(rim)]
        return shifted

    def facets(self, own, a):
        """The faces normal to axis ``a`` between the cells ``own`` and what is not metal."""
        return (self.metal ^ self.behind(self.metal, a)) & (own | self.behind(own, a))

    def mixed(self, own):
        """Whether a shape without stated normals takes or adjoins one of the cells ``own`` at their open surface. The
        drawn surface of the metal is not known then, and all of ``own`` keeps the area of the mesh's stairs. An end on
        a PEC or magnetic wall of the domain is not open and has no loss."""
        both = own & self.near_unstated
        for a in range(3):
            touched = np.array(self.facets(own, a) & (both | self.behind(both, a)))
            if not self.periodic[a]:
                np.moveaxis(touched, a, 0)[[0, -1]] = False
            if touched.any():
                return True
        return False

    def perfect(self, lossy, sheets, wires):
        """The edges that perfect metal holds.

        An edge that a perfect solid, a sheet or a wire also carries stays perfect: it shorts the lossy one beside
        it. The sheets and wires are read together, a pinned sheet among them, so the edge that joins two of them
        counts.
        """
        held = [np.array(m) for m in realized_pec_edge_masks(
            np.zeros(self.shape, dtype=bool), sheets=sheets, wires=wires, periodic=self.periodic)]
        for key, cells in self.seen.items():
            if key not in lossy:
                held = [p | np.asarray(q)
                        for p, q in zip(held, realized_pec_edge_masks(cells, periodic=self.periodic))]
        return held


def slanted_stairs(sim, root, shapes):
    """For each shape the stairs of its slanted faces: the drawn normal's sizes, and the smallest and the largest cell
    at each on the three axes, then whether they keep the area of the mesh all the same, for a shape that states no
    normals takes or touches cells there. None in place of the first three for a shape without slanted faces or own
    cells."""
    solids, found = _Solids(sim, root), []
    for shape in shapes:
        own = [solids.seen[id(e)] for e in sim._geometry if drawn_entry(e).shape is shape and id(e) in solids.seen]
        rows, cells = [], np.any(own, axis=0) if own else None
        for a in range(3) if own else ():
            facets = solids.facets(cells, a)
            read = drawn_normals(solids.drawn, a, root.grid, facets, solids.metal)
            if read is None:
                break
            index = np.nonzero(facets)
            sizes = [np.asarray(root.grid.cells(axis), dtype=np.float64) for axis in "xyz"]
            here = np.stack([size[i] for size, i in zip(sizes, index)], axis=1)
            behind = here.copy()
            behind[:, a] = sizes[a][np.where(solids.periodic[a], index[a] - 1, np.maximum(index[a] - 1, 0))]
            slanted = read.max(axis=1) < 1. - OrientedBox.orthogonality_tolerance
            rows.append([x[slanted] for x in (read, np.minimum(here, behind), np.maximum(here, behind))])
        normals, small, large = (np.concatenate(x) for x in zip(*rows)) if rows else (np.empty((0, 3)),) * 3
        found.append(((normals, small, large) if len(normals) else None, bool(len(normals)) and solids.mixed(cells)))
    return found


def build_wall_operator(sim, root, film, *, lane):
    """Read production ownership, sum each face's G/full curl spacing."""
    entries = getattr(sim, "_wall_losses", ())
    if not entries:
        return film
    admit_wall_loss(sim, lane)
    grid, periodic = root.grid, root.periodic
    shape = grid.shape
    faces = frozenset(f for entry in entries for f in entry.faces)
    all_faces = frozenset(sim._boundary_spec.pec_faces())
    held = wall_edge_masks(shape, all_faces - faces)
    body = root.edges
    sigma = [jnp.zeros(shape) for _ in range(3)]
    masks = list(_empty(shape))
    widths = [e_node_dual_spacings(grid.cells(axis)) for axis in "xyz"]
    lossy = [{id(e) for e in sim._geometry if drawn_entry(e).shape is entry.shape} if entry.shape is not None else set()
             for entry in entries]
    if any(not entry.faces for entry in entries):
        solids = _Solids(sim, root)
        metal, behind, perfect = solids.metal, solids.behind, solids.perfect(
            set().union(*lossy), root.sheets, root.wires)
    for entry, keys in zip(entries, lossy):
        conductance = 1 / jnp.sqrt(jnp.pi * entry.f0 * MU_0 / entry.sigma_bulk)
        candidates, kept = [], 0
        if entry.faces:
            for face in entry.faces:
                candidates.append(("xyz".index(face[0]), wall_edge_masks(shape, (face,)), body, [1.0] * 3))
        else:
            if any(key not in solids.seen for key in keys):
                refuse_wall_loss(sim, lane, "shape must realize as a PEC solid, not a sheet or wire")
            own = np.any([solids.seen[key] for key in keys], axis=0)
            stated = not solids.mixed(own) and all(
                type(e.shape) in DRAWN_NORMALS for e in sim._geometry if id(e) in keys)
            for a, axis in enumerate("xyz"):
                for side in ("lo", "hi"):
                    pad = getattr(grid, f"pad_{axis}_{side}")
                    sl: list[Any] = [slice(None)] * 3
                    sl[a] = slice(0, pad) if side == "lo" else slice(shape[a] - pad, None)
                    if pad and own[tuple(sl)].any():
                        refuse_wall_loss(sim, lane, "lossy PEC solid enters a CPML pad")
            own_edges = realized_pec_edge_masks(own, periodic=periodic)
            for a in range(3):
                face_edges = list(_empty(shape))
                share = [1.0] * 3
                facet = solids.facets(own, a)
                area = stair_area(solids.drawn, a, grid, facet, metal) if stated else None
                for c in range(3):
                    if c == a:
                        continue
                    b = 3 - a - c
                    share[c] = _outer_row_share(
                        facet if area is None else facet * area, b, grid.cells(b), periodic,
                        [getattr(grid, f"pad_{'xyz'[b]}_{side}") == 0 for side in ("lo", "hi")])
                    plus = metal | behind(metal, b)
                    face_edges[c] = (np.asarray(own_edges[c]) & np.asarray(body[c]) & (plus ^ behind(plus, a))
                                     & (facet | behind(facet, b)))
                    for d in range(3):
                        if not periodic[d]:
                            sl = [slice(None)] * 3
                            sl[d] = -1
                            if d == c:
                                face_edges[c][tuple(sl)] = False
                    for face in all_faces:
                        face_edges[c] &= ~wall_edge_masks(shape, (face,))[c]
                candidates.append((a, face_edges, perfect, share))
        for a, edge_set, blocked, share in candidates:
            extent = [1, 1, 1]
            extent[a] = shape[a]
            density = conductance / widths[a].reshape(extent)
            for c in range(3):
                selected = np.asarray(edge_set[c]) & ~np.asarray(blocked[c]) & ~held[c]
                if not periodic[c]:
                    ghost: list[Any] = [slice(None)] * 3
                    ghost[c] = -1
                    selected[tuple(ghost)] = False
                for _, component, index in root.released_port_edges:
                    if component == "e" + "xyz"[c]:
                        selected[index] = False
                if entry.faces:
                    for d, axis in enumerate("xyz"):
                        for side in ("lo", "hi"):
                            pad = getattr(grid, f"pad_{axis}_{side}")
                            sl = [slice(None)] * 3
                            sl[d] = slice(0, pad) if side == "lo" else slice(shape[d] - pad, None)
                            if pad and selected[tuple(sl)].any():
                                refuse_wall_loss(sim, lane, "lossy PEC domain face enters a CPML pad")
                kept += int(selected.sum())
                masks[c] |= selected
                sigma[c] = sigma[c] + jnp.where(selected, density * share[c], 0)
        if not kept:
            named = " and ".join(entry.faces) or f"the {type(entry.shape).__name__} given as shape"
            raise RfxRefusal(
                f"add_wall_loss: {named} keeps no lossy surface: other metal drawn later, a sheet, a wire or a domain "
                "wall lies on all of it, and the loss would vanish without a word. Draw the lossy solid after the "
                "metal it lies in, or cut that metal away where the lossy solid is")
    for poles in root.assembly[1:3]:
        if poles is not None:
            for pole_mask in poles[1]:
                occupied = realized_pec_edge_masks(np.asarray(pole_mask) != 0, periodic=periodic)
                if any(np.any(m & np.asarray(p)) for m, p in zip(masks, occupied)):
                    refuse_wall_loss(sim, lane, "dispersive Debye/Lorentz/Drude overlap at a lossy face")
    inner = None
    if any(not entry.faces for entry in entries):
        filled = solids.with_images(metal & np.asarray(root.pec_cells, dtype=bool))
        inner = tuple(jnp.asarray(held) for held in _open_at_ports(
            [filled & behind(filled, axis) for axis in range(3)], root.released_port_edges, periodic))
    if film is not None:
        for c, m in enumerate((film.mask_ex, film.mask_ey, film.mask_ez)):
            masks[c] |= np.asarray(m)
            if film.sigma_sheet[c] is not None:
                sigma[c] = sigma[c] + film.sigma_sheet[c]
    with jax.ensure_compile_time_eval():
        mask_ex, mask_ey, mask_ez = (jnp.asarray(m) for m in masks)
    return WallOperator(mask_ex=mask_ex, mask_ey=mask_ey, mask_ez=mask_ez, sigma_sheet=jnp.stack(sigma),
                        wall_faces=faces, footprint=None if film is None else film.footprint,
                        inner_h=inner)


def refuse_wall_and_f0_sheets(sim, lane):
    """Compact admission for calculators that cannot carry either operator."""
    from rfx.materials.thin_conductor import refuse_f0_sheets
    refuse_wall_loss(sim, lane)
    refuse_f0_sheets(sim._thin_conductors, lane)
