"""Lossy subsets of realized opaque PEC faces; no geometry is released."""
from dataclasses import dataclass, replace
from typing import Any

import jax.numpy as jnp
import numpy as np

from rfx.boundaries.pec import realized_pec_edge_masks, wall_edge_masks, _shift
from rfx.core.yee import MU_0
from rfx.errors import RfxRefusal
from rfx.geometry.composite import drawn_entry
from rfx.model.graded_grid import e_node_dual_spacings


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
    """Share of an E row's width that the face covers: 1 inside the face, half a cell's worth on its outer row."""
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
    return jnp.where(ahead & behind, 1.0, (w_ahead * ahead + w_behind * behind) / (w_ahead + w_behind))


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
    if sim._boundary == "upml":
        refuse_wall_loss(sim, lane, "UPML replaces the E update")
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
    records = {key: (cells, sheet, wire) for key, cells, sheet, wire, _ in root.assembly_entries}
    mirrors = sim._boundary_spec.pmc_faces()

    def with_images(cells):
        """Behind a high magnetic wall the ghost cells hold the image of the last cells."""
        cells = np.array(cells)
        for d, axis in enumerate("xyz"):
            if f"{axis}_hi" in mirrors and shape[d] > 1:
                ghost: list = [slice(None)] * 3
                last: list = [slice(None)] * 3
                ghost[d], last[d] = -1, -2
                cells[tuple(ghost)] = cells[tuple(last)]
        return cells

    def behind(cells, d):
        """The cell behind each node; behind a low magnetic wall it is the image of the first cell."""
        shifted = _shift(cells, d, periodic, +1, xp=np)
        if f"{'xyz'[d]}_lo" in mirrors:
            rim: list = [slice(None)] * 3
            rim[d] = 0
            shifted[tuple(rim)] = cells[tuple(rim)]
        return shifted

    for entry in entries:
        conductance = 1 / jnp.sqrt(jnp.pi * entry.f0 * MU_0 / entry.sigma_bulk)
        candidates = []
        if entry.faces:
            for face in entry.faces:
                candidates.append(("xyz".index(face[0]), wall_edge_masks(shape, (face,)), body, [1.0] * 3))
        else:
            keys = [id(e) for e in sim._geometry if drawn_entry(e).shape is entry.shape]
            own = np.zeros(shape, dtype=bool)
            for key in keys:
                cells, sheet, wire = records[key]
                if cells is None:
                    refuse_wall_loss(sim, lane, "shape must realize as a PEC solid, not a sheet or wire")
                own |= np.asarray(cells)
            for a, axis in enumerate("xyz"):
                for side in ("lo", "hi"):
                    pad = getattr(grid, f"pad_{axis}_{side}")
                    sl: list[Any] = [slice(None)] * 3
                    sl[a] = slice(0, pad) if side == "lo" else slice(shape[a] - pad, None)
                    if pad and own[tuple(sl)].any():
                        refuse_wall_loss(sim, lane, "lossy PEC solid enters a CPML pad")
            own = with_images(own)
            own_edges = realized_pec_edge_masks(own, periodic=periodic)
            other = list(_empty(shape))
            for key, (cells, sheet, wire) in records.items():
                if key in keys or (cells is None and sheet is None and wire is None):
                    continue
                edges = realized_pec_edge_masks(cells, sheets=() if sheet is None else (sheet,),
                                               wires=() if wire is None else (wire,), periodic=periodic)
                if edges is not None:
                    other = [p | np.asarray(q) for p, q in zip(other, edges)]
            for a in range(3):
                face_edges = list(_empty(shape))
                share = [1.0] * 3
                facet = own ^ behind(own, a)
                for c in range(3):
                    if c == a:
                        continue
                    b = 3 - a - c
                    share[c] = _outer_row_share(
                        facet, b, grid.cells(b), periodic,
                        [getattr(grid, f"pad_{'xyz'[b]}_{side}") == 0 for side in ("lo", "hi")])
                    plus = own | behind(own, b)
                    minus = behind(plus, a)
                    face_edges[c] = np.asarray(own_edges[c]) & np.asarray(body[c]) & (plus ^ minus)
                    for d in range(3):
                        if not periodic[d]:
                            sl = [slice(None)] * 3
                            sl[d] = -1
                            if d == c:
                                face_edges[c][tuple(sl)] = False
                    for face in all_faces:
                        face_edges[c] &= ~wall_edge_masks(shape, (face,))[c]
                candidates.append((a, face_edges, other, share))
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
                masks[c] |= selected
                sigma[c] = sigma[c] + jnp.where(selected, density * share[c], 0)
    for poles in root.assembly[1:3]:
        if poles is not None:
            for pole_mask in poles[1]:
                occupied = realized_pec_edge_masks(np.asarray(pole_mask) != 0, periodic=periodic)
                if any(np.any(m & np.asarray(p)) for m, p in zip(masks, occupied)):
                    refuse_wall_loss(sim, lane, "dispersive Debye/Lorentz/Drude overlap at a lossy face")
    inner = None
    if any(not entry.faces for entry in entries):
        solids = np.zeros(shape, dtype=bool)
        for cells, _, _ in records.values():
            if cells is not None:
                solids |= np.asarray(cells)
        solids = with_images(solids & np.asarray(root.pec_cells, dtype=bool))
        inner = tuple(jnp.asarray(held) for held in _open_at_ports(
            [solids & behind(solids, axis) for axis in range(3)], root.released_port_edges, periodic))
    if film is not None:
        for c, m in enumerate((film.mask_ex, film.mask_ey, film.mask_ez)):
            masks[c] |= np.asarray(m)
            if film.sigma_sheet[c] is not None:
                sigma[c] = sigma[c] + film.sigma_sheet[c]
    return WallOperator(mask_ex=jnp.asarray(masks[0]), mask_ey=jnp.asarray(masks[1]),
                        mask_ez=jnp.asarray(masks[2]), sigma_sheet=jnp.stack(sigma),
                        wall_faces=faces, footprint=None if film is None else film.footprint,
                        inner_h=inner)


def refuse_wall_and_f0_sheets(sim, lane):
    """Compact admission for calculators that cannot carry either operator."""
    from rfx.materials.thin_conductor import refuse_f0_sheets
    refuse_wall_loss(sim, lane)
    refuse_f0_sheets(sim._thin_conductors, lane)
