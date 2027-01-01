"""Surface current density on a perfectly conducting sheet or domain face.

Where E is held at zero, Ampere's law on the Yee lattice leaves the discrete
curl of H as the whole conductor current. The reader records the tangential H
planes half a cell below and above the metal and the normal H plane on it,
and applies the solver's own curl to them. Per unit width the jump of
tangential H is n x (H+ - H-); the normal H term closes the loop at the rim.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from rfx._traced_check import traced_check
from rfx.boundaries.pec import realized_pec_edge_masks, resolve_wall_faces
from rfx.core.jax_utils import is_tracer
from rfx.core.yee import CurlBoundary, curl_h
from rfx.measurement.current_moments import e_dual_spacings
from rfx.measurement.flux_weights import monitor_periodic_flags
from rfx.measurement.setup import register_plane
from rfx.model.graded_admission import host_cells

if TYPE_CHECKING:
    from collections.abc import Callable


class SheetCurrent(NamedTuple):
    """Current map of one conductor plane.

    ``axes`` names the two in-plane directions. Every other field but
    ``freqs`` holds one entry per direction of current, in that order.
    ``density`` (n_freqs, nu, nv) is the current per unit width and
    ``current`` the current through each electric edge, both time sums like
    the DFT planes: A s/m and A s. ``coordinates`` holds the edge positions
    along the two axes in metres. ``metal`` marks the edges on the conductor;
    density and current are zero elsewhere.
    """

    freqs: np.ndarray | jax.Array
    axes: tuple[str, str]
    density: tuple
    current: tuple
    coordinates: tuple
    metal: tuple

    def at_phase(self, degrees: float) -> tuple:
        """The two density maps at one phase of the time-harmonic cycle."""
        turn = np.exp(1j * np.deg2rad(degrees))
        return tuple(jnp.real(k * turn) for k in self.density)


class _Plane(NamedTuple):
    axis: int
    position: int
    metal: tuple
    label: str


_FACES = tuple(f"{a}_{side}" for a in "xyz" for side in ("lo", "hi"))


def _pads(grid, axis):
    name = "xyz"[axis]
    return int(getattr(grid, f"pad_{name}_lo", 0)), int(getattr(grid, f"pad_{name}_hi", 0))


def _interior(grid, axis, periodic, along):
    lo, hi = _pads(grid, axis)
    keep = np.zeros(grid.shape[axis], dtype=bool)
    keep[lo:grid.shape[axis] - hi] = True
    if along and not periodic[axis] and grid.shape[axis] > 1:
        keep[grid.shape[axis] - hi - 1:] = False
    return keep


def _face_plane(sim, grid, face, periodic):
    if any(face in entry.faces for entry in getattr(sim, "_wall_losses", ())):
        raise ValueError(f"sheet_current reads perfectly conducting faces, and {face} has a wall loss: its "
                         "tangential electric field is not zero")
    axis = "xyz".index(face[0])
    side = ("lo", "hi").index(face[2:])
    if face not in resolve_wall_faces(grid, periodic)[0] or _pads(grid, axis)[side]:
        raise ValueError(f"sheet_current needs a PEC domain face, and {face} is not one")
    shape = tuple(1 if a == axis else n for a, n in enumerate(grid.shape))
    metal = tuple(np.ones(shape, dtype=bool) for _ in range(3))
    return _Plane(axis, 0 if side == 0 else grid.shape[axis] - 1, metal, face)


def _sheet_plane(sim, sheet, periodic):
    record = sim.realized_geometry()
    label = sheet if isinstance(sheet, str) else f"thin_conductor[{int(sheet)}]"
    found = [e for e in record.entities if e.label == label] or [
        e for e in record.entities if e.name == label and e.kind == "sheet"]
    if len(found) != 1:
        sheets = [e.label for e in record.entities if e.kind == "sheet"]
        raise ValueError(f"sheet_current found {len(found)} conductors for {label!r}; the PEC sheets are {sheets}")
    entity = found[0]
    if entity.kind != "sheet" or entity.plane is None:
        raise ValueError(f"sheet_current reads zero-thickness PEC sheets and PEC domain faces; {label} is "
                         f"{entity.kind!r}. A resistive or impedance sheet has a tangential electric field, and "
                         "a solid conductor carries current on every side")
    axis, index = int(entity.plane[0]), int(entity.plane[1])
    held = record.edge_masks
    own = [np.asarray(m, dtype=bool) for m in entity.edge_masks]
    beside = [e for e in record.entities if e.kind == "sheet" and e.plane is not None and e.plane[:2] == entity.plane[:2]]
    if len(beside) > 1:
        joined = realized_pec_edge_masks(None, sheets=[e.sheet for e in beside], periodic=periodic)
        for c in range(3):
            alone = np.logical_or.reduce([np.asarray(e.edge_masks[c], dtype=bool) for e in beside])
            own[c] = own[c] | (np.asarray(joined[c], dtype=bool) & ~alone & np.asarray(entity.mask, dtype=bool))
    metal = tuple(np.take(m & np.asarray(h, dtype=bool), [index], axis=axis)
                  for m, h in zip(own, held, strict=True))
    return _Plane(axis, index, metal, entity.label)


def _widths(cells, periodic):
    """Dual width of each edge row and the inverse width of its normal-H difference.

    A row on a domain end owns half a cell, and no field lies beyond it.
    """
    if len(cells) == 1:
        return cells.copy(), np.zeros(1)
    width = .5 * (np.roll(cells, 1) + cells)
    inverse = 1. / width
    if not periodic:
        width[0], width[-1] = .5 * cells[0], .5 * cells[-2]
        inverse[0] = inverse[-1] = 0.
    return width, inverse


def _refuse_bloch(sim):
    from rfx.sources.tfsf import is_oblique
    if sim._tfsf is not None and sim._tfsf.method == "bloch" and is_oblique(sim._tfsf.angle_deg):
        raise ValueError("sheet_current does not support a plane wave at angle_deg with method='bloch': the fields at "
                         "the two ends of a period differ by a phase that its curl does not carry")


def _declarations(sim):
    return tuple(tuple((id(e), e) for e in group)
                 for group in (sim._geometry, sim._thin_conductors, sim._pinned_sheets,
                               getattr(sim, "_wall_losses", ())))


def _on_axis(values, axis):
    return np.reshape(values, tuple(-1 if a == axis else 1 for a in range(3)))


def _window(metal, axis, size):
    rows = np.flatnonzero(np.logical_or.reduce(metal).any(axis=tuple(a for a in range(3) if a != axis)))
    lo, hi = int(rows[0]), int(rows[-1]) + 1
    return (0, size) if lo == 0 or hi == size else (lo - 1, hi)


def _check_freqs(freqs):
    if (freqs.ndim != 1 or not freqs.size or freqs.dtype.kind not in "iuf"
            or not np.all(np.isfinite(freqs) & (freqs > 0))):
        raise ValueError("sheet_current needs a nonempty vector of positive and finite frequencies")


def _check_held(live):
    if np.any(live):
        raise ValueError("sheet_current found a tangential electric field on the sheet: a setting of the run "
                         "changed its metal, so the curl of H is not the conductor current alone")


def sheet_current(sim: Any, sheet: int | str, freqs: Any) -> Callable[[Any], SheetCurrent]:
    """Attach a surface current map after completing the model, before the run.

    ``sheet`` is the zero-based add_thin_conductor index, the label or name
    of a zero-thickness PEC sheet in ``sim.realized_geometry()``, or a PEC
    domain face such as "z_lo". The call adds up to five H planes over the
    metal to the run. Call the returned reader with the result.

    The map covers the metal outside the absorbing layers. It counts both
    sides of a sheet together. Where two abutting sheets meet between mesh
    lines, the edge across the joint belongs to the sheet on its lower side.
    Density at an outer edge of the metal grows as
    the mesh is refined, because the true current is singular there. Compare
    ``current`` summed across a section, or the density away from the edges.
    """
    if sim._refinement is not None:
        raise ValueError("sheet_current does not support subgridding")
    if sim._stencil_order != 2:
        raise ValueError("sheet_current requires stencil_order=2")
    _refuse_bloch(sim)
    if is_tracer(freqs):
        raise ValueError("sheet_current needs concrete frequencies")
    freqs = np.array(freqs)
    _check_freqs(freqs)
    grid = sim._build_realized_grid()
    shape = tuple(int(n) for n in grid.shape)
    periodic = tuple(bool(p) for p in monitor_periodic_flags(sim, grid))
    face = isinstance(sheet, str) and sheet in _FACES
    plane = _face_plane(sim, grid, sheet, periodic) if face else _sheet_plane(sim, sheet, periodic)
    axis, index = plane.axis, plane.position
    if shape[axis] == 1:
        raise ValueError("sheet_current needs more than one cell normal to the sheet")
    if any(is_tracer(host_cells(grid, a)) for a in range(3)):
        raise ValueError("sheet_current needs a concrete mesh")
    pad_lo, pad_hi = _pads(grid, axis)
    if not face and not pad_lo < index < shape[axis] - 1 - pad_hi:
        raise ValueError("sheet_current needs a sheet at least one cell inside the domain, clear of its "
                         "absorbing layers; name a PEC domain face to read the wall itself")
    tangential = tuple(a for a in range(3) if a != axis)
    metal = []
    for c in tangential:
        mask = plane.metal[c].copy()
        for a in tangential:
            mask &= _on_axis(_interior(grid, a, periodic, along=a == c), a)
        metal.append(mask)
    if not any(m.any() for m in metal):
        raise ValueError("sheet_current found no conductor edge outside the absorbing layers")
    window = {a: _window(metal, a, shape[a]) for a in tangential}
    whole = {a: window[a] == (0, shape[a]) for a in tangential}
    walls = resolve_wall_faces(grid, periodic)
    if any(f[0] == "xyz"[a] and np.any(np.take(m, 0 if f.endswith("lo") else shape[a] - 1, axis=a))
           for a in tangential for f in walls[1] for m in metal):
        raise ValueError("sheet_current does not support metal on a PMC face")
    boundary = CurlBoundary(periodic=tuple(a in whole and whole[a] and periodic[a] for a in range(3)))

    region = tuple(v for a in tangential for v in window[a])
    crop = tuple(slice(None) if a == axis else slice(*window[a]) for a in range(3))
    metal = [m[crop] for m in metal]
    cells = [np.asarray(host_cells(grid, a), dtype=np.float64) for a in range(3)]
    normal_width = e_dual_spacings(cells[axis])[index]
    rows = {a: slice(*window[a]) for a in tangential}
    widths = {a: _widths(cells[a], periodic[a]) for a in tangential}
    spacing = tuple(np.ones((1, 1, 1)) if a == axis else _on_axis(normal_width * widths[a][1][rows[a]], a)
                    for a in range(3))
    nodes = {a: np.array([float(grid.node_of(a, i)) for i in range(*window[a])]) for a in tangential}
    coordinates = tuple(tuple(nodes[a] + (.5 * cells[a][rows[a]] if a == c else 0.) for a in tangential)
                        for c in tangential)
    across = tuple(np.squeeze(_on_axis(widths[a][0][rows[a]], a), axis=axis) for a in reversed(tangential))

    tag = f"sheet_current[{len(sim._dft_planes)}]"
    planes = {}
    for c in range(3):
        for k in ((index,) if c == axis else (index - 1, index)):
            on_wall = c == axis and face
            if on_wall or not 0 <= k < shape[axis] - 1:
                continue
            planes[c, k] = f"{tag}:h{'xyz'[c]}[{k}]"
            register_plane(sim, "xyz"[axis], float(grid.node_of(axis, k)), "h" + "xyz"[c], jnp.asarray(freqs), 0,
                           planes[c, k], region)
    declared = _declarations(sim)
    with jax.ensure_compile_time_eval():
        asked = np.asarray(jnp.asarray(freqs))

    def recorded(result, c, k):
        name = planes.get((c, k))
        if name is None:
            return None
        probe = (result.dft_planes or {}).get(name)
        if probe is None:
            raise ValueError(f"sheet_current found no plane {name!r} in the result: it must come from a run "
                             "of this model started after the reader was attached")
        if (probe.axis, probe.index, probe.component, tuple(probe.region or ())) != (
                axis, k, "h" + "xyz"[c], region):
            raise ValueError(f"sheet_current plane {name!r} was realized elsewhere than on the sheet")
        if not is_tracer(probe.freqs) and not np.array_equal(probe.freqs, asked):
            raise ValueError(f"sheet_current plane {name!r} was recorded at other frequencies: the result is not "
                             "from this model")
        return probe

    def read(result):
        _refuse_bloch(sim)
        if _declarations(sim) != declared:
            raise ValueError("the structure changed after sheet_current was attached")
        if tuple(getattr(result.grid, "shape", ())) != shape:
            raise ValueError("sheet_current result grid shape does not match the model")
        for a in range(3):
            there = host_cells(result.grid, a)
            if not is_tracer(there) and not np.allclose(there, cells[a], rtol=1e-6, atol=0):
                raise ValueError(f"sheet_current result has other cells along {'xyz'[a]} than the model")
        switched = {f"pinned_sheet[{i}]" for i, _ in getattr(result, "sheet_reports_skipped", None) or ()}
        if plane.label in switched:
            raise ValueError(f"sheet_current cannot read {plane.label} of a forward(pinned_sheet_layout=...) that "
                             "switched its metal: where the metal is off, the curl of H is the displacement current. "
                             "Declare the final layout with add_pinned_sheet and run it without pinned_sheet_layout")
        state = getattr(result, "state", None)
        if state is not None:
            electric = [jnp.take(getattr(state, "e" + "xyz"[c]), jnp.array([index]), axis=axis)[crop]
                        for c in tangential]
            live = jnp.stack([jnp.any(m & (e != 0)) for m, e in zip(metal, electric)])
            traced_check("sheet_current", "sheet edges", _check_held, live)
        probes = {key: recorded(result, *key) for key in planes}
        like = next(iter(probes.values())).accumulator
        zero = jnp.zeros_like(like)
        fields = []
        for c in range(3):
            pair = [probes.get((c, k)) for k in (index - 1, index)]
            fields.append(jnp.stack([zero if p is None else p.accumulator for p in pair], axis=axis + 1))
        curl = jax.vmap(lambda hx, hy, hz: curl_h(hx, hy, hz, None, boundary.periodic, boundary=boundary,
                                                  inv_spacing=spacing))(*fields)
        density = tuple(jnp.where(jnp.squeeze(m, axis=axis), jnp.take(curl[c], 1, axis=axis + 1), 0)
                        for c, m in zip(tangential, metal))
        return SheetCurrent(freqs, ("xyz"[tangential[0]], "xyz"[tangential[1]]), density,
                            tuple(k * w for k, w in zip(density, across)), coordinates,
                            tuple(np.squeeze(m, axis=axis) for m in metal))

    return read
