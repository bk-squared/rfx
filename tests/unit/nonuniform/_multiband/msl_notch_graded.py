from __future__ import annotations

import warnings

from dataclasses import dataclass

import numpy as np

from rfx import Box, Simulation

from rfx.boundaries.pec import realized_wall_planes

from rfx.boundaries.spec import Boundary, BoundarySpec

from rfx.mesh_edges import EDGE_OFFSET

from rfx.model.graded_grid import node_positions_from_profile

from tests._realized_geometry import _node_line, realized

from tests.crossval.msl_notch_filter import (
    test_msl_notch_filter as case,
)

C_COARSE_M = case.DX_COARSEST_M

CAP_XY = 1.3

CAP_Z = 1.4

RUNWAY_CELLS = 9

BAND_MARGIN_M = 500e-6

_H = case.SUBSTRATE_THICKNESS_M

_W = case.TRACE_WIDTH_M

LATERAL_CLEARANCE_M = 17.0 * C_COARSE_M

TOP_CLEARANCE_M = case.DOMAIN_Y_M - (
    case.TRACE_CENTRE_Y_M + _W / 2.0 + case.STUB_LENGTH_M)

N_PROBE_OFFSET = 14

N_PROBE_SPACING = 6

N_PROBES = 5

@dataclass(frozen=True)
class Arm:
    """One solve: a rung (mesh density) and a node placement."""

    rung: str
    placement: str
    arm_length_m: float

RUNGS: dict[str, tuple[int, int]] = {
    "A": (6, 12), "B": (8, 16), "C": (12, 24),

    "Z6": (6, 24), "Z8": (8, 24), "Z16": (16, 24),

    "F16Z6": (6, 16),

    "ON13": (6, 13),
}

def rung_spec(rung) -> tuple[int, int]:
    """``(n_z, n)`` for a rung name, or for an explicit pair.

    The pair is the whole rung spec: ``n_z`` cells through the 254 um
    substrate and ``n`` cells across the 600 um metal.  Taking a pair as well
    as a name is what lets a caller ask for a mesh the table does not name.
    """
    if isinstance(rung, str):
        return RUNGS[rung]
    n_z, n = rung
    return int(n_z), int(n)

ARMS: dict[str, Arm] = {
    "A_on": Arm("A", "on-node", case.ARM_LENGTH_M),
    "A_off": Arm("A", "offset", case.ARM_LENGTH_M),
    "A_off_longarms": Arm("A", "offset", case.WITNESS_ARM_LENGTH_M),
    "B_off": Arm("B", "offset", case.ARM_LENGTH_M),
    "C_off": Arm("C", "offset", case.ARM_LENGTH_M),
}

def _geom_sum(fine: float, r: float, k: int) -> float:
    """Sum of ``k`` geometric cells ``fine*r, fine*r^2, ... fine*r^k``."""
    return float(fine * np.sum(r ** np.arange(1, k + 1)))

def _min_ramp_cells(fine: float, coarse: float, cap: float) -> int:
    """Fewest geometric cells that bridge ``fine`` to ``coarse`` under ``cap``."""
    return max(0, int(np.ceil(np.log(coarse / fine) / np.log(cap) - 1e-12)) - 1)

def _solve_run(fine: float, coarse: float, length: float, cap: float,
               *, mirrored: bool = False, k_extra: int = 12,
               p_max: int = 8000) -> np.ndarray:
    """A coarse run that meets a fine band, summing to ``length`` exactly.

    The run is ``p`` cells of exactly ``coarse`` plus a geometric ramp of ``k``
    cells down to (not including) ``fine``; with ``mirrored`` the ramp is
    repeated on the far side and the coarse cells sit between them.  Returned
    coarse-first.  The fewest ramp cells win, then the fewest coarse cells, so
    the answer is a function of the inputs alone.
    """
    ratio = coarse / fine
    k_min = _min_ramp_cells(fine, coarse, cap)
    sides = 2 if mirrored else 1
    for k in range(max(k_min, 1), max(k_min, 1) + k_extra):
        lo_r = (ratio / cap) ** (1.0 / k)
        hi_r = min(cap, ratio ** (1.0 / k))
        if lo_r > hi_r * (1.0 + 1e-12):
            continue
        lo_s = sides * _geom_sum(fine, lo_r, k)
        hi_s = sides * _geom_sum(fine, hi_r, k)
        for p in range(0, p_max):
            rest = length - p * coarse
            if rest < lo_s - 1e-15:
                break
            if rest > hi_s + 1e-15:
                continue
            a, b = lo_r, hi_r
            for _ in range(200):
                mid = 0.5 * (a + b)
                if sides * _geom_sum(fine, mid, k) < rest:
                    a = mid
                else:
                    b = mid
            r = 0.5 * (a + b)
            cells = fine * r ** np.arange(1, k + 1)


            cells[-1] += (rest / sides) - float(cells.sum())
            if mirrored:

                return np.concatenate([cells, np.full(p, coarse), cells[::-1]])
            return np.concatenate([np.full(p, coarse), cells[::-1]])
    raise ValueError(
        f"no ratio<={cap} run from {fine * 1e6:.4f} um to {coarse * 1e6:.4f} um "
        f"fits in {length * 1e6:.4f} um"
        + (" (two ramps)" if mirrored else ""))

def _lo_face_run(length: float, fine: float, cap: float) -> np.ndarray:
    """Cells from a lo absorber face up to (not including) a fine band."""
    return np.concatenate([
        np.full(RUNWAY_CELLS, C_COARSE_M),
        _solve_run(fine, C_COARSE_M, length - RUNWAY_CELLS * C_COARSE_M, cap),
    ])

def _hi_face_run(length: float, fine: float, cap: float) -> np.ndarray:
    """Cells from a fine band up to a hi absorber face."""
    return np.concatenate([
        _solve_run(fine, C_COARSE_M, length - RUNWAY_CELLS * C_COARSE_M,
                   cap)[::-1],
        np.full(RUNWAY_CELLS, C_COARSE_M),
    ])

def _mid_run(length: float, fine: float, cap: float) -> np.ndarray:
    """Coarse run between two fine bands of the same cell size."""
    return _solve_run(fine, C_COARSE_M, length, cap, mirrored=True)

def _z_profile(n_z: int) -> tuple[np.ndarray, float]:
    """``2*n_z`` cells of ``FZ`` over 0 -> 2h, then a ramp and a uniform tail.

    The tail cell ``cz`` is SOLVED, not set to C: the air column above 2h is
    1.246 mm and cannot hold nine 127 um cells plus a ratio-1.4 transition down
    to FZ at any rung.  ``cz <= C`` and the tail is at least ``RUNWAY_CELLS``
    cells long, so the z_hi absorber still stands on a uniform runway.
    """
    fz = _H / n_z
    length = case.DOMAIN_Z_M - 2.0 * _H
    k = max(1, _min_ramp_cells(fz, C_COARSE_M, CAP_Z))

    def total(cz: float, p: int) -> float:
        r = (cz / fz) ** (1.0 / (k + 1))
        return _geom_sum(fz, r, k) + p * cz

    for p in range(RUNWAY_CELLS, RUNWAY_CELLS + 80):
        if total(C_COARSE_M, p) < length:
            continue
        lo, hi = fz, C_COARSE_M
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            if total(mid, p) < length:
                lo = mid
            else:
                hi = mid
        cz = 0.5 * (lo + hi)
        r = (cz / fz) ** (1.0 / (k + 1))
        ramp = fz * r ** np.arange(1, k + 1)
        tail = np.full(p, cz)
        ramp[-1] += length - float(ramp.sum()) - float(tail.sum())
        return np.concatenate([np.full(2 * n_z, fz), ramp, tail]), float(cz)
    raise ValueError(f"z tail: no compliant profile for n_z={n_z}")

def fine_cell(rung: str, placement: str) -> float:
    """The in-plane fine cell.  ``n`` cells span the metal on the on-node arm,
    ``n + 2*EDGE_OFFSET`` on the offset arm (the metal then reaches
    ``EDGE_OFFSET`` of a cell past its outermost node at each free edge)."""
    _n_z, n = rung_spec(rung)
    if placement == "on-node":
        return _W / n
    if placement == "offset":
        return _W / (n + 2.0 * EDGE_OFFSET)
    raise ValueError(f"placement must be 'on-node' or 'offset', got {placement!r}")

def board(rung: str, placement: str, arm_length_m: float) -> dict:
    """Every DECLARED coordinate of the board this arm draws.

    Declared, not realized: these are the numbers the note states, computed
    from the case's constants.  :func:`profiles` reads the matching node off
    the profile's own cumulative sum and R1 compares the two.
    """
    n_z, n = rung_spec(rung)
    f = fine_cell(rung, placement)
    off = 0.0 if placement == "on-node" else EDGE_OFFSET * f
    margin_cells = int(np.ceil(BAND_MARGIN_M / f - 1e-9))
    y_lo = LATERAL_CLEARANCE_M
    y_hi = y_lo + _W
    y_open = y_hi + case.STUB_LENGTH_M
    stub_x = arm_length_m + case.PORT_MARGIN_M





    centre_is_a_node = (n % 2 == 0)
    declared = dict(
        trace_y_lo_node=y_lo + off, trace_y_hi_node=y_hi - off,
        stub_open_node=y_open - off,
        stub_x_lo_node=stub_x - _W / 2.0 + off,
        stub_x_hi_node=stub_x + _W / 2.0 - off,
        substrate_top=_H, z_band_top=2.0 * _H,
    )
    if centre_is_a_node:
        declared["trace_y_centre_node"] = y_lo + _W / 2.0
        declared["stub_x_centre_node"] = stub_x
    return dict(
        fine_cell_m=f, substrate_cell_m=_H / n_z,
        n_across_metal=n, n_substrate_cells=n_z,
        centre_is_a_node=centre_is_a_node,
        edge_offset_m=off, margin_cells=margin_cells,
        trace_y_lo_m=y_lo, trace_y_hi_m=y_hi, trace_centre_y_m=y_lo + _W / 2.0,
        stub_open_y_m=y_open, stub_centre_x_m=stub_x,
        arm_length_m=arm_length_m,
        domain_y_m=y_open + TOP_CLEARANCE_M,
        port_x_m=(case.PORT_MARGIN_M, case.PORT_MARGIN_M + 2.0 * arm_length_m),


        declared=declared,
    )

def profiles(rung: str, placement: str,
             arm_length_m: float = case.ARM_LENGTH_M,
             *, _mutate_margin_cells: int | None = None
             ) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """The three cell-size profiles of one arm, and the board they are cut to.

    Returns ``(dx_profile, dy_profile, dz_profile, board)``.  A band is a whole
    number of ``F`` cells laid down from the node the metal must own, so every
    declared metal-edge node, the substrate top and every band edge falls on a
    node of the profile's cumulative sum.  The board dict carries both the
    DECLARED coordinate and the node the profile actually produced; R1 compares
    them and :func:`build_graded` draws to the NODE, because a face drawn to a
    coordinate 1e-19 m off its node is on the wrong side of the rasterizer's
    inclusion test (measured on rung B: one extra 31.75 um cell of substrate
    above the trace plane).
    """
    b = board(rung, placement, arm_length_m)
    if _mutate_margin_cells is not None:
        b = dict(b, margin_cells=int(_mutate_margin_cells))
    f, m = b["fine_cell_m"], b["margin_cells"]
    n = b["n_across_metal"]
    n_z = b["n_substrate_cells"]
    d = b["declared"]

    half_band = (n / 2.0 + m) * f
    x_lo_run = _lo_face_run(b["stub_centre_x_m"] - half_band, f, CAP_XY)
    x_band = np.full(n + 2 * m, f)
    x_hi_run = _hi_face_run(b["stub_centre_x_m"] - half_band, f, CAP_XY)
    x = np.concatenate([x_lo_run, x_band, x_hi_run])

    b1_lo = d["trace_y_lo_node"] - m * f
    b1_hi = d["trace_y_hi_node"] + m * f
    b2_lo = d["stub_open_node"] - m * f
    b2_hi = d["stub_open_node"] + m * f
    y_lo_run = _lo_face_run(b1_lo, f, CAP_XY)
    y_band1 = np.full(n + 2 * m, f)
    y_mid = _mid_run(b2_lo - b1_hi, f, CAP_XY)
    y_band2 = np.full(2 * m, f)
    y_hi_run = _hi_face_run(b["domain_y_m"] - b2_hi, f, CAP_XY)
    y = np.concatenate([y_lo_run, y_band1, y_mid, y_band2, y_hi_run])

    z, cz = _z_profile(n_z)

    nx, ny, nz = (node_positions_from_profile(p) for p in (x, y, z))
    ix = int(x_lo_run.size)
    iy1 = int(y_lo_run.size)
    iy2 = iy1 + int(y_band1.size) + int(y_mid.size)
    axis_of = dict(
        stub_x_lo_node=(nx, ix + m),
        stub_x_hi_node=(nx, ix + m + n),
        trace_y_lo_node=(ny, iy1 + m),
        trace_y_hi_node=(ny, iy1 + m + n),
        stub_open_node=(ny, iy2 + m),
        substrate_top=(nz, n_z),
        z_band_top=(nz, 2 * n_z),
    )





    straddle = {}
    if b["centre_is_a_node"]:
        axis_of["stub_x_centre_node"] = (nx, ix + m + n // 2)
        axis_of["trace_y_centre_node"] = (ny, iy1 + m + n // 2)
    else:
        for label, arr, base, centre in (
                ("stub_x_centre", nx, ix + m, b["stub_centre_x_m"]),
                ("trace_y_centre", ny, iy1 + m, b["trace_centre_y_m"])):
            lo, hi = base + (n - 1) // 2, base + (n + 1) // 2
            straddle[label] = dict(
                nodes_m=(float(arr[lo]), float(arr[hi])),
                node_index=(int(lo), int(hi)), declared_centre_m=float(centre))
    index = {k: int(i) for k, (_a, i) in axis_of.items()}
    node = {k: float(a[i]) for k, (a, i) in axis_of.items()}

    b = dict(
        b, node=node, node_index=index, centre_straddle=straddle,
        band_x_m=(float(nx[ix]), float(nx[ix + x_band.size])),
        band_y_trace_m=(float(ny[iy1]), float(ny[iy1 + y_band1.size])),
        band_y_stub_end_m=(float(ny[iy2]), float(ny[iy2 + y_band2.size])),
        band_z_m=(0.0, float(nz[2 * n_z])),
        z_tail_cell_m=cz, coarse_cell_m=C_COARSE_M,
        declared_band_x_m=(b["stub_centre_x_m"] - half_band,
                           b["stub_centre_x_m"] + half_band),
        declared_band_y_trace_m=(b1_lo, b1_hi),
        declared_band_y_stub_end_m=(b2_lo, b2_hi),
        segment_cells=dict(x_lo=int(x_lo_run.size), x_band=int(x_band.size),
                           x_hi=int(x_hi_run.size), y_lo=int(y_lo_run.size),
                           y_band1=int(y_band1.size), y_mid=int(y_mid.size),
                           y_band2=int(y_band2.size),
                           y_hi=int(y_hi_run.size), z=int(z.size)),
    )
    return x, y, z, b

def build_graded(rung: str, placement: str,
                 arm_length_m: float = case.ARM_LENGTH_M,
                 *, _mutate_draw_offset: float | None = None,
                 _mutate_stub_short_m: float = 0.0,
                 _mutate_probe_offset: int | None = None,
                 _mutate_margin_cells: int | None = None
                 ) -> tuple[Simulation, tuple[np.ndarray, ...], dict]:
    """The notch filter on this arm's graded mesh.

    Substrate is a lossless slab filling the board; the line and the stub are
    zero-thickness PEC SHEETS on the substrate-top node plane; the ground is
    the z_lo PEC face -- the case's declaration, on a different mesh.

    Every face that must land on a node is drawn to the NODE the profile
    produced, never to the arithmetic that asked for it.  On rung B the
    substrate top's node sits 5e-20 m below 254 um (float dust in a cumulative
    sum of eight equal cells), and a box drawn to 254 um exactly then swallows
    the 31.75 um cell above the trace plane: the board solved carries 285.75 um
    of dielectric and the trace sheet is buried half a cell inside it.

    The ``_mutate_*`` arguments exist for the build test's deliberate defects
    and are never used by :func:`run_arm`.
    """
    x, y, z, b = profiles(rung, placement, arm_length_m,
                          _mutate_margin_cells=_mutate_margin_cells)
    domain = tuple(float(node_positions_from_profile(p)[-1]) for p in (x, y, z))
    nd = b["node"]

    draw_off = b["edge_offset_m"] if _mutate_draw_offset is None\
        else float(_mutate_draw_offset)
    z_sheet = nd["substrate_top"]
    y_lo_draw = nd["trace_y_lo_node"] - draw_off
    y_hi_draw = nd["trace_y_hi_node"] + draw_off
    x_lo_draw = nd["stub_x_lo_node"] - draw_off
    x_hi_draw = nd["stub_x_hi_node"] + draw_off
    y_open_draw = nd["stub_open_node"] + draw_off - _mutate_stub_short_m






    port_y = (nd["trace_y_centre_node"] if b["centre_is_a_node"]
              else b["trace_centre_y_m"])

    sim = Simulation(
        freq_max=case.FREQ_MAX_HZ, domain=domain, dx=C_COARSE_M,
        cpml_layers=case.CPML_LAYERS,
        boundary=BoundarySpec(x="cpml", y="cpml",
                              z=Boundary(lo="pec", hi="cpml")),
        dx_profile=x, dy_profile=y, dz_profile=z)
    sim.add_material("substrate", eps_r=case.EPS_R_SUBSTRATE)
    sim.add(Box((0.0, 0.0, 0.0), (domain[0], domain[1], z_sheet)),
            material="substrate")
    sim.add(Box((0.0, y_lo_draw, z_sheet), (domain[0], y_hi_draw, z_sheet)),
            material="pec")
    sim.add(Box((x_lo_draw, y_hi_draw, z_sheet),
                (x_hi_draw, y_open_draw, z_sheet)), material="pec")
    for x_feed, direction in zip(b["port_x_m"], ("+x", "-x")):
        sim.add_msl_port(position=(x_feed, port_y, 0.0),
                         width=_W, height=z_sheet, direction=direction,
                         impedance=case.PORT_IMPEDANCE_OHM,
                         n_probe_offset=(N_PROBE_OFFSET
                                         if _mutate_probe_offset is None
                                         else int(_mutate_probe_offset)),
                         n_probe_spacing=N_PROBE_SPACING, n_probes=N_PROBES)
    b = dict(b, domain_m=domain, port_centre_y_m=float(port_y),
             drawn_trace_y_m=(y_lo_draw, y_hi_draw),
             drawn_stub_x_m=(x_lo_draw, x_hi_draw),
             drawn_stub_open_y_m=y_open_draw,
             drawn_sheet_z_m=z_sheet,
             drawn_edge_offset_m=draw_off)
    return sim, (x, y, z), b

def realized_graded(sim: Simulation) -> dict:
    """What the lattice built, read off the graded grid's own node lines.

    The same statement as the case's ``realized_geometry`` -- one sheet plane,
    the line's node rows, the stub's node columns, the joint and the open end --
    except that every length is a difference of NODE COORDINATES.  ``xs[1] -
    xs[0]`` is a cell size only on a uniform mesh; here it is the first cell of
    the x_lo runway and has nothing to do with the metal.
    """
    rz = realized(sim)
    mx, my, _mz = (np.asarray(e) for e in rz.edge_masks)
    xs, ys, zs = (_node_line(rz.grid, a) for a in (0, 1, 2))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        eps = np.asarray(
            sim._assemble_materials_nu(rz.grid, pec_sheets=[],
                                       pec_wires=[])[0].eps_r)

    planes = [int(p) for p in realized_wall_planes(rz.edge_masks, 2)]
    n_volume = 0 if rz.pec_mask is None else int(np.asarray(rz.pec_mask).sum())
    out: dict = {
        "sheet_planes": planes, "n_sheet_planes": len(planes),
        "n_declared_sheets": len(rz.sheets), "n_volume_cells": n_volume,




        "grid_shape": tuple(int(v) for v in (xs.size, ys.size, zs.size)),
        "n_grid_cells": int((xs.size - 1) * (ys.size - 1) * (zs.size - 1)),
        "n_cells": int(xs.size * ys.size * zs.size),
        "n_ports": len(getattr(sim, "_msl_ports", []) or []),
        "dt_s": float(rz.grid.dt),
    }
    if len(planes) != 1:
        return out
    k = planes[0]
    out["sheet_plane_k"] = k
    out["sheet_plane_z_m"] = float(zs[k])


    ic, jc = eps.shape[0] // 2, eps.shape[1] // 2
    out["eps_below_sheet"] = float(eps[ic, jc, k - 1])
    out["eps_above_sheet"] = float(eps[ic, jc, k])

    ex_per_row = mx[:, :, k].sum(axis=0)
    if not ex_per_row.any():
        return out
    rows = np.flatnonzero(ex_per_row == ex_per_row.max())
    j0, j1 = int(rows.min()), int(rows.max())
    out.update(trace_rows=(j0, j1), n_trace_rows=int(rows.size),
               trace_y_m=(float(ys[j0]), float(ys[j1])),
               trace_width_node_span_m=float(ys[j1] - ys[j0]))

    stub_cols = np.flatnonzero(my[:, j1:, k].any(axis=1))
    if stub_cols.size == 0:
        return out
    i0, i1 = int(stub_cols.min()), int(stub_cols.max())
    above = np.flatnonzero(my[i0:i1 + 1, j1:, k].any(axis=0)) + j1
    first_j, last_j = int(above.min()), int(above.max())
    open_j = last_j + 1
    out.update(
        stub_cols=(i0, i1), n_stub_cols=int(stub_cols.size),
        stub_x_m=(float(xs[i0]), float(xs[i1])),
        stub_width_node_span_m=float(xs[i1] - xs[i0]),
        stub_first_edge_row=first_j, stub_gap_rows=first_j - j1,
        stub_contiguous=bool((last_j - first_j + 1) == int(above.size)),
        stub_attached=bool(first_j == j1
                           and (last_j - first_j + 1) == int(above.size)),
        stub_open_row=open_j, stub_open_y_m=float(ys[open_j]),
        stub_length_m=float(ys[open_j] - ys[j1]))
    return out
