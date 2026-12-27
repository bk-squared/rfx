"""RT/Duroid 5880 probe-fed patch against the frozen openEMS Stage B record.

Both drawings have a 39.70 × 49.25 mm PEC sheet over a 55.6 × 65.1 mm ground
and 3.175 mm of εr 2.2 laminate (tanδ 0.001 at 2.4 GHz). A 50 Ω probe spans
the sheets at (−8.73125, 0) mm from centre. Stage A is a separate tutorial.
All three Stage B meshes bracket each patch edge 1/3 cell inside and 2/3
outside. The thirds rule gives the drawn patch. The record does not measure
the electrical edge. The ground edges are on mesh lines.

rfx uses h/4, h/8 and h/12 in z. The graded x/y targets are h/4, h/8 and
h/11, leaving room to fit the last intervals without going below h/12.
Each free edge lies EDGE_OFFSET (0.35) of its outside cell beyond the last node.
Where the substrate ends at a ground edge, the sheet takes precedence and
the laminate ends on the last ground node. The probe lies on pinned lines.
The box has 10.3 and 11.9 mm lateral clearances, 9.525 mm below the ground,
15.875 mm above the patch and 19.05 mm CPML outside each face. A separate
h/4 comparison uses the record's larger box for diagnosis.

The 120 periods at 4 GHz cover 30 ns. For a design loaded Q of 20 the
amplitude lifetime Q/(π f) is at most 3.28 ns in the resonance window.
This allows eight lifetimes after a 3 ns drive allowance. Every read bin
must pass the identification check and the 1e-2 tail/record DFT limit.

The probe of both solvers is a filament on one line of cell edges. Such a
filament is a round wire whose radius follows the cells around it: 124 µm
in stage_b_fine and 156, 78 and 57 µm on the three rfx meshes. Its series
reactance therefore grows by 6.4 Ω per halving of the cell at 2.33 GHz, and
|S11| as solved approaches that of no fixed wire on either solver. |S11| is
judged on one wire: rfx's impedance is moved from its own radius to that of
stage_b_fine by the leading term of a thin wire's reactance,
tests/_lattice_filament.py. rfx's radius comes from the realized lines; the
openEMS record holds the lines beside its port, and the next ones follow its
generator's 1.2 mm rule. Nothing is fitted. An error of rfx with exactly this
dependence on frequency and cell size would not be seen. |S11| as solved is
reported.

The three meshes must converge in f0 (Re Zin maximum), R(f0) and dip
position. Against stage_b_fine the frequency bar is 1 %, the resistance
bar 2 % and the f0-aligned |S11| bar 2 dB over the common sweep. Bins
below −20 dB on either curve count by position only. Partial ladders and
the reference-box comparison give no verdict. No figure is committed from a run.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import time
import warnings
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pytest

from rfx import Box, GaussianPulse, PolylineWire, Simulation
from rfx.boundaries.spec import BoundarySpec
from rfx.grid import cells_spanning
from rfx.measurement.record_end import settling_verdict
from rfx.mesh_edges import EDGE_OFFSET, edge_aware_profiles, solved_sheet_span
from rfx.stepping.step_count import steps_for_periods

from tests._lattice_filament import filament_radius, on_wire
from tests._realized_geometry import _node_line, realized
from tests.crossval._v2_judging import (
    CONVERGED,
    DEEP_NULL_DB,
    FLAT_STEP,
    FREQ_BAR,
    LADDER_AGREEMENT,
    MAG_BAR_DB,
    RESISTANCE_BAR,
    aligned_magnitude,
    input_resistance,
    mesh_statement,
    refined_remax,
    remax_half_grid_witness,
)

EPS_R = 2.2
TAN_DELTA = 1.0e-3
H_SUB = 3.175e-3
EPS0 = 8.8541878128e-12
SIGMA_SUB = 2.0 * math.pi * 2.4e9 * EPS0 * EPS_R * TAN_DELTA
L_PATCH = 39.7e-3
W_PATCH = 49.25e-3
GP_X = 55.6e-3
GP_Y = 65.1e-3
SPAN_REALIZED_TOL_M = 1e-9
FEED_OFFSET_X = -8.73125e-3
PROBE_REALIZED_TOL_M = 1e-9
PORT_IMPEDANCE_OHM = 50.0
F_EXCITE_HZ = 2.4e9
EXCITE_BANDWIDTH = 1.0
FREQ_MAX_HZ = 4.0e9

CPML_THICKNESS_H = 6


class Frame(NamedTuple):
    cx: float
    cy: float
    z_ground: float
    z_patch: float
    domain: tuple
    label: str = "ladder box"


FRAME = Frame(12 * H_SUB, 14 * H_SUB, 3 * H_SUB, 4 * H_SUB,
              (24 * H_SUB, 28 * H_SUB, 9 * H_SUB))


def reference_box_frame(dx: float, rec: dict) -> Frame:
    """The record's inner absorber faces to the nearest h/4, with rfx's CPML outside."""
    stages = rec["meta"]["stages"]
    faces = [stages[n]["geometry_realized"]["pml"]["faces"]
             for n in OPENEMS_MESH_STATEMENT_STAGES + (OPENEMS_JUDGED_STAGE,)]
    keys = ("inner_face_lo_mm", "inner_face_hi_mm")
    for f in faces[1:]:
        assert all(f[a][k] == faces[0][a][k] for a in "xyz" for k in keys), (
            "the record's rungs do not share one absorber box")
    f = faces[0]

    def cells(mm: float) -> int:
        return int(round(abs(mm) * 1e-3 / dx))

    x, y, z = [(cells(f[a][keys[0]]), cells(f[a][keys[1]])) for a in "xyz"]
    return Frame(x[0] * dx, y[0] * dx, z[0] * dx, z[0] * dx + H_SUB,
                 tuple(sum(pair) * dx for pair in (x, y, z)), "openEMS box")


DOMAIN_X_M, DOMAIN_Y_M, DOMAIN_Z_M = FRAME.domain
X_CLEARANCE_M = FRAME.cx - GP_X / 2
Y_CLEARANCE_M = FRAME.cy - GP_Y / 2
BELOW_GROUND_M = FRAME.z_ground
ABOVE_PATCH_M = DOMAIN_Z_M - FRAME.z_patch


def cpml_layers(dx: float) -> int:
    """CPML cells at ``dx`` for an absorber ``CPML_THICKNESS_H``·h deep."""
    n = CPML_THICKNESS_H * H_SUB / dx
    assert abs(n - round(n)) < 1e-9, (dx, n)
    return int(round(n))


LADDER_M = (
    H_SUB / 4,
    H_SUB / 8,
    H_SUB / 12,
)
DX_COARSEST_M = LADDER_M[0]

N_FREQS = 901
SWEEP_HZ = (1.6e9, 3.4e9)
FREQS_HZ = np.linspace(SWEEP_HZ[0], SWEEP_HZ[1], N_FREQS)

F_TM010_TL_MODEL_HZ = 2433373588.639094
RESONANCE_BAND_HZ = (0.80 * F_TM010_TL_MODEL_HZ, 1.20 * F_TM010_TL_MODEL_HZ)
MINUS10_DB = -10.0

NUM_PERIODS = 120.0

WITNESS_PROBE_OFFSET_M = (15.0e-3, 5.0e-3, H_SUB / 2)

PASSIVITY_EXCESS_BAR = 0.01

_REPO_ROOT = Path(__file__).resolve().parents[3]
_REFERENCE_DIR = Path(__file__).resolve().parent / "reference"
_OPENEMS_JSON = _REFERENCE_DIR / "openems_patch.json"
OPENEMS_JUDGED_STAGE = "stage_b_fine"
OPENEMS_MESH_STATEMENT_STAGES = ("stage_b_coarse", "stage_b_mid")


def _ground_box(fr: Frame = FRAME, z: float | None = None) -> Box:
    z = fr.z_ground if z is None else z
    return Box((fr.cx - GP_X / 2, fr.cy - GP_Y / 2, z),
               (fr.cx + GP_X / 2, fr.cy + GP_Y / 2, z))


def _substrate_box(fr: Frame = FRAME) -> Box:
    ground = _ground_box(fr)
    return Box(ground.corner_lo, (*ground.corner_hi[:2], fr.z_patch))


def _patch_box(fr: Frame = FRAME, *, x_hi_trim: float = 0.0,
               extra_thickness: float = 0.0) -> Box:
    return Box((fr.cx - L_PATCH / 2, fr.cy - W_PATCH / 2, fr.z_patch),
               (fr.cx + L_PATCH / 2 - x_hi_trim, fr.cy + W_PATCH / 2,
                fr.z_patch + extra_thickness))


def _add_probe_and_witness(sim: Simulation, fr: Frame = FRAME, *,
                           extent: float = H_SUB, feed_offset: float | None = None) -> None:
    feed_offset = FEED_OFFSET_X if feed_offset is None else feed_offset
    sim.add_port(position=(fr.cx + feed_offset, fr.cy, fr.z_ground), component="ez",
                 impedance=PORT_IMPEDANCE_OHM, extent=extent,
                 waveform=GaussianPulse(f0=F_EXCITE_HZ, bandwidth=EXCITE_BANDWIDTH))
    ox, oy, oz = WITNESS_PROBE_OFFSET_M
    sim.add_probe(position=(fr.cx + ox, fr.cy + oy, fr.z_ground + oz), component="ez")


def _edge_aware(dx: float, fr: Frame = FRAME, edge_offset: float = EDGE_OFFSET) -> dict:
    """Both metal outlines take priority over coincident laminate faces."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        profiles = edge_aware_profiles(
            fr.domain, max(dx, H_SUB / 11), axes="xy", boundary_cell=dx,
            min_cell=H_SUB / 12, edge_offset=edge_offset,
            sheets=[_ground_box(fr), _patch_box(fr)], solids=[_substrate_box(fr)],
            faces={"x": [fr.cx + FEED_OFFSET_X], "y": [fr.cy]})
    profiles["dz_profile"] = np.full(cells_spanning(fr.domain[2], dx), dx)
    return profiles


def build(dx: float, fr: Frame = FRAME, *, uniform=False, edge_offset=EDGE_OFFSET,
          ground=None, substrate=None, patch=None, extent=H_SUB, feed_offset=None,
          short=False) -> Simulation:
    """The nominal drawing sets the mesh even for a mutated board."""
    profiles = {} if uniform else _edge_aware(dx, fr, edge_offset)
    sim = Simulation(freq_max=FREQ_MAX_HZ, domain=fr.domain, dx=dx,
                     cpml_layers=cpml_layers(dx), boundary=BoundarySpec.uniform("cpml"),
                     **profiles)
    sim.add_material("rt5880", eps_r=EPS_R, sigma=SIGMA_SUB)
    sim.add(ground if ground is not None else _ground_box(fr), material="pec")
    sim.add(substrate if substrate is not None else _substrate_box(fr), material="rt5880")
    sim.add(patch if patch is not None else _patch_box(fr), material="pec")
    if short:
        xy = (fr.cx + FEED_OFFSET_X, fr.cy)
        sim.add(PolylineWire(points=((*xy, fr.z_ground), (*xy, fr.z_patch)), radius=0.),
                material="pec")
    _add_probe_and_witness(sim, fr, extent=extent, feed_offset=feed_offset)
    return sim


def _sheet(sheet, lines, box, fr):
    spans = [solved_sheet_span(sheet.footprint, a, lines[a], box.corner_lo[a],
                               box.corner_hi[a], fr.domain[a], edge_offset=EDGE_OFFSET)
             for a in (0, 1)]
    return dict(cols=(spans[0].i0, spans[0].i1), rows=(spans[1].i0, spans[1].i1),
                centre_m=tuple((s.lo + s.hi) / 2 for s in spans),
                solved_m=tuple(s.hi - s.lo for s in spans))


def assert_realized(sim: Simulation, dx: float, fr: Frame = FRAME) -> dict:
    """Two PEC sheets bound the laminate and every driven edge is live."""
    rz = realized(sim)
    record = sim.realized_geometry()
    grid = rz.grid
    lines = tuple(_node_line(grid, a) for a in range(3))
    xs, ys, zs = lines
    sheets = sorted(rz.sheets, key=lambda sp: sp.plane)
    assert len(sheets) == 2 and all(sp.normal_axis == 2 for sp in sheets), "two PEC sheets"
    assert rz.pec_mask is None or not np.any(rz.pec_mask), "unexpected PEC volume"
    kg, kp = (int(sp.plane) for sp in sheets)
    assert rz.wall_planes(2) == [kg, kp], "unexpected wall planes"
    assert abs(zs[kg] - fr.z_ground) < 1e-12, "ground sheet's wall plane"
    assert abs(zs[kp] - fr.z_patch) < 1e-12, "patch sheet's wall plane"
    assert kp - kg == round(H_SUB / dx)
    ground = _sheet(sheets[0], lines, _ground_box(fr), fr)
    patch = _sheet(sheets[1], lines, _patch_box(fr), fr)
    for name, sheet, drawn in (("patch", patch, (L_PATCH, W_PATCH)),
                               ("ground", ground, (GP_X, GP_Y))):
        np.testing.assert_allclose(sheet["solved_m"], drawn, atol=SPAN_REALIZED_TOL_M,
                                   rtol=0, err_msg=f"solved {name} dimensions")
        np.testing.assert_allclose(sheet["centre_m"], (fr.cx, fr.cy), atol=1e-9,
                                   rtol=0, err_msg=f"solved {name} centre")

    i0, i1 = ground["cols"]
    j0, j1 = ground["rows"]
    eps = np.asarray(record.materials.eps_r)
    laminate = eps[i0:i1, j0:j1, kg:kp]
    assert np.all(np.round(laminate.astype(float), 6) == EPS_R), "incomplete substrate over ground"
    assert np.count_nonzero(eps != 1.0) == laminate.size, "substrate outside the ground footprint"

    assert len(record.ports) == 1
    port = record.ports[0]
    assert port.kind == "wire" and port.component == "ez"
    assert port.edges, "probe shorted by PEC"
    i, j, _ = port.edges[0]
    assert port.edges == tuple((i, j, k) for k in range(kg, kp)), "probe must span the sheets"
    assert rz.wall_planes(2, ij=(i, j)) == [kg, kp], "probe contacts"
    offset = (xs[i] - patch["centre_m"][0], ys[j] - patch["centre_m"][1])
    np.testing.assert_allclose(offset, (FEED_OFFSET_X, 0.), atol=PROBE_REALIZED_TOL_M,
                               rtol=0, err_msg="probe offset")
    assert sim._ports[0].impedance == PORT_IMPEDANCE_OHM
    (witness,) = record.probes
    assert witness.index[:2] != (i, j)
    assert abs(zs[witness.index[2]] - fr.z_ground - H_SUB / 2) < 1e-12

    depth = CPML_THICKNESS_H * H_SUB
    for axis, line, length in zip(record.domain, lines, fr.domain):
        assert abs(axis.length_m - length) < 1e-12
        assert axis.padding == (cpml_layers(dx),) * 2
        np.testing.assert_allclose((line[0], line[-1]), (-depth, length + depth),
                                   rtol=0, atol=1e-12)
    assert np.allclose(np.diff(zs), dx, rtol=0, atol=1e-12)
    smallest = min(float(np.min(np.diff(line))) for line in lines)
    assert smallest >= H_SUB / 12 - 1e-15
    cells = tuple(n - 1 for n in grid.shape)
    return dict(grid_shape=grid.shape, n_cells=math.prod(cells), min_cell_m=smallest,
                physical_cells=cells,
                dt_s=grid.dt, n_steps=steps_for_periods(grid.dt, FREQ_MAX_HZ, NUM_PERIODS),
                ground=ground, patch=patch, ground_plane_k=kg, patch_plane_k=kp,
                patch_x_solved_m=patch["solved_m"][0], patch_y_solved_m=patch["solved_m"][1],
                substrate_cells=kp - kg, substrate_m=(xs[i1] - xs[i0], ys[j1] - ys[j0]),
                probe_radius_m=filament_radius(np.diff(xs[i - 3:i + 4]), np.diff(ys[j - 3:j + 4])),
                probe_offset_from_patch_centre_m=offset, probe_impedance_ohm=sim._ports[0].impedance)


def _checked_board(sim, dx, fr=FRAME):
    g = assert_realized(sim, dx, fr)
    print(f"  {fr.label} h/{round(H_SUB/dx)}: {g['physical_cells']} cells with CPML, "
          f"{g['n_cells']} total, grid {g['grid_shape']} ({math.prod(g['grid_shape'])} sites), "
          f"minimum {g['min_cell_m']*1e6:.6f} µm, dt {g['dt_s']*1e12:.7f} ps, "
          f"{g['n_steps']} steps")
    for name, sizes in (("solved patch", g["patch"]["solved_m"]),
                        ("solved ground", g["ground"]["solved_m"]),
                        ("laminate", g["substrate_m"])):
        print(f"  {name} {sizes[0]*1e3:.6f} × {sizes[1]*1e3:.6f} mm")
    print(f"  the probe's filament stands for a wire of radius {g['probe_radius_m']*1e6:.2f} µm")
    print(f"  preflight at h/{round(H_SUB/dx)}")
    report = sim.preflight()
    assert report.ok, report.errors
    g["n_preflight"] = len(report)
    return g


def _check_settling(result):
    """All S bins have an identified tail at most −40 dB relative to the record."""
    w = result.settling_witness or {}
    assert w.get("status") == "pass", (w.get("status"), w.get("reason"))
    assert not w.get("source_dominated"), w.get("qualifier")
    assert settling_verdict(result.settling_db) == "pass", result.settling_db
    assert w.get("status_per_entry") and set(w["status_per_entry"].values()) == {"pass"}
    np.testing.assert_array_equal(w["freqs_hz"], result.freqs)
    for key in ("share_per_bin", "error_per_bin", "record_end_error_per_bin"):
        values = np.asarray(w[key])
        assert values.shape == FREQS_HZ.shape and np.isfinite(values).all(), key
        print(f"  {key} maximum {values.max():.6g} at {w['freqs_hz'][values.argmax()]/1e9:.6f} GHz")
        assert np.all((values >= 0) & (values <= 1e-2)), key


def _record_rung(dx: float, fr: Frame = FRAME):
    """Raw samples on the reference frequency grid carry no accuracy verdict."""
    import jax.numpy as jnp

    sim = build(dx, fr)
    g = _checked_board(sim, dx, fr)
    freqs = jnp.asarray(FREQS_HZ)
    t0 = time.perf_counter()
    res = sim.run(n_steps=g["n_steps"], compute_s_params=True, s_param_freqs=freqs)
    wall_s = time.perf_counter() - t0
    np.testing.assert_array_equal(res.freqs, freqs)
    s11 = np.asarray(res.s_params[0, 0, :], dtype=complex)
    return res, dict(dx_m=dx, freqs_hz=FREQS_HZ, s11=s11, settling_db=res.settling_db,
                     settling_witness=res.settling_witness, wall_s=wall_s, n_steps=g["n_steps"],
                     dt_s=g["dt_s"], n_cells=g["n_cells"], grid_shape=g["grid_shape"],
                     n_preflight=g["n_preflight"], realized=g)


def run_rung(dx: float, fr: Frame = FRAME) -> dict:
    """Only passive, settled records enter either comparison."""
    result, rung = _record_rung(dx, fr)
    _check_settling(result)
    peak = np.abs(rung["s11"]).max()
    print(f"  {rung['wall_s']:.1f} s, settling {result.settling_db:.2f} dB, max |S11| {peak:.5f}")
    assert peak - 1.0 <= PASSIVITY_EXCESS_BAR, f"passivity violation: max |S11| {peak}"
    return rung


def _load_spectral_features():
    """The case and the reference use the same spectral estimators."""
    import importlib.util

    path = _REPO_ROOT / "validation" / "crossval" / "comparators" / "spectral_features.py"
    spec = importlib.util.spec_from_file_location("_rt5880_spectral_features", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_sf = _load_spectral_features()


def zin_from_s11(s11) -> np.ndarray:
    """The port's input impedance from its reflection against 50 Ω."""
    s = np.asarray(s11, dtype=complex)
    return PORT_IMPEDANCE_OHM * (1.0 + s) / (1.0 - s)


def resonance(freqs_hz, s11_mag, zin) -> dict:
    """The dip, −10 dB band and interpolated Zin follow the frozen record's estimators."""
    f = np.asarray(freqs_hz, dtype=float)
    mag = np.asarray(s11_mag, dtype=float)
    z = np.asarray(zin, dtype=complex)
    ext = _sf.refined_extremum(f, mag, RESONANCE_BAND_HZ[0], RESONANCE_BAND_HZ[1],
                               transform="log")
    band = _sf.band_at_level(f, mag, MINUS10_DB, ext["index"])
    fr = float(ext["refined_f"])
    out = {
        "index": int(ext["index"]),
        "bin_f": float(ext["bin_f"]),
        "f": fr,
        "sub_bin_shift": float(ext["sub_bin_shift"]),
        "depth_db": float(ext["depth_db"]),
        "bin_width": float(ext["bin_width"]),
        "zin": complex(float(np.interp(fr, f, z.real)), float(np.interp(fr, f, z.imag))),
    }
    if band is None:
        out.update(f_lo_10db=float("nan"), f_hi_10db=float("nan"), bw_10db=float("nan"))
    else:
        out.update(f_lo_10db=band[0], f_hi_10db=band[1], bw_10db=band[1] - band[0])
    return out


def _load(path: Path) -> dict:
    with path.open() as fh:
        return json.load(fh)


def _db(mag) -> np.ndarray:
    return 20.0 * np.log10(np.maximum(np.asarray(mag, dtype=float), 1e-300))


def _stage_curve(stage: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(freqs_hz, |S11|, Zin)`` of one openEMS rung, from its own arrays."""
    f = np.asarray(stage["freqs_ghz"], dtype=float) * 1e9
    mag = np.asarray(stage["s11_mag"], dtype=float)
    zin = (np.asarray(stage["zin_re_ohm"], dtype=float)
           + 1j * np.asarray(stage["zin_im_ohm"], dtype=float))
    return f, mag, zin


def _record_probe_radius(meta: dict) -> float:
    """The wire that the openEMS port stands for: the record's lines beside it, then its generator's 1.2 mm cells."""
    lines, cell = meta["edge_table_realized"], 1.2 * meta["resolution_factor"]
    x, y = ([cell, *np.diff(lines[f"port {a}"]), cell] for a in "xy")
    return filament_radius(x, y) * 1e-3


def _compare(label: str, rung: dict, stage: dict, probe_radius: float) -> dict:
    """The shared magnitude comparison aligns the two Re(Zin) maxima, with one probe wire in both solvers."""
    ref_f, ref_mag, ref_zin = _stage_curve(stage)
    ours_f = np.asarray(rung["freqs_hz"], dtype=float)
    assert ours_f.shape == ref_f.shape and np.allclose(ours_f, ref_f, rtol=0, atol=1.0), (
        "rfx was not sampled on the record's own frequency grid")
    ref_db = _db(ref_mag)
    ref_res = resonance(ref_f, ref_mag, ref_zin)
    our_res = rung["resonance"]
    zr = input_resistance(ref_f, ref_zin, ours_f, zin_from_s11(rung["s11"]),
                          RESONANCE_BAND_HZ)
    zin = on_wire(zin_from_s11(rung["s11"]), ours_f, H_SUB,
                  rung["realized"]["probe_radius_m"], probe_radius)
    one_wire = np.abs((zin - PORT_IMPEDANCE_OHM) / (zin + PORT_IMPEDANCE_OHM))
    solved, own_wire, aligned = (
        aligned_magnitude(ref_f, ref_db, ours_f, _db(mag), zr["ref"]["f0_hz"],
                          zr["ours"]["f0_hz"], SWEEP_HZ, floor_db=DEEP_NULL_DB)[key]
        for mag, key in ((np.abs(rung["s11"]), "unaligned"), (np.abs(rung["s11"]), "aligned"),
                         (one_wire, "aligned")))
    return dict(
        one_wire_db=_db(one_wire),
        probe_radius_m=(rung["realized"]["probe_radius_m"], probe_radius),
        x_on_wire_ohm=float(np.interp(zr["ours"]["f0_hz"], ours_f, zin.imag)),
        own_wire_max_abs_delta_db=own_wire["max_abs_delta_db"],
        own_wire_worst_f_ghz=own_wire["f_at_max_hz"] / 1e9,
        resistance=zr, f0_pct=zr["f0_pct"],
        label=label, f_hz=ref_f, ref_db=ref_db, ours_db=solved["ours_db"],
        delta_db=solved["delta_db"], compared=solved["compared"],
        n_bins=int(ref_f.size), n_compared=solved["n_compared"],
        max_abs_delta_db=solved["max_abs_delta_db"],
        worst_index=solved["worst_index"],
        scale=zr["ref"]["f0_hz"] / zr["ours"]["f0_hz"],
        aligned_ours_db=aligned["ours_db"], aligned_delta_db=aligned["delta_db"],
        aligned_compared=aligned["compared"],
        aligned_n_compared=aligned["n_compared"],
        aligned_max_abs_delta_db=aligned["max_abs_delta_db"],
        aligned_worst_index=aligned["worst_index"],
        aligned_worst_f_ghz=aligned["f_at_max_hz"] / 1e9,
        ref_res=ref_res, our_res=our_res,
        res_pct=100.0 * (our_res["f"] - ref_res["f"]) / ref_res["f"],
    )


_MAX_TABLE_ROWS = 90


def _print_comparison(c: dict) -> None:
    r, o, z = c["ref_res"], c["our_res"], c["resistance"]
    zo, zf = z["ours"], z["ref"]
    print(f"  --- {c['label']} ---")
    print(f"    resonance f0 = the Re(Zin) peak (judged, bar {FREQ_BAR*100:.0f} %): "
          f"rfx {zo['f0_hz']/1e9:.6f} GHz vs reference {zf['f0_hz']/1e9:.6f} GHz -> "
          f"{z['f0_pct']:+.3f} % — both by refined_remax (largest Re(Zin) bin in "
          f"{RESONANCE_BAND_HZ[0]/1e9:.4f}–{RESONANCE_BAND_HZ[1]/1e9:.4f} GHz, "
          f"parabola vertex; sub-bin shifts {zo['sub_bin_shift']:+.3f} / "
          f"{zf['sub_bin_shift']:+.3f})")
    print(f"    input resistance R(f0) (judged, bar {z['bar']*100:g} %): rfx "
          f"{z['r_ours_ohm']:.3f} Ω vs reference {z['r_ref_ohm']:.3f} Ω -> "
          f"{100.0*(z['r_ours_ohm']-z['r_ref_ohm'])/z['r_ref_ohm']:+.3f} % "
          f"(|Δ| {z['rel']*100:.3f} %)")
    own, wire = (1e6 * a for a in c["probe_radius_m"])
    print(f"    X(f0) (reported): rfx {z['x_ours_ohm']:+.2f} Ω on its own wire of {own:.1f} µm, "
          f"{c['x_on_wire_ohm']:+.2f} Ω on the reference's {wire:.1f} µm vs {z['x_ref_ohm']:+.2f} Ω")
    print(f"    |S11| minimum (position judged): rfx {o['f']/1e9:.5f} GHz vs {r['f']/1e9:.5f} "
          f"GHz -> {c['res_pct']:+.3f} %; depth rfx {o['depth_db']:.2f} dB vs "
          f"{r['depth_db']:.2f} dB")
    print(f"    −10 dB band edges (reported): rfx {o['f_lo_10db']/1e9:.4f} – "
          f"{o['f_hi_10db']/1e9:.4f} GHz ({o['bw_10db']/1e6:.1f} MHz) vs "
          f"{r['f_lo_10db']/1e9:.4f} – {r['f_hi_10db']/1e9:.4f} GHz "
          f"({r['bw_10db']/1e6:.1f} MHz)")
    print(f"    |S11| as solved (reported): dB compared at {c['n_compared']} of the record's {c['n_bins']} "
          f"bins, {SWEEP_HZ[0]/1e9:.1f}–{SWEEP_HZ[1]/1e9:.1f} GHz (both curves above "
          f"{DEEP_NULL_DB:.0f} dB); max |ΔdB| = {c['max_abs_delta_db']:.3f} dB"
          + (f" at {c['f_hz'][c['worst_index']]/1e9:.4f} GHz"
             if c["worst_index"] >= 0 else ""))
    print(f"    |S11| aligned, each solver on its own wire (reported): max |ΔdB| = "
          f"{c['own_wire_max_abs_delta_db']:.3f} dB at {c['own_wire_worst_f_ghz']:.4f} GHz")
    print(f"    |S11| aligned, one wire (bar {MAG_BAR_DB:g} dB; rfx frequency axis × {c['scale']:.6f}, so "
          f"the two f0 coincide): dB compared at {c['aligned_n_compared']} of the "
          f"{c['n_bins']}; max |ΔdB| = {c['aligned_max_abs_delta_db']:.3f} dB at "
          f"{c['aligned_worst_f_ghz']:.4f} GHz")
    idx = np.arange(c["n_bins"])
    stride = max(1, int(np.ceil(idx.size / _MAX_TABLE_ROWS)))
    shown = set(idx[::stride].tolist())
    for worst in (c["worst_index"], c["aligned_worst_index"]):
        if worst >= 0:
            shown.add(worst)
    shown.update((r["index"], o["index"], zf["index"], zo["index"]))
    print(f"    (table printed every {stride} bins, plus the two |S11| minimum bins, "
          "the two Re(Zin) peak bins and "
          "the worst compared bin marked * as solved and ^ aligned, # both)")
    print("    f_GHz, ref_dB, rfx_dB, delta_dB, compared, "
          "rfx_aligned_dB, delta_aligned_dB, compared_aligned")
    for i in sorted(shown):
        worst_solved = i == c["worst_index"]
        worst_aligned = i == c["aligned_worst_index"]
        mark = ("#" if worst_solved and worst_aligned else
                "*" if worst_solved else "^" if worst_aligned else " ")
        print(f"     {mark}{c['f_hz'][i]/1e9:8.4f} {c['ref_db'][i]:10.3f} "
              f"{c['ours_db'][i]:10.3f} {c['delta_db'][i]:9.3f}  "
              f"{bool(c['compared'][i])!s:5} "
              f"{c['aligned_ours_db'][i]:10.3f} {c['aligned_delta_db'][i]:9.3f}  "
              f"{bool(c['aligned_compared'][i])}")


def _rungs() -> tuple[float, ...]:
    raw = os.environ.get("RFX_RT5880_PATCH_RUNGS", "").strip()
    if not raw:
        return LADDER_M
    return tuple(float(v) for v in raw.split(",") if v.strip())


def _reference_box_run(base: dict, dx: float, rec: dict) -> dict:
    """The larger box has the same CPML depth and contributes no verdict."""
    fr = reference_box_frame(dx, rec)
    print(f"\n  --- the openEMS record's box at dz = {dx*1e6:.3f} µm ---")
    print(f"  the same board in {fr.label}; box {fr.domain[0]*1e3:.3f} × "
          f"{fr.domain[1]*1e3:.3f} × {fr.domain[2]*1e3:.3f} mm instead of the "
          f"ladder's {DOMAIN_X_M*1e3:.3f} × {DOMAIN_Y_M*1e3:.3f} × "
          f"{DOMAIN_Z_M*1e3:.3f} mm; the absorber depth unchanged")
    other = run_rung(dx, fr)
    other_res = resonance(other["freqs_hz"], np.abs(other["s11"]), zin_from_s11(other["s11"]))
    other_rm = refined_remax(other["freqs_hz"], zin_from_s11(other["s11"]),
                             *RESONANCE_BAND_HZ)
    base_rm = base["remax"]
    f = np.asarray(base["freqs_hz"], dtype=float)
    a = _db(np.abs(base["s11"]))
    b = _db(np.abs(other["s11"]))
    keep = (a >= DEEP_NULL_DB) & (b >= DEEP_NULL_DB)
    d = b - a
    worst = int(np.argmax(np.where(keep, np.abs(d), -np.inf)))
    out = {
        "dx_m": dx, "frame": fr, "s11": other["s11"],
        "f0_hz": other_rm["f0_hz"], "r_ohm": other_rm["r_ohm"], "x_ohm": other_rm["x_ohm"],
        "f0_shift_pct": 100.0 * (other_rm["f0_hz"] - base_rm["f0_hz"]) / base_rm["f0_hz"],
        "r_shift_pct": 100.0 * (other_rm["r_ohm"] - base_rm["r_ohm"]) / base_rm["r_ohm"],
        "resonance_hz": other_res["f"], "depth_db": other_res["depth_db"],
        "zin": other_res["zin"], "bw_10db_hz": other_res["bw_10db"],
        "resonance_shift_pct": 100.0 * (other_res["f"] - base["resonance"]["f"])
                               / base["resonance"]["f"],
        "max_abs_delta_db": float(np.max(np.abs(d[keep]))), "n_compared": int(keep.sum()),
        "worst_f_hz": float(f[worst]), "n_cells": other["n_cells"],
        "wall_s": other["wall_s"], "settling_db": other["settling_db"],
    }
    print(f"  f0 (the Re(Zin) peak) {other_rm['f0_hz']/1e9:.6f} GHz, R "
          f"{other_rm['r_ohm']:.3f} Ω, X {other_rm['x_ohm']:+.3f} Ω in the record's box "
          f"vs {base_rm['f0_hz']/1e9:.6f} GHz, {base_rm['r_ohm']:.3f} Ω, "
          f"{base_rm['x_ohm']:+.3f} Ω in the ladder's: f0 {out['f0_shift_pct']:+.3f} %, "
          f"R {out['r_shift_pct']:+.3f} %")
    print(f"  |S11| minimum {other_res['f']/1e9:.6f} GHz ({other_res['depth_db']:.2f} dB, "
          f"−10 dB band {other_res['bw_10db']/1e6:.2f} MHz, Zin "
          f"{other_res['zin'].real:.2f}{other_res['zin'].imag:+.2f}j Ω) in the "
          f"record's box vs {base['resonance']['f']/1e9:.6f} GHz "
          f"({base['resonance']['depth_db']:.2f} dB) in the ladder's: "
          f"{out['resonance_shift_pct']:+.3f} %")
    print(f"  |S11|: max |Δ| = {out['max_abs_delta_db']:.3f} dB over "
          f"{out['n_compared']} of {f.size} bins where both curves are above "
          f"{DEEP_NULL_DB:.0f} dB; worst at {out['worst_f_hz']/1e9:.4f} GHz")
    print("    f_GHz, record's box |S11| dB, ladder box |S11| dB, Δ")
    for i in range(0, f.size, 10):
        print(f"      {f[i]/1e9:8.4f} {b[i]:10.3f} {a[i]:10.3f} {d[i]:8.3f}")
    return out


@pytest.mark.gpu
@pytest.mark.slow
def test_rt5880_patch_matches_the_openems_reference(tmp_path):
    """The mesh ladder, the convergence statement, then the comparison."""
    rungs = _rungs()
    print(f"\nThe RT/Duroid 5880 probe-fed patch — ladder "
          f"{[f'{d*1e6:.3f}µm' for d in rungs]}")
    print(f"  board: {L_PATCH*1e3:.2f} × {W_PATCH*1e3:.2f} mm patch on "
          f"{H_SUB*1e3:.3f} mm εr {EPS_R} tanδ {TAN_DELTA} (σ {SIGMA_SUB:.5e} S/m) over a "
          f"{GP_X*1e3:.1f} × {GP_Y*1e3:.1f} mm ground; 50 Ω probe "
          f"{FEED_OFFSET_X*1e3:+.5f} mm from the patch centre along x; box "
          f"{DOMAIN_X_M*1e3:.3f} × {DOMAIN_Y_M*1e3:.3f} × {DOMAIN_Z_M*1e3:.3f} mm "
          f"(ground edges {X_CLEARANCE_M*1e3:.3f} / {Y_CLEARANCE_M*1e3:.3f} mm clear "
          f"in x / y, {BELOW_GROUND_M*1e3:.3f} mm below the ground, "
          f"{ABOVE_PATCH_M*1e3:.3f} mm above the patch), CPML "
          f"{CPML_THICKNESS_H*H_SUB*1e3:.3f} mm deep outside it")

    openems = _load(_OPENEMS_JSON)
    judged_stage = openems[OPENEMS_JUDGED_STAGE]
    stages = openems["meta"]["stages"]

    results = []
    for dx in rungs:
        print(f"\n=== rung dz = {dx*1e6:.3f} µm ===")
        r = run_rung(dx)
        zin = zin_from_s11(r["s11"])
        r["resonance"] = res = resonance(r["freqs_hz"], np.abs(r["s11"]), zin)
        r["remax"] = rm = refined_remax(r["freqs_hz"], zin, *RESONANCE_BAND_HZ)
        r["remax_half_grid"] = hg = remax_half_grid_witness(r["freqs_hz"], zin,
                                                            *RESONANCE_BAND_HZ)
        r["s11_db"] = _db(np.abs(r["s11"]))
        print(f"  resonance f0 (the Re(Zin) peak) {rm['f0_hz']/1e9:.6f} GHz (bin "
              f"{rm['bin_f_hz']/1e9:.5f}, sub-bin shift {rm['sub_bin_shift']:+.3f}), "
              f"R {rm['r_ohm']:.3f} Ω, X {rm['x_ohm']:+.3f} Ω, flags {rm['flags']}; "
              f"half-grid estimates {[round(v/1e9, 6) for v in hg['f0_even_odd_hz']]} GHz "
              f"({hg['spread_bins']:.3f} bin apart, reported)")
        print(f"  |S11| minimum (position judged) {res['f']/1e9:.6f} GHz (bin "
              f"{res['bin_f']/1e9:.5f}, sub-bin shift {res['sub_bin_shift']:+.3f}), "
              f"depth {res['depth_db']:.3f} dB, −10 dB band {res['bw_10db']/1e6:.2f} MHz "
              f"({res['f_lo_10db']/1e9:.5f} – {res['f_hi_10db']/1e9:.5f} GHz), Zin "
              f"there {res['zin'].real:.2f}{res['zin'].imag:+.2f}j Ω")
        print("  |S11| on the record's grid — f_GHz, |S11| dB, Re Zin, Im Zin:")
        for f, a, z in zip(r["freqs_hz"], r["s11_db"], zin):
            print(f"    {f/1e9:8.4f} {a:10.4f} {z.real:10.3f} {z.imag:10.3f}")
        results.append(r)
        if len(results) == 1:
            ref_box = _reference_box_run(r, dx, openems)

    resonances = [r["remax"]["f0_hz"] for r in results]
    print("\n  mesh statement — f0 (the Re(Zin) peak) along the rfx ladder; the "
          "|S11| minimum beside it:")
    for r in results:
        print(f"    dz {r['dx_m']*1e6:8.3f} µm  f0 {r['remax']['f0_hz']/1e9:.6f} GHz  "
              f"R {r['remax']['r_ohm']:7.3f} Ω  X {r['remax']['x_ohm']:+7.3f} Ω  "
              f"|S11| min {r['resonance']['f']/1e9:.6f} GHz "
              f"{r['resonance']['depth_db']:7.2f} dB  {r['n_cells']} cells  "
              f"{r['n_steps']} steps  {r['wall_s']:.1f} s")
    mesh_stmt = mesh_statement(resonances, [f"{r['dx_m']*1e6:.3f}µm" for r in results])
    if len(resonances) >= 2:
        for (a, b), (ra, rb) in zip(zip(resonances, resonances[1:]),
                                    zip(results, results[1:])):
            print(f"    {ra['dx_m']*1e6:.3f} -> {rb['dx_m']*1e6:.3f} µm: "
                  f"{100.0*(b-a)/a:+.3f} %")
        print(f"    last two rungs differ by {mesh_stmt['last_two_pct']:.3f} % "
              f"(bar {LADDER_AGREEMENT*100:.0f} %)")
        print("    steps " + ", ".join(
            f"{p:+.3f} %" + (" (flat)" if fl else "")
            for p, fl in zip(mesh_stmt["steps_pct"], mesh_stmt["flat"]))
            + f" (flat when within {FLAT_STEP*100:.1f} %); monotone "
            f"{mesh_stmt['monotone']} -> {mesh_stmt['verdict']}")

    r_values = [r["remax"]["r_ohm"] for r in results]
    rung_labels = [f"{r['dx_m']*1e6:.3f}µm" for r in results]
    dip_stmt = mesh_statement([r["resonance"]["f"] for r in results], rung_labels)
    print(f"  |S11| minimum: {dip_stmt['verdict']} — {dip_stmt['reason']}")
    r_stmt = mesh_statement(r_values, rung_labels, flat_step=RESISTANCE_BAR / 10.0,
                            agreement=RESISTANCE_BAR, unit=("Ω", 1.0, 3))
    r_stmt_freq_bars = mesh_statement(r_values, rung_labels, unit=("Ω", 1.0, 3))
    print("\n  mesh statement — R(f0) along the rfx ladder (R's bars: flat within "
          f"{RESISTANCE_BAR/10*100:.1f} %, last two within {RESISTANCE_BAR*100:.0f} %):")
    print(f"    {r_stmt['verdict']} — {r_stmt['reason']}")
    print(f"    with the frequency's bars ({FLAT_STEP*100:.1f} % / "
          f"{LADDER_AGREEMENT*100:.0f} %), reported only: {r_stmt_freq_bars['verdict']} "
          f"— {r_stmt_freq_bars['reason']}")

    print("\n  the openEMS record's own mesh statement:")
    ref_res = []
    for name in OPENEMS_MESH_STATEMENT_STAGES + (OPENEMS_JUDGED_STAGE,):
        st = openems[name]
        ms = stages[name]
        f, mag, zin = _stage_curve(st)
        rr = resonance(f, mag, zin)
        rx = refined_remax(f, zin, *RESONANCE_BAND_HZ)
        ref_res.append(rx["f0_hz"])
        print(f"    {name:15s} factor {ms['resolution_factor']:.4f}  "
              f"{ms['mesh_realized']['substrate_z_cells_realized']} substrate cells  "
              f"{ms['mesh_realized']['n_cells']:9d} cells  f0 {rx['f0_hz']/1e9:.6f} GHz "
              f"R {rx['r_ohm']:.3f} Ω X {rx['x_ohm']:+.3f} Ω;  |S11| minimum "
              f"{rr['f']/1e9:.6f} GHz  {rr['depth_db']:7.2f} dB  −10 dB band "
              f"{rr['bw_10db']/1e6:.1f} MHz  Zin {rr['zin'].real:.2f}"
              f"{rr['zin'].imag:+.2f}j Ω  end energy "
              f"{ms['solver_run']['final_energy_db']:.2f} dB")
    print(f"    f0 coarse -> mid {100.0*(ref_res[1]-ref_res[0])/ref_res[0]:+.3f} %, "
          f"mid -> fine {100.0*(ref_res[2]-ref_res[1])/ref_res[1]:+.3f} %")

    partial = tuple(rungs) != LADDER_M

    finest = results[-1]
    comparisons = [_compare(f"openEMS {OPENEMS_JUDGED_STAGE}", r, judged_stage,
                            _record_probe_radius(stages[OPENEMS_JUDGED_STAGE])) for r in results]
    for rung, c in zip(results, comparisons):
        print(f"  h/{round(H_SUB/rung['dx_m'])} against {OPENEMS_JUDGED_STAGE}: "
              f"dip shift {c['res_pct']:+.3f} %, max aligned |ΔdB| on one wire "
              f"{c['aligned_max_abs_delta_db']:.3f} over {c['aligned_n_compared']} bins "
              f"(each on its own wire {c['own_wire_max_abs_delta_db']:.3f})")
    print("\n  openEMS (judged)")
    fine = comparisons[-1]
    _print_comparison(fine)
    for name in OPENEMS_MESH_STATEMENT_STAGES:
        _print_comparison(_compare(
            f"openEMS {name} ({stages[name]['mesh_realized']['substrate_z_cells_realized']}"
            " substrate cells) — the reference's own mesh statement, reported",
            finest, openems[name], _record_probe_radius(stages[name])))

    fig_path = _write_figure(results, comparisons, openems, tmp_path)
    print(f"\n  figure: {fig_path}")
    print(f"  the openEMS record's box at {ref_box['dx_m']*1e6:.3f} µm: f0 "
          f"{ref_box['f0_hz']/1e9:.6f} GHz, {ref_box['f0_shift_pct']:+.3f} %, R "
          f"{ref_box['r_ohm']:.3f} Ω ({ref_box['r_shift_pct']:+.3f} %); |S11| minimum "
          f"{ref_box['resonance_hz']/1e9:.6f} GHz, "
          f"{ref_box['resonance_shift_pct']:+.3f} % against the ladder box at the "
          f"same cell; |S11| up to {ref_box['max_abs_delta_db']:.3f} dB apart "
          f"({ref_box['n_cells']} cells, {ref_box['wall_s']:.1f} s) — reported, "
          "not judged")

    if partial:
        pytest.skip(
            "RFX_RT5880_PATCH_RUNGS restricted the ladder to "
            f"{[f'{d*1e6:.3f}µm' for d in rungs]}; f0 (the Re(Zin) peak) reads "
            f"{[f'{f/1e9:.6f} GHz' for f in resonances]}. A partial ladder shows no "
            "convergence trend, so the distances above are a diagnostic and this "
            "run states no verdict.")

    for statement in (mesh_stmt, r_stmt, dip_stmt):
        assert statement["verdict"] == CONVERGED, statement["reason"]
    assert abs(fine["f0_pct"]) < FREQ_BAR * 100, f"f0 shift {fine['f0_pct']:+.3f} %"
    assert abs(fine["res_pct"]) < FREQ_BAR * 100, f"|S11| dip shift {fine['res_pct']:+.3f} %"
    zr = fine["resistance"]
    assert zr["passed"], f"R(f0) differs by {zr['rel']*100:.3f} %"
    for rung, c in zip(results, comparisons):
        assert c["aligned_n_compared"] > 0
        assert c["aligned_max_abs_delta_db"] <= MAG_BAR_DB, (
            f"h/{round(H_SUB/rung['dx_m'])}: aligned |S11| on one probe wire differs by "
            f"{c['aligned_max_abs_delta_db']:.3f} dB at {c['aligned_worst_f_ghz']:.6f} GHz")
        assert c["x_on_wire_ohm"] * c["resistance"]["x_ref_ohm"] > 0, "the reactance has the other sign"


def _write_figure(results, comparisons, openems, tmp_path) -> Path:
    """Left: |S11| as solved, each mesh with its own probe wire. Right: every curve on the wire of the judged record."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir = os.environ.get("RFX_CROSSVAL_FIG_DIR")
    directory = Path(out_dir) if out_dir else Path(tmp_path)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "rt5880_patch.png"

    stage = openems[OPENEMS_JUDGED_STAGE]
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.9), sharex=True, sharey=True)
    for ax, title in zip(axes, ("each mesh with its own probe wire", "one probe wire in all")):
        ax.plot(stage["freqs_ghz"], _db(stage["s11_mag"]), "-", lw=2.4, color="0.65",
                label="openEMS, finest mesh")
        ax.set(title=title, xlabel="Frequency (GHz), as solved", xlim=(2.2, 2.5), ylim=(-26, 1))
        ax.grid(True, alpha=0.3)
    for style, r, c in zip((":", "--", "-"), results, comparisons):
        f = np.asarray(r["freqs_hz"]) / 1e9
        for ax, curve in zip(axes, (r["s11_db"], c["one_wire_db"])):
            ax.plot(f, curve, style, lw=1.2, color="tab:blue",
                    label=f"rfx, {round(H_SUB / r['dx_m'])} cells in the board")
    axes[0].set_ylabel("|S11| (dB)")
    axes[1].legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def test_the_lattice_builds_the_declared_board_on_every_rung():
    """Every rung places both sheets and the probe and passes preflight."""
    for dx in LADDER_M:
        _checked_board(build(dx), dx)


def test_assert_realized_catches_each_mutation():
    """Incorrect metal edges, stack, registration or probe contact invalidate the board."""
    dx = DX_COARSEST_M
    shifted = FRAME._replace(cx=FRAME.cx + dx)
    slab = _substrate_box()
    trimmed = Box(slab.corner_lo, (slab.corner_hi[0] - dx, *slab.corner_hi[1:]))
    cases = (
        (dict(uniform=True), "solved patch dimensions"),
        (dict(edge_offset=0.0), "solved patch dimensions"),
        (dict(patch=_patch_box(extra_thickness=dx)), "two PEC sheets"),
        (dict(ground=_ground_box(z=FRAME.z_ground - dx)), "ground sheet's wall plane"),
        (dict(extent=H_SUB - dx), "probe must span"),
        (dict(patch=_patch_box(x_hi_trim=dx)), "solved patch dimensions"),
        (dict(substrate=trimmed), "incomplete substrate"),
        (dict(short=True), "probe shorted"),
        (dict(ground=_ground_box(shifted), substrate=_substrate_box(shifted)), "solved ground"),
        (dict(substrate=_substrate_box(FRAME._replace(cy=FRAME.cy + dx))), "substrate"),
    )
    for mutation, message in cases:
        with pytest.raises(AssertionError, match=message):
            assert_realized(build(dx, **mutation), dx)


def test_a_probe_off_its_declared_node_is_refused():
    """The old −9 mm feed occupies another column at h/8."""
    dx = LADDER_M[1]
    with pytest.raises(AssertionError, match="probe offset"):
        assert_realized(build(dx, feed_offset=-9e-3), dx)


def _record_board(rec: dict, stage: str) -> dict:
    """The Stage B drawing, materials, feed and absorber in the record's frame."""
    st = rec["meta"]["stages"][stage]
    stand_in = st["plan_estimate"]["stand_in"]
    mm = stand_in["unit"]
    sub = stand_in["materials"]["sub"]
    (port,) = stand_in["ports"]
    edges = st["geometry_realized"]["patch_edges"]
    rows = {r["what"]: r for r in st["line_check"]["rows"]}
    assert all(rows[f"ground {axis}{side} edge"]["exact"] for axis in "xy" for side in "+-")
    f0 = float(stand_in["excite"][0])
    x_lo, x_hi = (edges[k]["declared_mm"] * mm for k in ("patch_x_lo", "patch_x_hi"))
    y_lo, y_hi = (edges[k]["declared_mm"] * mm for k in ("patch_y_lo", "patch_y_hi"))
    feed_x, feed_y = (v * mm for v in st["geometry_realized"]["feed"]["declared_xy_mm"])
    z_ground = rows["ground plane, z = 0"]["declared_mm"] * mm
    z_patch = rows["patch plane, z = h"]["declared_mm"] * mm
    return {
        "eps_r": float(sub["epsilon"]),
        "kappa": float(sub["kappa"]),
        "f0_hz": f0,
        "tan_delta": float(sub["kappa"]) / (2.0 * math.pi * f0 * EPS0 * float(sub["epsilon"])),
        "h": z_patch - z_ground,
        "l_patch": x_hi - x_lo,
        "w_patch": y_hi - y_lo,
        "gp_x": (rows["ground x+ edge"]["declared_mm"]
                 - rows["ground x- edge"]["declared_mm"]) * mm,
        "gp_y": (rows["ground y+ edge"]["declared_mm"]
                 - rows["ground y- edge"]["declared_mm"]) * mm,
        "feed_offset": (feed_x - 0.5 * (x_lo + x_hi), feed_y - 0.5 * (y_lo + y_hi)),
        "port_r": float(port["R"]),
        "port_direction": port["direction"],
        "port_xy": (port["start"][0] * mm, port["start"][1] * mm),
        "port_z": (port["start"][2] * mm, port["stop"][2] * mm),
        "z_planes": (z_ground, z_patch),
        "absorber_faces_mm": {a: (st["geometry_realized"]["pml"]["faces"][a]["inner_face_lo_mm"],
                                  st["geometry_realized"]["pml"]["faces"][a]["inner_face_hi_mm"])
                              for a in "xyz"},
    }


def test_the_board_is_the_openems_record_s_board():
    """Each frozen Stage B mesh brackets the same drawn board."""
    rec = _load(_OPENEMS_JSON)
    for stage in OPENEMS_MESH_STATEMENT_STAGES + (OPENEMS_JUDGED_STAGE,):
        b = _record_board(rec, stage)
        mesh = rec["meta"]["stages"][stage]
        for key, edge in mesh["geometry_realized"]["patch_edges"].items():
            axis, side = key.split("_")[1:]
            sign = 1 if side == "hi" else -1
            lines = mesh["edge_table_realized"][f"patch {axis}{'+' if sign > 0 else '-'}"]
            distances = sign * (np.asarray(lines) - edge["declared_mm"])
            inside, outside = -max(distances[distances < 0]), min(distances[distances > 0])
            assert inside / (inside + outside) == pytest.approx(1 / 3, abs=1e-12)
        print(f"\n  {stage}: εr {b['eps_r']}, kappa {b['kappa']:.6e} S/m at f0 "
              f"{b['f0_hz']/1e9:.2f} GHz (tanδ {b['tan_delta']:.6g}), h "
              f"{b['h']*1e3:.3f} mm, patch {b['l_patch']*1e3:.3f} × "
              f"{b['w_patch']*1e3:.3f} mm, ground {b['gp_x']*1e3:.3f} × "
              f"{b['gp_y']*1e3:.3f} mm, probe offset ({b['feed_offset'][0]*1e3:+.3f}, "
              f"{b['feed_offset'][1]*1e3:+.3f}) mm spanning z {b['port_z'][0]*1e3:.3f} "
              f"-> {b['port_z'][1]*1e3:.3f} mm, port {b['port_r']:.1f} Ω")
        assert EPS_R == b["eps_r"], (stage, EPS_R, b["eps_r"])
        assert TAN_DELTA == pytest.approx(b["tan_delta"], rel=1e-9), (stage, TAN_DELTA)
        assert SIGMA_SUB == pytest.approx(b["kappa"], rel=1e-12), (stage, SIGMA_SUB)
        assert H_SUB == pytest.approx(b["h"], abs=1e-12), (stage, H_SUB)
        assert L_PATCH == pytest.approx(b["l_patch"], abs=1e-12), (stage, L_PATCH)
        assert W_PATCH == pytest.approx(b["w_patch"], abs=1e-12), (stage, W_PATCH)
        assert GP_X == pytest.approx(b["gp_x"], abs=1e-12), (stage, GP_X)
        assert GP_Y == pytest.approx(b["gp_y"], abs=1e-12), (stage, GP_Y)
        assert FEED_OFFSET_X == pytest.approx(b["feed_offset"][0], abs=1e-12), (
            stage, FEED_OFFSET_X, b["feed_offset"])
        assert b["feed_offset"][1] == pytest.approx(0.0, abs=1e-12), stage
        assert b["port_xy"] == pytest.approx((b["feed_offset"][0], b["feed_offset"][1]),
                                             abs=1e-12), stage
        assert b["port_direction"] == "z"
        assert b["port_z"] == pytest.approx(b["z_planes"], abs=1e-12), (
            f"{stage}: the record's port spans z {b['port_z']}, its metal planes "
            f"are {b['z_planes']}")
        assert PORT_IMPEDANCE_OHM == b["port_r"], (stage, PORT_IMPEDANCE_OHM)

    b = _record_board(rec, OPENEMS_JUDGED_STAGE)
    dx = DX_COARSEST_M
    g = assert_realized(build(dx), dx)
    assert g["probe_impedance_ohm"] == b["port_r"]
    assert g["substrate_cells"] * dx == pytest.approx(b["h"], abs=1e-12)
    for name, want in (("patch", (b["l_patch"], b["w_patch"])),
                       ("ground", (b["gp_x"], b["gp_y"]))):
        assert g[name]["solved_m"] == pytest.approx(want, abs=SPAN_REALIZED_TOL_M)
    assert g["probe_offset_from_patch_centre_m"] == pytest.approx(
        b["feed_offset"], abs=PROBE_REALIZED_TOL_M)

    fr = reference_box_frame(dx, rec)
    faces = b["absorber_faces_mm"]
    got_faces = {
        "x": (-fr.cx, fr.domain[0] - fr.cx),
        "y": (-fr.cy, fr.domain[1] - fr.cy),
        "z": (-fr.z_ground, fr.domain[2] - fr.z_ground),
    }
    print(f"  reference-box frame at h/4: {fr.label}")
    for axis in "xyz":
        for got, want in zip(got_faces[axis], faces[axis]):
            assert abs(got - want * 1e-3) <= 0.5 * dx + 1e-12, (axis, got, want)


def test_the_reference_file_is_what_the_provenance_says():
    """The frozen reference, reproduce gate and spectral estimators retain their pins."""
    rec = _load(_OPENEMS_JSON)
    meta = rec["meta"]

    assert meta["tool"] == "openEMS"
    assert meta["openems"]["version"] == "0.37.0"
    assert meta["ci_runs_this"] is False
    assert rec["run_id"] == "369367264675"
    assert meta["rfx_commit"] == "be0a84a9629914d8d0a3d3ece7a9f2f0b67f607b"
    assert meta["rfx_openems_commit"] == "5b423bdfe0c84064cf9028167bb759007c33b182"
    assert hashlib.sha256(meta["rfx_openems_image"].encode()).hexdigest() == (
        "19d1f92291b72172fd9a5e47d4ff1f60305f19fefd08866cef763457b8e455ba")
    assert meta["record_complete"] is True
    assert meta["stages_completed"] == ["stage_a", "stage_b_coarse", "stage_b_mid",
                                        "stage_b_fine"]
    assert meta["produced_by"] == "tests/crossval/rt5880_patch/reference/make_openems_reference.py"

    gate = meta["stage_a_gate"]
    assert gate["passed"] is True
    assert gate["documented_f_hz"] == pytest.approx(2.430e9)
    assert gate["measured_f_hz"] == pytest.approx(2.43303e9, abs=1e4)
    assert gate["window_rel"] == 0.01
    assert "not a measurement of this board" in meta["stage_a_is"]
    assert meta["stage_a_tutorial"]["sha256"] == (
        "33017faa27dc22134fe56964b5cb56623c4043916df01921f27ee54ad1b6a79a")

    assert meta["tl_model_tm010_hz"] == pytest.approx(F_TM010_TL_MODEL_HZ, rel=1e-15)
    assert tuple(meta["resonance_band_ghz"]) == pytest.approx(
        (RESONANCE_BAND_HZ[0] / 1e9, RESONANCE_BAND_HZ[1] / 1e9), rel=1e-12)
    assert meta["boundary"] == ["PML_8"] * 6

    rungs = ("stage_b_coarse", "stage_b_mid", "stage_b_fine")
    stages = meta["stages"]
    assert [stages[n]["mesh_realized"]["substrate_z_cells_realized"] for n in rungs] == [4, 6, 8]
    factors = [stages[n]["resolution_factor"] for n in rungs]
    assert factors == pytest.approx([1.0, 2.0 ** -0.5, 0.5], rel=1e-12)
    for n in rungs:
        assert stages[n]["end_criteria_reached"] is True
        assert stages[n]["mesh_realized"]["substrate_top_on_a_line"] is True
        assert stages[n]["geometry_realized"]["feed"]["dx_mm"] == 0.0
        assert stages[n]["geometry_realized"]["stack"]["substrate_z_cells"] == (
            stages[n]["mesh_realized"]["substrate_z_cells_realized"])

    frozen = {
        "stage_b_coarse": (2.3502478870603607, -28.710297676700577, 70.51488407755357),
        "stage_b_mid": (2.3565745658798134, -24.418950147988795, 68.74919698934035),
        "stage_b_fine": (2.359061319234132, -20.58337699975389, 65.17136229823394),
    }
    for n in rungs:
        st = rec[n]
        f, mag, zin = _stage_curve(st)
        assert f.size == N_FREQS
        for key in ("s11_re", "s11_im", "s11_mag", "s11_deg", "zin_re_ohm",
                    "zin_im_ohm", "s11_power"):
            assert len(st[key]) == N_FREQS, (n, key)
        assert f == pytest.approx(FREQS_HZ, rel=1e-12)
        assert tuple(st["witness_band_ghz"]) == (1.6, 3.4)
        assert st["passivity_tol"] == 1.05
        assert st["max_s11_power_band"] == pytest.approx(float(np.max(mag ** 2)), abs=1e-9)
        assert st["max_s11_power_band"] <= st["passivity_tol"]

        got = resonance(f, mag, zin)
        want = st["resonance"]
        print(f"  openEMS {n}: estimator {got['f']/1e9:.6f} GHz vs record "
              f"{want['refined_f_ghz']:.6f} GHz, depth {got['depth_db']:.4f} vs "
              f"{want['depth_db']:.4f} dB, −10 dB band {got['bw_10db']/1e6:.3f} vs "
              f"{want['band_minus10db']['width_mhz']:.3f} MHz, Zin "
              f"{got['zin'].real:.3f}{got['zin'].imag:+.3f}j vs "
              f"{want['zin_at_refined_ohm']['re']:.3f}"
              f"{want['zin_at_refined_ohm']['im']:+.3f}j Ω")
        assert got["f"] == pytest.approx(want["refined_f_ghz"] * 1e9, abs=1e3)
        assert got["depth_db"] == pytest.approx(want["depth_db"], abs=1e-9)
        assert got["bw_10db"] == pytest.approx(want["band_minus10db"]["width_mhz"] * 1e6,
                                               abs=1e3)
        assert got["zin"].real == pytest.approx(want["zin_at_refined_ohm"]["re"], abs=1e-6)
        assert got["zin"].imag == pytest.approx(want["zin_at_refined_ohm"]["im"], abs=1e-6)
        rx = refined_remax(f, zin, *RESONANCE_BAND_HZ)
        print(f"  openEMS {n}: f0 (the Re(Zin) peak) {rx['f0_hz']/1e9:.6f} GHz, R "
              f"{rx['r_ohm']:.3f} Ω, X {rx['x_ohm']:+.3f} Ω, flags {rx['flags']}")
        assert rx["flags"] == []
        if n == OPENEMS_JUDGED_STAGE:
            assert rx["f0_hz"] == pytest.approx(2.319490e9, abs=1e3)
            assert rx["r_ohm"] == pytest.approx(73.457, abs=1e-3)
            assert rx["x_ohm"] == pytest.approx(42.95, abs=1e-2)
        f_frozen, depth_frozen, bw_frozen = frozen[n]
        assert want["refined_f_ghz"] == pytest.approx(f_frozen, abs=1e-12)
        assert want["depth_db"] == pytest.approx(depth_frozen, abs=1e-9)
        assert want["band_minus10db"]["width_mhz"] == pytest.approx(bw_frozen, abs=1e-9)
