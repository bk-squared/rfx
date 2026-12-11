from __future__ import annotations

import functools

import math

import numpy as np

import jax.numpy as jnp

from rfx.api import Simulation

from rfx.sources.sources import GaussianPulse

from rfx.sources.coaxial_port import (
    PTFE_EPS_R,
    SHELL_THICKNESS_M,
    coaxial_tem_characteristic_impedance,
    stamp_coaxial_annular_resistor,
    stamp_coaxial_line,
    stamp_coaxial_short_plane,
)

C0 = 299792458.0

DOMAIN_TWOPORT = (0.008, 0.008, 0.060)

DOMAIN_ONEPORT = (0.008, 0.008, 0.040)

FREQ_MAX = 40.0e9

CPML_LAYERS = 16

F_LO, F_HI, N_FREQS = 4.0e9, 12.0e9, 81

FREQS = np.linspace(F_LO, F_HI, N_FREQS)

TWO_PORT_DUTS = ("bead", "thru")

ONE_PORT_DUTS = ("short", "open", "r25", "r100")

DUTS = TWO_PORT_DUTS + ONE_PORT_DUTS

ONE_PORT_LOAD_OHM = {"r25": 25.0, "r100": 100.0}

DRIVES = {
    "fixture": dict(f0=8.0e9, bandwidth=1.2),
    "wide": dict(f0=8.0e9, bandwidth=1.6),
}

DEFAULT_DRIVE = "fixture"

PROBE_COUNT = 12

PROBE_START_CELLS = 8

PROBE_SPACING_CELLS = 4

DUT_OFFSET_CELLS = 4

BEAD_EPS_SCALE = 4.0

BEAD_ANNULUS_WIDTHS = 4

BEAD_MASK_VARIANTS = ("full_cross_section", "annulus_only")

BEAD_MASK = "full_cross_section"

def _c(a) -> dict:
    """A complex array as JSON: real and imaginary parts, plus its shape."""
    arr = np.asarray(a)
    return {"shape": list(arr.shape),
            "real": np.real(arr).astype(float).tolist(),
            "imag": np.imag(arr).astype(float).tolist()}

def settling_witness(res) -> dict:
    """The ring-down witness, and whether this call produced one at all.

    ``compute_coaxial_two_port`` computes ``settling_db`` from a concrete time
    series and SKIPS it whenever ``eps_scale`` is given (it cannot read a traced
    array back), so every bead record leaves it NaN; the one-port result carries
    no ``settling_db`` field at all. Where the energy witness is absent the
    contract admits one substitute — record-length invariance, measured by the
    doubled-record arms this driver submits beside the claims rung — so the
    absence is recorded here rather than papered over with the thru's value.
    """
    raw = getattr(res, "settling_db", None)
    if raw is None:
        return {"settling_db": None, "has_energy_witness": False,
                "why": "this lane's result carries no settling_db field"}
    arr = np.asarray(raw, dtype=float)
    finite = bool(np.all(np.isfinite(arr)))
    return {
        "settling_db": [None if not np.isfinite(v) else float(v) for v in np.atleast_1d(arr)],
        "has_energy_witness": finite,
        "why": None if finite else (
            "settling_db is NaN: compute_coaxial_two_port skips the ring-down "
            "witness on the eps_scale path, which every bead record takes"),
    }

def dx_of(rung: int) -> float:
    """The cell size a rung names: ``(outer - pin) / rung``, read from the
    port's own radii rather than from a number written here."""
    a, b = port_radii()
    return (b - a) / float(rung)

@functools.lru_cache(maxsize=None)
def port_radii() -> tuple[float, float]:
    """The registered port's radii, read from the API's own defaults."""
    sim = Simulation(freq_max=FREQ_MAX, domain=DOMAIN_TWOPORT, boundary="cpml")
    sim.add_coaxial_port((0.004, 0.004, 0.020), face="top", pin_length=5.0e-3)
    p = sim._coaxial_ports[0]
    return float(p.pin_radius), float(p.outer_radius)

def bead_length_m() -> float:
    """The bead's declared length: ``BEAD_ANNULUS_WIDTHS`` annulus widths, read
    from the port's own radii, so it is ``BEAD_ANNULUS_WIDTHS * rung`` cells at
    every rung by construction."""
    a, b = port_radii()
    return BEAD_ANNULUS_WIDTHS * (b - a)

def build_sim(rung: int, dut: str, *, drive: str = DEFAULT_DRIVE,
              domain: tuple[float, float, float] | None = None) -> Simulation:
    """The committed coax fixture at one cell size.

    The two lanes use their own fixture's z extent; ``domain`` overrides it for
    the AD stages, whose reduced board is recorded with the measurement.
    """
    if dut not in DUTS:
        raise ValueError(f"unknown dut {dut!r}; expected one of {DUTS}")
    if domain is None:
        domain = DOMAIN_TWOPORT if dut in TWO_PORT_DUTS else DOMAIN_ONEPORT
    dx = dx_of(rung)
    sim = Simulation(freq_max=FREQ_MAX, domain=domain, boundary="cpml",
                     cpml_layers=CPML_LAYERS, dx=dx)
    sim.add_coaxial_port((domain[0] / 2.0, domain[1] / 2.0, domain[2] / 2.0),
                         face="top", pin_length=5.0e-3,
                         waveform=GaussianPulse(**DRIVES[drive]))
    return sim

def declared(rung: int, dut: str,
             domain: tuple[float, float, float] | None = None) -> dict:
    a, b = port_radii()
    dx = dx_of(rung)
    if domain is None:
        domain = DOMAIN_TWOPORT if dut in TWO_PORT_DUTS else DOMAIN_ONEPORT
    z_tem = coaxial_tem_characteristic_impedance(a, b)
    rec = {
        "dut": dut,
        "lane": "two_port" if dut in TWO_PORT_DUTS else "one_port",
        "rung_annulus_cells": rung,
        "dx_m": dx,
        "dx_um": dx * 1e6,
        "domain_m": list(domain),
        "freq_max_hz": FREQ_MAX,
        "cpml_layers": CPML_LAYERS,
        "pin_radius_m": a,
        "outer_radius_m": b,
        "annulus_m": b - a,
        "annulus_cells": (b - a) / dx,
        "fill_eps_r": float(PTFE_EPS_R),
        "z_tem_ohm": z_tem,
        "probe_count": PROBE_COUNT,
        "probe_start_cells": PROBE_START_CELLS,
        "probe_spacing_cells": PROBE_SPACING_CELLS,
        "freqs_hz": [F_LO, F_HI, N_FREQS],
    }
    if dut == "bead":
        rec.update({
            "bead_eps_scale": BEAD_EPS_SCALE,
            "bead_length_m": bead_length_m(),
            "bead_length_annulus_widths": BEAD_ANNULUS_WIDTHS,
            "bead_cells": bead_length_m() / dx,
            "bead_mask": BEAD_MASK,
            "bead_fill_eps_r": float(PTFE_EPS_R) * BEAD_EPS_SCALE,
            "bead_z_tem_ohm": coaxial_tem_characteristic_impedance(
                a, b, float(PTFE_EPS_R) * BEAD_EPS_SCALE),
        })
    if dut in ONE_PORT_LOAD_OHM:
        rec["dut_impedance_ohm"] = ONE_PORT_LOAD_OHM[dut]
    return rec

def axial_layout(grid, lane: str, probes: tuple[int, int, int] | None = None, *,
                 dut_offset_cells: int = DUT_OFFSET_CELLS) -> dict:
    """The feed / source / probe indices the extractor derives internally.

    ``probes`` is ``(count, start_cells, spacing_cells)``; the AD stages pass
    their own reduced ladder, everything else takes the lane's defaults.
    ``dut_offset_cells`` is the one-port lane's keyword of the same name.
    """
    count, start, spacing = probes or (PROBE_COUNT, PROBE_START_CELLS,
                                       PROBE_SPACING_CELLS)
    nz = int(grid.shape[2])
    pad_lo, pad_hi = int(grid.pad_z_lo), int(grid.pad_z_hi)
    if lane == "two_port":
        z_hi_coax_top = nz - pad_hi - 2
        z_feed_top = z_hi_coax_top - 1
        z_src_top = z_hi_coax_top - 3
        z_lo_coax_bot = pad_lo + 2
        z_feed_bot = z_lo_coax_bot + 1
        z_src_bot = z_lo_coax_bot + 3
        probes_top = sorted(z_src_top - start - spacing * k for k in range(count))
        probes_bot = sorted(z_src_bot + start + spacing * k for k in range(count))
        return {
            "lane": lane, "nz": nz, "pad_z_lo": pad_lo, "pad_z_hi": pad_hi,
            "z_lo_coax": z_lo_coax_bot, "z_hi_coax": z_hi_coax_top,
            "z_feed_bot": z_feed_bot, "z_feed_top": z_feed_top,
            "z_src_bot": z_src_bot, "z_src_top": z_src_top,
            "probes_bot": probes_bot, "probes_top": probes_top,
            "probe_gap_cells": probes_top[0] - probes_bot[-1],
        }
    z_dut = pad_lo + int(dut_offset_cells)
    z_hi_coax = nz - pad_hi - 2
    z_feed = z_hi_coax - 1
    z_src = z_hi_coax - 3
    probe_z = [z_dut + start + spacing * k for k in range(count)]
    return {
        "lane": lane, "nz": nz, "pad_z_lo": pad_lo, "pad_z_hi": pad_hi,
        "z_dut": z_dut, "z_hi_coax": z_hi_coax, "z_feed": z_feed, "z_src": z_src,
        "probes": probe_z,
    }

def bead_indices(layout: dict, dx: float, *, shift_cells: int = 0) -> tuple[int, int]:
    """The bead's [start, stop) axial cell indices: ``round(6 mm / dx)`` cells
    centred between the two probe arrays, translated by ``shift_cells``."""
    n_bead = int(round(bead_length_m() / dx))
    if n_bead < 1:
        raise RuntimeError(f"the bead rounds to {n_bead} cells at dx = {dx:.6g} m")
    mid = 0.5 * (layout["probes_bot"][-1] + layout["probes_top"][0])
    z0 = int(round(mid - 0.5 * n_bead)) + int(shift_cells)
    return z0, z0 + n_bead

def wall_thickness(grid, center_xy, b: float) -> dict:
    """The outer wall's realized thickness, replicated from the stamper's rule.

    ``stamp_coaxial_line`` puts the wall's INNER face at the declared ``b`` and
    grows it outward by ``SHELL_THICKNESS_M``, clamped so that one cell of
    clearance is kept to the nearest absorbing face (PEC inside a CPML pad
    diverges). The arithmetic is replicated here rather than imported so the
    realized-geometry record has a second opinion; the mask the stamper
    returns is compared against it cell for cell in ``realized_geometry``.
    """
    dx = float(grid.dx)
    cx, cy = float(center_xy[0]), float(center_xy[1])
    nx, ny = int(grid.shape[0]), int(grid.shape[1])
    pad_x_lo, pad_x_hi = int(grid.pad_x_lo), int(grid.pad_x_hi)
    pad_y_lo, pad_y_hi = int(grid.pad_y_lo), int(grid.pad_y_hi)
    span_x = (nx - 1 - pad_x_lo - pad_x_hi) * dx
    span_y = (ny - 1 - pad_y_lo - pad_y_hi) * dx
    room = []
    if pad_x_lo:
        room.append(("x-lo", cx))
    if pad_x_hi:
        room.append(("x-hi", span_x - cx))
    if pad_y_lo:
        room.append(("y-lo", cy))
    if pad_y_hi:
        room.append(("y-hi", span_y - cy))
    thickness = float(SHELL_THICKNESS_M)
    face, clearance, allowed = None, None, None
    if room:
        face, clearance = min(room, key=lambda tpl: tpl[1])
        allowed = clearance - b - dx
        thickness = min(thickness, allowed)
    return {
        "thickness_m": float(thickness),
        "thickness_cells": float(thickness / dx),
        "declared_thickness_m": float(SHELL_THICKNESS_M),
        "clamped_by_absorber": bool(allowed is not None and allowed < SHELL_THICKNESS_M),
        "nearest_padded_face": face,
        "clearance_to_pad_m": None if clearance is None else float(clearance),
        "room_outside_declared_radius_m": None if allowed is None else float(allowed),
    }

def cross_section_masks(grid, center_xy, a: float, b: float) -> dict:
    """Radial masks in the x-y plane, on the same node convention the stamps
    use (``x = (i - pad_x_lo) * dx``).

    The annulus is ``(a, b]`` as drawn: since PR #1169 the outer conductor's
    INNER face sits at the declared outer radius and the wall grows outward,
    so the dielectric no longer loses its outermost ring to the wall and the
    cross-section stops moving with the mesh.
    """
    dx = float(grid.dx)
    i = np.arange(int(grid.shape[0]))
    j = np.arange(int(grid.shape[1]))
    x = (i - int(grid.pad_x_lo)) * dx - float(center_xy[0])
    y = (j - int(grid.pad_y_lo)) * dx - float(center_xy[1])
    r = np.hypot(x[:, None], y[None, :])
    wall = wall_thickness(grid, center_xy, b)
    shell_outer = b + wall["thickness_m"]
    return {
        "r": r,
        "pin": r <= a,
        "fill": (r <= b) & (r > a),
        "shell": (r <= shell_outer) & (r > b),
        "shell_inner_radius": float(b),
        "shell_outer_radius": float(shell_outer),
        "wall": wall,
    }

def bead_eps_scale(grid, center_xy, a: float, b: float, layout: dict, dx: float, *,
                   variant: str = BEAD_MASK, shift_cells: int = 0) -> np.ndarray:
    """``eps_scale`` for the bead: 4 inside it, 1 everywhere else."""
    if variant not in BEAD_MASK_VARIANTS:
        raise ValueError(f"unknown bead mask {variant!r}; expected {BEAD_MASK_VARIANTS}")
    z0, z1 = bead_indices(layout, dx, shift_cells=shift_cells)
    scale = np.ones(tuple(int(s) for s in grid.shape), dtype=np.float32)
    if variant == "full_cross_section":
        scale[:, :, z0:z1] = BEAD_EPS_SCALE
    else:


        fill = cross_section_masks(grid, center_xy, a, b)["fill"]
        scale[:, :, z0:z1] = np.where(fill[:, :, None], BEAD_EPS_SCALE, 1.0)
    return scale

def realized_geometry(sim: Simulation, rung: int, dut: str, *,
                      shift_cells: int = 0,
                      bead_mask: str = BEAD_MASK,
                      probes: tuple[int, int, int] | None = None,
                      dut_offset_cells: int = DUT_OFFSET_CELLS) -> dict:
    """What the grid and the stamps actually build, measured not assumed."""
    grid = sim._build_grid()
    lane = "two_port" if dut in TWO_PORT_DUTS else "one_port"
    layout = axial_layout(grid, lane, probes, dut_offset_cells=dut_offset_cells)
    port = sim._coaxial_ports[0]
    a, b = float(port.pin_radius), float(port.outer_radius)
    center_xy = (float(port.position[0]), float(port.position[1]))
    dz = float(grid.dx)

    materials, _, _ = sim._build_materials(grid)
    if lane == "two_port":
        materials, shell_inner, pec_cells = stamp_coaxial_line(
            grid, materials, center_xy=center_xy,
            z_lo_index=layout["z_lo_coax"], z_hi_index=layout["z_hi_coax"],
            pin_radius=a, outer_radius=b)
        for z in (layout["z_feed_top"], layout["z_feed_bot"]):
            materials = stamp_coaxial_annular_resistor(
                grid, materials, center_xy=center_xy, z_index=z, pin_radius=a,
                outer_radius=b, target_impedance=coaxial_tem_characteristic_impedance(a, b),
                shell_inner_radius=shell_inner, pec_cell_mask=pec_cells)
        ref_planes_m = [(layout["z_feed_top"] - grid.pad_z_lo) * dz,
                        (layout["z_feed_bot"] - grid.pad_z_lo) * dz]
        probe_planes_m = {
            "bot": [(z - grid.pad_z_lo) * dz for z in layout["probes_bot"]],
            "top": [(z - grid.pad_z_lo) * dz for z in layout["probes_top"]],
        }
    else:
        materials, shell_inner, pec_cells = stamp_coaxial_line(
            grid, materials, center_xy=center_xy,
            z_lo_index=layout["z_dut"], z_hi_index=layout["z_hi_coax"],
            pin_radius=a, outer_radius=b)
        materials = stamp_coaxial_annular_resistor(
            grid, materials, center_xy=center_xy, z_index=layout["z_feed"],
            pin_radius=a, outer_radius=b,
            target_impedance=coaxial_tem_characteristic_impedance(a, b),
            shell_inner_radius=shell_inner, pec_cell_mask=pec_cells)
        if dut == "short":
            materials, short_cells = stamp_coaxial_short_plane(
                grid, materials, center_xy=center_xy, z_index=layout["z_dut"],
                outer_radius=b)
            pec_cells = pec_cells | short_cells
        elif dut in ONE_PORT_LOAD_OHM:
            materials = stamp_coaxial_annular_resistor(
                grid, materials, center_xy=center_xy, z_index=layout["z_dut"],
                pin_radius=a, outer_radius=b,
                target_impedance=ONE_PORT_LOAD_OHM[dut],
                shell_inner_radius=shell_inner, pec_cell_mask=pec_cells)
        ref_planes_m = [(layout["z_dut"] - grid.pad_z_lo) * dz]
        probe_planes_m = {"line": [(z - grid.pad_z_lo) * dz for z in layout["probes"]]}

    eps = np.asarray(materials.eps_r)
    sig = np.asarray(materials.sigma)
    pec = np.asarray(pec_cells, dtype=bool)
    masks = cross_section_masks(grid, center_xy, a, b)

    z_probe = int(layout["probes_bot"][-1] if lane == "two_port" else layout["probes"][-1])
    r = masks["r"]
    pin_cells = int(masks["pin"].sum())
    shell_cells = int(masks["shell"].sum())
    fill_cells = int(masks["fill"].sum())





    pec_slice = pec[:, :, z_probe]
    replicated_conductor = masks["pin"] | masks["shell"]
    pec_mismatch = int(np.count_nonzero(pec_slice ^ replicated_conductor))
    fill_slice = masks["fill"]
    rec = {
        "grid_shape": [int(s) for s in grid.shape],
        "n_cells": int(np.prod(grid.shape)),
        "dx_m": dz,
        "dt_s": float(grid.dt),
        "pads": [int(grid.pad_x_lo), int(grid.pad_y_lo), int(grid.pad_z_lo),
                 int(grid.pad_z_hi)],
        "layout": {k: v for k, v in layout.items()},
        "annulus_cells": (b - a) / dz,
        "pin_radius_m": a,
        "outer_radius_m": b,
        "shell_inner_radius_m": float(shell_inner),
        "shell_outer_radius_m": masks["shell_outer_radius"],
        "wall": masks["wall"],
        "conductor_realization": "pec_edge_masks",


        "pin_cells_cross_section": pin_cells,
        "shell_cells_cross_section": shell_cells,
        "fill_cells_cross_section": fill_cells,
        "realized_pin_radius_max_m": float(r[masks["pin"]].max()) if pin_cells else None,
        "realized_fill_radius_min_m": float(r[fill_slice].min()) if fill_cells else None,
        "realized_fill_radius_max_m": float(r[fill_slice].max()) if fill_cells else None,
        "realized_annulus_cells_radial": float(
            (r[fill_slice].max() - r[masks["pin"]].max()) / dz) if fill_cells and pin_cells else None,
        "fill_eps_r_realized": float(np.median(eps[:, :, z_probe][fill_slice]))
        if fill_cells else None,
        "n_pec_cells_at_probe_plane": int(pec_slice.sum()),
        "pec_mask_vs_replicated_mismatch_cells": pec_mismatch,
        "realized_shell_radius_min_m": float(r[masks["shell"]].min()) if shell_cells else None,
        "realized_shell_radius_max_m": float(r[masks["shell"]].max()) if shell_cells else None,



        "n_sigma_cells_at_probe_plane": int(np.count_nonzero(sig[:, :, z_probe] > 0.0)),
        "reference_planes_m": ref_planes_m,
        "probe_planes_m": probe_planes_m,
        "z_probe_index_used_for_cross_section": z_probe,
        "waveform": {"f0": float(port.excitation.f0),
                     "bandwidth": float(port.excitation.bandwidth),
                     "amplitude": float(port.excitation.amplitude),
                     "cutoff": float(port.excitation.cutoff)},
    }
    if lane == "two_port":
        line_len = (layout["z_hi_coax"] - layout["z_lo_coax"]) * dz
        rec["line_length_m"] = line_len
        rec["feed_to_feed_m"] = (layout["z_feed_top"] - layout["z_feed_bot"]) * dz
        if dut == "bead":
            z0, z1 = bead_indices(layout, dz, shift_cells=shift_cells)
            rec.update({
                "bead_mask": bead_mask,
                "bead_shift_cells": int(shift_cells),
                "bead_z_cells": [z0, z1],
                "bead_n_cells": z1 - z0,
                "bead_z_m": [(z0 - grid.pad_z_lo) * dz, (z1 - grid.pad_z_lo) * dz],
                "bead_length_realized_m": (z1 - z0) * dz,


                "d_port1_to_bead_m": (layout["z_feed_top"] - z1) * dz,
                "d_port2_to_bead_m": (z0 - layout["z_feed_bot"]) * dz,
                "bead_inside_probe_gap": bool(
                    z0 > layout["probes_bot"][-1] and z1 < layout["probes_top"][0]),
            })
    else:
        rec["line_length_m"] = (layout["z_hi_coax"] - layout["z_dut"]) * dz
    return rec

def assert_realized(sim: Simulation, rung: int, dut: str, **kw) -> dict:
    """Refuse to solve unless the realized line IS the declared line."""
    m = realized_geometry(sim, rung, dut, **kw)
    d = declared(rung, dut, domain=tuple(float(v) for v in sim._domain))
    problems = []
    if abs(m["annulus_cells"] - rung) > 1e-9:
        problems.append(f"annulus realizes {m['annulus_cells']:.6f} cells, rung is {rung}")
    if m["fill_eps_r_realized"] is None or abs(
            m["fill_eps_r_realized"] - float(PTFE_EPS_R)) > 1e-6:
        problems.append(f"the fill realizes eps_r = {m['fill_eps_r_realized']}, the "
                        f"stamp declares {float(PTFE_EPS_R)}")
    if m["pin_cells_cross_section"] < 1 or m["shell_cells_cross_section"] < 1:
        problems.append(f"the cross-section rasterizes {m['pin_cells_cross_section']} pin "
                        f"and {m['shell_cells_cross_section']} shell cells")
    if m["n_pec_cells_at_probe_plane"] < 1:
        problems.append("no PEC cell at the probe plane — the line is not conducting there")






    if m["pec_mask_vs_replicated_mismatch_cells"]:
        problems.append(
            f"the conductor mask the stamper returned differs from this driver's "
            f"replication in {m['pec_mask_vs_replicated_mismatch_cells']} cells of the "
            f"probe-plane cross-section")
    if m["n_sigma_cells_at_probe_plane"]:
        problems.append(
            f"{m['n_sigma_cells_at_probe_plane']} cells carry a conductivity at the probe "
            f"plane; the conductors are PEC edges and the resistors are on other planes")
    if m["wall"]["thickness_cells"] < 1.0:
        problems.append(
            f"the outer wall realizes {m['wall']['thickness_cells']:.3f} cells "
            f"(clamped by the {m['wall']['nearest_padded_face']} absorber)")
    if m["realized_fill_radius_max_m"] is not None and (
            m["realized_fill_radius_max_m"] > m["outer_radius_m"] + 1e-15):
        problems.append(
            f"the dielectric reaches {m['realized_fill_radius_max_m']*1e3:.5f} mm, outside "
            f"the declared outer radius {m['outer_radius_m']*1e3:.5f} mm")
    lay = m["layout"]
    if m["layout"]["lane"] == "two_port":
        if lay["probe_gap_cells"] <= 0:
            problems.append(f"the two probe arrays overlap: gap {lay['probe_gap_cells']} cells")
        if dut == "bead":
            if not m["bead_inside_probe_gap"]:
                problems.append(
                    f"the bead at cells {m['bead_z_cells']} is not strictly between the "
                    f"probe arrays (bottom ends {lay['probes_bot'][-1]}, top starts "
                    f"{lay['probes_top'][0]})")




            want_cells = BEAD_ANNULUS_WIDTHS * int(rung)
            if m["bead_n_cells"] != want_cells:
                problems.append(
                    f"the bead rasterizes to {m['bead_n_cells']} cells, not the "
                    f"{want_cells} = {BEAD_ANNULUS_WIDTHS} x {rung} it is declared as")
            if abs(m["bead_length_realized_m"] - bead_length_m()) > 1e-9 * bead_length_m():
                problems.append(
                    f"the bead realizes {m['bead_length_realized_m']*1e3:.6f} mm, not the "
                    f"declared {bead_length_m()*1e3:.6f} mm")
    if problems:
        raise RuntimeError(
            "assert_realized: the realized line is not the declared line — refusing to "
            "solve. " + "; ".join(problems) + f" [declared: {d}] [measured: {m}]")
    return m

def cross_check_result_against_layout(rec_realized: dict, res, lane: str) -> dict:
    """The planes THIS driver replicated against the planes the RESULT reports.

    The two arithmetics are independent — one is in ``rfx/sparams/coax.py``,
    the other in ``axial_layout`` above — so agreement is a check and not a
    tautology. A disagreement means the driver is describing a different line
    from the one that was solved.
    """
    out = {"annulus_cells_reported": float(res.annulus_cells),
           "annulus_cells_replicated": rec_realized["annulus_cells"]}
    out["annulus_cells_agree"] = bool(
        abs(out["annulus_cells_reported"] - out["annulus_cells_replicated"]) < 1e-9)
    if lane == "two_port":
        rep = np.asarray(res.reference_planes, dtype=float)
        mine = np.asarray(rec_realized["reference_planes_m"], dtype=float)
        out["reference_planes_reported_m"] = rep.tolist()
        out["reference_planes_replicated_m"] = mine.tolist()
        out["reference_planes_max_abs_diff_m"] = float(np.max(np.abs(rep - mine)))
        out["reference_planes_agree"] = bool(out["reference_planes_max_abs_diff_m"] < 1e-12)
    if not out["annulus_cells_agree"] or not out.get("reference_planes_agree", True):
        raise RuntimeError(
            "cross_check_result_against_layout: the layout this driver replicated is not "
            f"the layout the extractor used — {out}")
    return out

def record_steps(grid, units: float) -> int:
    """``units`` one-way traversals of the z domain at the fill's phase
    velocity, in whole timesteps rounded up to a multiple of 100."""
    nz_phys = int(grid.shape[2]) - int(grid.pad_z_lo) - int(grid.pad_z_hi)
    lz = nz_phys * float(grid.dx)
    v = C0 / math.sqrt(float(PTFE_EPS_R))
    n = units * lz / v / float(grid.dt)
    return int(math.ceil(n / 100.0) * 100)

def solve_two_port(sim, *, n_steps: int, freqs=None, eps_scale=None,
                   probe_count: int = PROBE_COUNT,
                   probe_start_cells: int = PROBE_START_CELLS,
                   probe_spacing_cells: int = PROBE_SPACING_CELLS):
    return sim.compute_coaxial_two_port(
        n_steps=int(n_steps),
        freqs=jnp.asarray(FREQS if freqs is None else freqs),
        probe_count=probe_count, probe_start_cells=probe_start_cells,
        probe_spacing_cells=probe_spacing_cells, eps_scale=eps_scale)

def solve_one_port(sim, dut: str, *, n_steps: int, freqs=None, eps_scale=None,
                   probe_count: int = PROBE_COUNT,
                   dut_offset_cells: int = DUT_OFFSET_CELLS):
    kw = {"dut_offset_cells": int(dut_offset_cells)}
    if dut == "short":
        kw["termination"] = "short"
    elif dut == "open":
        kw["termination"] = "open"
    else:
        kw["termination"] = "matched"
        kw["dut_impedance"] = ONE_PORT_LOAD_OHM[dut]
    return sim.compute_coaxial_line_reflection(
        n_steps=int(n_steps), freqs=jnp.asarray(FREQS if freqs is None else freqs),
        probe_count=probe_count, eps_scale=eps_scale, **kw)

def _dut_eps_scale(sim, rung: int, dut: str, *, shift_cells: int = 0,
                   variant: str = BEAD_MASK, as_jnp: bool = True,
                   probes: tuple[int, int, int] | None = None):
    """The design-channel array a DUT needs, or None where it needs none."""
    if dut != "bead":
        return None
    grid = sim._build_grid()
    port = sim._coaxial_ports[0]
    a, b = float(port.pin_radius), float(port.outer_radius)
    layout = axial_layout(grid, "two_port", probes)
    arr = bead_eps_scale(grid, (float(port.position[0]), float(port.position[1])),
                         a, b, layout, float(grid.dx), variant=variant,
                         shift_cells=shift_cells)
    return jnp.asarray(arr) if as_jnp else arr

def tem_beta(freqs: np.ndarray, eps_r: float) -> np.ndarray:
    """Lossless TEM phase constant ``omega sqrt(eps_r) / c``."""
    return 2.0 * np.pi * np.asarray(freqs, dtype=float) * math.sqrt(eps_r) / C0

def bead_referee(freqs: np.ndarray, *, a: float, b: float, eps_fill: float,
                 eps_scale: float, length_m: float,
                 d_port1_m: float | None = None,
                 d_port2_m: float | None = None) -> dict:
    """A lossless TEM section of impedance ``Z_TEM / sqrt(eps_scale)`` and
    electrical length ``sqrt(eps_scale) beta0 L`` between two ``Z_TEM`` lines.

    ``S11 = Gamma (1 - e^{-2j theta}) / (1 - Gamma^2 e^{-2j theta})``,
    ``S21 = (1 - Gamma^2) e^{-j theta} / (1 - Gamma^2 e^{-2j theta})``,
    ``Gamma = (Z2 - Z1) / (Z2 + Z1)``. With ``d_port1_m`` / ``d_port2_m`` the
    result is also referred to the feed planes, the extra line being lossless
    ``Z_TEM``: ``S11 e^{-2j beta1 d1}``, ``S21 e^{-j beta1 (d1 + d2)}``.
    """
    freqs = np.asarray(freqs, dtype=float)
    z1 = coaxial_tem_characteristic_impedance(a, b, eps_fill)
    z2 = coaxial_tem_characteristic_impedance(a, b, eps_fill * eps_scale)
    gam = (z2 - z1) / (z2 + z1)
    beta1 = tem_beta(freqs, eps_fill)
    beta2 = tem_beta(freqs, eps_fill * eps_scale)
    theta = beta2 * length_m
    e1 = np.exp(-1j * theta)
    e2 = e1 ** 2
    den = 1.0 - gam ** 2 * e2
    s11 = gam * (1.0 - e2) / den
    s21 = (1.0 - gam ** 2) * e1 / den
    out = {
        "z1_ohm": z1, "z2_ohm": z2, "gamma": gam, "length_m": length_m,
        "eps_fill": eps_fill, "eps_scale": eps_scale,
        "theta_rad": theta.tolist(),
        "beta1_rad_per_m": beta1.tolist(), "beta2_rad_per_m": beta2.tolist(),
        "S11_at_bead": _c(s11), "S21_at_bead": _c(s21),
        "abs_S11": np.abs(s11).tolist(), "abs_S21": np.abs(s21).tolist(),

        "reflection_zero_hz": [
            n * C0 / (2.0 * length_m * math.sqrt(eps_fill * eps_scale))
            for n in range(1, 8)
            if float(freqs.min()) <= n * C0 / (2.0 * length_m
                                               * math.sqrt(eps_fill * eps_scale))
            <= float(freqs.max())],
    }
    if d_port1_m is not None and d_port2_m is not None:
        s11_p = s11 * np.exp(-2j * beta1 * d_port1_m)
        s22_p = s11 * np.exp(-2j * beta1 * d_port2_m)
        s21_p = s21 * np.exp(-1j * beta1 * (d_port1_m + d_port2_m))
        out.update({
            "d_port1_m": d_port1_m, "d_port2_m": d_port2_m,
            "S11_at_reference_plane": _c(s11_p),
            "S22_at_reference_plane": _c(s22_p),
            "S21_at_reference_plane": _c(s21_p),
        })
    return out

def power_metrics(S: np.ndarray) -> dict:
    """Column power, reciprocity and power closure, with their curves."""
    col = np.sum(np.abs(S) ** 2, axis=0)
    recip = np.abs(S[1, 0, :] - S[0, 1, :])
    smax = float(np.abs(S).max())
    return {
        "column_power": col.astype(float).tolist(),
        "max_column_power": float(col.max()),
        "argmax_column_power": [int(i) for i in
                                np.unravel_index(int(np.argmax(col)), col.shape)],
        "power_closure": (1.0 - col).astype(float).tolist(),
        "reciprocity_abs": recip.astype(float).tolist(),
        "max_abs_s": smax,
        "reciprocity_metric": float(recip.max() / max(smax, 1e-300)),
    }

def _vertex_delta(y0: float, y1: float, y2: float) -> float:
    denom = y0 - 2.0 * y1 + y2
    return 0.0 if denom == 0.0 else 0.5 * (y0 - y2) / denom

def parabolic_min(freqs: np.ndarray, y: np.ndarray) -> dict:
    """Locate the minimum of ``|S11|`` from the raw bin and from the vertex of
    the parabola through ``|S11|^2`` at that bin and its neighbours.

    Near a simple reflection zero ``S11 ~ a (f - f0)``, so ``|S11|^2`` IS a
    parabola there and ``|S11|`` is a V — which makes the squared form the
    estimator the physics justifies and the magnitude form a check on it.
    """
    k = int(np.argmin(y))
    step = float(freqs[1] - freqs[0])
    out = {"bin_index": k, "bin_hz": float(freqs[k]), "bin_value": float(y[k]),
           "bin_width_hz": step}
    if 0 < k < len(y) - 1:
        sq = np.asarray(y, dtype=float) ** 2
        d_sq = _vertex_delta(float(sq[k - 1]), float(sq[k]), float(sq[k + 1]))
        d_mag = _vertex_delta(float(y[k - 1]), float(y[k]), float(y[k + 1]))
        out["interp_hz"] = float(freqs[k]) + d_sq * step
        out["interp_delta_bins"] = float(d_sq)
        out["interp_on"] = "|S11|^2"
        out["interp_hz_on_magnitude"] = float(freqs[k]) + d_mag * step
        out["estimator_spread_hz"] = abs(out["interp_hz"] - out["interp_hz_on_magnitude"])
    else:
        out.update({"interp_hz": float(freqs[k]), "interp_delta_bins": 0.0,
                    "interp_on": "|S11|^2", "interp_hz_on_magnitude": float(freqs[k]),
                    "estimator_spread_hz": 0.0, "at_band_edge": True})
    return out
