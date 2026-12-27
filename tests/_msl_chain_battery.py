from __future__ import annotations

import numpy as np

import jax.numpy as jnp

from rfx import Box, Simulation

from rfx.boundaries.spec import Boundary, BoundarySpec

from rfx.sources.sources import GaussianPulse

EPS_R = 3.66

H_SUB = 300e-6

W_TRACE = 600e-6

W_STUB = 600e-6

L_STUB = 12e-3

L_LINE = 20e-3

PORT_MARGIN = 3e-3

MARGIN_LAT = 3e-3

AIR = 1.5e-3

CPML_LAYERS = 8

F_LO = 1e9

F_HI = 7e9

N_FREQS = 121

FREQS = np.linspace(F_LO, F_HI, N_FREQS)

RUNGS_UM = (100, 50, 25)

DUTS = ("notch", "thru")

DRIVES = {
    "default": dict(f0=F_HI / 2.0, bandwidth=0.8),
    "wide": dict(f0=4e9, bandwidth=1.0),
}

DEFAULT_DRIVE = "default"

def domain() -> tuple[float, float, float]:
    lx = L_LINE + 2 * PORT_MARGIN
    ly = MARGIN_LAT + W_TRACE + L_STUB + MARGIN_LAT
    lz = H_SUB + AIR
    return lx, ly, lz

def build_sim(dx: float, dut: str, *, drive: str = DEFAULT_DRIVE,
              probe_offset: int | None = None, probe_spacing: int | None = None,
              precision: str = "float32", snap: str = "strict") -> Simulation:
    """The board of the pre-declaration at one nominal mesh rung.

    Both DUTs use the notch's edge-aware profiles, including the stub sheet.
    The ground is the PEC wall ``Boundary(lo="pec")`` on z.

    The trace and the stub are ZERO-THICKNESS PEC sheets (equal z corners).
    Drawn with unequal corners the same Box is a volume and realizes a
    cell-thick slab with walls at two z planes, which is not this board.
    """
    if dut not in DUTS:
        raise ValueError(f"unknown dut {dut!r}; expected one of {DUTS}")
    lx, ly, lz = domain()
    from rfx.mesh_edges import edge_aware_profiles

    trace = Box((0.0, MARGIN_LAT, H_SUB),
                (lx, MARGIN_LAT + W_TRACE, H_SUB))
    stub = Box((lx / 2 - W_STUB / 2, MARGIN_LAT + W_TRACE, H_SUB),
               (lx / 2 + W_STUB / 2, MARGIN_LAT + W_TRACE + L_STUB, H_SUB))
    substrate = Box((0.0, 0.0, 0.0), (lx, ly, H_SUB))
    profiles = edge_aware_profiles(
        (lx, ly, lz), dx, sheets=[trace, stub], solids=[substrate],
        faces={"x": [8 * dx, lx - 8 * dx, PORT_MARGIN, PORT_MARGIN + L_LINE],
               "y": [8 * dx, ly - 8 * dx]}, axes="xy")
    sim = Simulation(snap=snap,
        freq_max=F_HI, domain=(lx, ly, lz), dx=dx, precision=precision,
        cpml_layers=CPML_LAYERS,
        boundary=BoundarySpec(x="cpml", y="cpml",
                              z=Boundary(lo="pec", hi="cpml")),
        **profiles,
    )
    sim.add_material("substrate", eps_r=EPS_R)
    sim.add(substrate, material="substrate")

    trace_y_lo = MARGIN_LAT
    trace_y_hi = MARGIN_LAT + W_TRACE
    sim.add(trace, material="pec")

    if dut == "notch":
        sim.add(stub, material="pec")

    y_centre = 0.5 * (trace_y_lo + trace_y_hi)
    wf = GaussianPulse(**DRIVES[drive])
    offset, spacing = probe_ladder(dx, dut)
    probe_kw = {"n_probe_offset": offset if probe_offset is None else int(probe_offset),
                "n_probe_spacing": spacing if probe_spacing is None else int(probe_spacing)}
    sim.add_msl_port(position=(PORT_MARGIN, y_centre, 0.0), width=W_TRACE,
                     height=H_SUB, direction="+x", impedance=50.0,
                     waveform=wf, **probe_kw)
    sim.add_msl_port(position=(PORT_MARGIN + L_LINE, y_centre, 0.0), width=W_TRACE,
                     height=H_SUB, direction="-x", impedance=50.0,
                     waveform=wf, **probe_kw)
    return sim

def probe_ladder(dx: float, dut: str) -> tuple[int, int]:
    """The stored probe counts at a supported rung; other rungs are refused."""
    rung = round(dx * 1e6)
    if rung not in RUNGS_UM or abs(dx - rung * 1e-6) > 1e-12:
        raise ValueError(f"unsupported battery rung {dx} m")
    return {"notch": {100: (27, 3), 50: (53, 7), 25: (103, 15)},
            "thru": {100: (18, 39), 50: (36, 80), 25: (71, 162)}}[dut][rung]

REPORTED_EDGES = ("free_edges_m", "trace_y_m", "trace_w_geometric_m", "stub_x_m",
                  "stub_w_geometric_m", "stub_len_m", "stub_len_centreline_m")
FREE_ENDS = {("trace", "y"): (0, 1), ("stub", "x"): (0, 1), ("stub", "y"): (1,)}
REPORTED_EDGE_TOL_CELLS = 0.05

def board_differences(stored: dict, live: dict, dx: float) -> list[str]:
    """What makes the board built today another board than the recorded one.

    The size report states a free edge by its rule for the cells beside it. The records state it 0.35 cell past
    the last node, up to 0.025 cell from the rule on these cells, so the free edges are compared within
    ``REPORTED_EDGE_TOL_CELLS`` and every other value within rounding. :func:`assert_realized` holds the live
    edges to the nodes.
    """
    from tests._chain_battery_drift import realized_differences

    def split(block):
        edges = {key: value for key, value in block.items() if key in REPORTED_EDGES}
        rest = {key: value for key, value in block.items() if key not in edges and key != "solved_bounds_m"}
        for name, bounds in block["solved_bounds_m"].items():
            for axis, ends in bounds.items():
                for side, at in enumerate(ends):
                    free = side in FREE_ENDS.get((name, axis), ())
                    (edges if free else rest)[f"solved_bounds_m.{name}.{axis}[{side}]"] = at
        return edges, rest

    (edges, rest), (live_edges, live_rest) = split(stored), split(live)
    out = realized_differences(rest, live_rest)
    out += realized_differences(edges, live_edges, abs_tol=REPORTED_EDGE_TOL_CELLS * dx)
    if abs(live["dt_s"] / stored["dt_s"] - 1) > 1e-9:
        out.append(f"dt_s: recorded {stored['dt_s']!r}, built {live['dt_s']!r}")
    return out

def _profile_stats(nodes, cells, padding) -> dict:
    """Interior profile statistics and contiguous runs of refined cell widths.

    Run index bounds are half-open cell indices in the padded realized grid.
    """
    lo, hi = padding
    end = len(cells) - hi - 1
    widths = np.asarray(cells)[lo:end]
    ratios = np.maximum(widths[1:] / widths[:-1], widths[:-1] / widths[1:])
    changing = np.flatnonzero(np.abs(widths - widths.max()) > 1e-15)
    groups = np.split(changing, np.flatnonzero(np.diff(changing) > 1) + 1)
    runs = [{"cell_range": [int(g[0] + lo), int(g[-1] + lo + 1)],
             "bounds_m": [float(nodes[g[0] + lo]), float(nodes[g[-1] + lo + 1])]}
            for g in groups if len(g)]
    return {"n": len(widths), "min_cell_m": float(widths.min()),
            "max_cell_m": float(widths.max()),
            "max_adjacent_ratio": float(ratios.max()) if len(ratios) else 1.0,
            "graded_runs": runs}

def realized_geometry(sim: Simulation, dx: float, dut: str) -> dict:
    """Read solved sheets, seam metal, profiles and probe nodes without stepping."""
    geo = sim.realized_geometry()
    from rfx.model.realization_verdict import admit_table
    admit_table(sim, geo.conductors)
    grid = sim._build_realized_grid()
    nodes = tuple(np.asarray(a) for a in geo.nodes)
    sheets = [e for e in geo.entities if e.kind == "sheet"]
    if len(sheets) != (2 if dut == "notch" else 1):
        raise RuntimeError(f"expected battery sheets, got {[e.kind for e in geo.entities]}")
    trace = sheets[0]
    k = int(np.argmin(np.abs(nodes[2] - H_SUB)))
    jt = int(np.flatnonzero(nodes[1] <= MARGIN_LAT + W_TRACE + 1e-15)[-1])
    bounds = {"trace": {a.axis: list(a.bounds_m) for a in trace.axes}}
    free_edges = {"trace_y": list(trace.axes[1].bounds_m)}
    eps = np.asarray(geo.materials.eps_r)
    i_mid = int(np.argmin(np.abs(nodes[0] - domain()[0] / 2)))
    j_mid = int(np.argmin(np.abs(nodes[1] - (MARGIN_LAT + W_TRACE / 2))))
    rec = {
        "lane": geo.lane, "snap": geo.snap,
        "grid_shape": list(grid.shape), "node_shape": [len(a) for a in nodes],
        "n_cells": int(np.prod(grid.shape)),
        "dt_s": float(geo.dt), "sheet_plane_k": k,
        "sheet_plane_z_m": float(nodes[2][k]), "n_pec_sheets": len(sheets),
        "n_pec_volume_cells": 0 if geo.pec_mask is None else int(np.asarray(geo.pec_mask).sum()),
        "solved_bounds_m": bounds, "free_edges_m": free_edges,
        "trace_y_m": list(trace.axes[1].bounds_m),
        "trace_w_geometric_m": float(trace.axes[1].extent_m),
        "trace_cells_across": int(np.count_nonzero(
            (nodes[1] >= trace.axes[1].bounds_m[0] - 1e-15)
            & (nodes[1] <= trace.axes[1].bounds_m[1] + 1e-15))) - 1,
        "substrate_cells_under_strip": int(np.count_nonzero(eps[i_mid, j_mid, :] > 1 + 1e-6)),
        "profiles": {a: _profile_stats(nodes[i], geo.cell_sizes[i], geo.domain[i].padding)
                     for i, a in enumerate("xyz")},
        "seam": None,
    }
    if dut == "notch":
        stub = sheets[1]
        bounds["stub"] = {a.axis: list(a.bounds_m) for a in stub.axes}
        free_edges["stub_x"] = list(stub.axes[0].bounds_m)
        free_edges["stub_open_y"] = [float(stub.axes[1].bounds_m[1])]
        xc = domain()[0] / 2
        ix = np.flatnonzero((nodes[0] >= xc - W_STUB / 2 - 1e-15)
                            & (nodes[0] <= xc + W_STUB / 2 + 1e-15))
        metal = np.asarray(geo.edge_masks[1])
        rec["seam"] = {"metal_nodes": int(metal[ix, jt, k].sum()),
                       "stub_x_nodes": len(ix),
                       "outside_metal": bool(metal[int(ix[0]) - 1, jt, k]),
                       "stub_y_free_ends": list(stub.axes[1].free_ends)}
        rec.update({"stub_x_m": list(stub.axes[0].bounds_m),
                    "stub_w_geometric_m": float(stub.axes[0].extent_m),
                    "stub_len_m": float(stub.axes[1].bounds_m[1] - trace.axes[1].bounds_m[1]),
                    "stub_len_centreline_m": float(stub.axes[1].bounds_m[1]
                                                   - (MARGIN_LAT + W_TRACE / 2))})
    ports = []
    for e in sim._resolve_msl_probe_entries(grid):
        sign = 1 if e.direction[0] == "+" else -1
        feed_index = int(np.argmin(np.abs(nodes[0] - e.position[0])))
        indices = [feed_index + sign * (e.n_probe_offset + n * e.n_probe_spacing)
                   for n in range(e.n_probes)]
        ports.append({"name": e.name, "direction": e.direction,
                      "feed_plane_m": float(nodes[0][feed_index]),
                      "n_probe_offset": int(e.n_probe_offset),
                      "n_probe_spacing": int(e.n_probe_spacing), "n_probes": int(e.n_probes),
                      "probe_planes_m": [float(nodes[0][i]) for i in indices],
                      "waveform": {k: float(getattr(e.waveform, k))
                                   for k in ("f0", "bandwidth", "amplitude", "cutoff")}})
    rec["ports"] = ports
    return rec

def _solved_edge(nodes, drawn: float, side: int, normal: float) -> float:
    """The profiles put the last metal node 0.35 cell inside a drawn edge; it solves by the edge rule."""
    inside = np.flatnonzero(side * (nodes - drawn) <= 1e-15)
    last = int(inside[-1] if side > 0 else inside[0])
    cell = abs(float(nodes[last + side] - nodes[last]))
    return drawn + side * (0.25 * np.hypot(cell, normal) - 0.35 * cell)

def assert_realized(sim: Simulation, dx: float, dut: str) -> dict:
    """Refuse before any step unless free edges, seam, substrate and ladders agree.

    Explicit ladder overrides are checked against their declarations, including
    the plane stage's shifted offset. Free sheet edges have a 1 nm tolerance.
    """
    m = realized_geometry(sim, dx, dut)
    expected = {"trace_y": [MARGIN_LAT, MARGIN_LAT + W_TRACE]}
    if dut == "notch":
        xc = domain()[0] / 2
        expected.update({"stub_x": [xc - W_STUB / 2, xc + W_STUB / 2],
                         "stub_open_y": [MARGIN_LAT + W_TRACE + L_STUB]})
    nodes = sim.realized_geometry().nodes
    for name, drawn in expected.items():
        sides = (-1, 1) if len(drawn) == 2 else (1,)
        drawn = [_solved_edge(np.asarray(nodes["xy".index(name[-1])]), at, side, dx)
                 for at, side in zip(drawn, sides)]
        if not np.allclose(m["free_edges_m"][name], drawn, rtol=0, atol=1e-9):
            raise AssertionError(f"battery free edge {name}: {m['free_edges_m'][name]} != {drawn}")
    if dut == "notch":
        seam = m["seam"]
        if (seam["metal_nodes"] != seam["stub_x_nodes"] or seam["outside_metal"]
                or seam["stub_y_free_ends"] != [False, True]):
            raise AssertionError(f"battery trace-stub seam: {seam}")
    if m["n_pec_volume_cells"] or abs(m["sheet_plane_z_m"] - H_SUB) > 1e-12:
        raise AssertionError(f"battery sheet plane or volume: {m}")
    if m["substrate_cells_under_strip"] != {100: 3, 50: 6, 25: 12}[round(dx * 1e6)]:
        raise AssertionError(f"battery substrate cells: {m['substrate_cells_under_strip']}")
    defaults = probe_ladder(dx, dut)
    for p, e, feed in zip(m["ports"], sim._msl_ports, (PORT_MARGIN, PORT_MARGIN + L_LINE), strict=True):
        if abs(p["feed_plane_m"] - feed) > 1e-12:
            raise AssertionError(f"battery feed plane: {p}")
        ladder = (e.n_probe_offset, e.n_probe_spacing)
        expected_ladder = tuple(default if value is None else value
                                for value, default in zip(ladder, defaults))
        if (p["n_probe_offset"], p["n_probe_spacing"]) != expected_ladder:
            raise AssertionError(f"battery probe ladder: {p} != {expected_ladder}")
    return m

def solve(sim, *, num_periods: float, freqs=None, **kw):
    return sim.compute_msl_s_matrix(
        freqs=jnp.asarray(FREQS if freqs is None else freqs),
        num_periods=float(num_periods), **kw)

def _vertex_delta(y0: float, y1: float, y2: float) -> float:
    denom = y0 - 2.0 * y1 + y2
    return 0.0 if denom == 0.0 else 0.5 * (y0 - y2) / denom

def parabolic_min(freqs: np.ndarray, y: np.ndarray) -> dict:
    """Locate the minimum of ``|S21|`` three ways and keep all three.

    * the raw bin — what the sweep can say without any model;
    * the vertex of the parabola through ``|S21|`` at that bin and its
      neighbours;
    * the vertex of the parabola through ``|S21|^2``. Near a simple
      transmission zero ``S21 ~ a (f - f0)``, so ``|S21|^2`` IS a parabola
      there and ``|S21|`` is a V — which makes this the estimator the physics
      justifies and the other one a check on it.

    The spread between the two interpolated values is recorded beside them: on
    a sweep whose bin is wider than the bar, it is the only empirical handle on
    what the interpolation costs.
    """
    k = int(np.argmin(y))
    step = float(freqs[1] - freqs[0])
    out = {"bin_index": k, "bin_hz": float(freqs[k]), "bin_value": float(y[k]),
           "bin_width_hz": step}
    if 0 < k < len(y) - 1:
        d_mag = _vertex_delta(float(y[k - 1]), float(y[k]), float(y[k + 1]))
        sq = np.asarray(y, dtype=float) ** 2
        d_sq = _vertex_delta(float(sq[k - 1]), float(sq[k]), float(sq[k + 1]))
        out["interp_hz"] = float(freqs[k]) + d_sq * step
        out["interp_delta_bins"] = float(d_sq)
        out["interp_on"] = "|S21|^2"
        out["interp_hz_on_magnitude"] = float(freqs[k]) + d_mag * step
        out["interp_delta_bins_on_magnitude"] = float(d_mag)
        out["estimator_spread_hz"] = abs(out["interp_hz"] - out["interp_hz_on_magnitude"])
    else:
        out["interp_hz"] = float(freqs[k])
        out["interp_delta_bins"] = 0.0
        out["interp_on"] = "|S21|^2"
        out["interp_hz_on_magnitude"] = float(freqs[k])
        out["interp_delta_bins_on_magnitude"] = 0.0
        out["estimator_spread_hz"] = 0.0
        out["at_band_edge"] = True
    return out

def power_metrics(S: np.ndarray) -> dict:
    """Column power, its excess over the bar, reciprocity and power closure.

    The closure residual ``1 - sum_i |S_i1|^2`` is what the absorber and
    radiation take on a lossless board. It is recorded with its curve.
    """
    col = np.sum(np.abs(S) ** 2, axis=0)
    recip = np.abs(S[1, 0, :] - S[0, 1, :])
    smax = float(np.abs(S).max())
    return {
        "column_power": col.astype(float).tolist(),
        "max_column_power": float(col.max()),
        "argmax_column_power": [int(i) for i in np.unravel_index(int(np.argmax(col)), col.shape)],
        "power_closure": (1.0 - col).astype(float).tolist(),
        "reciprocity_abs": recip.astype(float).tolist(),
        "max_abs_s": smax,
        "reciprocity_metric": float(recip.max() / max(smax, 1e-300)),
    }
