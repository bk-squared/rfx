from __future__ import annotations

from rfx import Box, Simulation

from rfx.boundaries.spec import Boundary, BoundarySpec

from rfx.fidelity import fidelity_report

EPS_R = 3.66

H_SUB = 254e-6

W_TRACE = 600e-6

L_LINE = 10e-3

PORT_MARGIN = 2e-3

DX_GRID = [
    ("aligned h_sub/3", H_SUB / 3.0),
    ("aligned h_sub/4", H_SUB / 4.0),
    ("aligned h_sub/5", H_SUB / 5.0),
    ("aligned h_sub/6", H_SUB / 6.0),
    ("misaligned 80um", 80e-6),
    ("misaligned 60um", 60e-6),
]

def _build_sim_no_solve(dx: float) -> Simulation:
    """Same geometry as msl_z0_bias_floor_sweep.run_one(), pre-solve only."""
    lx = L_LINE + 2 * PORT_MARGIN
    ly = W_TRACE + 2 * (2 * H_SUB + 8 * dx)
    lz = H_SUB + 1.5e-3
    sim = Simulation(
        freq_max=5e9, domain=(lx, ly, lz), dx=dx, cpml_layers=8,
        boundary=BoundarySpec(x="cpml", y="cpml",
                              z=Boundary(lo="pec", hi="cpml")),
    )
    sim.add_material("ro4350b", eps_r=EPS_R)
    sim.add(Box((0.0, 0.0, 0.0), (lx, ly, H_SUB)), material="ro4350b")
    yc = ly / 2.0
    sim.add(Box((0.0, yc - W_TRACE / 2.0, H_SUB),
                (lx, yc + W_TRACE / 2.0, H_SUB + dx)), material="pec")
    sim.add_msl_port(position=(PORT_MARGIN, yc, 0.0), width=W_TRACE,
                     height=H_SUB, direction="+x", impedance=50.0)
    sim.add_msl_port(position=(PORT_MARGIN + L_LINE, yc, 0.0), width=W_TRACE,
                     height=H_SUB, direction="-x", impedance=50.0)
    return sim

def realized_h_w_um(dx: float) -> tuple[float, float]:
    """Current material/PEC-body extents for historical geometry-drift checks.

    entity[0] is the 'ro4350b' substrate Box (z-axis realized extent =
    realized h_sub); entity[1] is the 'pec' trace Box (y-axis realized
    extent = realized W). These are geometry extents, NOT an RF gap or an
    electrical-width calibration: the dielectric column can extend into a
    PEC volume. For example the 80um case has a 320um dielectric extent
    but a 240um ground-to-trace gap under #931. No solve is performed.
    """
    sim = _build_sim_no_solve(dx)
    report = fidelity_report(sim, print_report=False)
    sub_item = report[1]
    trace_item = report[2]
    assert sub_item["entity"].startswith("geometry[0]"), sub_item["entity"]
    assert trace_item["entity"].startswith("geometry[1]"), trace_item["entity"]
    h_real_um = next(a for a in sub_item["axes"] if a["axis"] == "z")[
        "realized_extent_um"]
    w_real_um = next(a for a in trace_item["axes"] if a["axis"] == "y")[
        "realized_extent_um"]
    return float(h_real_um), float(w_real_um)
