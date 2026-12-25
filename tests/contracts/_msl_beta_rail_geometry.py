from __future__ import annotations

import numpy as np

from rfx import Box, Simulation

from dataclasses import replace

from rfx.preflight.line_stub import line_stub_findings, read_band, resonant_odd_orders

DX = 2e-4

Y_C = 0.01316

W_TRACE = 0.002413

H_SUB = 0.000794

EPS_TRUE = 2.2

FREQS = np.linspace(4e9, 18e9, 8)

def _build(args, eps_r_sub_declared: float, n_probe_spacing=None) -> Simulation:
    domain = (args.domain_x, 0.02632, 0.0038)
    sim = Simulation(freq_max=20e9, domain=domain, dx=DX,
                     boundary="cpml", cpml_layers=8)
    sim.add_material("sub", eps_r=EPS_TRUE)
    sim.add(Box((0, 0, 0), (domain[0], domain[1], H_SUB)), material="sub")
    sim.add(Box((0.001, Y_C - W_TRACE / 2, H_SUB),
                (domain[0] - 0.001, Y_C + W_TRACE / 2, H_SUB + DX)),
            material="pec")
    kw = {} if n_probe_spacing is None else {"n_probe_spacing": n_probe_spacing}
    sim.add_msl_port(position=(args.feed_x, Y_C, 0.0), width=W_TRACE,
                     height=H_SUB, direction="+x", impedance=50.0,
                     eps_r_sub=eps_r_sub_declared, name="p1", **kw)

    for finding in line_stub_findings(sim):
        if resonant_odd_orders(finding, read_band(sim, FREQS)) is not None:
            trace = sim._geometry[1]
            lo = (finding.port_node_m, *trace.shape.corner_lo[1:])
            sim._geometry[1] = replace(trace, shape=Box(lo, trace.shape.corner_hi))

            sim.add(Box((0, 0, 0), (domain[0], domain[1], 0)), material="pec")
    return sim
