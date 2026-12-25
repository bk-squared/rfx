from __future__ import annotations

from rfx import Box, Simulation

from rfx.preflight.line_port_coverage import local_port_cell

from rfx.sources import GaussianPulse

EPS_R = 3.38

H_SUB = 0.787e-3

W = 10.129e-3

L = 8.595e-3

W_MSL = 1.8e-3

PORT_MARGIN = 5.0e-3

FEED_LEN = 8.0e-3

DOM_X, DOM_Y, DOM_Z = 29.747e-3, 18.130e-3, 12.787e-3

N_SUB_CELLS = 4

DX = H_SUB / N_SUB_CELLS

T_COPPER = 35e-6

Z_GND_PLANE = 21 * DX

Z_TRACE_PLANE = Z_GND_PLANE + H_SUB

X_PATCH0 = PORT_MARGIN + FEED_LEN

Y_C = DOM_Y / 2.0

_FOILS = (
    ("ground", (0.0, 0.0), (DOM_X, DOM_Y), Z_GND_PLANE),
    ("feed", (PORT_MARGIN, Y_C - W_MSL / 2), (X_PATCH0, Y_C + W_MSL / 2), Z_TRACE_PLANE),
    ("patch", (X_PATCH0, Y_C - W / 2), (X_PATCH0 + L, Y_C + W / 2), Z_TRACE_PLANE),
)

def build(kind: str) -> Simulation:
    """``kind`` is ``"sheet"`` or ``"volume"``."""
    if kind not in ("sheet", "volume"):
        raise ValueError(kind)
    sim = Simulation(freq_max=15e9, domain=(DOM_X, DOM_Y, DOM_Z),
                     dx=DX, cpml_layers=8, boundary="cpml")
    sim.add_material("ro4003c", eps_r=EPS_R, sigma=0.0)
    sim.add(Box((0, 0, Z_GND_PLANE), (DOM_X, DOM_Y, Z_TRACE_PLANE)),
            material="ro4003c")
    for _name, (x0, y0), (x1, y1), z in _FOILS:
        if kind == "sheet":
            if _name == "feed":
                x0 -= local_port_cell(sim, (PORT_MARGIN, Y_C, Z_GND_PLANE))



            sim.add_thin_conductor(Box((x0, y0, z), (x1, y1, z)),
                                   thickness=T_COPPER)
        else:
            sim.add(Box((x0, y0, z), (x1, y1, z + DX)), material="pec")

    sim.add_msl_port(
        position=(PORT_MARGIN, Y_C, Z_GND_PLANE + (DX if kind == "volume" else 0.0)),
        width=W_MSL, height=H_SUB - (DX if kind == "volume" else 0.0), direction="+x", impedance=50.0,
        waveform=GaussianPulse(f0=8.5e9, bandwidth=1.6),
    )
    sim.add_probe(position=(X_PATCH0 + 0.7 * L, Y_C - 0.2 * W,
                            0.5 * (Z_GND_PLANE + Z_TRACE_PLANE)),
                  component="ez")
    return sim
