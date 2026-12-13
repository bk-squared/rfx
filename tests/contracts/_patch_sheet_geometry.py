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

Z_GND = 21 * DX

def build(kind: str, h_sub: float = H_SUB, dx: float = DX) -> Simulation:
    """``kind`` is ``"sheet"``, ``"vol1"`` or ``"vol2"``."""
    if kind not in ("sheet", "vol1", "vol2"):
        raise ValueError(kind)
    n_metal = 2 if kind == "vol2" else 1
    t_metal = 0.0 if kind == "sheet" else n_metal * dx
    dom_z = DOM_Z + (n_metal - 1) * dx
    sim = Simulation(freq_max=15e9, domain=(DOM_X, DOM_Y, dom_z),
                     dx=dx, cpml_layers=8, boundary="cpml")
    z_gnd_hi = Z_GND + t_metal
    z_sub_lo, z_sub_hi = z_gnd_hi, z_gnd_hi + h_sub
    x_patch0 = PORT_MARGIN + FEED_LEN
    y_c = DOM_Y / 2.0
    start = PORT_MARGIN - (local_port_cell(sim, (PORT_MARGIN, y_c, z_sub_lo))
                           if kind == "sheet" else 0.0)
    foils = (
        ((0.0, 0.0), (DOM_X, DOM_Y), Z_GND, z_gnd_hi),
        ((start, y_c - W_MSL / 2), (x_patch0, y_c + W_MSL / 2),
         z_sub_hi, z_sub_hi + t_metal),
        ((x_patch0, y_c - W / 2), (x_patch0 + L, y_c + W / 2),
         z_sub_hi, z_sub_hi + t_metal),
    )
    sim.add_material("ro4003c", eps_r=EPS_R, sigma=0.0)
    for (x0, y0), (x1, y1), z_lo, z_hi in foils[:1]:
        _add_foil(sim, kind, x0, y0, x1, y1, z_lo, z_hi)
    sim.add(Box((0, 0, z_sub_lo), (DOM_X, DOM_Y, z_sub_hi)), material="ro4003c")
    for (x0, y0), (x1, y1), z_lo, z_hi in foils[1:]:
        _add_foil(sim, kind, x0, y0, x1, y1, z_lo, z_hi)
    sim.add_msl_port(position=(PORT_MARGIN, y_c, z_sub_lo), width=W_MSL,
                     height=h_sub, direction="+x", impedance=50.0,
                     waveform=GaussianPulse(f0=8.5e9, bandwidth=1.6))
    sim.add_probe(position=(x_patch0 + 0.7 * L, y_c - 0.2 * W,
                            0.5 * (z_sub_lo + z_sub_hi)), component="ez")
    return sim

def _add_foil(sim, kind, x0, y0, x1, y1, z_lo, z_hi):
    if kind == "sheet":
        sim.add_thin_conductor(Box((x0, y0, z_lo), (x1, y1, z_lo)))
    else:
        sim.add(Box((x0, y0, z_lo), (x1, y1, z_hi)), material="pec")
