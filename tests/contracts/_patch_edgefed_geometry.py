from __future__ import annotations

from rfx import Box, Simulation

from rfx.sources import GaussianPulse

EPS_R = 3.38; H_SUB = 0.787e-3; W = 10.129e-3; L = 8.595e-3; W_MSL = 1.8e-3

EPS_R = 3.38; H_SUB = 0.787e-3; W = 10.129e-3; L = 8.595e-3; W_MSL = 1.8e-3

EPS_R = 3.38; H_SUB = 0.787e-3; W = 10.129e-3; L = 8.595e-3; W_MSL = 1.8e-3

EPS_R = 3.38; H_SUB = 0.787e-3; W = 10.129e-3; L = 8.595e-3; W_MSL = 1.8e-3

EPS_R = 3.38; H_SUB = 0.787e-3; W = 10.129e-3; L = 8.595e-3; W_MSL = 1.8e-3

Z_GND = 4e-3; PORT_MARGIN = 5e-3; FEED_LEN = 8.0e-3

Z_GND = 4e-3; PORT_MARGIN = 5e-3; FEED_LEN = 8.0e-3

Z_GND = 4e-3; PORT_MARGIN = 5e-3; FEED_LEN = 8.0e-3

DOM = (29.747e-3, 18.130e-3, 12.787e-3)

def build(dx, n_probe_offset):
    sim = Simulation(freq_max=15e9, domain=DOM, dx=dx, cpml_layers=8, boundary="cpml")
    sim.add_material("ro4003c", eps_r=EPS_R, sigma=0.0)
    z_gnd_hi = Z_GND + dx; z_sub_lo, z_sub_hi = z_gnd_hi, z_gnd_hi + H_SUB
    z_tr_lo, z_tr_hi = z_sub_hi, z_sub_hi + dx
    x_patch0 = PORT_MARGIN + FEED_LEN; y_c = DOM[1] / 2.0
    sim.add(Box((0, 0, Z_GND), (DOM[0], DOM[1], z_gnd_hi)), material="pec")
    sim.add(Box((0, 0, z_sub_lo), (DOM[0], DOM[1], z_sub_hi)), material="ro4003c")
    sim.add(Box((PORT_MARGIN, y_c - W_MSL / 2, z_tr_lo), (x_patch0, y_c + W_MSL / 2, z_tr_hi)), material="pec")
    sim.add(Box((x_patch0, y_c - W / 2, z_tr_lo), (x_patch0 + L, y_c + W / 2, z_tr_hi)), material="pec")
    sim.add_msl_port(position=(PORT_MARGIN, y_c, z_sub_lo), width=W_MSL, height=H_SUB,
                     direction="+x", impedance=50.0,
                     waveform=GaussianPulse(f0=8.5e9, bandwidth=1.6), eps_r_sub=EPS_R, mode="laplace",
                     n_probes=4, n_probe_offset=n_probe_offset)
    return sim
