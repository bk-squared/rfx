from __future__ import annotations

from rfx import Box, Simulation

from rfx.sources import GaussianPulse

EPS_R = 3.38

H_SUB = 0.787e-3

W = 10.129e-3

L = 8.595e-3

W_MSL = 1.8e-3

NOTCH_G = 0.90e-3

PORT_MARGIN = 5.0e-3

Z_GND = 4e-3

FEED_LEN = 8.0e-3

DOM_X, DOM_Y, DOM_Z = 29.747e-3, 18.130e-3, 12.787e-3

N_SUB = 4

DX = H_SUB / N_SUB

def build(inset_m: float | None, fed: bool = True, tip_fixed: bool = False):
    """inset_m None -> plain patch, no feed (the depth-independent ruler).

    #1512: the feed starts at the port plane. tip_fixed=True translates both
    by +inset along x, preserving the device-side FEED_LEN. The default keeps
    the port fixed, lengthening the device-side feed with inset. Historical
    open-end measurements below predate removal of the 5 mm port-back stub.

    fed=False with an inset depth cuts the SAME notches but omits the feed
    line and the MSL port, driving the cavity with the ruler's own interior
    Ez dipole instead.  That separates the two things the fed sweep moves
    together: removing patch metal (which lowers every mode) and attaching
    the 50 ohm line (the pull this file is about).  With it,
        attach pull(d) = f_fed(d) / f_notch_ruler(d) - 1
    is the attachment alone, and f_notch_ruler(0) must reproduce the plain
    ruler exactly -- a built-in control, since inset 0 cuts no notches.
    """
    sim = Simulation(freq_max=15e9, domain=(DOM_X, DOM_Y, DOM_Z), dx=DX,
                     cpml_layers=8, boundary="cpml")
    z_gnd_hi = Z_GND + DX
    z_sub_lo, z_sub_hi = z_gnd_hi, z_gnd_hi + H_SUB
    z_tr_lo, z_tr_hi = z_sub_hi, z_sub_hi + DX
    x_p0 = PORT_MARGIN + FEED_LEN
    y_c = DOM_Y / 2.0
    sim.add_material("ro4003c", eps_r=EPS_R, sigma=0.0)
    sim.add(Box((0, 0, Z_GND), (DOM_X, DOM_Y, z_gnd_hi)), material="pec")
    sim.add(Box((0, 0, z_sub_lo), (DOM_X, DOM_Y, z_sub_hi)), material="ro4003c")

    if inset_m is None:

        sim.add(Box((x_p0, y_c - W / 2, z_tr_lo),
                    (x_p0 + L, y_c + W / 2, z_tr_hi)), material="pec")
        sim.add_source(position=(x_p0 + 0.31 * L, y_c - 0.27 * W,
                                 0.5 * (z_sub_lo + z_sub_hi)),
                       component="ez", amplitude_kind="field",
                       waveform=GaussianPulse(f0=8.5e9, bandwidth=1.6))
    else:


        x_tip = x_p0 + inset_m
        x_open = inset_m if (fed and tip_fixed) else 0.0
        if fed:
            sim.add(Box((PORT_MARGIN + x_open, y_c - W_MSL / 2, z_tr_lo),
                        (x_tip, y_c + W_MSL / 2, z_tr_hi)), material="pec")
        if inset_m <= 0:
            sim.add(Box((x_p0, y_c - W / 2, z_tr_lo),
                        (x_p0 + L, y_c + W / 2, z_tr_hi)), material="pec")
        else:


            y_lo_hi = y_c - W_MSL / 2 - NOTCH_G
            y_hi_lo = y_c + W_MSL / 2 + NOTCH_G
            sim.add(Box((x_p0, y_c - W / 2, z_tr_lo),
                        (x_p0 + L, y_lo_hi, z_tr_hi)), material="pec")
            sim.add(Box((x_p0, y_hi_lo, z_tr_lo),
                        (x_p0 + L, y_c + W / 2, z_tr_hi)), material="pec")
            sim.add(Box((x_tip, y_lo_hi, z_tr_lo),
                        (x_p0 + L, y_hi_lo, z_tr_hi)), material="pec")
        if fed:
            sim.add_msl_port(position=(PORT_MARGIN + x_open, y_c, z_sub_lo), width=W_MSL,
                             height=H_SUB, direction="+x", impedance=50.0,
                             waveform=GaussianPulse(f0=8.5e9, bandwidth=1.6))
        else:

            sim.add_source(position=(x_p0 + 0.31 * L, y_c - 0.27 * W,
                                     0.5 * (z_sub_lo + z_sub_hi)),
                           component="ez", amplitude_kind="field",
                           waveform=GaussianPulse(f0=8.5e9, bandwidth=1.6))



    x_c = x_p0 + 0.5 * L
    z_m = 0.5 * (z_sub_lo + z_sub_hi)
    quad = [(x_c - 0.30 * L, y_c - 0.26 * W),
            (x_c + 0.30 * L, y_c - 0.26 * W),
            (x_c - 0.30 * L, y_c + 0.26 * W),
            (x_c + 0.30 * L, y_c + 0.26 * W)]
    for (xq, yq) in quad:
        sim.add_probe(position=(xq, yq, z_m), component="ez")
    return sim, quad
