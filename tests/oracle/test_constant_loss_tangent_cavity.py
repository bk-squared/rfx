"""A PEC cavity filled with a constant_loss_tangent dielectric rings at the constant-Q model's exact complex root.

A mode of wavenumber k in a homogeneous fill rings at the root of omega**2 eps(omega) = (c k)**2.
For the constant-Q model eps = eps_r / cos(pi g) (j omega / omega_ref)**(-2 g), g = arctan(tan_delta)/pi,
the root has arg theta = pi g / (2 - 2 g): Q = 1 / (2 tan theta), 0.9933 / tan_delta here (1 - g to first
order, not 1), and its magnitude follows in closed form. The mode frequencies and Qs are judged against that
root. In a homogeneous fill Q barely moves with the mesh, so the three meshes mainly judge the frequency.
A constant sigma matched at f_ref is the control: its Q is omega_r eps0 eps_r / sigma, proportional to f.
"""
from __future__ import annotations

import numpy as np
import pytest

from rfx import Box, GaussianPulse, Simulation, constant_loss_tangent
from rfx.harminv import matrix_pencil_from_probe

C0 = 299_792_458.0
EPS0 = 8.8541878128e-12
EPS_R, TAN_DELTA, F_REF, BAND = 4.04, 0.021, 2e9, (2e9, 5e9)
LX, LY = 80e-3, 30e-3
MODES = ((1, 1), (2, 1), (3, 1), (4, 1))
F_MAX = 6e9
RECORD_S = 24e-9
RECORD_FACTORS = (1.0, 1.5, 2.0)
SOURCE_OFF_S = 2e-9
MESHES = (1e-3, 0.5e-3, 0.25e-3)
F_BAR = 0.01
Q_BAR = 0.02
RECORD_Q_BAR = 0.005
MIN_AMPLITUDE = 1e-2
NEIGHBOUR_AMPLITUDE = 0.1


def _gamma():
    return np.arctan(TAN_DELTA) / np.pi


def _wavenumber(m, n):
    return np.pi * np.hypot(m / LX, n / LY)


def _constant_q_root(m, n):
    g = _gamma()
    theta = np.pi * g / (2 - 2 * g)
    omega_ref = 2 * np.pi * F_REF
    magnitude = ((C0 * _wavenumber(m, n)) ** 2 * np.cos(np.pi * g)
                 / (EPS_R * omega_ref ** (2 * g))) ** (1 / (2 - 2 * g))
    return magnitude * np.cos(theta) / (2 * np.pi), 1 / (2 * np.tan(theta))


def _sigma_root(m, n, sigma):
    omega_i = sigma / (2 * EPS0 * EPS_R)
    omega_r = np.sqrt((C0 * _wavenumber(m, n)) ** 2 / EPS_R - omega_i ** 2)
    return omega_r / (2 * np.pi), omega_r * EPS0 * EPS_R / sigma


SIGMA = 2 * np.pi * F_REF * EPS0 * EPS_R * TAN_DELTA


def _ring(dx, fill, record_s=RECORD_S):
    sim = Simulation(freq_max=F_MAX, domain=(LX, LY, dx), dx=dx, boundary="pec", mode="2d_tmz")
    if fill == "constant_tan_delta":
        m = constant_loss_tangent(EPS_R, TAN_DELTA, f_ref=F_REF, band=BAND)
        sim.add_material("fill", eps_r=m.eps_inf, debye_poles=m.poles)
    else:
        sim.add_material("fill", eps_r=EPS_R, sigma=SIGMA)
    sim.add(Box((-1.0, -1.0, -1.0), (LX + 1.0, LY + 1.0, 1.0)), material="fill")
    sim.add_source((0.13 * LX, 0.31 * LY, 0.0), component="ez",
                   waveform=GaussianPulse(f0=3.5e9, bandwidth=0.9))
    sim.add_probe((0.71 * LX, 0.62 * LY, 0.0), component="ez")
    res = sim.run(num_periods=record_s * F_MAX)
    dt = float(res.grid.dt)
    ez = np.asarray(res.time_series[:, 0], dtype=np.float64)
    assert ez.size * dt >= 0.99 * record_s
    modes = matrix_pencil_from_probe(ez, dt, (0.8 * BAND[0], 1.2 * BAND[1]),
                                     source_decay_time=SOURCE_OFF_S)
    largest = max((md.amplitude for md in modes), default=0.0)
    root = _constant_q_root if fill == "constant_tan_delta" else (lambda m, n: _sigma_root(m, n, SIGMA))
    found = {}
    for mn in MODES:
        f = root(*mn)[0]
        near = [md for md in modes if abs(md.freq / f - 1) < 0.03]
        listing = [(round(md.freq / 1e9, 4), round(md.Q, 2), float(md.amplitude)) for md in modes]
        assert near, f"TM{mn} near {f / 1e9:.4f} GHz not identified: {listing}"
        chosen = max(near, key=lambda md: md.amplitude)
        assert chosen.amplitude >= MIN_AMPLITUDE * largest, (mn, listing)
        assert all(md is chosen or md.amplitude <= NEIGHBOUR_AMPLITUDE * chosen.amplitude
                   for md in near), (mn, listing)
        found[mn] = chosen
    return found


def _trend_ok(values, exact, flat):
    steps = np.abs(np.diff(values))
    return steps[1] <= steps[0] or np.max(np.abs(np.asarray(values) / exact - 1)) <= flat


@pytest.mark.slow_physics
def test_every_mode_rings_at_the_constant_q_root_on_three_meshes():
    table = {dx: _ring(dx, "constant_tan_delta") for dx in MESHES}
    for mn in MODES:
        f_exact, q_exact = _constant_q_root(*mn)
        freqs = [table[dx][mn].freq for dx in MESHES]
        qs = [table[dx][mn].Q for dx in MESHES]
        print(f"TM{mn}: f/f_exact {[round(f / f_exact, 6) for f in freqs]}, "
              f"Q/Q_exact {[round(q / q_exact, 5) for q in qs]}, Q*tan_delta exact {q_exact * TAN_DELTA:.5f}")
        for dx, f, q in zip(MESHES, freqs, qs):
            assert abs(f / f_exact - 1) <= F_BAR, (dx, mn, f, f_exact)
            assert abs(q / q_exact - 1) <= Q_BAR, (dx, mn, q, q_exact)
        assert _trend_ok(freqs, f_exact, 1e-3), (mn, freqs, f_exact)
        assert _trend_ok(qs, q_exact, 0.005), (mn, qs, q_exact)
    records = {r: _ring(MESHES[0], "constant_tan_delta", record_s=r * RECORD_S) for r in RECORD_FACTORS[1:]}
    records[1.0] = table[MESHES[0]]
    for mn in MODES:
        qs = [records[r][mn].Q for r in RECORD_FACTORS]
        print(f"TM{mn}: Q over records {RECORD_FACTORS} x {RECORD_S * 1e9:.0f} ns: {[round(q, 3) for q in qs]}")
        assert all(abs(q / qs[0] - 1) <= RECORD_Q_BAR for q in qs[1:]), (mn, qs)


@pytest.mark.slow_physics
def test_constant_sigma_control_rings_at_its_own_root_with_q_proportional_to_f():
    found = _ring(MESHES[0], "constant_sigma")
    for mn, md in found.items():
        f_exact, q_exact = _sigma_root(*mn, SIGMA)
        assert abs(md.freq / f_exact - 1) <= F_BAR, (mn, md.freq, f_exact)
        assert abs(md.Q / q_exact - 1) <= Q_BAR, (mn, md.Q, q_exact)
    assert found[MODES[-1]].Q * TAN_DELTA >= 2.0
