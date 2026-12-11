from __future__ import annotations

import json

from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]

C0 = 299_792_458.0

ETA0 = 376.730313668

MAX_TOL = 0.05

_NOISE_FLOOR_FIXTURE = (
    REPO / "tests" / "fixtures" / "waveguide_broad_e5" / "noise_floor_measurement.json"
)

def _committed_noise_floor() -> float:
    """Read the committed empty-guide noise-floor measurement (T2.4).

    Raises rather than falling back to the retired 0.0021 constant — a missing or
    malformed measurement must surface, not silently resurrect the bare number
    T2.4 set out to retire.
    """
    return float(json.loads(_NOISE_FLOOR_FIXTURE.read_text())["noise_floor"])

def airy_slab(f, eps_r, L, fc_v):
    fc_d = fc_v / np.sqrt(eps_r)
    z_v = ETA0 / np.sqrt(1.0 - (fc_v / f) ** 2)
    z_d = (ETA0 / np.sqrt(eps_r)) / np.sqrt(1.0 - (fc_d / f) ** 2)
    rho = (z_d - z_v) / (z_d + z_v)
    tau = 2 * z_d / (z_d + z_v)
    tau_back = 2 * z_v / (z_d + z_v)
    beta_d = (2 * np.pi * f * np.sqrt(eps_r) / C0) * np.sqrt(1.0 - (fc_d / f) ** 2)
    delta = beta_d * L
    e2 = np.exp(-2j * delta)
    denom = 1.0 - rho * rho * e2
    s11 = rho * (1.0 - e2) / denom
    s21 = tau * tau_back * np.exp(-1j * delta) / denom
    return s11, s21
