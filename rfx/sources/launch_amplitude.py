"""The drive an auxiliary plane-wave line needs to launch a wave of unit amplitude.

A soft source adds its sample to one node after the update, so the launched wave
is not the sample. With ``S = c dt / cell``, ``w = pi f dt`` and ``K`` the phase
of the wave per line node, the update equations of a line along the integer
direction ``m`` give

    launched / added = sin(w) / (S^2 sum_a m_a sin(m_a K)),

which is ``1 / (2 S cos(K / 2))`` on a line along an axis and ``1 / (2 S |m|)``
for long waves. A drive with a carrier uses the value at the
carrier; a baseband or caller-supplied waveform has none and uses the long-wave
value, whose error falls with the square of the cell.
"""

import numpy as np

from rfx.core.yee import EPS_0, MU_0
from rfx.errors import RfxRefusal

CARRIER_WAVEFORMS = ("modulated_gaussian", "continuous_wave")
_C0 = float(1.0 / np.sqrt(EPS_0 * MU_0))


def long_wave_drive(dt, cell):
    return float(2.0 * _C0 * dt / cell)


def carrier_drive(f0, dt, cell, across=0.0, xp=np):
    """Added over launched at ``f0``; ``across`` is half the transverse phase per cell."""
    courant = _C0 * dt / cell
    turn = np.sin(np.pi * f0 * dt)
    along = (turn / courant) ** 2 - xp.sin(across) ** 2
    return 2.0 * courant ** 2 * xp.sqrt(along * (1.0 - along)) / turn


def require_carrier(f0, dt, cell, *, maximum=1., across=0., angle=None):
    """The carrier must lie on the travelling branch below temporal Nyquist."""
    if not 0.0 < f0 * dt < 0.5:
        raise RfxRefusal(
            f"TF/SF: f0={f0 / 1e9:.12g} GHz must be positive and below the temporal Nyquist "
            f"frequency of {0.5 / dt / 1e9:.12g} GHz for dt={dt:.12g} s. Use smaller cells or a lower f0.")
    target = (np.sin(np.pi * f0 * dt) / (_C0 * dt / cell)) ** 2
    if abs(across) >= np.pi / 2 or not 0.0 < target - np.sin(across) ** 2 < maximum:
        tilt = "" if angle is None else f" and {angle:g} degrees"
        raise RfxRefusal(
            f"TF/SF: at {f0 / 1e9:g} GHz{tilt} the mesh carries no travelling plane wave "
            f"({_C0 / f0 / cell:.2g} cells per wavelength); use smaller cells or a lower f0")
    return target


def line_drive(waveform, f0, dt, cell, *, widest=None):
    """Calibrate at the source and require propagation over the entire line."""
    if waveform not in CARRIER_WAVEFORMS:
        return long_wave_drive(dt, cell)
    require_carrier(f0, dt, cell if widest is None else widest)
    return float(carrier_drive(f0, dt, cell))


def lattice_drive(waveform, f0, dt, cell, m, slowest):
    """``line_drive`` for the integer direction ``m``; ``slowest`` is the K where the line stops carrying waves."""
    m = np.abs(np.asarray(m, dtype=np.float64))
    courant, turn = _C0 * dt / cell, np.sin(np.pi * f0 * dt)
    if waveform not in CARRIER_WAVEFORMS:
        return long_wave_drive(dt, cell) * float(np.linalg.norm(m))
    target = require_carrier(f0, dt, cell, maximum=np.sum(np.sin(m * slowest / 2) ** 2))
    lo, hi = 0.0, float(slowest)
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if np.sum(np.sin(m * mid / 2) ** 2) < target else (lo, mid)
    return float(courant ** 2 * np.sum(m * np.sin(m * lo)) / turn)


def check_declared_carrier(sim, root):
    """Use the line's own calibration in preflight. Bloch checks the solved angle at setup."""
    from rfx.sources.tfsf import is_oblique, tfsf_from_declaration
    from rfx.sources.tfsf_discrete_plane_wave import launch_window_width
    entry = sim._tfsf
    if entry is None or entry.waveform not in CARRIER_WAVEFORMS:
        return
    if is_oblique(entry.angle_deg) and entry.method == "bloch":
        return
    grid = root.grid if root is not None else sim._build_realized_grid()
    if entry.closed_box:
        m = sim.tfsf_incidence()["m"]
        f0 = entry.f0 if entry.f0 is not None else sim._freq_max / 2
        lattice_drive(entry.waveform, f0, grid.dt, grid.dx, m, launch_window_width(m)[0])
    else:
        tfsf_from_declaration(entry, grid, sim._freq_max, bounds_only=True, dtype=np.float32)
