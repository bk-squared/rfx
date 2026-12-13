from __future__ import annotations

import contextlib

import dataclasses as _dc

import numpy as np

from rfx import Box, Simulation

from rfx.boundaries.spec import Boundary, BoundarySpec

from rfx.sources.sources import GaussianPulse

_EPS_R = 3.66

_H_SUB = 254e-6

_W_TRACE = 600e-6

_DX = 80e-6

_DOMAIN = (8e-3, 3e-3, 754e-6)

_CPML_LAYERS = 8

_FREQ_MAX = 5e9

_X_FEED = 2.0e-3

_X_MSL = 5.5e-3

_FEED_DIRECTION = "-x"

_REFPLANE_N = 10

_N_PROBES = 3

_NO_LW_DRIVE_SENTINEL = 10_000_000

class RefplaneCapture:
    """Per-drive raw payloads captured from ``_forward_from_materials``."""

    def __init__(self) -> None:
        self.runs: list[dict] = []
        self.grid = None
        self.positive_control: list[dict] = []

@contextlib.contextmanager
def refplane_instrumentation(n_cells: int = _REFPLANE_N):
    """Swap ``reference_plane_cells`` on and pass a legal ``_sparam_drive_idx``.

    See the module docstring (blocker B1) for why both halves are required and
    why the sentinel — not ``0`` — is used on a run with no lw drive.
    """
    cap = RefplaneCapture()
    orig = Simulation._forward_from_materials

    def patched(self, grid, materials, debye_spec, lorentz_spec, **kw):
        lw_slots = [k for k, pe in enumerate(self._ports)
                    if pe.impedance != 0.0]
        driven = [k for k in lw_slots if self._ports[k].excite]
        if len(driven) > 1:
            raise RuntimeError(
                "refplane instrumentation: more than one lw port is excited on "
                "this run; the single-drive assumption behind "
                "_sparam_drive_idx does not hold.")
        drive_idx = (lw_slots.index(driven[0]) if driven
                     else _NO_LW_DRIVE_SENTINEL)
        saved = list(self._ports)
        try:
            self._ports = [
                _dc.replace(pe, reference_plane_cells=int(n_cells))
                if pe.impedance != 0.0 else pe
                for pe in saved
            ]
            kw["_sparam_drive_idx"] = drive_idx
            raw = orig(self, grid, materials, debye_spec, lorentz_spec, **kw)
        finally:
            self._ports = saved
        if not isinstance(raw, dict):
            return raw

        rp = raw.get("wire_refplane")
        if rp is None or len(rp) == 0:
            raise AssertionError(
                "refplane instrumentation: raw['wire_refplane'] is empty — the "
                "reference planes did not register. Do not trust anything "
                "downstream.")
        wire = raw.get("wire") or ()
        excite_flags = [bool(s.excite) for s, _ in wire]
        expect = [bool(pe.excite) for pe in saved if pe.impedance != 0.0]
        if excite_flags != expect:
            raise AssertionError(
                "refplane instrumentation: the drive index changed WHAT IS "
                f"EXCITED (accumulator excite={excite_flags}, lane intent="
                f"{expect}). Refusing to continue.")
        cap.positive_control.append({
            "drive_idx": int(drive_idx),
            "n_refplane_specs": int(len(rp)),
            "lw_excite_flags": excite_flags,
            "lane_intent": expect,
        })
        cap.grid = grid
        cap.runs.append(raw)
        return raw

    Simulation._forward_from_materials = patched
    try:
        yield cap
    finally:
        Simulation._forward_from_materials = orig

def b_msl_probe0(v0, i0, z0_hj):
    """``_b_msl`` reproduced verbatim: ``(V0 - Z_hj I)/(2 sqrt(Z_hj))``.

    The factor 2 is written out here on purpose — it is exactly what makes
    ``b_msl`` a FULL-amplitude power wave (``b = V-/sqrt(Z)``), which is why
    F3 divides ``|out|`` by ``sqrt(Re Zc)`` and NOT by ``2 sqrt(Re Zc)``.
    """
    return (np.asarray(v0, dtype=np.complex128)
            - float(z0_hj) * np.asarray(i0, dtype=np.complex128)) / (
                2.0 * np.sqrt(float(z0_hj)))
