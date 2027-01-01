"""Advisory records for multi-device runs, built from realized grid counts."""

import jax

from rfx._diagnostic_transport import result_with_diagnostics
from rfx.diagnostic_records import Diagnostic

__all__ = ["split_axis_advisory", "with_split_axis_advisory"]

_MEASURED = {"measured_slowdown_3_devices": "1.51-1.69"}
_MEASUREMENT = (
    "In a measurement of October 2026 a vacuum box with its longest axis along y "
    f"took {_MEASURED['measured_slowdown_3_devices']} times as long per step as the "
    "same box with that axis along x on 3 RTX A6000 GPUs (CPML and PEC boundaries), "
    "and with CPML on 2 GPUs it ran slower than on one."
)


def split_axis_advisory(grid, n_devices, lane):
    """Report a grid whose longest axis is not the split axis x."""
    nx, ny, nz = grid.nx, grid.ny, grid.nz
    if not (n_devices > 1 and nx < max(ny, nz)):
        return ()
    axis, n_axis = ("y", ny) if ny >= nz else ("z", nz)
    return (Diagnostic(
        code="multi_device_split_axis", severity="advisory",
        subject="device split axis",
        path=lane,
        values={"nx": nx, "ny": ny, "nz": nz, "n_devices": n_devices,
                "longest_axis": axis, **_MEASURED},
        message=(
            f"This run splits the grid along x across {n_devices} devices, but x "
            f"has {nx} cells while {axis} has {n_axis}. {_MEASUREMENT} "
            "If the structure allows, put its longest axis along x. "
            "The run is not changed."
        ),
    ),)


def with_split_axis_advisory(result, devices, lane):
    """Attach the advisory to a multi-device result; ``devices=None`` means all."""
    n_devices = len(jax.devices() if devices is None else devices)
    return result_with_diagnostics(
        result, split_axis_advisory(result.grid, n_devices, lane))
