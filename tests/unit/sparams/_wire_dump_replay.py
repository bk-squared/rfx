from __future__ import annotations

import json

from pathlib import Path

from typing import Any

import numpy as np

def _complex_to_jsonable(arr: np.ndarray) -> list[Any]:
    arr = np.asarray(arr)
    return [{"re": float(np.real(x)), "im": float(np.imag(x))} for x in arr.reshape(-1)]

def _load_dump(path: Path) -> dict[str, Any]:
    with np.load(path, allow_pickle=True) as data:
        metadata = json.loads(str(data["metadata_json"].item()))
        return {
            "metadata": metadata,
            "freqs": np.asarray(data["freqs_hz"], dtype=np.float64),
            "raw_v": np.asarray(data["raw_voltages_fdt"], dtype=np.complex128),




            "raw_vp": (
                np.asarray(data["raw_port_voltages_fdt"],
                           dtype=np.complex128)
                if "raw_port_voltages_fdt" in data else None
            ),



            "raw_vref": (
                np.asarray(data["raw_drive_ref_voltages_fdt"],
                           dtype=np.complex128)
                if "raw_drive_ref_voltages_fdt" in data else None
            ),
            "raw_i": np.asarray(data["raw_currents"], dtype=np.complex128),
            "z0": np.asarray(data["port_impedances_ohm"], dtype=np.float64),
            "cell_counts": np.asarray(data["port_cell_counts"], dtype=np.int64),
            "production_s": np.asarray(data["production_smatrix"], dtype=np.complex128),
            "port_names": tuple(str(x) for x in data["port_names"].tolist()),
            "driven": tuple(int(x) for x in data["driven_port_indices"].tolist()),
        }

def replay_wire_port_vi_dump(path: Path, *, atol: float = 1e-9, rtol: float = 1e-6) -> dict[str, Any]:
    dump = _load_dump(path)
    freqs = dump["freqs"]
    raw_v = dump["raw_v"]
    raw_vp = dump["raw_vp"]
    raw_vref = dump["raw_vref"]
    raw_i = dump["raw_i"]
    z0 = dump["z0"]
    cell_counts = dump["cell_counts"]
    production_s = dump["production_s"]
    driven = dump["driven"]
    port_names = dump["port_names"]

    if raw_v.shape != raw_i.shape:
        raise ValueError(f"raw voltage/current shape mismatch: {raw_v.shape} vs {raw_i.shape}")
    if raw_v.ndim != 3:
        raise ValueError(
            "raw_voltages_fdt/raw_currents must have shape "
            f"(n_driven, n_ports, n_freqs); got {raw_v.shape}"
        )
    n_driven, n_ports, n_freqs = raw_v.shape
    if freqs.shape != (n_freqs,):
        raise ValueError(f"freqs shape {freqs.shape} incompatible with raw shape {raw_v.shape}")
    if z0.shape != (n_ports,):
        raise ValueError(f"port_impedances_ohm must have shape ({n_ports},); got {z0.shape}")
    if cell_counts.shape != (n_ports,) or np.any(cell_counts <= 0):
        raise ValueError(
            f"port_cell_counts must contain positive counts with shape ({n_ports},); "
            f"got {cell_counts}"
        )
    if production_s.shape != (n_ports, n_ports, n_freqs):
        raise ValueError(
            "production_smatrix shape must be "
            f"({n_ports}, {n_ports}, {n_freqs}); got {production_s.shape}"
        )
    if len(driven) != n_driven:
        raise ValueError(f"driven_port_indices length {len(driven)} != n_driven {n_driven}")

    if raw_vp is not None and raw_vp.shape != raw_v.shape:
        raise ValueError(
            "raw_port_voltages_fdt shape "
            f"{raw_vp.shape} != raw_voltages_fdt shape {raw_v.shape}"
        )
    if raw_vref is not None and raw_vref.shape != raw_v.shape:
        raise ValueError(
            "raw_drive_ref_voltages_fdt shape "
            f"{raw_vref.shape} != raw_voltages_fdt shape {raw_v.shape}"
        )




    offdiag_frame = str(
        dump["metadata"].get("offdiag_frame", "percell"))
    if offdiag_frame not in ("percell", "wholeport"):
        raise ValueError(f"unknown offdiag_frame {offdiag_frame!r}")
    if offdiag_frame == "wholeport" and raw_vp is None:
        raise ValueError(
            "offdiag_frame='wholeport' requires the raw_port_voltages_fdt "
            "channel — the whole-port waves cannot be replayed without it")

    replay_s = np.zeros((n_ports, n_ports, n_freqs), dtype=np.complex128)
    for drive_row, driven_port in enumerate(driven):
        v_drive = raw_v[drive_row, driven_port, :]




        v_drive_ref = (raw_vref[drive_row, driven_port, :]
                       if raw_vref is not None else v_drive)
        i_drive = raw_i[drive_row, driven_port, :]
        safe_i = np.where(np.abs(i_drive) > 0.0, i_drive, 1e-30 + 0j)
        if raw_vp is not None:




            z_in = raw_vp[drive_row, driven_port, :] / safe_i
        else:

            z_in = -v_drive_ref / safe_i

        for receiver in range(n_ports):
            if receiver == driven_port:
                replay_s[receiver, driven_port, :] = (
                    (z_in - z0[receiver]) / (z_in + z0[receiver])
                )
                continue

            if offdiag_frame == "wholeport":


                b_receiver = (
                    raw_vp[drive_row, receiver, :]
                    - z0[receiver] * raw_i[drive_row, receiver, :]
                ) / (2.0 * np.sqrt(z0[receiver]))
                a_driven = (
                    raw_vp[drive_row, driven_port, :]
                    + z0[driven_port] * i_drive
                ) / (2.0 * np.sqrt(z0[driven_port]))
                safe_a = np.where(np.abs(a_driven) > 0.0, a_driven, 1.0 + 0j)
                replay_s[receiver, driven_port, :] = b_receiver / safe_a
                continue

            z_cell_receiver = z0[receiver] / float(cell_counts[receiver])
            z_cell_driven = z0[driven_port] / float(cell_counts[driven_port])

            b_receiver = (
                raw_v[drive_row, receiver, :]
                - z_cell_receiver * raw_i[drive_row, receiver, :]
            ) / (2.0 * np.sqrt(z_cell_receiver))
            a_driven = (
                -v_drive_ref + z_cell_driven * i_drive
            ) / (2.0 * np.sqrt(z_cell_driven))
            safe_a = np.where(np.abs(a_driven) > 0.0, a_driven, 1.0 + 0j)
            replay_s[receiver, driven_port, :] = b_receiver / safe_a

    diff = np.abs(replay_s - production_s)
    allowed = atol + rtol * np.maximum(np.abs(replay_s), np.abs(production_s))
    ok = bool(np.all(diff <= allowed))
    return {
        "status": "passed" if ok else "failed",
        "dump": str(path),
        "metadata": dump["metadata"],
        "n_ports": n_ports,
        "n_freqs": n_freqs,
        "freqs_hz": freqs.tolist(),
        "port_names": list(port_names),
        "port_cell_counts": cell_counts.astype(int).tolist(),
        "max_abs_diff": float(np.max(diff)) if diff.size else 0.0,
        "max_allowed": float(np.max(allowed)) if allowed.size else float(atol),
        "atol": float(atol),
        "rtol": float(rtol),
        "replayed_smatrix_complex_flat": _complex_to_jsonable(replay_s),
    }
