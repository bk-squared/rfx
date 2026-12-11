"""Coaxial line reflection against the closed form, retaken on three meshes.

Retakes the cases of ``tests/fixtures/coax_broad_e5/`` (short, open, matched,
25 and 100 ohm loads on two lines, 4-12 GHz) on the current code with the
coax chain battery's own setup: its board, drive, record length, plane rule,
realized-geometry refusal and settling witness
(``coax_chain_battery_measure.py``, imported). Only the line radii and the
load change here. Rungs name annulus cells, ``dx = (b - a) / rung``.

    python scripts/diagnostics/coax_closed_form_retake.py \
        --line alt_63ohm --dut matched --rung 4 --out DIR [--run-id ID]
"""
from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

import numpy as np

from rfx.api import Simulation
from rfx.sources.coaxial_port import coaxial_tem_characteristic_impedance
from rfx.sources.sources import GaussianPulse

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location(
    "coax_chain_battery_measure", HERE / "coax_chain_battery_measure.py")
battery = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(battery)

LINES = {"sma_48ohm": (0.635e-3, 2.055e-3), "alt_63ohm": (0.5e-3, 2.3e-3)}
LOADS = {"short": None, "open": None, "matched": None, "r25": 25.0, "r100": 100.0}
SCHEMA = "rfx.coax_closed_form_retake"


def use_line(line: str) -> tuple[float, float]:
    a, b = LINES[line]
    battery.port_radii = lambda: (a, b)

    def build_sim(rung, dut, *, drive=battery.DEFAULT_DRIVE, domain=None):
        domain = battery.DOMAIN_ONEPORT if domain is None else domain
        sim = Simulation(freq_max=battery.FREQ_MAX, domain=domain, boundary="cpml",
                         cpml_layers=battery.CPML_LAYERS, dx=battery.dx_of(rung))
        sim.add_coaxial_port((domain[0] / 2.0, domain[1] / 2.0, domain[2] / 2.0),
                             face="top", pin_length=5.0e-3, pin_radius=a, outer_radius=b,
                             waveform=GaussianPulse(**battery.DRIVES[drive]))
        return sim

    battery.build_sim = build_sim
    return a, b


def closed_form(dut: str, z0: float) -> complex:
    if dut == "short":
        return -1.0 + 0j
    if dut == "open":
        return 1.0 + 0j
    r = z0 if dut == "matched" else LOADS[dut]
    return complex((r - z0) / (r + z0))


def solve(sim, dut: str, n_steps: int):
    kw = {"dut_offset_cells": int(battery.DUT_OFFSET_CELLS),
          "n_steps": int(n_steps), "freqs": battery.jnp.asarray(battery.FREQS)}
    if dut in ("short", "open"):
        kw["termination"] = dut
    else:
        kw["termination"] = "matched"
        if LOADS[dut] is not None:
            kw["dut_impedance"] = LOADS[dut]
    return sim.compute_coaxial_line_reflection(**kw)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--line", choices=sorted(LINES), required=True)
    ap.add_argument("--dut", choices=sorted(LOADS), required=True)
    ap.add_argument("--rung", type=int, choices=battery.RUNGS, required=True)
    ap.add_argument("--record-units", type=float, default=battery.DEFAULT_RECORD_UNITS)
    ap.add_argument("--drive", choices=sorted(battery.DRIVES), default=battery.DEFAULT_DRIVE)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--n-steps", type=int, default=None)
    args = ap.parse_args(argv)

    a, b = use_line(args.line)
    geo_dut = args.dut if args.dut in battery.DUTS else "short"
    sim = battery.build_sim(args.rung, geo_dut, drive=args.drive)
    geo = battery.assert_realized(sim, args.rung, geo_dut)
    pf = battery.preflight_record(sim)
    n_steps = args.n_steps or battery.record_steps(sim._build_grid(), args.record_units)
    z_tem = coaxial_tem_characteristic_impedance(a, b)

    rec = battery._base(args, "closed_form_retake", args.dut, args.rung)
    rec.update({
        "schema": SCHEMA, "line": args.line, "pin_radius_m": a, "outer_radius_m": b,
        "z_tem_analytic_ohm": z_tem, "drive": args.drive,
        "record_units": float(args.record_units), "n_steps": int(n_steps),
        "dx_m": battery.dx_of(args.rung), "realized": geo, "preflight": pf,
        "closed_form_at_z_tem": battery._c(np.full(len(battery.FREQS), closed_form(args.dut, z_tem))),
        "load_ohm": LOADS[args.dut],
    })
    battery._log(f"closed-form retake line={args.line} dut={args.dut} rung={args.rung} n_steps={n_steps}")
    with battery._Captured() as cap:
        res = solve(sim, args.dut, n_steps)
        rec["result"] = battery._one_port_record(res)
    rec["warnings"] = cap.warnings
    rec["wall_s"] = cap.wall
    rec["peak_memory"] = battery.peak_memory()
    args.out.mkdir(parents=True, exist_ok=True)
    battery._write(args.out / f"retake_{args.line}_{args.dut}_rung{args.rung}.json", rec)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
