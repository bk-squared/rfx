"""Compare TE slab powers at fixed transverse wavenumber on one requested mesh.

Run from the checkout with python -m scripts.validation.oblique_slab_airy.
The open Bloch source needs a fixed record. The host pencil checks its tail
on the physical Ez and collocated Hy samples used for each power ratio.
"""

import argparse
import json
import sys
from pathlib import Path

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from rfx import Box, Simulation, ringdown
from rfx.core.yee import EPS_0
from rfx.grid import C0, Grid
from rfx.measurement.record_end import injection_end
from rfx.probes.probes import flux_spectrum, subtract_flux_monitors
from rfx.sparams._tail_witness import tail_share_witness

DOMAIN = (70e-3, 4e-3, 4e-3)
FRONT, BACK = 20e-3, 50e-3
THICKNESS = 10e-3
EPS_R, SIGMA = 2.2, 1e-3
F0, BANDWIDTH, ANGLE = 10.73e9, 0.148, 30.
FREQS = np.linspace(7.4e9, 14e9, 133, dtype=np.float32)
RECORD_S = 10e-9
TAIL_LIMIT = 1e-2


def scene(dx, slab, freqs=FREQS):
    sim = Simulation(freq_max=14e9, domain=DOMAIN, dx=dx, cpml_layers=20,
                     boundary=dict(x="cpml", y="periodic", z="periodic"))
    if slab:
        x = (DOMAIN[0] - THICKNESS) / 2
        sim.add_material("slab", eps_r=EPS_R, sigma=SIGMA)
        sim.add(Box((x, 0., 0.), (x + THICKNESS, *DOMAIN[1:])), material="slab")
    sim.add_tfsf_source(f0=F0, bandwidth=BANDWIDTH, polarization="ez", angle_deg=ANGLE)
    for name, x in (("front", FRONT), ("back", BACK)):
        sim.add_flux_monitor(axis="x", coordinate=x, freqs=freqs, name=name)
    return sim


def steps(dx):
    return int(np.ceil(RECORD_S / Grid.courant_dt(dx)))


def airy(freqs):
    """TE admittance is proportional to kx. Positive time phase gives Im(kx) < 0."""
    f = np.asarray(freqs, dtype=float)
    omega = 2 * np.pi * f
    sine = F0 * np.sin(np.deg2rad(ANGLE)) / f
    air = np.sqrt(1 - sine**2)
    slab = np.sqrt(EPS_R - 1j * SIGMA / (omega * EPS_0) - sine**2)
    r = (air - slab) / (air + slab)
    p = np.exp(-1j * omega * slab * THICKNESS / C0)
    denominator = 1 - (r * p)**2
    return (np.rad2deg(np.arcsin(sine)),
            abs(r * (1 - p**2) / denominator)**2,
            abs((1 - r**2) * p / denominator)**2)


def powers(empty, slab):
    """Subtract incident fields before forming reflected power, positive toward -x."""
    ref, sample = empty.flux_monitors, slab.flux_monitors
    reflected = subtract_flux_monitors(sample["front"], ref["front"])
    incident = np.asarray(flux_spectrum(ref["front"]), dtype=float)
    through = np.asarray(flux_spectrum(ref["back"]), dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return (-np.asarray(flux_spectrum(reflected)) / incident,
                np.asarray(flux_spectrum(sample["back"])) / through, through / incident)


def _run(dx, slab):
    """TE is invariant in z. Retain every y and both half-cell H samples."""
    sim = scene(dx, slab)
    grid = sim._build_grid()
    for x in (FRONT, BACK):
        left = grid.node_of("x", grid.index_of("x", x) - 1)
        for j in range(grid.ny):
            y = grid.node_of("y", j)
            for component, position in (("ez", x), ("hy", left), ("hy", x)):
                sim.add_probe((position, y, 0.), component)
    preflight = sim.preflight().format()
    result = sim.run(n_steps=steps(dx))
    records = np.asarray(result.time_series, float).reshape(-1, 2, grid.ny, 3)
    samples = np.stack((records[..., 0], records[..., 1:].mean(axis=-1)), axis=-1)
    source_end = injection_end(len(samples), grid.dt, sim=sim, grid=grid, records=sim._probes)
    return result, samples, preflight, source_end


def _witness(samples, dt, freqs, source_end):
    """Use the multichannel rfx.ringdown pencil behind the shared record-end test.

    Each channel keeps its own in-record denominator. Its physical E or H
    clock phase cancels in the magnitudes of the tail and fit disagreement.
    """
    report = dict(status="cannot judge", source_end_step=source_end)
    if source_end is None or source_end >= len(samples):
        return dict(report, reason="source end unavailable or outside the record")
    result = tail_share_witness([("Ez_Hy", samples)], dt, source_end, freqs, freq_max=14e9)
    share, error = result.share_per_bin, result.error_per_bin
    report.update(windows=result.window_starts)
    if result.status not in ("pass", "fail"):
        return dict(report, reason=result.reason, tail_fraction=[None] * len(freqs),
                    identification_error=[None] * len(freqs))
    ok = (share <= TAIL_LIMIT) & (error <= ringdown.RingdownSpec().witness_tol)
    report.update(tail_fraction=_numbers(share), identification_error=_numbers(error),
                  bin_ok=ok.tolist())
    if result.status != "pass" or not ok.all():
        return dict(report, reason=result.reason or "tail or identification error exceeds tolerance")
    return dict(report, status="pass")


def _numbers(values):
    return [float(v) if np.isfinite(v) else None for v in values]


def validate(dx):
    empty, incident, pre_empty, empty_end = _run(dx, False)
    slab, total, pre_slab, slab_end = _run(dx, True)
    grid = slab.grid
    freqs = np.asarray(slab.flux_monitors["front"].freqs, float)
    theta, reference_r, reference_t = airy(freqs)
    r, t, empty_t = powers(empty, slab)
    source_end = None if None in (empty_end, slab_end) else max(empty_end, slab_end)
    witnesses = {name: _witness(samples, float(grid.dt), freqs, source_end) for name, samples in (
        ("empty", incident), ("slab", total), ("reflected", total[:, 0] - incident[:, 0]))}
    ok = (all(w["status"] == "pass" for w in witnesses.values())
          and np.isfinite([r, t, empty_t]).all() and np.all(empty_t > 0))
    return dict(status="record witnessed" if ok else "cannot judge", dx_m=float(grid.dx),
                shape=list(map(int, grid.shape)), dt_s=float(grid.dt), steps=len(total),
                monitor_x_m={key: grid.node_of("x", m.index) for key, m in slab.flux_monitors.items()},
                preflight=dict(empty=pre_empty, slab=pre_slab),
                frequency_hz=freqs.tolist(), theta_deg=theta.tolist(),
                R2=_numbers(r), T2=_numbers(t), empty_T2=_numbers(empty_t),
                airy_R2=reference_r.tolist(), airy_T2=reference_t.tolist(),
                record_witness=witnesses)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dx", type=float, choices=(1e-3, 5e-4, 2.5e-4), required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.write_text(json.dumps(validate(args.dx), indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
