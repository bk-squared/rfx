"""Measure TM and TE frequencies and Q of a PEC cavity with a lossy slab."""

import argparse
import cmath
import io
import json
import math
import sys
import warnings
from contextlib import redirect_stdout
from pathlib import Path

import jax
import numpy as np
from scipy.optimize import newton

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from rfx import Box, ModulatedGaussian, Simulation
from rfx.boundaries.spec import Boundary, BoundarySpec
from rfx.harminv import matrix_pencil

SIDE = 240e-6
DEPTH = 105e-6
EPS_R = 11.6964
SIGMA = 0.242
BAND = (200e9, 760e9)
MODES = {"TM": (266.63e9, 561.35e9, 706.21e9), "TE": (335.26e9, 669.34e9)}


def graded_heights(n):
    """Cells of 60/n um up to the one that holds the slab face, then 1 to 1.25 times wider."""
    dz = 60e-6 / n
    below = math.floor(DEPTH / dz) + 1
    rest = SIDE - below * dz
    widths = np.linspace(1., 1.25, round(rest / (1.125 * dz)))
    return np.concatenate([np.full(below, dz), widths * rest / widths.sum()])


def ringdown(n, smoothing, graded):
    """Record 2 ns after the two current pulses and retain the run's preflight."""
    dx = 60e-6 / n
    options = {"dz_profile": graded_heights(n)} if graded else {}
    domain = (SIDE, 4 * dx, SIDE)
    wall = Boundary(lo="pec", hi="pec")
    sim = Simulation(freq_max=1e12, domain=domain, dx=dx, precision="float64",
                     boundary=BoundarySpec(x=wall, y="periodic", z=wall), **options)
    sim.add_material("slab", eps_r=EPS_R, sigma=SIGMA)
    sim.add(Box((0., 0., 0.), (SIDE, domain[1], DEPTH)), material="slab")
    sim.freeze_mesh()
    pulse = ModulatedGaussian(f0=sum(BAND) / 2, bandwidth=0.8)
    xy = (SIDE / 2, domain[1] / 2)
    for component in ("ez", "ey"):
        sim.add_source((*xy, 174e-6), component, waveform=pulse, amplitude_kind="current")
        for z in (198e-6, 54e-6, 138e-6):
            sim.add_probe((*xy, z), component)
    realized = sim.realized_geometry()
    cells = [axis.n_cells for axis in realized.domain]
    if cells != [4 * n, 4, len(graded_heights(n)) if graded else 4 * n] or realized.refused or realized.refused_thin_conductors:
        raise ValueError(f"Unexpected cavity realization: {cells}, {realized.refused}, "
                         f"{realized.refused_thin_conductors}")
    lo, hi = realized.entities[0].axes[2].cell_range
    z = realized.nodes[2]
    k = int(np.searchsorted(z, DEPTH)) - 1
    fill = float((DEPTH - z[k]) / (z[k + 1] - z[k]))
    dt = realized.dt
    end = 2 * pulse.t0
    output = io.StringIO()
    with redirect_stdout(output), warnings.catch_warnings(record=True) as findings:
        result = sim.run(n_steps=math.ceil((end + 2e-9) / dt), subpixel_smoothing=smoothing)
    series = np.asarray(result.time_series, dtype=np.float64)[math.ceil(end / dt):]
    return series, dt, {
        "n": n, "smoothing": smoothing, "graded": graded, "cells": cells, "dt": dt, "sigma_S_per_m": SIGMA, "eps_r": EPS_R,
        "slab_z_cells": int(hi - lo), "face_fill": fill,
        "preflight": output.getvalue(), "warnings": [str(w.message) for w in findings],
    }


def reference(family, guess):
    """Solve the slab dispersion for complex angular frequency with exp(+jωt)."""
    def dispersion(omega):
        eps = EPS_R - 1j * SIGMA / (omega * 8.8541878128e-12)
        k2 = (omega / 299792458.0) ** 2
        kt2 = (math.pi / SIDE) ** 2
        b1 = cmath.sqrt(eps * k2 - kt2)
        b2 = cmath.sqrt(k2 - kt2)
        t1, t2 = cmath.tan(b1 * DEPTH), cmath.tan(b2 * (SIDE - DEPTH))
        if family == "TM":
            return b1 / eps * t1 + b2 * t2
        return b1 / t1 + b2 / t2

    omega = newton(dispersion, 2 * math.pi * guess, rtol=1e-14)
    return omega.real / (2 * math.pi), omega.real / (2 * omega.imag)


def measure(series, dt):
    """Match poles per field component and use the median over its three probes.

    Resolve the weak poles too. The default singular-value cutoff biases
    the lowest TM decay differently at each probe by an amount comparable
    to its discretization error.
    """
    modes = []
    for family, traces in zip(MODES, np.split(series, 2, axis=1), strict=True):
        spectra = [matrix_pencil(trace, dt, *BAND, sv_threshold=1e-9) for trace in traces.T]
        for guess in MODES[family]:
            f_ref, q_ref = reference(family, guess)
            poles = [min(spectrum, key=lambda mode: abs(mode.freq - f_ref)) for spectrum in spectra]
            if any(pole.decay <= 0 for pole in poles):
                raise ValueError(f"Non-decaying {family} pole near {f_ref} Hz: {poles}")
            f = float(np.median([pole.freq for pole in poles]))
            q = float(np.median([pole.Q for pole in poles]))
            modes.append(dict(family=family, f_ref=f_ref, Q_ref=q_ref, f_rfx=f, Q_rfx=q,
                              e=q_ref / q - 1, frequency_error=f / f_ref - 1,
                              q_spread=np.ptp([pole.Q for pole in poles]) / q,
                              max_error=max(pole.error for pole in poles)))
    return modes


def validate(n, smoothing="full_tensor", graded=False):
    """Resolve weak per-step damping in double precision and return frequencies in Hz."""
    with jax.enable_x64():
        series, dt, info = ringdown(n, smoothing, graded)
    return {**info, "modes": measure(series, dt)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, choices=(13, 17, 25), required=True)
    parser.add_argument("--smoothing", choices=("true", "full_tensor"), default="full_tensor")
    parser.add_argument("--graded", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = validate(args.n, True if args.smoothing == "true" else args.smoothing, args.graded)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
