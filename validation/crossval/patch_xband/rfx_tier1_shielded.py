"""X-band patch cross-validation, Tier 1: the shielded resonances computed with rfx.

The structure of docs/crossval/patch_xband_4solver.md, section 1, in the all-PEC box
of section 2: lossless RO4003C, zero-thickness PEC sheets, the feed shorted to the
x = 0 wall. An interior Ez point source rings the cavity; a matrix-pencil census of a
five-plus-five Ez probe cross after the source has ended gives each mode's frequency,
and the sign changes along the cross count its nodal lines along x and y. Each mesh
has a node 0.35 of a cell inside every free metal edge
(rfx.mesh_edges.edge_aware_profiles), so the sheets' effective edges lie near the drawn
edges on every mesh. The prong and feed ends that butt into the patch body are seams
inside one conductor, not edges; the per-sheet realization warnings printed for them
do not apply to the joined conductor.

Usage: python rfx_tier1_shielded.py OUT.json 4,6,8  (substrate cells per mesh)
"""

import json
import math
import sys

import numpy as np

from rfx import Box, GaussianPulse, Simulation
from rfx.harminv import matrix_pencil
from rfx.mesh_edges import edge_aware_profiles

mm = 1e-3
EPS_R = 3.38
H = 0.787 * mm
LX, LY, LZ = 30.595 * mm, 30.129 * mm, 10.787 * mm
XP0, L, YP0, W = 12.0 * mm, 8.595 * mm, 10.0 * mm, 10.129 * mm
WF, D, G = 1.8 * mm, 2.4 * mm, 0.9 * mm
YC = YP0 + W / 2
T_REC = 15e-9
START_FRAC = 0.2
BAND = (6e9, 14e9)
N_LINE = 5


def shapes():
    xi = XP0 + D
    metal = [
        Box((xi, YP0, H), (XP0 + L, YP0 + W, H)),
        Box((XP0, YP0, H), (xi, YC - WF / 2 - G, H)),
        Box((XP0, YC + WF / 2 + G, H), (xi, YP0 + W, H)),
        Box((0, YC - WF / 2, H), (xi, YC + WF / 2, H)),
    ]
    return metal, Box((0, 0, 0), (LX, LY, H))


def build(n_sub):
    dx = H / n_sub
    metal, substrate = shapes()
    profiles = edge_aware_profiles(
        (LX, LY, LZ), dx, sheets=metal, solids=[substrate], axes="xyz"
    )
    sim = Simulation(
        freq_max=15e9,
        domain=(LX, LY, LZ),
        dx=dx,
        boundary="pec",
        cpml_layers=0,
        snap="strict",
        **profiles,
    )
    sim.add_material("ro4003c", eps_r=EPS_R, sigma=0.0)
    sim.add(substrate, material="ro4003c")
    for sheet in metal:
        sim.add_thin_conductor(sheet)
    sim.add_source(
        position=(XP0 + 0.8 * L, YP0 + 0.3 * W, H / 2),
        component="ez",
        amplitude_kind="field",
        waveform=GaussianPulse(f0=9.5e9, bandwidth=1.2),
    )
    xc = XP0 + 0.5 * L
    for t in np.linspace(-0.4, 0.4, N_LINE):
        sim.add_probe(position=(xc + t * L, YC + 0.3 * W, H / 2), component="ez")
    for t in np.linspace(-0.4, 0.4, N_LINE):
        sim.add_probe(position=(xc + 0.11 * L, YC + t * W, H / 2), component="ez")
    return sim


def census(signals, dt):
    seen = []
    for s in signals:
        for m in matrix_pencil(s, dt, *BAND):
            if (
                m.Q > 2
                and abs(m.amplitude) > 1e-12
                and not any(abs(m.freq - g.freq) / m.freq < 2e-3 for g in seen)
            ):
                seen.append(m)
    seen.sort(key=lambda m: m.freq)
    if not seen:
        return []
    poles = [-m.decay + 2j * math.pi * m.freq for m in seen]
    n = np.arange(len(signals[0]))
    basis = np.column_stack(
        [np.exp(p * dt) ** n for p in poles]
        + [np.exp(np.conjugate(p) * dt) ** n for p in poles]
    )
    amps = np.array(
        [
            np.linalg.lstsq(basis, np.asarray(y, dtype=complex), rcond=None)[0][
                : len(poles)
            ]
            for y in signals
        ]
    )
    rows = []
    for k, m in enumerate(seen):
        a = amps[:, k]
        ref = a[int(np.argmax(np.abs(a)))]
        profile = np.real(a * np.conjugate(ref)) / max(abs(ref) ** 2, 1e-300)
        rows.append(
            dict(
                f_ghz=m.freq / 1e9,
                q=float(m.Q),
                fit_error=float(m.error),
                x_sign_changes=int(np.sum(np.diff(np.sign(profile[:N_LINE])) != 0)),
                y_sign_changes=int(np.sum(np.diff(np.sign(profile[N_LINE:])) != 0)),
                amplitude=float(np.mean(np.abs(a))),
            )
        )
    return rows


def run(n_sub):
    sim = build(n_sub)
    grid = sim._build_nonuniform_grid()
    result = sim.run(n_steps=int(math.ceil(T_REC / float(grid.dt))))
    series = np.asarray(result.time_series, dtype=float)
    start = int(series.shape[0] * START_FRAC)
    return dict(
        substrate_cells=n_sub,
        steps=int(series.shape[0]),
        dt_s=float(result.dt),
        modes=census(
            [series[start:, i] for i in range(series.shape[1])], float(result.dt)
        ),
    )


if __name__ == "__main__":
    out = [run(int(n)) for n in sys.argv[2].split(",")]
    with open(sys.argv[1], "w") as f:
        json.dump(out, f, indent=1)
    for r in out:
        for m in r["modes"]:
            print(
                r["substrate_cells"],
                f"{m['f_ghz']:.4f} GHz",
                m["x_sign_changes"],
                m["y_sign_changes"],
            )
