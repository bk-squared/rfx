"""Peak memory and wall time of one forward() gradient on the coax battery's rung-4 one-port board."""
from __future__ import annotations

import json
import resource
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import coax_chain_battery_measure as bat  # noqa: E402

THETA0 = 1.0


def rss_gib():
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 2 ** 30 if sys.platform == "darwin" else r / 2 ** 20


def main(argv):
    mode = argv[1]
    sim = bat.build_sim(bat.AD_RUNG, "short")
    port = sim._coaxial_ports[0]
    grid = sim._build_grid()
    dx = float(grid.dx)
    full = bat.record_steps(grid, bat.DEFAULT_RECORD_UNITS)
    steps = {"build": 20, "short": 600, "double": 1200, "full": full}[mode]
    cx, cy = float(port.position[0]), float(port.position[1])
    box = ((cx - 1.5e-3, cy - 1.5e-3, 0.010), (cx + 1.5e-3, cy + 1.5e-3, 0.010 + 6 * dx))
    b = sim._design_box_bounds_from_corners(grid, box)
    shape = (b[1] - b[0], b[3] - b[2], b[5] - b[4])
    out = {"mode": mode, "grid": [int(s) for s in grid.shape], "dx": dx,
           "n_steps": steps, "full_record_steps": full, "box_m": box,
           "box_cells": list(b), "box_shape": list(shape),
           "port": {"position": [float(v) for v in port.position],
                    "pin_length": float(port.pin_length)},
           "device": str(jax.devices()[0])}

    def loss(theta):
        eps = jnp.full(shape, 1.0, jnp.float32) * (1.0 + theta)
        r = sim.forward(n_steps=steps, port_s11_freqs=bat.AD_FREQS, skip_preflight=True,
                        design_box=box, design_eps_override=eps, checkpoint=False)
        s = jnp.asarray(r.s_params)
        out.setdefault("s_shape", list(s.shape))
        return jnp.sum(jnp.abs(s) ** 2)

    t = time.time()
    v, g = jax.value_and_grad(loss)(jnp.float32(THETA0))
    out.update(loss=float(v), grad=float(g), wall_s=time.time() - t, peak_rss_gib=rss_gib())
    print("PROBE " + json.dumps(out), flush=True)


if __name__ == "__main__":
    main(sys.argv)
