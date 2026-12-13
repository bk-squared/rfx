from __future__ import annotations

import numpy as np

import jax.numpy as jnp

from tests import _waveguide_chain_battery_fixture as F

from tests import _waveguide_chain_battery_gates as G

def _override_kw(sim, dut, kind, theta) -> dict:
    ov = F.design_override(sim, dut, theta, kind=kind)
    return {"eps_override": ov} if kind == "eps" else {"sigma_override": ov}

def _finite_s(S, *, tag: str):
    assert np.all(np.isfinite(np.asarray(S))), f"FD configuration defect BLOCKED: nonfinite S on {tag}"
    return S

def measure_fd_samples(sim, dut, kind, lane, objectives) -> tuple[object, dict, dict]:
    """Called in x64. Certify ALL arms before the first solve; reuse f0 for identity."""
    validity = F.assert_fd_stencil_admissible(sim, dut, kind)
    samples = []
    for theta in validity["thetas"]:
        S = sim.compute_waveguide_s_matrix(
            num_periods=F.NUM_PERIODS, normalize=lane,
            **_override_kw(sim, dut, kind, jnp.asarray(theta, jnp.float64))).s_params
        samples.append(_finite_s(jnp.asarray(S), tag=f"{dut}/{kind}/theta={theta}"))
    fd = {}
    for name in objectives:
        values = [float(G.objective_value(S, name)) for S in samples]
        assert all(np.isfinite(v) for v in values), f"FD configuration defect BLOCKED: {name} {values}"
        fd[name] = {"f_plus": values[1], "h": validity["h"],
                    "loss_dtype": str(np.asarray(G.objective_value(samples[0], name)).dtype),
                    "stencil": validity["stencil"]}
        if kind == "eps":
            fd[name].update(f0=values[0], f_2h=values[2])
        else:
            fd[name]["f_minus"] = values[2]
    return samples[0], fd, validity
