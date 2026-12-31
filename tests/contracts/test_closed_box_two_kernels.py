"""Without an absorber the H and E updates stay two kernels of the time loop.

XLA may otherwise join them into one GPU kernel that cannot write in place, and
every field is then copied at every step.
"""
import re

import jax
import numpy as np
import pytest

from rfx import Box, GaussianPulse, Simulation
from rfx.backend import backend_class
from rfx.stepping import scan


def _sim(nodes, graded, boundary):
    cells = nodes - 1
    side = cells * 1e-3
    more = dict(dz_profile=np.linspace(.8e-3, 1.2e-3, cells)) if graded else {}
    sim = Simulation(freq_max=15e9, domain=(side,) * 3, dx=1e-3, boundary=boundary,
                     cpml_layers=0 if boundary == "pec" else 4, **more)
    sim.add_material("block", eps_r=2.75)
    sim.add(Box((side * .3,) * 3, (side * .6,) * 3), material="block")
    sim.add_source((side / 2,) * 3, "ez", waveform=GaussianPulse(f0=7.5e9, bandwidth=.8))
    sim.add_probe((side * .7, side / 2, side / 2), "ez")
    return sim


def _record(sim, steps):
    return lambda _: sim.run(n_steps=steps, compute_s_params=False, skip_preflight=True).time_series


def _inner(eqn):
    for value in eqn.params.values():
        for part in value if isinstance(value, (tuple, list)) else (value,):
            part = getattr(part, "jaxpr", part)
            if hasattr(part, "eqns"):
                yield part


def _field_barriers(jaxpr, shape, in_loop=False):
    """How often the time loop puts exactly three whole fields behind a barrier."""
    count = 0
    for eqn in jaxpr.eqns:
        if in_loop and eqn.primitive.name == "optimization_barrier":
            count += [v.aval.shape for v in eqn.outvars] == [shape] * 3
        for part in _inner(eqn):
            count += _field_barriers(part, shape, in_loop or eqn.primitive.name in ("scan", "while"))
    return count


@pytest.mark.parametrize("graded", [False, True], ids=["uniform", "graded"])
@pytest.mark.parametrize("backend, boundary, expected", [
    ("gpu", "pec", 1), ("gpu", "cpml", 0), ("cpu", "pec", 0)])
def test_only_a_gpu_step_without_absorber_separates_h_from_e(monkeypatch, graded, backend, boundary, expected):
    monkeypatch.setattr(scan, "backend_class", lambda: backend_class(backend))
    sim = _sim(13, graded, boundary)
    shape = sim.run(n_steps=1, compute_s_params=False, skip_preflight=True).state.ex.shape
    traced = jax.make_jaxpr(_record(sim, 4))(0.)
    assert _field_barriers(traced.jaxpr, shape) == expected


@pytest.mark.gpu_gate
@pytest.mark.skipif(jax.default_backend() != "gpu", reason="reads the program compiled for a GPU")
@pytest.mark.parametrize("graded", [False, True], ids=["uniform", "graded"])
@pytest.mark.parametrize("nodes", [49, 81, 113])
def test_no_gpu_kernel_writes_h_and_e(nodes, graded):
    sim = _sim(nodes, graded, "pec")
    text = jax.jit(_record(sim, 40)).lower(0.).compile().as_text()
    field = rf"f32\[{nodes},{nodes},{nodes}\]"
    written = [len(re.findall(field, line.split(" fusion(")[0]))
               for line in text.splitlines() if " fusion(" in line]
    assert 1 <= max(written) <= 3
