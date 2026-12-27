"""The coefficients of a medium with poles are the same numbers in a plain, a compiled and a batched call."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import rfx.stepping.pole_support as pole_support
from rfx import Box, DebyePole, PolylineWire, Simulation
from rfx.materials.lorentz import LorentzPole


@pytest.mark.parametrize("wire", [None, 84e-6])
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_every_call_form_steps_with_the_same_pole_coefficients(monkeypatch, seed, wire):
    rng = np.random.default_rng(seed)
    values = jnp.asarray((rng.uniform(1, 9), rng.uniform(.1, 9), rng.uniform(.1, 5),
                          rng.uniform(.5, 2) * (2 * np.pi * 1.2e10) ** 2), dtype=jnp.float32)
    sigma, tau, slow, delta = (10 ** rng.uniform(*span) for span in ((-3, 0), (-12.5, -10), (-12.5, -10), (9, 10.5)))
    held, scan_factors = [], pole_support.scan_factors

    def kept(*args):
        held.append(scan_factors(*args))
        return held[-1]

    monkeypatch.setattr(pole_support, "scan_factors", kept)

    def solve(x):
        held.clear()
        sim = Simulation(8e9, (.008,) * 3, dx=.001, boundary="pec", snap="declared")
        sim.add_material("medium", eps_r=x[0], sigma=sigma, debye_poles=[DebyePole(x[1], tau), DebyePole(x[2], slow)],
                         lorentz_poles=[LorentzPole(2 * np.pi * 9e9, delta, x[3])])
        sim.add(Box((0.,) * 3, (.008, .008, .0045)), material="medium")
        if wire:
            sim.add(PolylineWire(((0., .004, .004), (.008, .004, .004)), wire), material="pec")
        edge = (.004, .0045, .004)
        sim.add_source(edge, "ey", amplitude_kind="current", waveform=lambda t: jnp.where(t == 0, 1e-9, 0.))
        sim.add_probe(edge, "ey")
        record = sim.forward(n_steps=1, skip_preflight=True, checkpoint=False).time_series
        assert held
        return record, held[-1]

    drive, plain = solve(values)
    peak = float(jnp.max(jnp.abs(drive)))
    assert peak > 0. and len(jax.tree.leaves(plain)) > 10
    for step, factors in (jax.jit(solve)(values), jax.tree.map(lambda x: x[0], jax.vmap(solve)(values[None]))):
        assert float(jnp.max(jnp.abs(step - drive))) <= 1.2e-7 * peak
        jax.tree.map(np.testing.assert_array_equal, factors, plain)
