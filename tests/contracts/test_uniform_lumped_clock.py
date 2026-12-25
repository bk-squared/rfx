"""Lumped elements integrate their current with the step that advances the field.

Every Ez edge of a small periodic cube carries the same load, so the curl is
zero and the cube is one circuit: the cell capacitance across the load. The
trapezoidal step maps each circuit pole s to (1 + s dt/2)/(1 - s dt/2).
"""

import jax.numpy as jnp
import numpy as np
import pytest

import rfx

_EPS = 8.8541878128e-12
_W = 2 * np.pi * 6e9
_CELLS = 3


def _loads(cell):
    reactance = 1 / (_W * cell)
    return {
        "L": dict(R=0., L=1 / (cell * _W**2), C=0.),
        "L parallel C": dict(R=0., L=1 / (3 * cell * _W**2), C=2 * cell, topology="parallel"),
        "L series C": dict(R=0., L=1.5 / (cell * _W**2), C=2 * cell, topology="series"),
        "R series L": dict(R=.1 * reactance, L=1 / (cell * _W**2), C=0., topology="series"),
        "R series C": dict(R=5 * reactance, L=0., C=2 * cell, topology="series"),
    }


def _poles(cell, load):
    resistance, inductance, capacitance = load["R"], load["L"], load["C"]
    if load.get("topology") == "parallel":
        cell, capacitance = cell + capacitance, 0.
    elastance = 1 / capacitance if capacitance else 0.
    if not inductance:
        rate = 1 / resistance
        system = [[-rate / cell, rate * elastance / cell], [rate, -rate * elastance]]
    else:
        system = [[0., 0., -1 / cell], [0., 0., 1.],
                  [1 / inductance, -elastance / inductance, -resistance / inductance]]
        if not capacitance:
            system = [[0., -1 / cell], [1 / inductance, -resistance / inductance]]
    return np.linalg.eigvals(np.array(system))


@pytest.mark.parametrize("solve", ["run", "forward"])
@pytest.mark.parametrize("name", ["L", "L parallel C", "L series C", "R series L", "R series C"])
@pytest.mark.parametrize("order,h", [(2, 1e-3), (4, 1e-3), (4, .5e-3), (4, .25e-3)])
def test_lumped_circuit_rings_at_its_declared_values(order, h, name, solve):
    load = _loads(_EPS * h)[name]
    sim = rfx.Simulation(domain=(_CELLS * h,) * 3, dx=h, freq_max=20e9, stencil_order=order,
                         boundary=dict.fromkeys("xyz", "periodic"))
    kick = rfx.CustomWaveform(lambda t: jnp.where(t == 0., 1., 0.))
    for i, j, k in np.ndindex(_CELLS, _CELLS, _CELLS):
        point = (i * h, j * h, (k + .5) * h)
        sim.add_source(point, "ez", amplitude_kind="field", waveform=kick)
        sim.add_lumped_rlc(point, "ez", **load)
    sim.add_probe((h, h, 1.5 * h), "ez")
    steps = round(.6 / h)
    out = getattr(sim, solve)(n_steps=steps)
    trace = np.asarray(out.time_series[:, 0], dtype=np.float64)
    half = _poles(_EPS * h, load) * float(out.dt) / 2
    modes = ((1 + half) / (1 - half)) ** np.arange(steps)[:, None]
    weights = np.linalg.lstsq(modes, trace.astype(complex), rcond=None)[0]
    peak = np.abs(trace).max()
    assert peak > .1
    np.testing.assert_allclose((modes @ weights).real, trace, atol=1e-4 * peak, rtol=0)
