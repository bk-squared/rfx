import jax.numpy as jnp
import numpy as np
import pytest

import rfx
from rfx.errors import RfxUnsupported


def _cube(eps):
    sim = rfx.Simulation(domain=(.012,) * 3, freq_max=5e9, boundary="pec")
    sim.add_material("fill", eps_r=eps)
    sim.add(rfx.Box((0.,) * 3, (.012,) * 3), material="fill")
    point = (.006,) * 3
    pulse = rfx.CustomWaveform(lambda t: jnp.where(t == 0, 1e-9, 0.))
    sim.add_source(point, "ez", amplitude_kind="current", waveform=pulse)
    sim.add_probe(point, "ez")
    return sim


def test_automatic_mesh_matches_individual_runs_with_and_without_flux():
    sim = _cube(2.)
    values = [2., 9.]
    separate = [_cube(eps).run(n_steps=3) for eps in values]
    plain = rfx.vmap_material_sweep(sim, "fill.eps_r", values, n_steps=3)
    sim.add_flux_monitor(axis="x", coordinate=.006, freqs=jnp.array([1e9]))
    monitored = rfx.vmap_material_sweep(sim, "fill.eps_r", values, n_steps=3)
    assert separate[0].dt > separate[1].dt
    for result in (plain, monitored):
        np.testing.assert_array_equal(result.dt, [r.dt for r in separate])
        np.testing.assert_array_equal(result.time_series, [r.time_series for r in separate])


def test_automatic_mesh_rejects_different_period_counts_before_batching():
    with pytest.raises(RfxUnsupported, match="2: 6, 9: 14"):
        rfx.vmap_material_sweep(_cube(2.), "eps_r", [2., 9.], num_periods=.1)
