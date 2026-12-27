"""Restart selection compares the actual returned designs."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import rfx
from rfx.errors import AccuracyWarning
from rfx.optimize import _adam_multistart


@pytest.mark.parametrize("jit", [False, True])
@pytest.mark.parametrize("best,clamp,winner,x", [
    (False, None, 1, 0.), (True, None, 0, .25), (False, .4, 0, -.15),
])
def test_restart_can_reverse_after_one_adam_step(jit, best, clamp, winner, x):
    chosen, history, histories, index = _adam_multistart(
        lambda z: z**2, [jnp.asarray(.25), jnp.asarray(1.)], n_iters=1,
        lr=1., jit=jit, best_iterate=best, step_clamp=clamp)
    assert histories == [[.0625], [1.]]
    assert index == winner and history == histories[winner]
    assert float(chosen) == pytest.approx(x, abs=1e-6)


def test_invalid_final_scores_and_early_stops():
    def run(starts, n_iters):
        return _adam_multistart(
            lambda z: jnp.log(z), list(map(jnp.asarray, starts)),
            n_iters=n_iters, lr=1., jit=False)

    with pytest.raises(RuntimeError, match="no finite final"):
        run([.25, .5], 1)
    assert run([.25, 2.], 1)[-1] == 1
    with pytest.warns(AccuracyWarning, match="non-finite"):
        saved, history, _, winner = run([.25, .5], 2)
    assert winner == 0 and float(saved) == .25
    np.testing.assert_allclose(history, [np.log(.25)], rtol=1e-6)


@pytest.mark.parametrize("best,count,calls", [(False, 1, 1), (False, 2, 4), (True, 2, 2)])
def test_ties_and_forward_count(best, count, calls):
    evaluations = []

    def cost(z):
        evaluations.append(None)
        return z**2

    result = _adam_multistart(cost, [jnp.asarray(.25), jnp.asarray(-.25)][:count],
                              n_iters=1, lr=.1, best_iterate=best, jit=False)
    assert result[-1] == 0
    assert len(evaluations) == calls


def test_impulse_replay_selects_lower_final_error():
    p = (.002,) * 3
    sim = rfx.Simulation(domain=(.004,) * 3, dx=.001, freq_max=5e9, boundary="pec")
    pulse = rfx.CustomWaveform(lambda t: jnp.where(t == 0, 1., 0.))
    sim.add_source(p, "ez", waveform=pulse, amplitude_kind="field")
    sim.add_probe(p, "ez")
    region = rfx.DesignRegion(p, p, eps_range=(1., 9.))

    def fit(n, init=None):
        return rfx.optimize(sim, region, lambda r: (r.time_series[1, 0] - .275)**2,
                            n_starts=n, seed=42, init_latent=init, n_steps=2,
                            n_iters=5, lr=.1, verbose=False)

    def replay(result):
        eps = float(result.eps_design.item())
        return (1 - 5.2272 / (3 + eps) - .275)**2

    start = jax.random.normal(jax.random.split(jax.random.PRNGKey(42), 1)[0], (1, 1, 1))
    candidates = [fit(1), fit(1, start)]
    best = min(candidates, key=replay)
    actual = fit(2)
    assert replay(actual) == pytest.approx(replay(best), abs=1e-10)
    np.testing.assert_allclose(actual.loss_history, best.loss_history, rtol=1e-4)


def test_float64_restarts_stay_inside_a_narrow_interval():
    with jax.enable_x64(True):
        point = (.006,) * 3
        sim = rfx.Simulation(domain=(.012,) * 3, dx=.002, freq_max=5e9,
                             boundary="pec", precision="float64")
        pulse = rfx.CustomWaveform(lambda t: jnp.where(t == 0, 1e-9, 0.))
        sim.add_source(point, "ez", amplitude_kind="current", waveform=pulse)
        sim.add_probe(point, "ez")
        bounds = (2.00000001, 2.00000002)
        region = rfx.DesignRegion(point, point, eps_range=bounds)
        result = rfx.optimize(sim, region, lambda r: -r.time_series[0, 0],
                              init_latent=jnp.zeros((1, 1, 1), dtype=jnp.float64),
                              n_steps=2, n_starts=2, seed=0, n_iters=1, lr=.1, verbose=False)
        assert bounds[0] <= result.eps_design.item() <= bounds[1]
        assert result.eps_design.dtype == result.latent.dtype == jnp.float64
