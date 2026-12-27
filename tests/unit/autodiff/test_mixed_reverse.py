"""Reverse admission at half-precision field storage, including wide observables."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import rfx


_FREQ = 6e9
_REFUSAL = "Reverse-mode.*precision='mixed'.*float16.*precision='float32'"


@pytest.fixture(autouse=True)
def cpu():
    with jax.default_device(jax.devices("cpu")[0]), jax.enable_x64(False):
        yield


def _line(precision, h, length, drive, receiver, waveform, *, plane=True):
    sim = rfx.Simulation(
        freq_max=16e9, domain=(length, h, h), dx=h, precision=precision,
        boundary=dict(x="pec", y="periodic", z="periodic"),
    )
    sim.add_source((drive, 0., 0.), "ez", amplitude_kind="field",
                   waveform=rfx.CustomWaveform(waveform))
    sim.add_probe((receiver, 0., 0.), "ez")
    if plane:
        sim.add_dft_plane_probe(axis="x", coordinate=receiver, component="ez",
                                name="out", freqs=jnp.array([_FREQ]))
    return sim, sim.freeze_mesh()


def _plane(result):
    return result.dft_planes["out"].accumulator[0, 0, 0].real


@pytest.mark.parametrize("precision", ["mixed", "float32"])
def test_first_arrival_spectrum(precision):
    h = .001
    sim, grid = _line(precision, h, .008, .003, .004, lambda t: jnp.where(t == 0, 1., 0.))
    assert tuple(grid.shape) == (9, 1, 1)
    expected = (299792458. * grid.dt / h)**2 * grid.dt * np.cos(4 * np.pi * _FREQ * grid.dt)

    def score(mu):
        return _plane(sim.forward(mu_r_override=jnp.full(grid.shape, mu), n_steps=2))

    run = sim.run(n_steps=2)
    assert run.state.ez.dtype == (jnp.float16 if precision == "mixed" else jnp.float32)
    value, tangent = jax.jvp(score, (1.,), (1.,))
    tol = .002 if precision == "mixed" else 1e-5
    np.testing.assert_allclose([_plane(run), value, tangent], [expected, expected, -expected],
                               rtol=tol, atol=0)
    if precision == "float32":
        np.testing.assert_allclose(jax.jit(jax.grad(score))(1.), -expected, rtol=tol, atol=0)
        return

    with pytest.raises(rfx.RfxUnsupported, match=_REFUSAL):
        jax.grad(score)(1.)
    with pytest.raises(rfx.RfxUnsupported, match=_REFUSAL):
        jax.grad(jax.jit(score))(1.)
    _, pullback = jax.vjp(score, 1.)
    with pytest.raises(rfx.RfxUnsupported, match=_REFUSAL):
        pullback(jnp.float32(1e12))
    grad, aux = jax.grad(lambda mu: (mu**2, score(mu)), has_aux=True)(1.)
    assert grad == 2.
    np.testing.assert_allclose(aux, expected, rtol=tol, atol=0)
    values = jax.vmap(score)(jnp.array([1., 2.]))
    np.testing.assert_allclose(values, [expected, expected / 2], rtol=tol, atol=0)
    with pytest.raises(rfx.RfxUnsupported, match=_REFUSAL):
        jax.grad(lambda mus: jax.vmap(score)(mus).sum())(jnp.array([1., 2.]))


@pytest.mark.parametrize("precision", ["mixed", "float32"])
def test_wide_time_loss_with_large_magnetic_cotangent(precision):
    h = .0015
    sim, grid = _line(precision, h, .012, .0045, .006,
                      lambda t: jnp.where(t == 0, 540., 0.), plane=False)

    def loss(mu):
        r = sim.forward(mu_r_override=jnp.full(grid.shape, mu), n_steps=2, checkpoint=False)
        return -r.time_series[1, 0].astype(jnp.float32)**2

    field = 540. * (299792458. * grid.dt / h)**2
    value, tangent = jax.jvp(loss, (1.,), (1.,))
    np.testing.assert_allclose([value, tangent], [-field**2, 2 * field**2], rtol=.002, atol=0)
    if precision == "mixed":
        with pytest.raises(rfx.RfxUnsupported, match=_REFUSAL):
            jax.jit(jax.value_and_grad(loss))(1.)
    else:
        np.testing.assert_allclose(jax.grad(loss)(1.), 2 * field**2, rtol=1e-5, atol=0)


def test_mixed_decay_run_keeps_first_arrival():
    h = .001
    sim, grid = _line("mixed", h, .008, .003, .004, lambda t: jnp.where(t == 0, 1., 0.),
                      plane=False)
    result = sim.run(until_decay=1e-3, decay_min_steps=6, decay_max_steps=6,
                     decay_check_interval=3)
    assert result.state.ez.dtype == jnp.float16
    assert result.time_series.shape == (6, 1)
    np.testing.assert_allclose(result.time_series[1, 0], (299792458. * grid.dt / h)**2,
                               rtol=.002, atol=0)


def test_mixed_segmented_pulse():
    def pulse(t):
        u = t - .27e-9
        return jnp.exp(-.5 * (u / 47e-12)**2) * jnp.cos(2 * jnp.pi * _FREQ * u)

    sim, grid = _line("mixed", .0015, .480, .180, .228, pulse)

    def score(mu):
        return _plane(sim.forward(mu_r_override=jnp.full(grid.shape, mu),
                                  n_steps=320, checkpoint_segments=4))

    value, tangent = jax.jit(lambda mu: jax.jvp(score, (mu,), (1.,)))(1.44)
    assert np.isfinite(value) and value != 0
    assert np.isfinite(tangent) and tangent > 0
    with pytest.raises(rfx.RfxUnsupported, match=_REFUSAL):
        jax.jit(jax.grad(score))(1.44)
