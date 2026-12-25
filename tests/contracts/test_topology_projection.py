"""Projection is part of the effective design, including on early return."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import rfx
from rfx.errors import AccuracyWarning
from rfx.topology import _get_beta, _projection_schedule, density_to_eps, density_to_material_fields


def _projection_reference(rho, beta, eta=.5):
    r = np.asarray(rho, dtype=np.float64)
    x = beta * (r - eta)
    value = np.sinh(beta * r) * np.cosh(beta * (1 - eta)) / (np.sinh(beta) * np.cosh(x))
    slope = beta / (np.tanh(beta * eta) + np.tanh(beta * (1 - eta))) / np.cosh(x)**2
    return value, slope


@pytest.mark.parametrize("x64", [False, True])
def test_projected_tails_and_slopes_at_and_away_from_the_threshold(x64):
    with jax.enable_x64(x64):
        rho = jnp.array([0., 1e-8, .1875, .36, .38, .5, .64, .8125, 1.])
        evaluate = jax.vmap(jax.value_and_grad(rfx.apply_projection), in_axes=(0, None, None))
        compiled = jax.jit(evaluate)
        for beta, eta in ((64., .5), (8., .25), (1., 0.), (1., 1.)):
            expected = _projection_reference(rho, beta, eta)
            for run in (evaluate, compiled):
                value, slope = run(rho, beta, eta)
                for actual, target in zip((value, slope), expected, strict=True):
                    np.testing.assert_allclose(actual, target, rtol=1e-12 if x64 else 5e-6, atol=0)


def test_complementary_pec_weight_survives_a_rounded_unit_foreground():
    rho = jnp.float32(.64)
    expected, _ = _projection_reference(1 - float(rho), 64.)
    fields = density_to_material_fields(rho, 1., 2., beta=64., pec_bg=True)
    np.testing.assert_allclose(fields.pec_occupancy, expected, rtol=1e-6, atol=0)
    assert fields.eps == 2.


def test_material_endpoints_and_mixed_slopes_in_both_orders():
    def properties(r, bg, fg, beta):
        return jnp.stack(density_to_eps(r, bg[0], fg[0], beta=beta,
                                        sigma_bg=bg[1], sigma_fg=fg[1]))

    def evaluate(r, bg, fg):
        def mix(x):
            return properties(x, bg, fg, 1.)

        value, tangent = jax.jvp(mix, (r,), (jnp.ones_like(r),))
        return properties(r, bg, fg, 64.), value, tangent, jax.jacrev(mix)(r)

    rho = jnp.array([0., .25, .5, .75, 1.], dtype=jnp.float32)
    weight, slope = _projection_reference(rho, 1.)
    batch = jax.vmap(evaluate, in_axes=(0, None, None))
    compiled = jax.jit(batch)
    strong = np.array([65536., 750000.], dtype=np.float32)
    for sigma in (1 / 64, .04):
        weak = np.array([1.001, sigma], dtype=np.float32)
        for bg, fg in ((strong, weak), (weak, strong)):
            reference = (1 - weight[:, None]) * bg + weight[:, None] * fg
            derivative = slope[:, None] * (fg.astype(float) - bg)
            for run in (batch, compiled):
                sharp, mixed, tangent, gradient = run(rho, jnp.asarray(bg), jnp.asarray(fg))
                assert sharp.dtype == jnp.float32
                np.testing.assert_array_equal(sharp[0], bg)
                np.testing.assert_array_equal(sharp[-1], fg)
                np.testing.assert_allclose(mixed[1:-1], reference[1:-1], rtol=1e-6, atol=0)
                for actual in (tangent, gradient):
                    np.testing.assert_allclose(actual, derivative, rtol=1e-6, atol=0)


def _capacitor(weak):
    point = (.005, 0., 0.)
    sim = rfx.Simulation(domain=(.01, .001, .001), dx=.001, freq_max=8e9, cpml_layers=0,
                         boundary=dict(x="pec", y="periodic", z="periodic"))
    sim.add_material("weak", eps_r=2., sigma=weak)
    sim.add_material("strong", eps_r=2., sigma=750000.)
    pulse = rfx.CustomWaveform(lambda t: jnp.where(t == 0., 1., 0.))
    sim.add_source(point, "ex", amplitude_kind="field", waveform=pulse)
    sim.add_probe(point, "ex")
    return sim, point


def _capacitor_fit(sim, point, bg, fg, rho, objective, lr=0.):
    region = rfx.TopologyDesignRegion(point, point, material_bg=bg, material_fg=fg)
    return rfx.topology_optimize(
        sim, region, objective, n_iterations=1, learning_rate=lr, beta_schedule=[(0, 64.)],
        init_density=jnp.full((1, 1, 1), rho, dtype=jnp.float32), verbose=False,
    )


def _capacitor_field(sim, shape, sigma):
    return sim.forward(
        n_steps=1020, checkpoint_segments=20, eps_override=jnp.full(shape, 2.),
        sigma_override=jnp.full(shape, sigma),
    ).time_series[1000, 0]


def test_pure_weak_conductor_matches_direct_decay_in_both_orders():
    with jax.enable_x64(False):
        weak = 1 / 64
        sim, point = _capacitor(weak)
        mesh = sim.freeze_mesh()
        direct = _capacitor_field(sim, mesh.shape, weak)
        g = weak * mesh.dt / (4 * 8.8541878128e-12)
        expected = ((1 - g) / (1 + g))**1000
        np.testing.assert_allclose(direct, expected, rtol=1e-4, atol=0)
        for bg, fg, rho in (("strong", "weak", 1.), ("weak", "strong", 0.)):
            fit = _capacitor_fit(sim, point, bg, fg, rho, lambda r: r.time_series[1000, 0])
            projected, _ = _projection_reference(fit.density, 64.)
            np.testing.assert_allclose(fit.density_projected, projected, rtol=5e-6, atol=0)
            np.testing.assert_allclose(fit.history, [expected], rtol=1e-4, atol=0)
            np.testing.assert_allclose(fit.history, [direct], rtol=1e-4, atol=0)


def test_resolved_projection_tail_drives_decay_and_an_optimizer_update():
    with jax.enable_x64(False):
        sim, point = _capacitor(0.)
        mesh = sim.freeze_mesh()
        rho = jnp.float32(.36)
        fraction, slope = _projection_reference(rho, 64.)
        k = 750000. * mesh.dt / (4 * 8.8541878128e-12)
        g = k * fraction
        expected = ((1 - g) / (1 + g))**1000
        derivative = -2000 * expected * k * slope / (1 - g**2)

        def field(r):
            return _capacitor_field(sim, mesh.shape, 750000. * rfx.apply_projection(r, 64.))

        value, grad = jax.jit(jax.value_and_grad(field))(rho)
        np.testing.assert_allclose([value, grad], [expected, derivative], rtol=1e-4, atol=0)
        fit = _capacitor_fit(sim, point, "weak", "strong", .36,
                             lambda r: (r.time_series[1000, 0] - .1)**2, lr=.017)
        np.testing.assert_allclose(fit.history, [(expected - .1)**2], rtol=4e-4, atol=0)
        assert fit.density.item() > .361
        reflected = _capacitor_fit(sim, point, "strong", "weak", .64,
                                   lambda r: r.time_series[1000, 0])
        np.testing.assert_allclose(reflected.history, [expected], rtol=1e-4, atol=0)


@pytest.mark.parametrize("initial,expected", [
    (.5, [.5, .5, 4, 4, 16, 16, 64]),
    (8, [8, 8, 8, 8, 16, 16, 64]),
    (64, [64] * 7),
    (1, [1, 1, 4, 4, 16, 16, 64]),
])
def test_continuation_never_softens_the_initial_projection(initial, expected):
    schedule = _projection_schedule(initial, None)
    assert [_get_beta(i, schedule) for i in (0, 29, 30, 59, 60, 79, 80)] == expected


def _cube():
    sim = rfx.Simulation(domain=(.004,) * 3, dx=.001, freq_max=10e9, boundary="pec")
    pulse = rfx.CustomWaveform(lambda t: jnp.where(t == 0, 1., 0.))
    sim.add_source((.002,) * 3, "ey", waveform=pulse, amplitude_kind="field")
    sim.add_probe((.002,) * 3, "ey")
    return sim


def _fit(sim, objective, beta=1., schedule=None, steps=1, lr=0., jit=True, fg="alumina"):
    region = rfx.TopologyDesignRegion((0.,) * 3, (.004,) * 3,
                                      material_bg="vacuum", material_fg=fg, beta_projection=beta)
    return rfx.topology_optimize(
        sim, region, objective, n_iterations=steps, learning_rate=lr, beta_schedule=schedule,
        init_density=jnp.full((5,) * 3, .375), verbose=False, jit=jit)


def _field(r):
    return r.time_series[1, 0]


def _barrier(r):
    return -jnp.log(_field(r)**2 - .25)


@pytest.mark.parametrize("jit", [False, True])
def test_region_beta_sets_initial_field_and_explicit_schedule_wins(jit):
    sim = _cube()
    for schedule, beta in ((None, 64.), ([(0, 1.)], 1.)):
        fit = _fit(sim, _field, beta=64., schedule=schedule, jit=jit)
        rho = .5 * (1 - np.tanh(beta / 8) / np.tanh(beta / 2))
        assert fit.beta_history == [beta]
        np.testing.assert_allclose(fit.density_projected, rho, rtol=0, atol=4e-7)
        np.testing.assert_allclose(fit.eps_design, 1 + 8.8 * rho, atol=3e-6, rtol=0)
        np.testing.assert_allclose(fit.history, [1 - 1.3068 / (1 + 8.8 * rho)], atol=3e-6, rtol=0)
    metal = _fit(sim, _field, beta=8., fg="pec", jit=jit)
    np.testing.assert_allclose(metal.pec_occupancy_design, .5 * (1 - np.tanh(1) / np.tanh(4)),
                               atol=4e-7, rtol=0)


@pytest.mark.parametrize("jit", [False, True])
@pytest.mark.parametrize("sequence,lr,losses", [
    ([1., 8.], .01, [1.48655259]),
    ([1., 4., 8.], 0., [1.48655259, 2.17611459]),
])
def test_rejected_projection_restores_last_accepted_pair(jit, sequence, lr, losses):
    sim = _cube()
    saved = []
    for last in (16., 64.):
        schedule = list(enumerate([*sequence, last]))
        with pytest.warns(AccuracyWarning, match="last finite design"):
            fit = _fit(sim, _barrier, schedule=schedule, steps=len(schedule), lr=lr, jit=jit)
        assert fit.beta_history == sequence
        np.testing.assert_allclose(fit.history, losses, rtol=1e-4)
        replay = sim.forward(n_steps=2, eps_override=fit.eps_design)
        np.testing.assert_allclose(_barrier(replay), losses[-1], rtol=1e-4)
        saved.append((fit.density, fit.density_projected, fit.eps_design))
    for a, b in zip(*saved):
        np.testing.assert_array_equal(a, b)


def test_finite_loss_with_invalid_derivative_restores_previous_beta():
    def objective(result):
        e = _field(result)
        lower = jax.lax.stop_gradient(jnp.where(e > .5, 0., e))
        return jnp.sqrt(e - lower)

    sim = _cube()
    with pytest.warns(AccuracyWarning, match="last finite design"):
        fit = _fit(sim, objective, schedule=[(0, 1.), (1, 8.), (2, 64.)], steps=3)
    assert fit.beta_history == [1., 8.]
    assert len(fit.history) == 1
    np.testing.assert_allclose(fit.density_projected, .36545295, atol=4e-7)


def test_empty_history_is_initial_design():
    sim = _cube()
    schedule = [(0, 8.), (1, 64.)]
    initial = _fit(sim, _barrier, schedule=schedule, steps=0)
    with pytest.warns(AccuracyWarning, match="no finite iterate"):
        failed = _fit(sim, _barrier, schedule=schedule, steps=2)
    assert initial.beta_history == [] and failed.beta_history == [8.]
    assert initial.history == failed.history == []
    np.testing.assert_allclose(initial.density_projected, .11894735, atol=4e-7)
    np.testing.assert_array_equal(failed.eps_design, initial.eps_design)
    for beta in (0., -1., np.inf, np.nan, 1e-50):
        with pytest.raises(ValueError, match="projection beta"):
            _fit(sim, _field, beta=beta, steps=0)


def test_a_half_precision_density_is_projected_in_single_precision():
    def sigma(rho):
        return density_to_eps(rho, 1., 2., beta=64., sigma_bg=0., sigma_fg=750000.)[1]

    weight, slope = _projection_reference(float(np.float16(.36)), 64.)
    for run in (jax.value_and_grad(sigma), jax.jit(jax.value_and_grad(sigma))):
        value, derivative = run(jnp.float16(.36))
        np.testing.assert_allclose([value, derivative], [750000 * weight, 750000 * slope], rtol=1e-3)


def test_integer_endpoints_are_read_as_numbers():
    weight, _ = _projection_reference(.75, 1.)
    eps, _ = density_to_eps(jnp.float32(.75), jnp.uint8(10), jnp.uint8(2), beta=1.)
    np.testing.assert_allclose(eps, 10 - 8 * weight, rtol=1e-6)


@pytest.mark.parametrize("beta, rounding", [(1e-23, 1e-6), (1e-6, 1e-6), (9e-5, 1e-5), (1.1e-4, 1e-3)])
def test_a_projection_without_sharpness_is_the_density(beta, rounding):
    """At eta = 1/2 the projection leaves the density with the square of beta, so the slope in beta starts at zero."""
    for run in (jax.grad, jax.jacfwd):
        assert abs(float(run(rfx.apply_projection, argnums=1)(jnp.float32(.25), jnp.float32(beta)))) < rounding
        assert float(run(rfx.apply_projection)(jnp.float32(.25), jnp.float32(beta))) == pytest.approx(1., rel=1e-5)
    assert float(rfx.apply_projection(jnp.float32(.25), jnp.float32(beta))) == pytest.approx(.25, rel=1e-6)


@pytest.mark.parametrize("iterations", [0, 1])
def test_untouched_density_keeps_pure_background(iterations):
    sim = _cube()
    sim.add_material("background", eps_r=2.)
    sim.add_material("foreground", eps_r=65536., sigma=750000.)
    point = (.002,) * 3
    region = rfx.TopologyDesignRegion(point, point, material_bg="background",
                                      material_fg="foreground", beta_projection=1.)
    initial = jnp.zeros((1, 1, 1))
    fit = rfx.topology_optimize(sim, region, lambda r: _field(r) * jnp.nan,
                                init_density=initial, n_iterations=iterations, verbose=False)
    assert fit.history == []
    np.testing.assert_array_equal(fit.density, initial)
    np.testing.assert_array_equal(fit.density_projected, 0.)
    np.testing.assert_array_equal(fit.eps_design, 2.)
