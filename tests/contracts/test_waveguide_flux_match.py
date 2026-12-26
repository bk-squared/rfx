"""The flux S-matrix near a match: size from the power, phase and slope from the device's own wave (#3747)."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import rfx
from rfx.measurement.waveguide_power import REFLECTION_FROM_POWER, flux_reflection


@pytest.mark.parametrize("xp", [np, jnp])
def test_the_size_follows_the_power_and_near_a_match_the_wave(xp):
    wave = xp.asarray([.3j, .3 * REFLECTION_FROM_POWER ** 2, 0., 1.])
    power = xp.asarray([.25, 1e-7, 1e-7, 1.])
    s = np.asarray(flux_reflection(power, wave, xp.asarray([1., 1., 1., 0.]), np.ones(4, bool), xp=xp))
    np.testing.assert_allclose(s[0], .5j, rtol=1e-4)
    np.testing.assert_allclose(s[1], wave[1], rtol=1e-3)
    assert s[2] == 0 and np.isnan(s[3])


def test_the_slope_at_a_match_is_that_of_the_wave():
    def read(t):
        wave = (2. - 1.j) * t * jnp.asarray([1., 1.])
        s = flux_reflection(5. * t ** 2 * jnp.asarray([1., 1.]), wave, jnp.asarray([1., 0.]), np.ones(2, bool))
        return jnp.stack([s[0].real, s[0].imag])

    for t in (0., .01, .1):
        np.testing.assert_allclose(jax.jacfwd(read)(t), [2., -1.], rtol=1e-4)
        np.testing.assert_allclose(jax.jacrev(read)(t), [2., -1.], rtol=1e-4)


def test_a_weak_insert_before_a_two_mode_port():
    """To first order S changes sign with the contrast, and the two modes reflect into each other alike."""
    def reflected(contrast):
        sim = rfx.Simulation(domain=(.040, .020, .008), dx=1e-3, freq_max=18e9, cpml_layers=8, precision="float64",
                             boundary=dict(x="cpml", y="pec", z="pec"))
        for x, way in ((.008, "+x"), (.032, "-x")):
            sim.add_waveguide_port(x, direction=way, f0=17.5e9, bandwidth=.2, freqs=np.asarray([17e9, 18e9]),
                                   ref_offset=3, probe_offset=3, name=way, n_modes=2)
        insert = jnp.zeros(sim._build_grid().shape).at[8 + 16:8 + 22, 0:7].set(contrast)
        result = sim.compute_waveguide_s_matrix(n_steps=1000, eps_override=1 + insert, normalize="flux",
                                                skip_preflight=True)
        return np.asarray(result.s_params)[:2, :2]

    with jax.enable_x64():
        up, down = reflected(1e-3), reflected(-1e-3)
    np.testing.assert_allclose(up[1, 0], up[0, 1], rtol=.01)
    np.testing.assert_allclose(up, -down, rtol=0, atol=.02 * np.abs(up).max())


@pytest.fixture
def double_precision():
    with jax.enable_x64():
        yield


@pytest.mark.parametrize("graded", [False, True])
def test_a_loss_with_a_target_has_one_slope_at_a_match_in_both_directions_of_ad(graded, double_precision):
    """|S11 - 0.1j|^2 of an empty guide against the contrast of an insert, beside a central difference."""
    h, n = 2e-3, 30
    sim = rfx.Simulation(domain=(n * h, .020, .004), dx=h, freq_max=12e9, cpml_layers=8, precision="float64",
                         boundary=dict(x="cpml", y="pec", z="pec"), **(dict(dx_profile=np.full(n, h)) if graded else {}))
    for x, way in ((.010, "+x"), (.050, "-x")):
        sim.add_waveguide_port(x, direction=way, f0=10.5e9, bandwidth=.4, freqs=np.array([10e9, 11e9]),
                               ref_offset=3, probe_offset=3, name=way)
    insert = jnp.zeros(sim._build_realized_grid().shape).at[8 + 13:8 + 18].set(1.)

    def loss(contrast):
        s = sim.compute_waveguide_s_matrix(n_steps=800, eps_override=1 + contrast * insert, normalize="flux",
                                           skip_preflight=True, checkpoint_segments=20).s_params
        return jnp.sum(jnp.abs(s[0, 0] - .1j) ** 2)

    _, forward = jax.jvp(loss, (0.,), (1.,))
    reverse = jax.grad(loss)(0.)
    difference = (loss(1e-3) - loss(-1e-3)) / 2e-3
    assert abs(difference) > .01
    np.testing.assert_allclose([forward, reverse], difference, rtol=5e-3)
