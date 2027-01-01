"""Complex wave derivatives of the microstrip fit, before and after the phase search."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx.measurement.msl_waves import _lstsq_alpha_gamma
from rfx.measurement.two_wave_fit import two_wave_amplitudes
from rfx.probes.msl_wave_decomp import extract_msl_nprobe


def line(e, n, k):
    x = jnp.arange(n, dtype=jnp.float32) * 0.002
    beta = jnp.float32(np.pi * k / n) / 0.002 * jnp.sqrt(e)
    z = 50 / jnp.sqrt(e)
    g = (75 - z) / (75 + z)
    v = jnp.exp(-1j * beta * x) + g * jnp.exp(1j * beta * x)
    return v, x, beta, (1 - g) / z


@pytest.mark.parametrize("n,k", [(5, 1), (7, 2), (8, 1), (8, 3), (8, 4), (9, 3), (12, 6)])
def test_supplied_phase(n, k):
    def read(e):
        v, x, beta, _ = line(e, n, k)
        a, b, _ = _lstsq_alpha_gamma(v, x, beta.astype(jnp.complex64))
        g = b / a
        return jnp.stack((g.real, g.imag, jnp.abs(g)**2))

    t = jnp.float32(1)
    value, forward = jax.jvp(read, (t,), (t,))
    np.testing.assert_allclose(value, [0.2, 0., 0.04], rtol=0, atol=5e-5)
    for got in (forward, jax.jit(jax.jacrev(read))(t)):
        np.testing.assert_allclose(got, [0.24, 0., 0.096], rtol=0, atol=5e-5)


@pytest.mark.parametrize("k", [1, 3, 4])
@pytest.mark.parametrize("moving_seed", [False, True])
def test_eight_probes_through_phase_search(k, moving_seed):
    def read(e):
        v, x, beta, current = line(e, 8, k)
        seed = beta if moving_seed else jnp.float32(np.pi * k / 8) / 0.002
        r = extract_msl_nprobe(v, x, jnp.asarray([current]), seed)
        return jnp.abs(r["s11"][0])**2, r["beta_railed"][0]

    t = jnp.float32(1)
    power, rail = read(t)
    assert not bool(rail)
    np.testing.assert_allclose(power, 0.04, rtol=0, atol=1e-4)
    def objective(e):
        return read(e)[0]

    _, forward = jax.jvp(objective, (t,), (t,))
    reverse = jax.jit(jax.grad(objective))(t)
    h = jnp.float32(0.001)
    fd = (objective(t + h) - objective(t - h)) / (2 * h)
    for slope in (forward, reverse):
        assert np.isfinite(slope) and slope > 0
        np.testing.assert_allclose(slope, fd, rtol=0, atol=0.001)


@pytest.mark.parametrize(
    "n,h,guess,phi,ratio,power,beta,slope",
    [
        (
            8, 0.0025, 0.97, 0, 1.000165581703186,
            0.09001773423589417, 157.07962097974345, 0.013466854318289765,
        ),
        (
            5, 0.0025, 1, 0.4, 1.00022554397583,
            0.09000557317788493, 251.32750717542345, 0.011651385190591952,
        ),
        (
            7, 0.0012, 1, 0, 1.0002131462097168,
            0.09001333258381292, 373.99921591662576, 0.011689383211222776,
        ),
        (
            8, 0.0025, 1, 0, 1.000210165977478,
            0.09002249850967527, 157.07962104410132, 0.011684428757665302,
        ),
    ],
)
def test_fixed_seed_refinement(n, h, guess, phi, ratio, power, beta, slope):
    """Differentiate the estimated phase as well as the final wave split."""
    base = np.pi / (n * h)
    x = jnp.asarray(np.arange(n) * h, dtype=jnp.float32)
    zero = jnp.float32(0)

    def read(p, factor):
        b = base * (factor + p)
        g = (0.3 + 0.02 * p) * jnp.exp(1j * (phi - 2 * b * (n + 1) * h))
        v = jnp.exp(-1j * b * x) + g * jnp.exp(1j * b * x)
        fit = extract_msl_nprobe(v, x, (1 - g) / 50, base * guess)
        return jnp.abs(fit["s11"][0])**2, (
            fit["beta"][0].real / base, fit["beta_railed"][0],
        )

    def evaluate(factor):
        (value, (phase, rail)), reverse = jax.value_and_grad(read, has_aux=True)(
            zero, factor
        )
        _, forward = jax.jvp(lambda p: read(p, factor)[0], (zero,), (jnp.float32(1),))
        return value, phase, rail, forward, reverse

    factor = jnp.float32(ratio)
    for result in (
        evaluate(factor),
        jax.jit(evaluate)(factor),
        jax.jit(jax.vmap(evaluate))(factor[None]),
    ):
        value, phase, rail, forward, reverse = result
        assert not np.any(rail)
        np.testing.assert_allclose(value, power, rtol=0, atol=1e-6)
        np.testing.assert_allclose(phase, beta / base, rtol=0, atol=2e-6)
        for tangent in (forward, reverse):
            np.testing.assert_allclose(tangent, slope, rtol=0, atol=5e-5)


def test_probes_half_a_wave_apart_hold_no_reflection():
    """V_n = (-1)^n [1 + j t n]: both waves are the same at every probe, so S11 is not a number."""
    n = jnp.arange(8)

    def read(t):
        v = ((-1.) ** n * (1 + 1j * t * n)).astype(jnp.complex64)
        return extract_msl_nprobe(v, 1e-3 * np.arange(8), jnp.ones(1, jnp.complex64), jnp.float32(np.pi / 1e-3))

    out = read(jnp.float32(1e-9))
    for name in ("s11", "z0", "alpha", "gamma"):
        assert np.isnan(out[name][0]), name


def test_parallel_columns_keep_one_direction_in_value_and_slope():
    with jax.enable_x64():
        w, dw, y, dy = (jnp.asarray(np.random.default_rng(k).normal(size=(2, 6)).T @ [1, 1j]) for k in range(4))

        def shortest(t):
            v = jnp.array([1., (.3 + .5j) * (1 + t)])
            return two_wave_amplitudes((w + t * dw)[:, None] * jnp.conj(v), y + t * dy, 1e-12)

        slope = jax.jvp(shortest, (0.,), (1.,))[1]
        h = 1e-6
        np.testing.assert_allclose(slope, (shortest(h) - shortest(-h)) / (2 * h), rtol=1e-7)


@pytest.mark.parametrize("count,origin", [(3, .025), (6, 0.), (8, .050)])
def test_uniform_planes_cannot_split_a_constant_or_alternating_record(count, origin):
    n = np.arange(count)
    x = origin + 1e-3 * n
    guess = jnp.array([300., .98 * np.pi / .001, 300.])
    records = np.array([np.ones(count), (-1.)**n, np.zeros(count)], np.complex64)
    for noise in (0., 1e-8):
        v = jnp.asarray(records * (1 + 1j * noise * n), jnp.complex64)
        for fit in (extract_msl_nprobe, jax.jit(extract_msl_nprobe)):
            out = fit(v, x, jnp.full(3, .02), guess)
            for name in ("s11", "z0", "alpha", "gamma"):
                assert np.isnan(out[name]).all(), name
            assert np.all(out["beta_railed"])


def test_uneven_planes_whole_half_waves_apart_cannot_split_the_record():
    """At 0, 1, 3, 4 and 6 half waves both directions give the same five voltages; a quarter wave less they do not."""
    x = 1e-3 * np.array([0, 1, 3, 4, 6])
    half = np.pi / 1e-3
    record = np.array([[1, -1, -1, 1, 1]], np.complex64)
    for guess in (.95, .98, 1., 1.02):
        for fit in (extract_msl_nprobe, jax.jit(extract_msl_nprobe)):
            out = fit(jnp.asarray(record), x, jnp.full(1, .02), jnp.full(1, guess * half))
            assert np.isnan([out[name][0] for name in ("s11", "z0", "alpha", "gamma")]).all(), guess
            assert out["beta_railed"][0]
    wave = np.exp(-.5j * half * x) + .3 * np.exp(.5j * half * x)
    out = extract_msl_nprobe(jnp.asarray(wave[None], jnp.complex64), x, jnp.full(1, .02), jnp.full(1, .49 * half))
    np.testing.assert_allclose(out["s11"][0], .3, atol=1e-5)


@pytest.mark.parametrize("planes,seed", [
    ((0, 1, 2, 3, 4), 1.), ((0, 1, 3, 4, 6), 1.), ((0, 2, 5, 7), 1.),
    ((0, 1, 2.0001, 3, 4), 1.003), ((0, -1.001, -3, -4, -6), .997),
])
def test_an_answer_with_the_directions_exchanged_inside_the_scan_is_not_a_number(planes, seed):
    """The scan reaches 35 % either way. At 0.8 and 1.3 half waves the exchanged answer lies outside it."""
    x, half = 1e-3 * np.array(planes), np.pi / 1e-3
    spacing = np.array([.7, .8, .84, .86, .94, .97, .99, .995, 1., 1.01, 1.06, 1.2, 1.22, 1.3])
    beta = spacing * half
    v = np.exp(-1j * beta[:, None] * x) + .3 * np.exp(1j * beta[:, None] * x)
    mirror = 2 * half - beta
    two = (mirror >= .65 * seed * beta) & (mirror <= 1.35 * seed * beta)
    swapped = .3 * np.exp(-1j * mirror[:, None] * x) + np.exp(1j * mirror[:, None] * x)
    assert np.all(np.linalg.norm((v - swapped)[two], axis=1) < .01 * np.linalg.norm(v[two], axis=1))
    for fit in (extract_msl_nprobe, jax.jit(extract_msl_nprobe)):
        out = fit(jnp.asarray(v, jnp.complex64), x, jnp.full(beta.size, .014, jnp.complex64), jnp.asarray(beta * seed))
        for name in ("s11", "z0", "alpha", "gamma"):
            np.testing.assert_array_equal(np.isnan(out[name]), two, err_msg=name)
        np.testing.assert_array_equal(out["beta_railed"], two)
        np.testing.assert_allclose(out["s11"][~two], .3, atol=1e-2)
        np.testing.assert_allclose(out["z0"][~two], 50, atol=1.)


def test_a_half_wave_is_found_with_a_guess_beside_it_and_rounded_voltages():
    half, rng = np.pi / 1e-3, np.random.default_rng(0)
    for planes in ((0, 1, 20), (0, 1, 3, 4, 6)):
        x = 1e-3 * np.array(planes)
        guess = np.repeat(np.linspace(.97, 1.03, 13), 6) * half
        noise = rng.normal(size=(guess.size, x.size, 2)) @ [6e-8, 6e-8j]
        v = (-1.) ** np.array(planes) + noise
        out = extract_msl_nprobe(jnp.asarray(v, jnp.complex64), x, jnp.full(guess.size, .02), jnp.asarray(guess))
        assert np.isnan(out["s11"]).all() and np.asarray(out["beta_railed"]).all(), planes


def test_no_voltage_with_a_current_has_no_impedance_on_any_planes():
    for planes in ((0, 1, 3, 4, 6), (0, 1, 2, 3, 4)):
        for current in (.02, 0.):
            out = extract_msl_nprobe(jnp.zeros((1, 5), jnp.complex64), 1e-3 * np.array(planes),
                                     jnp.full(1, current, jnp.complex64), jnp.full(1, 300.))
            assert np.isnan(out["z0"][0]) and np.isnan(out["s11"][0]) and out["beta_railed"][0]
            assert np.isnan(out["alpha"][0]) == (current != 0)


@pytest.mark.parametrize("rounding", [0., 1e-3])
@pytest.mark.parametrize("planes", [(0, 1, 4), (0, 1, 8), (0, 1, 12), (0, 1, 20), (0, 1, 40), (0, 1, 5, 20)])
def test_few_planes_over_many_half_waves_give_the_right_split_or_none(planes, rounding):
    """200 lines with 0.7 half waves between the first two planes, up to 88 rad over the last (#3861)."""
    rng = np.random.default_rng(3861)
    x = np.array(planes) * 1e-3
    beta = .7 * np.pi / 1e-3 * (1 + rng.uniform(-.02, .02, 200))
    gamma = rng.uniform(0, .9, 200) * np.exp(2j * np.pi * rng.random(200))
    v = np.exp(-1j * beta[:, None] * x) + gamma[:, None] * np.exp(1j * beta[:, None] * x)
    v = v + rounding * rng.normal(size=(*v.shape, 2)) @ [1, 1j]
    guess = jnp.asarray(beta * (1 + rng.uniform(-.02, .02, 200)))
    got = extract_msl_nprobe(jnp.asarray(v, jnp.complex64), x, jnp.ones(200, jnp.complex64), guess)
    read = ~np.asarray(got["beta_railed"])
    np.testing.assert_array_equal(np.isfinite(got["s11"]), read)
    assert read.mean() > (.99 if planes in ((0, 1, 4), (0, 1, 8), (0, 1, 5, 20)) else .5)
    np.testing.assert_allclose(np.asarray(got["s11"])[read], gamma[read], atol=.01 + 10 * rounding)


def test_planes_over_more_phase_than_the_scan_resolves_give_no_number():
    x, beta = np.array([0, 1e-3, .2]), .7 * np.pi / 1e-3
    v = np.exp(-1j * beta * x) + .3 * np.exp(1j * beta * x)
    got = extract_msl_nprobe(jnp.asarray(v[None], jnp.complex64), x, jnp.ones(1, jnp.complex64), jnp.array([beta]))
    assert np.isnan(got["s11"]).all() and np.isnan(got["z0"]).all() and got["beta_railed"].all()
