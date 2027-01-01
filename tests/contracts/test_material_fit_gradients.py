"""Material fit gradients and convergence of the recorded loss."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import rfx
from rfx.differentiable_material_fit import (_frequencies_without_reference, _loss_has_plateaued,
                                             _normalize_probe_spectra)
from rfx.errors import RfxRefusal
from rfx.material_fit import DebyeFitResult


def _close(value, reference):
    peak = np.max(np.abs(reference))
    tol = 9 * np.spacing(np.float32(peak or 1.0))
    np.testing.assert_allclose(value, reference, atol=tol, rtol=0, equal_nan=False)


@pytest.mark.parametrize("compiled", [False, True])
def test_matched_series_load(compiled):
    def loss(r, weight):
        z = r + 1j * jnp.array([0., 2.])
        s = (z - 1) / (z + 1)
        return rfx.sparam_loss(s, jnp.zeros_like(s), weight_phase=weight)

    def evaluate(weight):
        value, reverse = jax.value_and_grad(loss)(1., weight)
        _, tangent = jax.jvp(lambda r: loss(r, weight), (1.,), (1.,))
        return jnp.stack((value, reverse, tangent))

    fn = jax.jit(evaluate) if compiled else evaluate
    _close(fn(0.), [.25, -.125, -.125])
    _close(jax.vmap(evaluate)(jnp.zeros(2)), [[.25, -.125, -.125]] * 2)
    _close(loss(1., .5), .25 + .25 * (np.pi / 4) ** 2)


def test_a_magnitude_error_counts_the_same_in_a_weak_curve():
    """#1324: 5 % off in a curve at 0.02 weighs as much as in one at 1."""
    curve = jnp.array([1., .5, .25], dtype=jnp.complex64)
    for level in (1., .02, 1e-25):
        np.testing.assert_allclose(rfx.sparam_loss(1.05 * level * curve, level * curve),
                                   .05**2 * (1 + .25 + .0625) / 3, rtol=1e-5)
    both = jnp.stack((curve, .02 * curve))
    np.testing.assert_allclose(rfx.sparam_loss(both.at[1].multiply(1.05), both),
                               .05**2 * (1 + .25 + .0625) / 6, rtol=1e-5)


@pytest.mark.parametrize("mode", ["per_probe_max", "reshape", "reference_probe"])
def test_ratio_response_and_drive_derivatives(mode):
    def loss(p, log_drive, peak):
        a = jnp.exp(log_drive) * (peak / 6) * p
        signal = a * jnp.array([p, 3.], dtype=jnp.complex64)
        if mode == "reference_probe":
            raw = jnp.stack((signal, 3 * a * jnp.ones_like(signal)))
            out = _normalize_probe_spectra(raw, 1, (1, 1, 2), normalization=mode, reference_probe=1)
        elif mode == "reshape":
            out = _normalize_probe_spectra(signal[None], 2, (1, 1, 2))
        else:
            out = _normalize_probe_spectra(signal[None], 1, (1, 1, 2))
        return rfx.sparam_loss(out, jnp.array([.2, .8]), weight_phase=0.)

    def check(peak):
        value, (dp, da) = jax.value_and_grad(loss, argnums=(0, 1))(2., 0., peak)
        _, forward = jax.jvp(lambda p: loss(p, 0., peak), (2.,), (1.,))
        return value, dp, forward, da

    peaks = jnp.array([1., 1.14e-19, 1.08e-19, 1.09504e-20, 2e-30], dtype=jnp.float32)
    for fn in (jax.vmap(check), jax.jit(jax.vmap(check))):
        value, dp, forward, da = fn(peaks)
        _close(value, 29 / 225 / .8**2)
        _close(dp, 7 / 45 / .8**2)
        _close(forward, 7 / 45 / .8**2)
        _close(da, 0.)


def test_reference_phase_sensitivity_and_weak_spectra():
    def ratio(raw):
        return _normalize_probe_spectra(raw, 1, (1, 1, raw.shape[1]),
                                        normalization="reference_probe", reference_probe=1)[0, 0]

    def response(p):
        return ratio(1e-22 * p * jnp.array([[2 + 1j], [1 + 1j * p]]))[0]

    q, tangent = jax.jvp(response, (2.,), (1.,))
    _close(q, (4 - 3j) / 5)
    _close(tangent, (-11 + 2j) / 25)
    _close(jax.grad(lambda p: response(p).real)(2.), -11 / 25)
    samples = 1e-30 * jnp.array([[1., 1., 1., 0.], [.5j, 1j, 2j, 0.]])
    _close(ratio(samples)[:3], [-2j, -1j, -.5j])
    assert np.isnan(ratio(samples)[3])
    raw = 1e-30 * jnp.array([[0., 0.], [.5, -.5], [2., -2.]], dtype=jnp.complex64)
    result = _normalize_probe_spectra(raw, 3, (3, 3, 2))
    _close(result[jnp.arange(1, 3), jnp.arange(1, 3)], [[1., -1.], [1., -1.]])
    assert np.isnan(result[0, 0]).all()


def test_silent_channel_preserves_a_finite_fit_update():
    def step(p):
        response = jnp.array([[p, p + 1j], [0j, 0j], [1j, 1j]])
        proxy = _normalize_probe_spectra(response, 2, (2, 2, 2),
                                         normalization="reference_probe", reference_probe=2)
        return rfx.sparam_loss(proxy, jnp.zeros_like(proxy), weight_phase=0.)

    value, derivative = jax.jit(jax.value_and_grad(step))(2.)
    _close(value, 9 / 8)
    _close(derivative, 1.)


def test_weak_drive_takes_the_same_first_step():
    def fit(volts):
        def fixture(eps, debye, lorentz):
            size = (.0104, .0016, .0008)
            sim = rfx.Simulation(domain=size, dx=.0008, boundary="pec", freq_max=12e9)
            sim.add_material("fill", eps_r=eps, sigma=2.25)
            sim.add(rfx.Box((0.,) * 3, size), material="fill")
            pulse = rfx.ModulatedGaussian(f0=9e9, bandwidth=.5, amplitude=volts, cutoff=5.)
            sim.add_port((.0008, .0008, 0.), "ez", impedance=60., waveform=pulse)
            sim.add_probe((.0096, .0008, 0.), "ez")
            return sim

        target = np.array([[[.32 + .14j, .72 - .21j, .46 - .13j]]])
        return rfx.differentiable_material_fit(
            fixture, target, np.array([5.4, 9., 11.25]) * 1e9,
            n_debye_poles=0, n_iterations=1, verbose=False)

    strong, weak = fit(1.), fit(1e-6)
    np.testing.assert_allclose(weak.loss_history, strong.loss_history, rtol=1e-4)
    np.testing.assert_allclose(weak.final_s_params, strong.final_s_params, atol=1e-4, rtol=0)
    np.testing.assert_allclose([strong.eps_inf, weak.eps_inf], 2.0201003, atol=1e-5, rtol=0)


@pytest.mark.parametrize(("history", "expected"), [
    ([7.666e-10, 8.081e-8, 1.0236e-7, 3.455e-8, 7.661e-10], False),
    ([100., 99.4, 100.6, 100., 100.], False),
    ([100., 100., 101., 100., 100.], False),
    ([500., 100., 100.99, 100., 100.2, 100.], True),
    ([0.] * 4, False),
    ([0.] * 5, True),
    ([0., 0., 1e-30, 0., 0.], False),
    ([1., np.nan, 1., 1., 1.], False),
    ([1., 1., 1., np.inf, 1.], False),
])
def test_plateau_requires_the_whole_recent_window(history, expected):
    assert _loss_has_plateaued(history) is expected


def test_balanced_probe_pair_converges_at_zero_loss():
    def fixture(eps, debye, lorentz):
        h = .00125
        size = (4 * h, 2 * h, h)
        sim = rfx.Simulation(domain=size, dx=h, boundary="pec", freq_max=8e9)
        sim.add_material("host", eps_r=1., sigma=1.5)
        sim.add(rfx.Box((0.,) * 3, size), material="host")
        for name, i, value in (("left", 0, 2.), ("right", 3, eps)):
            sim.add_material(name, eps_r=value, sigma=1.5)
            sim.add(rfx.Box((i * h, 0., 0.), ((i + 1) * h, 2 * h, h)), material=name)
        sim.add_port((2 * h, h, 0.), "ez", impedance=50.,
                     waveform=rfx.ModulatedGaussian(5.6e9, .7))
        sim.add_probe((3 * h, h, 0.), "ez")
        sim.add_probe((h, h, 0.), "ez")
        return sim

    fit = rfx.differentiable_material_fit(
        fixture, np.ones((1, 1, 1), complex), np.array([5e9]), n_debye_poles=0,
        initial_guess=DebyeFitResult(2., [], 0.), n_iterations=5, weight_phase=0.,
        normalization="reference_probe", reference_probe=1, verbose=False,
    )
    assert fit.loss_history == [0.] * 5
    assert fit.converged


def test_a_fit_without_a_reference_is_refused():
    """The reference probe reads the field along a metal wall, which is zero at every step."""
    def fixture(eps, debye, lorentz):
        h = .002
        size = (4 * h, 2 * h, h)
        sim = rfx.Simulation(domain=size, dx=h, boundary="pec", freq_max=8e9)
        sim.add_material("fill", eps_r=eps, sigma=1.5)
        sim.add(rfx.Box((0.,) * 3, size), material="fill")
        sim.add_port((h, h, 0.), "ez", impedance=50., waveform=rfx.ModulatedGaussian(5e9, .7))
        sim.add_probe((3 * h, h, 0.), "ez")
        sim.add_probe((2 * h, h, 0.), "ex")
        return sim

    with pytest.raises(RfxRefusal, match="recorded nothing"):
        rfx.differentiable_material_fit(
            fixture, np.zeros((1, 1, 1), complex), np.array([5e9]), n_debye_poles=0, n_iterations=5,
            normalization="reference_probe", reference_probe=1, verbose=False)


def test_the_bins_without_a_reference_are_named():
    s = np.zeros((2, 2, 3), complex)
    s[[0, 1], [0, 1], 1] = np.nan
    np.testing.assert_array_equal(_frequencies_without_reference(s, np.array([1e9, 2e9, 3e9]), "reference_probe"), [2e9])
    s[1, 1] = np.nan
    with pytest.raises(RfxRefusal, match=r"port\(s\) \[1\]"):
        _frequencies_without_reference(s, np.array([1e9, 2e9, 3e9]), "reference_probe")


@pytest.mark.parametrize("level", [1., .02, 1.e-20])
def test_missing_reference_does_not_set_the_peak(level):
    from rfx.differentiable_material_fit import _loss_where_measured

    def loss(gain):
        raw = jnp.asarray([[level * gain, level], [1., 0.]], jnp.complex64)
        proxy = _normalize_probe_spectra(raw, 1, (1, 1, 2), normalization="reference_probe", reference_probe=1)
        return _loss_where_measured(proxy, jnp.array([[[level, 10.]]]), 1., .1)

    for evaluate in (jax.value_and_grad(loss), jax.jit(jax.value_and_grad(jax.checkpoint(loss)))):
        value, tangent = evaluate(1.05)
        np.testing.assert_allclose([value, tangent], [.0025, .1], rtol=1.e-5)


def test_a_frequency_without_a_reference_costs_nothing():
    """Two responses equal to the reference at the first frequency, nothing recorded at the second."""
    from rfx.differentiable_material_fit import _loss_where_measured, _normalize_probe_spectra

    spectra = jnp.asarray([[1., 0.]] * 3, jnp.complex64)
    proxy = np.asarray(_normalize_probe_spectra(spectra, 2, (2, 2, 2), normalization="reference_probe",
                                                reference_probe=2))
    np.testing.assert_array_equal(proxy[..., 0], np.eye(2))
    assert np.isnan(proxy[..., 1]).all()

    target = jnp.stack([jnp.eye(2), jnp.ones((2, 2))], axis=-1)

    def loss(gain):
        read = _normalize_probe_spectra(spectra.at[:2].multiply(gain), 2, (2, 2, 2), normalization="reference_probe",
                                        reference_probe=2)
        return _loss_where_measured(read, target, 1., 0.)

    _close(loss(1.), 0.)
    _close(loss(3.), 2 * 2 ** 2 / 4)
    _close(jax.grad(loss)(3.), 2 * 2 * 2 / 4)
