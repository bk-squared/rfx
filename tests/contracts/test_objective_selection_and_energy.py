"""Optimization losses and derivatives on networks, probe records and DFT planes."""

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx.observables import field_softmax
from rfx.optimize import _adam_multistart
from rfx.optimize_objectives import (
    maximize_bandwidth,
    maximize_s21,
    maximize_transmitted_energy,
    minimize_reflected_energy,
    minimize_s11,
    minimize_s11_at_freq_wave_decomp,
    steer_probe_array,
    target_impedance,
)


def _check(actual, expected):
    actual = np.asarray(actual)
    expected = np.broadcast_to(expected, actual.shape)
    np.testing.assert_array_equal(actual[expected == 0], 0)
    if actual.dtype in (np.float64, np.complex128):
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)
    else:
        tolerance = 9 * np.spacing(np.abs(expected).astype(np.float32))
        assert np.all(np.abs(actual - expected) <= tolerance), (actual, expected)


def _values_and_slopes(losses):
    def evaluate(*args):
        values = losses(*args)
        return values, values

    return jax.jacrev(evaluate, has_aux=True)


def _network(p, labels):
    b = jnp.where(labels > 5e9, 2 * p, 0.0)
    r, t = -1j * b / (2 + 1j * b), 2 / (2 + 1j * b)
    return SimpleNamespace(s_params=jnp.array([[r, t], [t, r]]), freqs=labels)


def _nearest(result, q):
    return jnp.stack([
        minimize_s11([q])(result), maximize_s21([q])(result),
        target_impedance(q, z0=50.0)(result), minimize_s11_at_freq_wave_decomp(q)(result),
    ])


@pytest.mark.parametrize("reverse", [False, True])
def test_nearest_query_and_labels_keep_x64_precision_and_first_tie(reverse):
    def losses(p, labels, q):
        return _nearest(_network(p, labels), q)

    with jax.enable_x64():
        labels = np.array([[4e9, 6e9]] * 5 + [[4e9, 6e9 - 100]])
        if reverse:
            labels = labels[:, ::-1]
        queries = 5e9 + np.array([-500, -100, 0, 100, 500, 0])
        upper = np.array([False, False, reverse, True, True, True])[:, None]
        evaluate = jax.vmap(_values_and_slopes(losses), in_axes=(None, 0, 0))
        for run in (evaluate, jax.jit(evaluate)):
            slopes, values = run(1.0, jnp.asarray(labels), jnp.asarray(queries))
            _check(values, np.where(upper, [0.4, -0.5, 2000, 0.5], [0, -1, 0, 0]))
            _check(slopes, np.where(upper, [0.5, 0.5, 800, 0.5], 0))


def test_host_labels_resolve_near_ties_and_closed_band_without_jax_x64():
    labels = np.array([4e9, 6e9])

    def losses(p):
        result = _network(p, labels)
        return jnp.concatenate([
            _nearest(result, 5e9 + 100),
            jnp.array([maximize_bandwidth(5e9 - 100, 2e9)(result)]),
        ])

    with jax.enable_x64(False):
        for run in (_values_and_slopes(losses), jax.jit(_values_and_slopes(losses))):
            slopes, values = run(1.0)
            _check(values, [0.4, -0.5, 2000, 0.5, 0])
            _check(slopes, [0.5, 0.5, 800, 0.5, 0])


def test_host_targets_preserve_their_original_values_until_evaluation():
    with jax.enable_x64(False):
        q = 5e9 + 100
        frequencies, array, scalar = [q], np.array([q]), np.array(q)
        objectives = (
            minimize_s11(frequencies), maximize_s21(array), target_impedance(scalar, z0=50.0),
            minimize_s11_at_freq_wave_decomp(scalar), maximize_bandwidth(5e9 + 200, 2e9),
        )
        frequencies[0] = array[0] = scalar[()] = 4e9

    def losses(p):
        result = _network(p, jnp.array([4e9, 6e9], dtype=jnp.float32))
        return jnp.stack([objective(result) for objective in objectives])

    for x64 in (False, True):
        with jax.enable_x64(x64):
            evaluate = _values_and_slopes(losses)
            for run in (evaluate, jax.jit(evaluate)):
                slopes, values = run(1.0)
                _check(values[:4], [0.4, -0.5, 2000, 0.5] if x64 else [0, -1, 0, 0])
                _check(slopes[:4], [0.5, 0.5, 800, 0.5] if x64 else 0)
                _check(values[4], 10 * np.log10(5))
                _check(slopes[4], 10 / np.log(10))
            assert losses(jnp.float32(1.0)).dtype == jnp.float32


def test_closed_band_uses_the_requested_endpoints_under_tracing():
    def losses(p, labels, center, width):
        return maximize_bandwidth(center, width)(_network(p, labels))

    with jax.enable_x64():
        labels = jnp.array([[4e9, 6e9], [6e9, 4e9], [4e9, 6e9 + 100]])
        centers = jnp.array([5e9 - 100, 5e9, 5e9])
        evaluate = jax.vmap(jax.value_and_grad(losses), in_axes=(None, 0, 0, None))
        for run in (evaluate, jax.jit(evaluate)):
            values, slopes = run(1.0, labels, centers, 2e9)
            _check(values, [0, 5 * np.log10(5), 0])
            _check(slopes, [0, 5 / np.log(10), 0])


def _band(samples, labels, width=2e9):
    result = SimpleNamespace(s_params=samples[None, None, :], freqs=labels)
    return maximize_bandwidth(5e9, width)(result)


@pytest.mark.parametrize("x64", [False, True])
def test_band_excludes_invalid_samples_before_differentiation_and_marks_empty_rows(x64):
    with jax.enable_x64(x64):
        outside = 6e9 + 100 if x64 else 7e9
        labels = jnp.array([[5e9, outside], [outside, 5e9], [3e9, outside],
                            [5e9, 6e9], [4e9, 6e9]])
        samples = jnp.array([[0.5, np.nan], [np.inf, 0.5], [0.5, 0.5],
                             [0.5, np.nan], [0.0, 0.0]])
        evaluate = jax.vmap(jax.value_and_grad(_band))
        for run in (evaluate, jax.jit(evaluate)):
            values, slopes = run(samples, labels)
            _check(values[:2], 10 * np.log10(2.5))
            _check(slopes[:2], np.eye(2) * 40 / np.log(10))
            assert np.isnan(values[2:4]).all()
            _check(values[4], 0)
            _check(slopes[4], 0)
        for run in (_band, jax.jit(_band)):
            assert np.isnan(run(jnp.empty(0), jnp.empty(0)))
            assert np.isnan(run(jnp.ones(1), jnp.array([outside])))
            with pytest.raises(ValueError, match="result.freqs"):
                run(jnp.ones(2), jnp.ones(1))
            with pytest.raises(ValueError, match="result.freqs"):
                run(jnp.ones(2), jnp.ones((1, 2)))


def test_complex_band_counts_matched_endpoint_and_zeros_excluded_cotangents():
    with jax.enable_x64():
        labels = jnp.array([4e9, 4.5e9, 5.5e9, 6e9])

        def loss(r):
            z = r + 1j * jnp.array([0.0, 1.0])
            return _band((z - 1) / (z + 1), labels[1:3], 1e9)

        for run in (jax.value_and_grad(loss), jax.jit(jax.value_and_grad(loss))):
            value, slope = run(1.0)
            _check(value, 5 * np.log10(2))
            _check(slope, -4 / np.log(10))

        samples = jnp.array([np.nan, 0, 0.2 + 0.4j, np.inf])
        expected = np.array([0, 0, 10 * (1 - 2j) / np.log(10), 0])
        evaluate = jax.value_and_grad(_band)
        for run in (evaluate, jax.jit(evaluate)):
            for order in (slice(None), slice(None, None, -1)):
                value, gradient = run(samples[order], labels[order], 1e9)
                _check(value, 5 * np.log10(2))
                _check(gradient, expected[order])


def _channels(p, n, xp):
    amplitudes = xp.arange(n, dtype=xp.float32) + p
    return SimpleNamespace(
        time_series=xp.stack((xp.ones_like(amplitudes), amplitudes)),
        s_params=xp.diag(amplitudes / 8)[:, :, None],
        freqs=xp.array([5e9]),
    )


def _indexed_objectives(i):
    return (
        minimize_reflected_energy(i), maximize_transmitted_energy(i),
        steer_probe_array(i, 0), steer_probe_array(0, i),
        minimize_s11_at_freq_wave_decomp(5e9, i),
    )


@pytest.mark.parametrize("n", [1, 2, 7])
def test_channel_aliases_values_and_derivatives(n):
    indices = np.arange(-n, n)
    k = np.arange(1, n + 1, dtype=float)
    values = np.stack((k**2, -1 - k**2, -k**2, -1 / k**2, k**2 / 64), axis=1)
    slopes = np.stack((
        2 * k, -2 * k, 2 * k * (k - 1), -2 * (k - 1) / k**3, k / 32,
    ), axis=1)

    def losses(p, xp=jnp):
        result = _channels(p, n, xp)
        return jnp.array([[obj(result) for obj in _indexed_objectives(i)] for i in indices])

    with jax.enable_x64(False):
        _check(losses(1.0, np), values[indices])
        _check(maximize_transmitted_energy()(_channels(1.0, n, jnp)), -1 - n**2)
        evaluate = _values_and_slopes(losses)
        for run in (evaluate, jax.jit(evaluate)):
            derivatives, actual = run(1.0)
            _check(actual, values[indices])
            _check(derivatives, slopes[indices])


@pytest.mark.parametrize("n", [1, 2, 7])
def test_invalid_channels_are_rejected_before_gather_even_after_reuse(n):
    names = ["port_probe_idx", "output_probe_idx", "target_probe_idx",
             "suppress_probe_idx", "port_idx"]
    for i in (-n - 1, n, 2**80, np.uint64(2**63 + 1)):
        for obj, name in zip(_indexed_objectives(i), names):
            if i == n:
                assert np.isfinite(obj(_channels(1.0, n + 1, jnp)))
            for xp in (np, jnp):
                with pytest.raises(IndexError, match=f"{name}={int(i)}.*{n} channels"):
                    obj(_channels(1.0, n, xp))
            with pytest.raises(IndexError, match=name):
                jax.jit(lambda p: obj(_channels(p, n, jnp)))(1.0)
    for i in (False, np.bool_(True), 0.5, jnp.array(True)):
        for obj in _indexed_objectives(i):
            with pytest.raises(TypeError, match="integer index"):
                obj(_channels(1.0, n, jnp))


def test_traced_integer_channel_check_is_consumed_by_the_gather():
    @jax.jit
    def loss(i):
        return maximize_transmitted_energy(i)(_channels(1.0, 2, jnp))

    _check(loss(jnp.int32(-1)), -5)
    with pytest.raises((IndexError, RuntimeError), match="output_probe_idx=2"):
        loss(jnp.int32(2)).block_until_ready()


def test_missing_data_and_port_shape_diagnostics_precede_indexing():
    with pytest.raises(ValueError, match="time-series probe data"):
        steer_probe_array(1)(SimpleNamespace(time_series=jnp.empty((5, 0))))
    with pytest.raises(ValueError, match="n_ports"):
        minimize_s11_at_freq_wave_decomp(5e9, 7)(
            SimpleNamespace(s_params=jnp.ones((1, 2, 1)), freqs=jnp.array([5e9]))
        )
    with pytest.raises(ValueError, match="declare port 1"):
        maximize_s21([5e9])(_channels(1.0, 1, jnp))


def _energies(ts, late_fraction=0.5):
    result = SimpleNamespace(time_series=ts)
    return jnp.stack([
        minimize_reflected_energy(-2, late_fraction=late_fraction)(result),
        maximize_transmitted_energy(-1)(result),
        steer_probe_array(-1, -2, late_fraction=late_fraction)(result),
    ])


@pytest.mark.parametrize("n", [15, 16, 17])
@pytest.mark.parametrize("dtype", [jnp.float16, jnp.float32, jnp.float64])
def test_widen_before_energy_sum_preserves_absolute_and_relative_scales(n, dtype):
    with jax.enable_x64(dtype == jnp.float64):
        ts = jnp.array([[64, 64]] * n + [[64, 32]] * n, dtype=dtype)
        scales = jnp.array([0.5, 1, 2], dtype=dtype)
        records = ts * scales[:, None, None]
        expected = [[1, -5120 * n * k**2, -0.25] for k in (0.5, 1, 2)]
        single = _energies(ts)
        assert single.dtype == (jnp.float64 if dtype == jnp.float64 else jnp.float32)
        _check(single, expected[1])
        for run in (jax.vmap(_energies), jax.jit(jax.vmap(_energies))):
            _check(run(records), expected)


def test_half_precision_individual_squares_and_unused_channel():
    samples = np.array([256.0, 2.0**-14])
    records = jnp.array([[[0, x, x], [65504, x, x]] for x in samples], dtype=jnp.float16)
    expected = [[1, -2 * x**2, -1] for x in samples]
    for run in (jax.vmap(_energies), jax.jit(jax.vmap(_energies))):
        _check(run(records), expected)
        _check(run(records.at[:, :, 0].set(0)), expected)
    with pytest.raises(IndexError, match="output_probe_idx"):
        maximize_transmitted_energy(2)(SimpleNamespace(time_series=records[0, :, :2]))


def test_half_precision_gradients_and_odd_nondefault_split():
    ts = jnp.array([[64, 64]] * 16 + [[64, 32]] * 16, dtype=jnp.float16)
    expected = np.zeros((3, 32, 2))
    expected[0, :16, 0], expected[0, 16:, 0] = -1 / 512, 1 / 512
    expected[1, :16, 1], expected[1, 16:, 1] = -128, -64
    expected[2, 16:, 0], expected[2, 16:, 1] = 1 / 2048, -1 / 1024
    for run in (jax.jacrev(_energies), jax.jit(jax.jacrev(_energies))):
        _check(run(ts), expected)
    odd = jnp.array([[256, 0]] * 3 + [[128, 64]] * 2, dtype=jnp.float16)
    for run in (_energies, jax.jit(_energies, static_argnums=1)):
        _check(run(odd, 0.4), [1 / 6, -8192, -0.25])


@pytest.mark.parametrize("x64", [False, True])
def test_reflection_is_invariant_to_drive_in_forward_and_reverse_mode(x64):
    objective = minimize_reflected_energy()

    def loss(r, drive):
        return objective(SimpleNamespace(time_series=drive * jnp.array([[1.], [r]])))

    def evaluate(drive):
        value, tangent = jax.jvp(lambda r: loss(r, drive), (.5,), (1.,))
        return value, tangent, jax.grad(loss)(.5, drive)

    with jax.enable_x64(x64):
        drives = jnp.array([1., 1e-16, 1e-20, 1e20])
        for run in (jax.vmap(evaluate), jax.jit(jax.vmap(evaluate))):
            values, tangents, slopes = run(drives)
            _check(values, .25)
            _check(tangents, 1.)
            _check(slopes, 1.)
        for incident in (0., np.nan, np.inf):
            assert np.isnan(objective(SimpleNamespace(time_series=jnp.array([[incident], [1.]]))))


@pytest.mark.parametrize("x64", [False, True])
def test_steering_is_invariant_to_drive_in_forward_and_reverse_mode(x64):
    objective = steer_probe_array(1, 0, late_fraction=1.0)

    def losses(delta, k):
        def steer(samples):
            return objective(SimpleNamespace(time_series=k * jnp.array(samples)))

        x, p = 1 + delta, 2 + delta
        return jnp.stack([
            steer([[x**2, x]]),
            steer([[0.3267 / (2 + delta), 0.3267 / (4 + delta)]]),
            steer([[1, 1 + p], [p, 0]]),
            steer([[x, 1], [-1, 0]]),
        ])

    def evaluate(k):
        values, jvp = jax.jvp(lambda d: losses(d, k), (0.0,), (1.0,))
        return values, jvp, jax.jacrev(losses)(0.0, k)

    with jax.enable_x64(x64):
        drives = jnp.array([2.0**-60, 2.0**-22, 1e-6, 1.0, 2.0**60])
        for run in (jax.vmap(evaluate), jax.jit(jax.vmap(evaluate))):
            values, jvp, vjp = run(drives)
            _check(values, [-1, -0.25, -1.8, -0.5])
            _check(jvp, [2, -0.125, 0.24, 0.5])
            _check(vjp, [2, -0.125, 0.24, 0.5])


def test_steering_distinguishes_silent_target_and_missing_reference():
    def loss(ts):
        return steer_probe_array(1)(SimpleNamespace(time_series=ts))

    rows = jnp.array([[[1, 0]], [[0, 1]], [[0, 0]], [[np.inf, 1]], [[np.nan, 1]]])
    for run in (jax.vmap(jax.value_and_grad(loss)), jax.jit(jax.vmap(jax.value_and_grad(loss)))):
        values, slopes = run(rows)
        _check(values[0], 0)
        _check(slopes[0], 0)
        assert np.isnan(values[1:]).all()
    assert np.isnan(jax.jit(loss)(jnp.empty((0, 2))))


def _leakage(amplitude):
    bins = jnp.stack((amplitude, 1j * amplitude))[:, None, None]
    return field_softmax("read", beta=10.0)(SimpleNamespace(dft_planes={"read": bins}))


def _opposing_bins(q, beta, amplitude=1.0):
    powers = jnp.stack((1 + q, 1 - 0.1 / beta - 1.11 * q))
    bins = amplitude * jnp.sqrt(powers)[:, None, None]
    cost = field_softmax("read") if beta == 1 else field_softmax("read", beta=beta)
    return cost(SimpleNamespace(dft_planes={"read": bins}))


@pytest.mark.parametrize("beta", [1, 5, 10, 20, 50])
def test_softmax_gradient_tracks_score_when_peak_rises_and_mean_falls(beta):
    def score(q):
        return _opposing_bins(q, beta)

    with jax.enable_x64():
        q = jnp.asarray(0.0, dtype=jnp.float64)
        slope = jax.grad(score)(q)
        assert slope > 0
        for h in (1e-5, 5e-6):
            difference = (score(q + h) - score(q - h)) / (2 * h)
            np.testing.assert_allclose(slope, difference, rtol=1e-5, atol=0)


def test_softmax_tiny_moving_peak_retains_both_derivatives_in_float32():
    def score(q):
        return _opposing_bins(q, 10, amplitude=1e-11)

    def slopes(q):
        _, tangent = jax.jvp(score, (q,), (jnp.ones_like(q),))
        return tangent, jax.grad(score)(q)

    weights = np.array([1.0, np.exp(-0.1)])
    weights /= weights.sum()
    entropy = -np.dot(weights, np.log(weights))
    expected = 1e-22 * (weights[0] - 1.11 * weights[1] + entropy / 10)
    with jax.enable_x64(False):
        actual = jax.jit(slopes)(jnp.asarray(0.0, dtype=jnp.float32))
        np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=0)


@pytest.mark.parametrize("x64", [False, True])
def test_dark_plane_has_zero_value_and_gradient_beside_resolved_leaks(x64):
    def evaluate(a):
        value, tangent = jax.jvp(_leakage, (a,), (jnp.ones_like(a),))
        return value, tangent, jax.grad(_leakage)(a)

    with jax.enable_x64(x64):
        amplitudes = jnp.array([0.0, 2.0**-46, 1.0])
        expected = np.asarray(amplitudes, dtype=float)
        rtol = 1e-12 if x64 else 1e-6
        for run in (jax.vmap(evaluate), jax.jit(jax.vmap(evaluate))):
            values, tangents, gradients = run(amplitudes)
            np.testing.assert_allclose(
                values, expected**2 * (1 + np.log(2) / 10), rtol=rtol, atol=0,
            )
            for slopes in (tangents, gradients):
                np.testing.assert_allclose(
                    slopes, 2 * expected * (1 + np.log(2) / 10), rtol=rtol, atol=0,
                )


def test_dark_plane_cannot_hide_a_leak_or_invalid_sample_on_another_plane():
    objective = field_softmax(["dark", "other"], beta=10.0)

    def cost(a):
        planes = {"dark": jnp.zeros((2, 1, 1)), "other": a.reshape(1, 1, 1)}
        return objective(SimpleNamespace(dft_planes=planes))

    values = jax.jit(jax.vmap(cost))(jnp.array([1.0, jnp.nan]))
    _check(values[0], np.logaddexp(np.log(2), 10) / 10)
    assert np.isnan(values[1])


@pytest.mark.parametrize("drive", [1e-14, 1.0])
def test_best_iterate_prefers_balanced_second_start_at_either_drive_scale(drive):
    def cost(gain):
        return _leakage(drive * (1 - gain[0]))

    gain, history, histories, winner = _adam_multistart(
        cost, [jnp.array([0.0]), jnp.array([1.0])],
        n_iters=1, lr=0.01, best_iterate=True,
    )
    assert histories[0][0] > 0
    assert winner == 1
    assert history == [0.0]
    np.testing.assert_array_equal(gain, [1.0])
