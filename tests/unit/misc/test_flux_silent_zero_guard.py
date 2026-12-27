"""flux_spectrum on fields so weak that one cell's E x H* is below the smallest normal float32.

The integral is formed from scaled fields, so the power is right as long as float32 can hold
the power itself. Where it cannot, the value is 0 and the eager call says so; under jit/grad
the check is skipped (flux_spectrum is on the AD tape via normalize='flux').
"""

import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx.probes.probes import FluxMonitor, flux_spectrum


def _monitor(e_scale: float, h_scale: float, n_freqs: int = 3) -> FluxMonitor:
    shape = (n_freqs, 4, 4)
    c64 = jnp.complex64
    return FluxMonitor(
        e1_dft=jnp.full(shape, e_scale + 0j, dtype=c64),
        e2_dft=jnp.zeros(shape, dtype=c64),
        h1_dft=jnp.zeros(shape, dtype=c64),
        h2_dft=jnp.full(shape, h_scale + 0j, dtype=c64),
        freqs=jnp.linspace(1e9, 3e9, n_freqs),
        axis=0, index=5,
        dA=jnp.asarray(1.0, dtype=jnp.float32),
        total_steps=100, window="rect", window_alpha=0.25,
    )


def test_power_below_float32_warns_and_stays_zero():
    mon = _monitor(1e-20, 1e-22)
    with pytest.warns(UserWarning, match="below the smallest normal float32"):
        flux = flux_spectrum(mon)
    assert np.all(np.asarray(flux) == 0.0)


def test_healthy_flux_does_not_warn():
    mon = _monitor(1e-3, 1e-3)
    assert float(np.abs(np.asarray(mon.e1_dft)[0, 0, 0])) * float(np.abs(np.asarray(mon.h2_dft)[0, 0, 0])) > np.finfo(np.float32).tiny, "Healthy monitor products must exceed the minimum normal float32 value"
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        flux = flux_spectrum(mon)
    assert float(np.max(np.abs(np.asarray(flux)))) > 0


def test_empty_monitor_does_not_warn():
    """All-zero accumulators = genuinely zero flux, not an artefact."""
    mon = _monitor(0.0, 0.0)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        flux = flux_spectrum(mon)
    assert np.all(np.asarray(flux) == 0.0)


def test_traced_call_skips_guard_and_matches_eager():
    """Under jit the guard must not fire and must not perturb the value.

    Traces the ARRAY leaves only (static str/int fields stay Python values,
    matching production usage where flux_spectrum runs inside jitted
    extraction with traced accumulators, PR #172).
    """
    mon = _monitor(1e-20, 1e-22)

    def _f(e1_dft, h2_dft):
        return flux_spectrum(mon._replace(e1_dft=e1_dft, h2_dft=h2_dft))

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        jitted = jax.jit(_f)(mon.e1_dft, mon.h2_dft)
    with pytest.warns(UserWarning, match="below the smallest normal float32"):
        eager = flux_spectrum(mon)
    np.testing.assert_array_equal(np.asarray(jitted), np.asarray(eager))


_LEVELS = [(1e-3, 1e-3), (3e-18, 2e-20), (1e-17, 1e-21), (2e-19, 1e-18)]


def _uneven_monitor():
    """One frequency per level; the cell power runs over four decades, 128 x 128 cells."""
    rng = np.random.default_rng(3)
    shape = (len(_LEVELS), 128, 128)
    e, h = (np.asarray([pair[k] for pair in _LEVELS])[:, None, None] for k in (0, 1))
    def field(scale):
        size = 10.0 ** rng.uniform(-2, 0, shape)
        return jnp.asarray(scale * size * np.exp(1j * rng.uniform(-1, 1, shape)), jnp.complex64)
    return FluxMonitor(
        e1_dft=field(e), e2_dft=field(e), h1_dft=-field(h), h2_dft=field(h),
        freqs=jnp.linspace(1e9, 3e9, len(_LEVELS)), axis=0, index=5,
        dA=jnp.full((128, 128), 0.25, jnp.float32), dA2=jnp.full((128, 128), 0.5, jnp.float32),
        total_steps=100, window="rect", window_alpha=0.25)


@pytest.mark.parametrize("wrap", [lambda f: f, jax.jit], ids=["eager", "jit"])
def test_power_is_right_where_single_cells_underflow(wrap):
    mon = _uneven_monitor()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        got = wrap(lambda e: flux_spectrum(mon._replace(e1_dft=e)))(mon.e1_dft)
    np.testing.assert_allclose(np.asarray(got, float), flux_spectrum(mon, exact_f64=True), rtol=1e-5)


def test_one_lost_frequency_among_right_ones_warns():
    mon = _uneven_monitor()
    mon = mon._replace(h1_dft=mon.h1_dft.at[2].multiply(1e-6), h2_dft=mon.h2_dft.at[2].multiply(1e-6))
    with pytest.warns(UserWarning, match="exactly 0.0 at 1 of 4 frequencies"):
        got = np.asarray(flux_spectrum(mon), float)
    assert got[2] == 0.0
    keep = [0, 1, 3]
    np.testing.assert_allclose(got[keep], flux_spectrum(mon, exact_f64=True)[keep], rtol=1e-5)


def test_gradient_and_jvp_of_a_weak_power():
    """A ratio to the power at start, as a transmission is; its exact derivative is linear in the fields."""
    mon = _uneven_monitor()
    p0 = flux_spectrum(mon, exact_f64=True)

    def ratio(e_factor, h_factor):
        m = mon._replace(e1_dft=mon.e1_dft * e_factor, e2_dft=mon.e2_dft * e_factor,
                         h1_dft=mon.h1_dft * h_factor, h2_dft=mon.h2_dft * h_factor)
        return flux_spectrum(m) / jnp.asarray(p0, jnp.float32)

    one = jnp.float32(1.0)
    np.testing.assert_allclose(jax.jacrev(ratio, (0, 1))(one, one), np.ones((2, len(_LEVELS))), rtol=1e-5)
    np.testing.assert_allclose(jax.jacfwd(ratio, (0, 1))(one, one), np.ones((2, len(_LEVELS))), rtol=1e-5)


def test_scaling_keeps_every_bit_of_a_healthy_power():
    mon = _uneven_monitor()
    plain = jnp.real(jnp.sum(mon.e1_dft * jnp.conj(mon.h2_dft) * mon.dA, axis=(-2, -1))
                     - jnp.sum(mon.e2_dft * jnp.conj(mon.h1_dft) * mon.dA2, axis=(-2, -1)))
    assert np.asarray(flux_spectrum(mon))[0] == np.asarray(plain)[0]
    assert abs(float(plain[1]) / flux_spectrum(mon, exact_f64=True)[1] - 1) > 0.05
