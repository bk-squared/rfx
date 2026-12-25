"""A microstrip port follows a traced substrate permittivity, or refuses it by name."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import rfx
from rfx._traced_refusal import TracedStructureRefusal

MM, X, H = 1e-3, 2.2, 1e-3
FREQS = np.array([6e9, 9e9, 12e9])
WIDTHS = np.full(32, MM)
WIDTHS[24:28] = np.array([.8, 1.2, .8, 1.2]) * MM
COUNTS = dict(n_probe_offset=6, n_probe_spacing=3)


def _model(eps, *, graded=False, mode="uniform", counts=COUNTS, reference=None):
    sim = rfx.Simulation(
        domain=(32 * MM, 16 * MM, 8 * MM), dx=MM, freq_max=16e9, boundary="pec", cpml_layers=0,
        precision="float64", snap="declared", **({"dx_profile": WIDTHS} if graded else {}))
    sim.add_material("line", eps_r=eps, sigma=.5)
    sim.add_material("cover", eps_r=1., sigma=.5)
    sim.add(rfx.Box((0, 0, 0), (32 * MM, 16 * MM, 3 * MM)), material="line")
    sim.add(rfx.Box((0, 0, 3 * MM), (32 * MM, 16 * MM, 8 * MM)), material="cover")
    sim.add(rfx.Box((6 * MM, 6 * MM, 3 * MM), (28 * MM, 10 * MM, 3 * MM)), material="pec")
    sim.add_msl_port((6 * MM, 8 * MM, 0.), width=4 * MM, height=3 * MM, direction="+x",
                     impedance=50., n_probes=3, mode=mode, name="launch", eps_r_sub=reference, **counts)
    sim.add_probe((12 * MM, 8 * MM, MM), "ez")
    return sim


def _s11(eps, **kwargs):
    return _model(eps, **kwargs).compute_msl_s_matrix(freqs=FREQS, n_steps=256).S[0, 0]


@pytest.mark.parametrize("graded", [False, True])
def test_reflection_and_slope_follow_the_live_substrate(graded):
    with jax.enable_x64():
        def read(eps):
            return _s11(eps, graded=graded)

        plain = np.asarray(read(X))
        difference = np.asarray(read(X + H) - read(X - H)) / (2 * H)
        value, slope = jax.jvp(read, (X,), (1.,))
        batched = jax.vmap(read)(jnp.array([X, X + H]))
        reverse = jax.grad(lambda eps: jnp.real(read(eps)[1]))(X)
        peak, largest = np.abs(plain).max(), np.abs(difference).max()
        assert largest > 0
        np.testing.assert_allclose(value, plain, atol=1e-4 * peak, rtol=0)
        np.testing.assert_allclose(batched, [plain, read(X + H)], atol=1e-4 * peak, rtol=0)
        np.testing.assert_allclose(slope, difference, atol=.01 * largest, rtol=0)
        np.testing.assert_allclose(reverse, difference[1].real, atol=.01 * largest, rtol=0)


def test_a_fixed_reference_line_compiles():
    with jax.enable_x64():
        plain = np.asarray(_s11(X, reference=X))
        compiled = np.asarray(jax.jit(lambda eps: _s11(eps, reference=X))(X))
        np.testing.assert_allclose(compiled, plain, atol=1e-4 * np.abs(plain).max(), rtol=0)


def test_a_launch_or_a_count_that_needs_a_plain_number_is_refused_by_name():
    with jax.enable_x64():
        with pytest.raises(TracedStructureRefusal, match="'launch': mode='laplace'.*eps_r_sub="):
            jax.jvp(lambda e: _s11(e, mode="laplace"), (X,), (1.,))
        with pytest.raises(TracedStructureRefusal, match="'launch': automatic probe counts.*'line'"):
            jax.jvp(lambda e: _s11(e, counts={}), (X,), (1.,))
        with pytest.raises(TracedStructureRefusal, match="traced material.*under jax.jit"):
            jax.jit(_s11)(X)
