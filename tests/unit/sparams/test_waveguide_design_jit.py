"""A design loop compiles the waveguide S-matrix and gets the eager value and gradient."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx import Simulation
from rfx.boundaries.spec import BoundarySpec

FREQS = np.linspace(8e9, 11e9, 4)


def _guide(graded, freqs=FREQS):
    widths = np.full(45, 2e-3)
    widths[20:25] = 1.6e-3
    length = float(widths.sum()) if graded else .090
    sim = Simulation(
        freq_max=12e9, domain=(length, .024, .004), dx=2e-3, cpml_layers=8,
        boundary=BoundarySpec(x="cpml", y="pec", z="pec"),
        **({"dx_profile": widths} if graded else {}))
    for name, x, direction in (("a", .020, "+x"), ("b", length - .020, "-x")):
        sim.add_waveguide_port(x, direction=direction, freqs=freqs, n_freqs=len(FREQS), f0=9.5e9,
                               probe_offset=4, ref_offset=2, name=name)
    grid = sim._build_nonuniform_grid() if graded else sim._build_realized_grid()
    middle = grid.shape[0] // 2
    blocks = np.zeros((2, *grid.shape))
    blocks[0, middle - 3:middle, 4:9] = 1.
    blocks[1, middle:middle + 3, 2:6] = 1.
    return sim, blocks


@pytest.mark.parametrize("graded,normalize", [
    pytest.param(False, False, id="uniform-raw"),
    pytest.param(False, "flux", id="uniform-flux"),
    pytest.param(True, "flux", id="graded-flux"),
])
def test_compiled_design_matches_eager_value_and_gradient(graded, normalize):
    sim, blocks = _guide(graded)

    def loss(design):
        eps = jnp.asarray(1. + jnp.tensordot(design, blocks, 1), jnp.float32)
        s = sim.compute_waveguide_s_matrix(
            n_steps=200, normalize=normalize, eps_override=eps, skip_preflight=True).s_params
        return jnp.sum(jnp.abs(s[1, 0]) ** 2), s

    step = jax.value_and_grad(loss, has_aux=True)
    compiled = jax.jit(step)
    (first, _), _ = compiled(jnp.array([.4, 2.], jnp.float32))
    design = jnp.array([1.5, .7], jnp.float32)
    (value, s), gradient = compiled(design)
    (expected, s_eager), slope = step(design)
    s, s_eager, gradient, slope = map(np.asarray, (s, s_eager, gradient, slope))
    assert np.isfinite(s_eager).all() and np.all(slope != 0) and float(first) != float(value)
    np.testing.assert_allclose(s, s_eager, rtol=0, atol=1e-4 * np.max(np.abs(s_eager)))
    np.testing.assert_allclose(value, expected, rtol=1e-4)
    np.testing.assert_allclose(gradient, slope, rtol=0, atol=1e-4 * np.max(np.abs(slope)))


@pytest.mark.parametrize("graded,normalize", [(False, False), (True, "flux")], ids=["uniform-raw", "graded-flux"])
def test_a_design_compiles_with_the_default_frequencies(graded, normalize):
    """The default bins, freq_max / 10 to freq_max, are formed inside the compiled call."""
    sim, blocks = _guide(graded, freqs=None)

    def solve(design):
        eps = jnp.asarray(1. + design * blocks[0], jnp.float32)
        return sim.compute_waveguide_s_matrix(
            n_steps=200, normalize=normalize, eps_override=eps, skip_preflight=True)

    eager = solve(jnp.float32(1.5))
    s = np.asarray(jax.jit(lambda d: solve(d).s_params)(jnp.float32(1.5)))
    np.testing.assert_allclose(eager.freqs, np.linspace(1.2e9, 12e9, len(FREQS)), rtol=1e-6)
    expected = np.asarray(eager.s_params)
    np.testing.assert_array_equal(np.isnan(s), np.isnan(expected))
    np.testing.assert_allclose(s, expected, rtol=0, atol=1e-4 * np.nanmax(np.abs(expected)))
