"""The WR-90 design loss uses port-one reflection at every frequency."""

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np

from examples.inverse_design.differentiable_s11_design import _make_objective


def test_s11_design_sums_only_reflection_across_the_band():
    def two_port(*, eps_override, **kwargs):
        s11 = eps_override[1] * jnp.array([0.25j, 0.25 + 0.25j, 0.5])
        s = jnp.full((2, 2, 3), 0.125j).at[0, 0, :].set(s11)
        return SimpleNamespace(s_params=s)

    sim = SimpleNamespace(compute_waveguide_s_matrix=two_port)
    objective = _make_objective(sim, jnp.ones(3), jnp.array([0.0, 1.0, 0.0]))
    value, slope = jax.value_and_grad(objective)(0.5)
    np.testing.assert_allclose([value, slope], [7 / 64, 7 / 16], rtol=1e-6)
