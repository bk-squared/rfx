"""An interface through a centred wire cannot distinguish its two sides."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx import Box, CustomWaveform, Simulation
from tests._x64_compat import enable_x64


@pytest.mark.parametrize("graded", [False, True])
def test_wire_first_return_and_material_partials(graded):
    """Use the first Ampere return of a one-cell pin in a PEC box."""
    h, radius, resistance = 1.5e-3, 50e-6, 50.
    point = (12e-3, 9e-3, 0.)
    profiles = {"dx_profile": np.full(16, h)} if graded else {}

    with enable_x64():
        def pin(pair=None):
            sim = Simulation(domain=(.024, .018, h), freq_max=8e9, dx=h, boundary="pec",
                             precision="float64", **profiles)
            if pair is not None:
                for i, mu in enumerate(pair):
                    name = f"half{i}"
                    sim.add_material(name, mu_r=mu)
                    sim.add(Box((i * point[0], 0., 0.), ((i + 1) * point[0], .018, h)),
                            material=name)
            sim.add_port(point, "ez", extent=h, radius=radius, impedance=resistance,
                         waveform=CustomWaveform(lambda t: jnp.where(t == 0, 1., 0.)))
            sim.add_probe(point, "ez")
            return sim

        sim = pin()
        grid = sim.freeze_mesh()
        assert grid.shape == (17, 13, 2)

        def drive(pair):
            x = jnp.arange(grid.shape[0])[:, None, None]
            mu = jnp.broadcast_to(jnp.where(x < 8, pair[0], pair[1]), grid.shape)
            return sim.forward(mu_r_override=mu, n_steps=2, checkpoint=False).time_series[:, 0]

        eps0, mu0 = 8.8541878128e-12, 1.25663706212e-6
        g = grid.dt / (2 * eps0 * resistance * h)
        delta = 2 / np.pi * np.log(np.exp(-np.euler_gamma) * h / (np.sqrt(8) * radius))
        s2 = (grid.dt / h)**2 / (eps0 * mu0)
        e1 = 2 * g / ((1 + g) * h)
        derivative = e1 * 2 * s2 / ((1 + g) * (1 + delta))
        e2 = e1 * (1 - g) / (1 + g) - derivative * (1 + 1/4)
        for pair in ([1., 4.], [4., 1.]):
            np.testing.assert_allclose(drive(pair), [e1, e2], rtol=1e-6)
            if graded:
                declared = pin(pair).run(n_steps=2, compute_s_params=False).time_series[:, 0]
                np.testing.assert_allclose(declared, [e1, e2], rtol=1e-6)
        grad = jax.grad(lambda pair: drive(pair)[1])(jnp.ones(2))
        np.testing.assert_allclose(grad, [derivative, derivative], rtol=1e-6)
