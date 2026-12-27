"""The gradient of a solved lumped element stays finite for an objective in raw field units."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx.api import Simulation

LOADS = {"series R+C": ("series", dict(R=1e-3, C=4.7e-12), "C"),
         "series R+L": ("series", dict(R=50.0, L=2.6e-9), "L"),
         "lone L": ("parallel", dict(L=2.6e-9), "L")}


@pytest.mark.parametrize("load", LOADS)
def test_gradient_follows_the_objective_scale(load):
    topology, values, name = LOADS[load]
    sim = Simulation(freq_max=7.5e9, domain=(.016,) * 3, dx=.001, boundary="cpml", cpml_layers=6)
    sim.add_source((.005, .008, .008), "ez", amplitude_kind="current")
    sim.add_lumped_rlc((.008, .008, .008), "ez", topology=topology, **values)
    sim.add_probe((.009, .008, .008), "ez")

    def gradient(gain):
        def objective(scale):
            result = sim.forward(n_steps=300, checkpoint=False, skip_preflight=True,
                                 rlc_values_override={0: {name: values[name] * scale}})
            return gain * jnp.sum(result.time_series ** 2)
        return float(jax.jit(jax.grad(objective))(jnp.float32(1.0)))

    unit = gradient(1e-12) * 1e12
    base = gradient(1.0 / unit)
    assert np.isfinite(base) and base == pytest.approx(1.0, rel=1e-3)
    assert gradient(1e14 / unit) == pytest.approx(1e14, rel=1e-3)
