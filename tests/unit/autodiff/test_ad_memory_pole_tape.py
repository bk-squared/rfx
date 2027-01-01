"""What a stored step keeps for a body with poles, against the plan and the compiled program."""
import jax
import jax.numpy as jnp
import pytest

from rfx import Box, GaussianPulse, Simulation, Sphere
from rfx.materials.debye import DebyePole
from rfx.materials.lorentz import LorentzPole

STEPS = 240
DEBYE = DebyePole(delta_eps=2.0, tau=8e-12)
LORENTZ = LorentzPole(omega_0=6e10, delta=1e9, kappa=3.6e21)


@pytest.mark.parametrize("poles", (dict(debye_poles=[DEBYE]), dict(debye_poles=[DEBYE], lorentz_poles=[LORENTZ])),
                         ids=("debye", "debye+lorentz"))
def test_the_plan_covers_a_gradient_through_a_body_with_poles(poles):
    sim = Simulation(freq_max=10e9, domain=(.02, .02, .016), dx=.001, boundary="pec")
    sim.add_material("k", eps_r=3.0, **poles)
    sim.add(Box((.007,) * 3, (.013,) * 3), material="k")
    sim.add_source((.004,) * 3, "ez", waveform=GaussianPulse(f0=5e9, bandwidth=.7), amplitude_kind="current")
    sim.add_probe((.015, .015, .012), "ez")

    def loss(eps):
        result = sim.forward(eps_override=eps, n_steps=STEPS, checkpoint=False, skip_preflight=True)
        return jnp.sum(result.time_series ** 2)

    eps = jnp.full(sim.freeze_mesh().shape, 1.5, jnp.float32)
    memory = jax.jit(jax.grad(loss)).lower(eps).compile().memory_analysis()
    needed = (memory.argument_size_in_bytes + memory.output_size_in_bytes
              + memory.temp_size_in_bytes - memory.alias_size_in_bytes)
    planned = sim.estimate_ad_memory(STEPS, checkpoint=False).ad_full_gb * 1e9
    assert needed <= 1.02 * planned
    jax.clear_caches()


def test_a_full_tensor_step_keeps_six_arrays_for_a_traced_conductivity():
    def scene(sigma):
        sim = Simulation(freq_max=10e9, domain=(.012,) * 3, dx=.001, boundary="pec")
        sim.add_material("k", eps_r=3.0, sigma=sigma)
        sim.add(Sphere((.006,) * 3, .0032), material="k")
        sim.add_source((.003,) * 3, "ez", waveform=GaussianPulse(f0=5e9, bandwidth=.7), amplitude_kind="current")
        sim.add_probe((.009,) * 3, "ez")
        return sim

    def kept(steps):
        def trace(sigma):
            return scene(sigma).forward(n_steps=steps, checkpoint=False, skip_preflight=True,
                                        subpixel_smoothing="full_tensor").time_series
        _, pullback = jax.vjp(trace, jnp.float32(.05))
        return sum(leaf.size for leaf in jax.tree_util.tree_leaves(pullback))

    cells = 13 ** 3
    assert kept(16) - kept(8) <= 8 * 6.1 * cells
