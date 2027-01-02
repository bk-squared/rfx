"""Memory a gradient in lumped R, L and C keeps beyond the run's own record, against JAX's compiled programs."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx import Box, DebyePole
from rfx.api import Simulation

LOADS = {"series R+L": ("series", dict(R=50.0, L=2e-9), False),
         "lone L": ("parallel", dict(L=2e-9), False),
         "series R+C": ("series", dict(R=1e-3, C=1e-12), False),
         "lone C": ("parallel", dict(C=1e-12), True),
         "lone R": ("series", dict(R=50.0), True)}


GRADED = .0015 * np.array([1.] * 7 + [1.1, .9] + [1.] * 7)


def _sim(topology="series", values=None, **mesh):
    sim = Simulation(freq_max=7.5e9, domain=(.024,) * 3, dx=.0015, boundary="cpml", cpml_layers=4, **mesh)
    sim.add_source((.006, .012, .012), "ez", amplitude_kind="current")
    sim.add_probe((.018, .012, .012), "ez")
    if values:
        sim.add_lumped_rlc((.012, .012, .012), "ez", topology=topology, **values)
    return sim


def _compiled_bytes(sim, values, n_steps, transform, loads=1, **knobs):
    def objective(scale):
        traced = {name: value * scale for name, value in values.items()}
        result = sim.forward(n_steps=n_steps, skip_preflight=True,
                             rlc_values_override={i: traced for i in range(loads)}, **knobs)
        return jnp.sum(result.time_series ** 2)

    with jax.default_device(jax.devices("cpu")[0]):
        memory = jax.jit(transform(objective)).lower(jnp.float32(1.0)).compile().memory_analysis()
    return (memory.argument_size_in_bytes + memory.output_size_in_bytes
            + memory.temp_size_in_bytes - memory.alias_size_in_bytes)


@pytest.mark.parametrize("mesh", ["uniform", "graded"])
@pytest.mark.parametrize("load", LOADS)
def test_tape_of_a_load_gradient(load, mesh):
    topology, values, whole_fields = LOADS[load]
    sim = _sim(topology, values, **(dict(dz_profile=GRADED) if mesh == "graded" else {}))
    estimate = sim.estimate_ad_memory(400, checkpoint=False, design="loads")
    gradient, run = [(_compiled_bytes(sim, values, 800, transform, checkpoint=False)
                      - _compiled_bytes(sim, values, 400, transform, checkpoint=False)) / 400
                     for transform in (jax.value_and_grad, lambda objective: objective)]
    compiled = gradient - run
    if whole_fields:
        assert .999 <= estimate.tape_step_bytes / compiled <= 1.6
        assert estimate.tape_step_bytes == pytest.approx(estimate.carry_bytes / 3, rel=1e-3)
    else:
        assert compiled < .01 * estimate.carry_bytes
        assert compiled <= estimate.tape_step_bytes < .01 * estimate.carry_bytes


def test_tape_of_three_loads_beside_a_pole():
    sim = _sim()
    sim.add_material("debye", eps_r=3., debye_poles=[DebyePole(delta_eps=1., tau=1e-11)])
    sim.add(Box((.009,) * 3, (.015,) * 3), material="debye")
    for i, component in enumerate(("ez", "ex", "ey")):
        sim.add_lumped_rlc((.012 - .003 * i, .012, .012), component, topology="parallel", R=50.)
    estimate = sim.estimate_ad_memory(400, checkpoint=False, design="loads")
    sizes = [_compiled_bytes(sim, dict(R=50.), n, transform, loads=3, checkpoint=False)
             for transform in (jax.value_and_grad, lambda objective: objective) for n in (400, 800)]
    compiled = (sizes[1] - sizes[0] - sizes[3] + sizes[2]) / 400
    assert compiled == pytest.approx(estimate.carry_bytes, rel=1e-3)
    assert estimate.tape_step_bytes == pytest.approx(compiled, rel=1e-3)


@pytest.mark.parametrize("mesh", [{}, dict(dz_profile=GRADED)], ids=["uniform", "graded"])
def test_plan_for_loads_needs_no_checkpointing_where_the_material_plan_does(mesh):
    sim = _sim(*LOADS["series R+L"][:2], **mesh)
    budget = 4 * sim.estimate_ad_memory(4000, checkpoint=False, design="loads").ad_full_gb
    loads = sim.plan_ad_memory(4000, budget, design="loads")
    assert loads.full_ad_fits and loads.checkpoint is False
    material = sim.plan_ad_memory(4000, budget)
    assert not material.full_ad_fits
    assert "design='loads'" in material.recommendation


def test_loads_plan_refuses_what_it_cannot_count():
    with pytest.raises(ValueError, match="at least one add_lumped_rlc"):
        _sim().estimate_ad_memory(4, design="loads")
    with pytest.raises(ValueError, match="takes no design_box"):
        _sim(*LOADS["lone L"][:2]).estimate_ad_memory(4, design="loads", design_box=((.009,) * 3, (.015,) * 3))
    with pytest.raises(NotImplementedError, match="design='loads' requires one device"):
        _sim(*LOADS["lone L"][:2], dz_profile=GRADED).estimate_ad_memory(4, design="loads", distributed=True)
