"""The estimate for a Kerr gradient against the program JAX compiles for it."""
import jax
import jax.numpy as jnp
import pytest

from rfx import Box, GaussianPulse, Simulation

STEPS = 240


def _scene(chi3, boundary):
    absorber = {"cpml_layers": 4} if boundary == "cpml" else {}
    sim = Simulation(freq_max=10e9, domain=(.016,) * 3, dx=.001, boundary=boundary, **absorber)
    sim.add_material("k", eps_r=2.0, chi3=chi3)
    sim.add(Box((.006,) * 3, (.010,) * 3), material="k")
    sim.add_source((.003,) * 3, "ez", waveform=GaussianPulse(f0=5e9, bandwidth=.7), amplitude_kind="current")
    sim.add_probe((.013,) * 3, "ez")
    return sim


def _compiled_bytes(sim, **request):
    eps = jnp.full(sim.freeze_mesh().shape, 2.0, jnp.float32)

    def loss(value):
        result = sim.forward(eps_override=value, n_steps=STEPS, skip_preflight=True, **request)
        return jnp.sum(result.time_series ** 2)

    memory = jax.jit(jax.grad(loss)).lower(eps).compile().memory_analysis()
    return (memory.argument_size_in_bytes + memory.output_size_in_bytes
            + memory.temp_size_in_bytes - memory.alias_size_in_bytes)


@pytest.mark.parametrize("chi3", (1e-10, -1e-10))
@pytest.mark.parametrize("boundary", ("pec", "cpml"))
@pytest.mark.parametrize("request_", (dict(checkpoint=False), dict(checkpoint_segments=8), {}),
                         ids=("full", "segments", "default"))
def test_kerr_estimate_covers_the_compiled_gradient(boundary, request_, chi3):
    sim = _scene(chi3, boundary)
    estimate = sim.estimate_ad_memory(STEPS, **request_)
    planned = estimate.ad_segmented_gb if "checkpoint_segments" in request_ else estimate.ad_full_gb
    needed = _compiled_bytes(sim, **request_) / 1e9
    assert needed <= planned <= 1.6 * needed
    jax.clear_caches()


def test_a_plan_for_a_kerr_model_fits_its_budget_when_compiled():
    sim = _scene(1e-10, "pec")
    linear = _scene(0.0, "pec").estimate_ad_memory(STEPS, checkpoint=False).ad_full_gb
    budget = 1.2 * linear
    plan = sim.plan_ad_memory(STEPS, budget, checkpoint=False)
    assert plan.segmented_fits and not plan.full_ad_fits
    assert _compiled_bytes(sim, checkpoint_segments=plan.checkpoint_segments) <= budget * 1e9
    jax.clear_caches()


@pytest.mark.parametrize("chi3", (1e-10, -1e-10))
def test_a_stored_kerr_step_keeps_its_inputs_and_not_its_passes(chi3):
    linear = _compiled_bytes(_scene(0.0, "pec"), checkpoint=False)
    assert _compiled_bytes(_scene(chi3, "pec"), checkpoint=False) < 4 * linear
    jax.clear_caches()


@pytest.mark.parametrize("active", [0., 1e-10])
@pytest.mark.parametrize("options", [{}, dict(checkpoint=False), dict(checkpoint_segments=4)])
def test_unused_kerr_declaration_does_not_change_the_memory_plan(active, options):
    sim = _scene(active, "pec")
    before = sim.estimate_ad_memory(160, **options)
    sim.add_material("unused", eps_r=2., chi3=-.02)
    after = sim.estimate_ad_memory(160, **options)
    assert (after.ad_full_gb, after.ad_segmented_gb, after.tape_step_bytes) == (
        before.ad_full_gb, before.ad_segmented_gb, before.tape_step_bytes)
