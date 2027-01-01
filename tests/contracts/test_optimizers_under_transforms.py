"""An optimizer or a sweep notes the way out where its loop needs a traced value as a plain number."""

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import rfx
from rfx import Box, GaussianPulse, ProgressiveStage, Simulation
from rfx._traced_inputs import HIDDEN_NUMBER
from rfx.optimize import DesignRegion
from rfx.topology import TopologyDesignRegion

LO, HI = (.004, .003, .003), (.005, .004, .004)
ONE, ZERO = jnp.ones(1), jnp.zeros(1)
QUIET = dict(verbose=False, skip_preflight=True)


def scene(dx=1e-3, *, eps=2.2, block=False):
    sim = Simulation(domain=(.009, .007, .007), dx=dx, freq_max=15e9, boundary="pec")
    sim.add_source((.002, .003, .003), "ez", waveform=GaussianPulse(f0=8e9, bandwidth=1.), amplitude_kind="field")
    sim.add_probe((.007, .003, .003), "ez")
    sim.add_material("block", eps_r=eps)
    if block:
        sim.add(Box(LO, HI), material="block")
    return sim


def scaled(value):
    return lambda result: value * jnp.sum(result.time_series ** 2)


CALLS = {
    "optimize": lambda v: rfx.optimize(scene(), DesignRegion(LO, HI), scaled(v), n_iters=1, n_steps=20, **QUIET),
    "progressive_optimize": lambda v: rfx.progressive_optimize(
        scene, DesignRegion(LO, HI), scaled(v), [ProgressiveStage(dx=1e-3, n_iters=1, n_steps=20)], **QUIET),
    "topology_optimize": lambda v: rfx.topology_optimize(
        scene(), TopologyDesignRegion(LO, HI, material_fg="block"), scaled(v), n_iterations=1, **QUIET),
    "gradient_check": lambda v: rfx.gradient_check(scene(), ZERO, scaled(v), n_steps=20),
    "minimize": lambda v: rfx.minimize(lambda x: v * jnp.sum(x ** 2), ONE, n_iters=1),
    "quick_convergence": lambda v: rfx.quick_convergence(scene(), metric=scaled(v), dx_factors=[1., .5], n_steps=20),
    "vmap_material_sweep": lambda v: rfx.vmap_material_sweep(scene(eps=v, block=True), "block.sigma", [.01, .02], n_steps=20),
}
CALLS["minimize, worst case"] = lambda v: rfx.minimize(
    lambda x: v * x ** 2, ONE, bounds=[(.5, 2.)], method="mma", worst_case=True, n_iters=1)
CALLS["gradient_check, added"] = lambda v: rfx.gradient_check(
    scene(), ZERO, lambda result: scaled(1e9)(result) + v, n_steps=20)
CALLS["vmap_material_sweep, all"] = lambda v: rfx.vmap_material_sweep(
    scene(eps=v, block=True), "sigma", [.01, .02], n_steps=20)
NAMED = {"gradient_check, added": "gradient_check", "vmap_material_sweep, all": "vmap_material_sweep",
         "minimize, worst case": "minimize", "progressive_optimize": "optimize", "quick_convergence": "convergence_study"}
REGION = DesignRegion(LO, HI)


def _noted(error, owner):
    """The error of JAX, with one note of the function whose loop met the value."""
    notes = [note for note in error.__notes__ if "runs a loop on the host" in note]
    assert len(notes) == 1 and notes[0].startswith(f"{owner}() runs") and notes[0].endswith("transform forward().")


@pytest.mark.parametrize("entry", CALLS)
@pytest.mark.parametrize("transform", ["jvp", "jit"])
def test_a_number_that_the_loop_needs_is_named(entry, transform):
    def call(value):
        CALLS[entry](value)
        return value

    with pytest.raises(HIDDEN_NUMBER) as caught:
        if transform == "jvp":
            jax.jvp(call, (1.5,), (1.,))
        else:
            jax.jit(call)(1.5)
    _noted(caught.value, NAMED.get(entry, entry))


def _convergence(**given):
    return rfx.convergence_study(scene, [1e-3, .5e-3], lambda result: 1., run_kwargs=dict(n_steps=5), **given)


SETTINGS = {
    "start": ("minimize", lambda v: rfx.minimize(lambda x: jnp.sum(x ** 2), v * ONE, n_iters=2)),
    "bounds": ("minimize", lambda v: rfx.minimize(lambda x: jnp.sum(x ** 2), ONE, bounds=[(0., v)], n_iters=2)),
    "bounds object": ("minimize", lambda v: rfx.minimize(lambda x: jnp.sum(x ** 2), ONE, n_iters=2,
                                                         bounds=SimpleNamespace(lb=0., ub=v))),
    "corner": ("optimize", lambda v: rfx.optimize(scene(), DesignRegion(LO, (v * HI[0] / 1.5, *HI[1:])), scaled(1.),
                                                  n_iters=0, n_steps=5, **QUIET)),
    "number of steps": ("optimize", lambda v: rfx.optimize(scene(), REGION, scaled(1.), n_iters=v, n_steps=5, **QUIET)),
    "breakpoint": ("topology_optimize", lambda v: rfx.topology_optimize(
        scene(), TopologyDesignRegion(LO, HI, material_fg="block"), scaled(1.), n_iterations=0,
        beta_schedule=[(v, 1.)], **QUIET)),
    "order": ("convergence_study", lambda v: _convergence(expected_order=v)),
}


@pytest.mark.parametrize("setting", SETTINGS)
def test_a_setting_that_the_loop_needs_is_named(setting):
    owner, run = SETTINGS[setting]

    def call(value):
        run(value)
        return value

    value = 1 if setting == "number of steps" else 1.5
    if owner == "minimize":
        with pytest.raises(rfx.RfxRefusal, match="must hold plain numbers.*call minimize.. outside jax.jit"):
            jax.jit(call)(value)
        return
    with pytest.raises(HIDDEN_NUMBER) as caught:
        jax.jit(call)(value)
    _noted(caught.value, owner)


def _wrong_type(message):
    def objective(x):
        raise TypeError(message)
    return objective


@pytest.mark.parametrize("transform", ["none", "grad", "vmap"])
@pytest.mark.parametrize("objective,error,text", [
    (lambda x: float(x[0]) * x[0], jax.errors.ConcretizationTypeError, "Abstract tracer"),
    (lambda x: x[0] + "bad", TypeError, "unsupported operand"),
    (_wrong_type("Tracer file is missing"), TypeError, "Tracer file"),
    (lambda x: [x], rfx.RfxRefusal, "or a scalar otherwise"),
    (np.linalg.norm, jax.errors.TracerArrayConversionError, "__array__"),
], ids=["reads a number", "adds a text", "own error", "returns a list", "numpy function"])
def test_an_error_of_the_objective_keeps_its_type(objective, error, text, transform):
    """A transform around the call has no part in it: a caller that skips refused models must still see it."""
    def run(value):
        return value * rfx.minimize(objective, ONE, n_iters=1, jit=False).fun

    with pytest.raises(error, match=text) as caught:
        {"none": run, "grad": jax.grad(run), "vmap": lambda v: jax.vmap(run)(jnp.array([v]))}[transform](1.)
    assert type(caught.value) is error


@pytest.mark.parametrize("base", [TypeError, jax.errors.ConcretizationTypeError])
def test_an_error_that_takes_no_note_stays_the_error(base):
    class Unsupported(base):
        def __init__(self):
            Exception.__init__(self, "Tracer input unsupported")

        def add_note(self, note):
            raise AttributeError(note)

    def objective(x):
        raise Unsupported

    def run(value):
        try:
            return value * rfx.minimize(objective, ONE, n_iters=1, jit=False).fun
        except Unsupported:
            return 3. * value

    assert jax.value_and_grad(run)(1.) == (3., 3.)


def test_optimize_follows_the_rate_and_clamp_of_one_step():
    """One step from one start ends the loop, so nothing reads the design; a second step reads a traced loss."""
    def design(rate, clamp=None, n_iters=1):
        return jnp.sum(rfx.optimize(scene(), REGION, scaled(1e9), n_iters=n_iters, n_steps=30, lr=rate,
                                    step_clamp=clamp, **QUIET).eps_design)

    for run, value in ((design, .03), (lambda clamp: design(.2, clamp), .03)):
        slope = jax.grad(run)(value)
        assert slope > 1.
        assert slope == pytest.approx((run(1.1 * value) - run(.9 * value)) / (.2 * value), rel=.01)
    assert jax.vmap(design)(jnp.array([.03]))[0] == pytest.approx(design(.03), rel=1e-6)
    with pytest.raises(HIDDEN_NUMBER) as caught:
        jax.grad(lambda rate: design(rate, n_iters=2))(.03)
    _noted(caught.value, "optimize")


def _topology(steps, region=None, **options):
    region = TopologyDesignRegion(LO, HI, material_fg="block") if region is None else region
    return rfx.topology_optimize(scene(), region, scaled(1e9), n_iterations=steps, **options, **QUIET).eps_design


def _stage_rate(rate):
    stages = [ProgressiveStage(dx=1e-3, n_iters=2, n_steps=30), ProgressiveStage(dx=1e-3, n_iters=1, n_steps=30, lr=rate)]
    return rfx.progressive_optimize(scene, REGION, scaled(1e9), stages, **QUIET).final_eps_design


FOLLOWED = {
    "the bound of a design without a step": (lambda v: rfx.optimize(
        scene(), DesignRegion(LO, HI, eps_range=(1., v)), scaled(1e9), n_iters=0, n_steps=30, **QUIET).eps_design, 12.),
    "the rate of the last stage": (_stage_rate, .03),
    "the rate of one topology step": (lambda v: _topology(1, learning_rate=v), .03),
    "the start of a topology without a step": (
        lambda v: _topology(0, init_density=v * jnp.linspace(.4, 1.2, 8).reshape(2, 2, 2)), .5),
    "a filter radius that another setting replaces": (lambda v: _topology(
        0, TopologyDesignRegion(LO, HI, material_fg="block", filter_radius=v * 1e-3, min_feature_size=2e-3),
        init_density=v * jnp.linspace(.4, 1.2, 8).reshape(2, 2, 2)), .5),
    "a sharpness that the schedule replaces": (lambda v: _topology(
        1, TopologyDesignRegion(LO, HI, material_fg="block", beta_projection=v), beta_schedule=[(0, 1.)],
        learning_rate=.02 * v), 1.5),
}


@pytest.mark.parametrize("case", FOLLOWED)
def test_an_input_that_the_loop_never_reads_is_followed(case):
    run, value = FOLLOWED[case]

    def design(given):
        return jnp.vdot(run(given), jnp.arange(1., 9.).reshape(2, 2, 2))

    slope = jax.grad(design)(value)
    assert abs(slope) > .01
    assert slope == pytest.approx((design(1.05 * value) - design(.95 * value)) / (.1 * value), rel=.02)
    assert jax.vmap(design)(jnp.array([value]))[0] == pytest.approx(design(value), rel=1e-6)
