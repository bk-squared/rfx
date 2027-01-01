"""``design_method="auto"``: the same gradient as the whole grid, or the whole grid itself with a reason."""
import importlib
import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx import Box, DesignRegion, Simulation, TopologyDesignRegion, optimize, topology_optimize
from rfx._design_route import DesignRoute
from rfx.materials.debye import DebyePole

optimize_module, topology_module = (importlib.import_module(f"rfx.{name}") for name in ("optimize", "topology"))
DX = 1e-3
REGION = (.008, .008, .008), (.011, .011, .010)
OFF_CENTRE = {"corner_lo": REGION[0], "corner_hi": REGION[1]}


def scene(boundary="cpml", port="lumped", **options):
    sim = Simulation(freq_max=options.pop("freq_max", 15e9), domain=(.018,) * 3, dx=DX, boundary=boundary,
                     cpml_layers=6 if boundary == "cpml" else 0, **options)
    sim.add_material("block", eps_r=2.5, sigma=.02)
    sim.add_material("fill", eps_r=6., sigma=.1)
    sim.add(Box((.004, .006, .006), (.013, .013, .013)), material="block")
    if port == "lumped":
        sim.add_port((.005, .009, .009), "ez", impedance=50.)
    elif port == "wire":
        sim.add_port((.005, .009, .008), "ez", impedance=50., extent=.003)
    else:
        sim.add_source((.005, .009, .009), "ez")
    sim.add_probe((.014, .009, .009), "ez")
    return sim


def energy(result):
    return jnp.sum(result.time_series ** 2) * 1e6


def first_step(monkeypatch, run, module, wrapper):
    """The loss and gradient at the first design, and the result."""
    seen, original = [], getattr(module, wrapper)

    def recording(*args, **options):
        evaluate = original(*args, **options)

        def call(*values):
            out = evaluate(*values)
            seen.append(jax.tree.map(np.asarray, out))
            return out
        return call
    monkeypatch.setattr(module, wrapper, recording)
    result = run()
    monkeypatch.undo()
    return seen[0], result


def of_optimize(monkeypatch, sim, method, region=OFF_CENTRE, **options):
    latent = options.pop("latent", None)
    return first_step(monkeypatch, lambda: optimize(
        sim, DesignRegion(eps_range=(1., 6.), **region), options.pop("objective", energy), n_iters=2, n_steps=90, lr=.1,
        init_latent=latent, verbose=False, skip_preflight=True, design_method=method, **options),
        optimize_module, "_jit_with_fallback")


def of_topology(monkeypatch, sim, method, region=OFF_CENTRE, *, foreground="fill", density=None, **options):
    return first_step(monkeypatch, lambda: topology_optimize(
        sim, TopologyDesignRegion(material_bg="block", material_fg=foreground, **region, **options), energy,
        n_iterations=2, learning_rate=.1, init_density=density, verbose=False, skip_preflight=True, design_method=method),
        topology_module, "_value_and_grad_with_fallback")


def agree(one, other):
    (loss, slope), (expected, reference) = one, other
    assert np.abs(reference).max() > 0
    assert loss == pytest.approx(expected, rel=1e-5)
    assert np.abs(slope - reference).max() <= 1e-4 * np.abs(reference).max()


@pytest.mark.parametrize("boundary, port", (("cpml", "lumped"), ("cpml", "wire"), ("cpml", "source"), ("pec", "wire")))
def test_the_box_gives_the_permittivity_gradient_of_the_whole_grid(monkeypatch, boundary, port):
    start = jnp.asarray(np.random.default_rng(1).normal(size=(4, 4, 3)), jnp.float32)
    options = {} if port == "source" else {"port_s11_freqs": np.array([5e9, 9e9])}
    full, box = (of_optimize(monkeypatch, scene(boundary, port), method, latent=start, **options)
                 for method in ("full", "auto"))
    assert (full[1].design_method, box[1].design_method) == ("full", "box")
    agree(box[0], full[0])
    np.testing.assert_allclose(box[1].eps_design, full[1].eps_design, rtol=1e-4)


@pytest.mark.parametrize("foreground", ("fill", "pec"))
def test_the_box_gives_the_density_gradient_of_the_whole_grid(monkeypatch, foreground):
    start = jnp.asarray(np.random.default_rng(2).uniform(.2, .8, (4, 4, 3)), jnp.float32)
    full, box = (of_topology(monkeypatch, scene(freq_max=60e9), method, foreground=foreground, density=start)
                 for method in ("full", "auto"))
    assert (full[1].design_method, box[1].design_method) == ("full", "box")
    agree(box[0], full[0])


def with_pole(sim):
    sim.add_material("water", eps_r=3., debye_poles=[DebyePole(delta_eps=2., tau=8e-12)])
    sim.add(Box((.004, .004, .004), (.006, .006, .006)), material="water")
    return sim


def on_the_port():
    return {"corner_lo": (.004, .008, .008), "corner_hi": (.007, .011, .010)}


@pytest.mark.parametrize("build, options, words", (
    (scene, {"region": on_the_port()}, "port"),
    (lambda: scene(port="source"), {"region": on_the_port()}, "source"),
    (lambda: scene(dz_profile=np.full(18, DX)), {}, "graded mesh"),
    (lambda: with_pole(scene()), {}, "poles"),
    (scene, {"checkpoint_segments": 9}, "checkpoint_segments"),
))
def test_the_whole_grid_runs_where_the_box_does_not_carry_the_model(monkeypatch, build, options, words):
    full, auto = (of_optimize(monkeypatch, build(), method, **options) for method in ("full", "auto"))
    assert auto[1].design_method == "full" and words in auto[1].design_reason
    np.testing.assert_array_equal(auto[0][1], full[0][1])


def test_the_whole_grid_runs_where_a_metal_design_covers_a_port(monkeypatch):
    _, auto = of_topology(monkeypatch, scene(freq_max=60e9), "auto", on_the_port(), foreground="pec")
    assert auto.design_method == "full" and "port" in auto.design_reason


@pytest.mark.parametrize("region, released", ((OFF_CENTRE, 0), (on_the_port(), 1)))
def test_the_choice_adds_no_warning_about_a_run_that_did_not_happen(monkeypatch, region, released):
    said = []
    for method in ("full", "auto"):
        with warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter("always")
            of_topology(monkeypatch, scene(freq_max=60e9), method, region, foreground="pec")
        said.append([str(w.message) for w in seen if "Port occupancy release" in str(w.message)])
    assert len(said[1]) == released
    if released:
        assert said[1] == said[0]


def test_a_box_that_ran_gives_its_warnings_on():
    def box():
        warnings.warn("from the box", UserWarning)
        return 1
    with pytest.warns(UserWarning, match="from the box"):
        assert DesignRoute("box").solve(None, box) == 1


def test_equal_warnings_of_one_box_run_are_shown_once():
    def box():
        for _ in range(4):
            warnings.warn("the same advice")
        return 1

    with warnings.catch_warnings(record=True) as shown:
        warnings.simplefilter("default")
        assert DesignRoute("box").solve(None, box) == 1
    assert [str(w.message) for w in shown] == ["the same advice"]


def test_a_box_estimated_to_need_more_is_not_used(monkeypatch):
    region = {"corner_lo": (.0, .0, .0), "corner_hi": (.018,) * 3}
    sim = scene("pec", "source")
    _, auto = of_optimize(monkeypatch, sim, "auto", region)
    assert auto.design_method == "full" and auto.design_reason


def test_a_refusal_of_the_objective_is_raised_once(monkeypatch):
    calls = []

    def refuse(result):
        calls.append(1)
        raise NotImplementedError("mine")
    with pytest.raises(NotImplementedError, match="mine"):
        of_optimize(monkeypatch, scene(), "auto", objective=refuse)
    assert len(calls) == 1


def test_an_unknown_method_is_refused():
    with pytest.raises(ValueError, match="design_method"):
        optimize(scene(), DesignRegion(eps_range=(1., 6.), **OFF_CENTRE), energy, n_iters=1, n_steps=20,
                 verbose=False, skip_preflight=True, design_method="box")
