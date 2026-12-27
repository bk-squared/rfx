"""Label ownership includes incident cells on both sides of a material face."""
import jax
import numpy as np
import pytest

from rfx import Box, Simulation
from rfx.measurement.energy_windows import prepare, _add
from rfx.model.conductors import prepare_solve
from rfx.model.materials import with_components


@pytest.mark.parametrize("graded", [False, True])
def test_label_partition(graded):
    def model(labelled):
        options = {"dx_profile": .001 * np.array([1., 1., 1., 1., .9, 1.1, 1., 1., 1., 1.])} if graded else {}
        sim = Simulation(freq_max=10e9, domain=(.010, .008, .006), dx=.001, boundary="pec", precision="float64",
                         snap="declared", **options)
        sim.add_material("block", sigma=.75 if labelled else 0.)
        sim.add_material("other", sigma=.25)
        sim.add(Box((.002, .002, .001), (.006, .006, .005)), material="block")
        sim.add(Box((.002, .002, .001), (.004, .004, .003)), material="other")
        if labelled:
            sim.add_thin_conductor(Box((.006, .002, .001), (.006, .006, .005)), sigma_bulk=2.9e3)
            sim.add_energy_windows("parts", [(0, 1, None)], ("block", "thin_conductor[0]"))
        root = prepare_solve(sim).realized()
        components = with_components(root.materials, root.grid, periodic=root.periodic).components
        return sim, root, np.stack(components.sigma_update)

    with jax.enable_x64():
        sim, root, full = model(True)
        _, _, remainder = model(False)
        plan = prepare(sim, root)
        parts = {}
        for label, slices in plan.losses.items():
            parts[label] = np.zeros_like(full)
            for axis, box, sigma in slices:
                assert sigma.size < np.prod(root.grid.shape)
                parts[label][axis][box] = sigma
        block, film = parts["block"], parts["thin_conductor[0]"]
        assert np.all(block[1:, 6, 4, 3] > 0)
        assert np.all(film[1:, 6, 4, 3] > 0) and not film[0].any()
        assert not block[:, 3, 3, 2].any() and np.all(remainder[:, 3, 3, 2] > 0)
        np.testing.assert_allclose(block + film + remainder, full, rtol=1e-14, atol=0)


def test_two_films_that_share_a_cell_add_up_to_the_solved_film():
    sim = Simulation(freq_max=10e9, domain=(.012, .012, .008), dx=.001, boundary="pec", snap="declared")
    for first, last in ((.002, .0037), (.0037, .00395)):
        sim.add_thin_conductor(Box((first, .002, .004), (last, .010, .004)), sigma_bulk=4e4, thickness=1e-5)
    sim.add_energy_windows("parts", [(0, 1, None)], ("thin_conductor[0]", "thin_conductor[1]"))
    root = prepare_solve(sim).realized()
    solved, total = np.asarray(root.materials.sigma_film[0]), np.zeros(root.grid.shape)
    for slices in prepare(sim, root).losses.values():
        for axis, box, sigma in slices:
            if axis == 0:
                total[box] += np.asarray(sigma)
    np.testing.assert_allclose(solved[3, 6, 4], 400., rtol=1e-6)
    np.testing.assert_allclose(total, solved, rtol=1e-6)


@pytest.mark.parametrize("replacement", [.3, 4e-6, .750004])
def test_conductivity_replaced_by_another_value_is_refused(replacement):
    from dataclasses import replace
    from rfx.errors import RfxUnsupported
    sim = Simulation(freq_max=10e9, domain=(.010, .008, .006), dx=.001, boundary="pec")
    sim.add_material("block", sigma=.75)
    sim.add(Box((.002, .002, .001), (.006, .006, .005)), material="block")
    sim.add_energy_windows("parts", [(0, 1, None)], ("block",))
    root = prepare_solve(sim).realized()
    assert prepare(sim, root).losses["block"]
    stamped = replace(root, materials=root.materials._replace(sigma=root.materials.sigma.at[3, 3, 2].set(replacement)))
    with pytest.raises(RfxUnsupported, match="rewritten"):
        prepare(sim, stamped)


def test_float32_rounded_assembly_keeps_the_label():
    with jax.enable_x64():
        sim = Simulation(freq_max=10e9, domain=(.010, .008, .006), dx=.001, boundary="pec")
        sim.add_material("first", sigma=.1)
        sim.add_material("second", sigma=np.float64(.25))
        sim.add(Box((.002, .002, .001), (.004, .004, .003)), material="first")
        sim.add(Box((.006, .004, .003), (.008, .006, .005)), material="second")
        sim.add_energy_windows("parts", [(0, 1, None)], ("first", "second"))
        root = prepare_solve(sim).realized()
        plan = prepare(sim, root)
        assert plan.losses["first"] and plan.losses["second"]


@pytest.mark.parametrize("matched", [True, False])
def test_coaxial_ports_refuse_loss_labels(matched):
    from rfx.sources.coaxial_port import coaxial_tem_characteristic_impedance
    dx, a, b = .0005, .000635, .002055
    sim = Simulation(freq_max=10e9, domain=(.012, .012, .052), dx=dx,
                     boundary="cpml", cpml_layers=4, snap="declared")
    sim.add_coaxial_port((.006, .006, .002), face="top", pin_length=0)
    sigma = float(np.log(b / a)) / (np.pi * dx * coaxial_tem_characteristic_impedance(a, b)) if matched else 5e-5
    sim.add_material("block", sigma=sigma)
    sim.add(Box((.007, .006, .048), (.0075, .0065, .0485)), material="block")
    sim.add_energy_windows("m", [(0, 2, None)], loss=("block",))
    with pytest.raises(ValueError, match="energy_windows.*coaxial"):
        sim.run(n_steps=2, skip_preflight=True, compute_s_params=False)


def test_float32_neumaier_retains_small_terms():
    import jax.numpy as jnp
    values = jnp.asarray([1., 1.e8, -1.e8], jnp.float32)
    zero = jnp.zeros((), jnp.float32)
    (total, correction), _ = jax.lax.scan(lambda c, x: (_add(c, x), None), (zero, zero), values)
    assert total + correction == 1.
