"""At density 0 or 1 a design region behaves as the declared material, or the pair of materials is refused."""
import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import rfx
from rfx import DebyePole
from rfx.errors import RfxRefusal

DX, F0 = 0.0015, 6e9
SIZE = (4 * DX, 3 * DX, 2 * DX)


def _model(fill=None):
    """A small PEC box, a port on one Ez edge, probes there and one cell further."""
    sim = rfx.Simulation(domain=SIZE, dx=DX, boundary="pec", freq_max=8e9)
    sim.add_material("ceramic", eps_r=9.0, sigma=0.01)
    sim.add_material("magnetic", eps_r=2.0, mu_r=4.0)
    sim.add_material("magnetic_ceramic", eps_r=9.0, mu_r=4.0)
    sim.add_material("kerr", eps_r=2.0, chi3=1e-12)
    sim.add_material("metal_like", eps_r=2.0, lorentz_poles=[rfx.drude_pole(2e10, 1e9)])
    sim.add_material("wet", eps_r=5.0, debye_poles=[DebyePole(delta_eps=70.0, tau=8.3e-12)])
    if fill:
        sim.add(rfx.Box((0.0,) * 3, SIZE), material=fill)
    sim.add_port((DX, DX, 0.0), "ez", waveform=rfx.ModulatedGaussian(f0=F0, bandwidth=0.55, cutoff=5.0))
    for x in (DX, 2 * DX):
        sim.add_probe((x, DX, 0.0), "ez")
    return sim


def _transfer(result):
    near, far = jnp.exp(-2j * jnp.pi * F0 * result.dt * jnp.arange(len(result.time_series))) @ result.time_series
    return jnp.abs(far / near) ** 2


def _endpoint(sim, density, background, foreground):
    region = rfx.TopologyDesignRegion((0.0,) * 3, SIZE, material_bg=background, material_fg=foreground)
    out = rfx.topology_optimize(sim, region, _transfer, n_iterations=1, beta_schedule=[(0, 64.0)],
                                init_density=jnp.full((5, 4, 3), density), verbose=False, skip_preflight=True)
    return out.history[0]


def _direct(material):
    sim = _model(material)
    steps = sim._build_grid().num_timesteps(num_periods=20.0)
    return float(_transfer(sim.forward(n_steps=steps, skip_preflight=True)))


@pytest.mark.parametrize("already_there", [None, "wet", "magnetic", "metal_like"])
@pytest.mark.parametrize("pair", [("vacuum", "ceramic"), ("magnetic", "magnetic_ceramic")])
def test_a_pure_density_is_the_declared_material(pair, already_there):
    for density, material in zip((0.0, 1.0), pair):
        assert _endpoint(_model(already_there), density, *pair) == pytest.approx(_direct(material), rel=1e-5)


@pytest.mark.parametrize("pair, named", [
    (("alumina", "water_20c"), "water_20c.*Debye"), (("water_20c", "pec"), "water_20c.*Debye"),
    (("vacuum", "metal_like"), "metal_like.*Lorentz or Drude"), (("kerr", "vacuum"), "kerr.*chi3"),
    (("vacuum", "magnetic"), "mu_r.*vacuum.*magnetic")])
def test_a_material_that_the_density_cannot_carry_is_refused_before_any_solve(pair, named, monkeypatch):
    sim = _model()
    monkeypatch.setattr(sim, "_forward_from_materials", lambda *a, **k: pytest.fail("a solve started"))
    with pytest.raises(RfxRefusal, match=named):
        _endpoint(sim, 0.5, *pair)


@pytest.mark.parametrize("beta, named", [(2.0, True), (1e4, False)])
def test_a_design_that_is_partly_metal_is_named(beta, named):
    region = rfx.TopologyDesignRegion((0.0,) * 3, SIZE, material_bg="vacuum", material_fg="pec")
    density = np.zeros((5, 4, 3))
    density[3:] = 0.8
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        rfx.topology_optimize(_model(), region, lambda result: jnp.sum(result.time_series ** 2), n_iterations=1,
                              beta_schedule=[(0, beta)], init_density=jnp.asarray(density), verbose=False,
                              learning_rate=1e-6, skip_preflight=True)
    texts = [str(w.message) for w in seen if "design cells end partly metal" in str(w.message)]
    assert [text.split(" design cells")[0] for text in texts] == (["topology_optimize: 24 of 60"] if named else [])


def test_the_count_of_partly_metal_cells_leaves_a_traced_run_alone():
    """The learning rate is differentiated and batched through an optimization step whose design is partly metal."""
    region = rfx.TopologyDesignRegion((0.0,) * 3, SIZE, material_bg="vacuum", material_fg="pec")

    def occupied(rate):
        return rfx.topology_optimize(_model(), region, lambda result: jnp.sum(result.time_series ** 2), n_iterations=1,
                                     init_density=jnp.full((5, 4, 3), 0.3), verbose=False, learning_rate=rate,
                                     skip_preflight=True).pec_occupancy_design.sum()

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert np.isfinite(jax.grad(occupied)(0.01))
        rates = jnp.array([0.01, 0.1])
        np.testing.assert_allclose(jax.vmap(occupied)(rates), [occupied(rate) for rate in (0.01, 0.1)], rtol=1e-4)
