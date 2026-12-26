"""``"upml"`` is another name for ``"cpml"`` wherever a boundary is declared."""

import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import rfx
from rfx import Box, DebyePole, GaussianPulse, Grid, Simulation
from rfx.boundaries.spec import Boundary, BoundarySpec
from rfx.core.yee import init_materials
from rfx.errors import RfxRefusal

DECLARATIONS = {
    "scalar": lambda name: name,
    "spec": BoundarySpec.uniform,
    "one_face": lambda name: BoundarySpec(x="cpml", y="periodic", z=Boundary("pec", name, hi_thickness=3)),
    "mapping": lambda name: {"x": name, "y": "cpml", "z": {"lo": name, "hi": "pmc"}},
    "from_dict": lambda name: BoundarySpec.from_dict({"x": name, "y": "pec", "z": name}),
}


def _scene(boundary, *, eps_r=4.0, source="field", **options):
    material = {key: options.pop(key) for key in ("debye_poles", "chi3") if key in options}
    sim = Simulation(freq_max=12e9, domain=(0.012, 0.010, 0.008), dx=1e-3, cpml_layers=4,
                     boundary=boundary, **options)
    sim.add_material("glass", eps_r=eps_r, sigma=0.05, **material)
    if source == "plane_wave":
        sim.add(Box((0.005, 0.004, 0.003), (0.007, 0.006, 0.005)), material="glass")
        sim.add_tfsf_source(f0=8e9, bandwidth=0.5, margin=2, closed_box=True)
    else:
        sim.add(Box((0.006, 0, 0), (0.012, 0.010, 0.008)), material="glass")
        sim.add_source((0.003, 0.005, 0.004), "ez", waveform=GaussianPulse(f0=8e9), amplitude_kind=source)
    for x in (0.0, 0.006, 0.012):
        sim.add_probe((x, 0.005, 0.004), "ez")
    return sim


def _same_bits(first, second):
    first, second = jax.tree.leaves(first), jax.tree.leaves(second)
    assert len(first) == len(second) > 0
    for a, b in zip(first, second):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
    assert max(float(np.max(np.abs(np.asarray(leaf)))) for leaf in first) > 0


@pytest.mark.parametrize("form", DECLARATIONS)
def test_every_declaration_gives_the_cpml(form):
    first, second = (_scene(DECLARATIONS[form](name)) for name in ("upml", "cpml"))
    assert first._boundary == "cpml"
    assert first._boundary_spec == second._boundary_spec
    assert "upml" not in str(first._boundary_spec.to_dict())
    assert first.boundary_model() == second.boundary_model()


@pytest.mark.parametrize("entry", ["run", "forward"])
@pytest.mark.parametrize("form", ["scalar", "one_face"])
def test_fields_are_those_of_the_cpml(entry, form):
    first, second = (getattr(_scene(DECLARATIONS[form](name)), entry)(n_steps=60, skip_preflight=True)
                     for name in ("upml", "cpml"))
    _same_bits(first.time_series, second.time_series)
    if entry == "run":
        _same_bits(first.state, second.state)


@pytest.mark.parametrize("entry", ["run", "forward"])
@pytest.mark.parametrize("options", [
    dict(dz_profile=np.array([1.0, 1.1, 1.1, 1.0, 0.9, 0.9, 1.0, 1.0]) * 1e-3),
    dict(debye_poles=[DebyePole(delta_eps=1.0, tau=1e-11)]),
    dict(chi3=1e-3),
    dict(cpml_kappa_max=3.0),
    dict(source="plane_wave"),
], ids=["graded_mesh", "debye", "kerr_in_the_absorber", "kappa", "plane_wave"])
def test_what_the_cpml_carries_the_name_carries(entry, options):
    first, second = (getattr(_scene(name, **options), entry)(n_steps=20, skip_preflight=True).time_series
                     for name in ("upml", "cpml"))
    _same_bits(first, second)


def test_two_devices_carry_the_name(two_devices):
    first, second = (_scene(name, source="current").run(
        n_steps=20, skip_preflight=True, devices=two_devices).time_series for name in ("upml", "cpml"))
    _same_bits(first, second)


def test_the_batched_sweep_takes_the_name():
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*fall.*back.*")
        first, second = (rfx.vmap_material_sweep(_scene(name), "glass.eps_r", np.array([2.0, 6.0]), n_steps=20)
                         for name in ("upml", "cpml"))
    _same_bits(first.time_series, second.time_series)


@pytest.fixture(scope="module")
def grid():
    return Grid(freq_max=12e9, domain=(0.012, 0.010, 0.008), dx=1e-3, cpml_layers=4)


@pytest.mark.parametrize("stop", ["steps", "decay"])
def test_the_uniform_loop_takes_the_name(grid, stop):
    def solve(name):
        point = (0.003, 0.005, 0.004)
        options = dict(boundary=name, sources=[rfx.make_source(grid, point, "ez", GaussianPulse(f0=8e9), 60)],
                       probes=[rfx.make_probe(grid, point, "ez")])
        if stop == "steps":
            return rfx.run(grid, init_materials(grid.shape), 60, **options)
        return rfx.run_until_decay(grid, init_materials(grid.shape), decay_by=1e-3, monitor_position=point,
                                   min_steps=40, max_steps=60, check_interval=20, **options)
    first, second = solve("upml"), solve("cpml")
    _same_bits((first.time_series, first.state), (second.time_series, second.state))


def test_the_port_extractors_take_the_name(grid):
    from rfx.probes.probes import extract_s_matrix
    from rfx.sources.sources import LumpedPort, WirePort

    lumped = LumpedPort(position=(0.001, 0.005, 0.004), component="ez", impedance=50.0,
                        excitation=GaussianPulse(f0=8e9))
    wire = WirePort((0.001, 0.005, 0.003), (0.001, 0.005, 0.005), "ez", impedance=50.0,
                    excitation=GaussianPulse(f0=8e9))
    for extract, port in ((extract_s_matrix, lumped), (rfx.extract_s_matrix_wire, wire)):
        found = {name: np.asarray(extract(grid, init_materials(grid.shape), [port], jnp.array([8e9]), 12, boundary=name))
                 for name in ("upml", "cpml", "pec")}
        np.testing.assert_array_equal(found["upml"], found["cpml"])
        assert np.max(np.abs(found["upml"] - found["pec"])) > 0


def test_the_radar_cross_section_takes_the_name():
    grid = Grid(freq_max=12e9, domain=(0.016,) * 3, dx=1e-3, cpml_layers=4)
    materials = init_materials(grid.shape)
    centre = tuple(n // 2 for n in grid.shape)
    materials = materials._replace(eps_r=materials.eps_r.at[centre].set(4.0))
    first, second = (rfx.compute_rcs(grid, materials, 60, f0=8e9, boundary=name, cpml_layers=4,
                                     theta_obs=np.array([np.pi / 2]), phi_obs=np.array([0.0, np.pi]))
                     for name in ("upml", "cpml"))
    _same_bits(first.rcs_linear, second.rcs_linear)


def test_the_automatic_mesh_and_the_configuration_file_take_the_name():
    from rfx.config.loader import simulation_from_dict

    geometry = [(Box((0, 0, 0), (0.02, 0.02, 0.0016)), "fr4")]
    chosen = [rfx.auto_configure(geometry, freq_range=(1e9, 5e9), materials={"fr4": {"eps_r": 4.4}}, boundary=name)
              for name in ("upml", "cpml")]
    assert chosen[0].boundary == "cpml"
    np.testing.assert_equal(chosen[0].to_sim_kwargs(), chosen[1].to_sim_kwargs())
    built = [simulation_from_dict({"frequency": {"freq_max": 10e9}, "domain": [0.01, 0.01, 0.01], "dx": 1e-3,
                                   "boundary": name}) for name in ("upml", "cpml")]
    assert built[0]._boundary_spec == built[1]._boundary_spec and built[0]._boundary == "cpml"


def test_a_stored_design_and_its_exports_take_the_name():
    from rfx.interop import design_to_dict, simulation_from_design
    from rfx.interop.emitters._commercial_plan import plan_document
    from rfx.interop.emitters.meep import plan_meep_projection
    from rfx.interop.emitters.openems import plan_openems_projection

    sim = Simulation(freq_max=10e9, domain=(0.010, 0.010, 0.010), dx=1e-3, boundary="cpml", cpml_layers=8)
    sim.add_port((0.005, 0.005, 0.005), "ez", impedance=50.0, waveform=GaussianPulse(f0=5e9))
    document = design_to_dict(sim)

    def renamed(value):
        if isinstance(value, dict):
            return {key: renamed(item) for key, item in value.items()}
        return "upml" if value == "cpml" else value

    stored = {**document, "boundary": renamed(document["boundary"])}
    assert stored != document
    assert design_to_dict(simulation_from_design(stored)) == document
    assert plan_openems_projection(stored) == plan_openems_projection(document)
    for tool in ("CST", "HFSS"):
        assert plan_document(stored, tool).faces == plan_document(document, tool).faces

    sim = Simulation(freq_max=10e9, domain=(0.010, 0.010, 0.010), dx=1e-3, boundary="cpml", cpml_layers=8)
    sim.add_source((0.005, 0.005, 0.005), "ez", waveform=GaussianPulse(f0=5e9))
    sim.add_probe((0.006, 0.005, 0.005), "ez")
    document = design_to_dict(sim)
    stored = {**document, "boundary": renamed(document["boundary"])}
    assert plan_meep_projection(stored) == plan_meep_projection(document)


def test_a_step_that_receives_the_unread_name_refuses(grid, monkeypatch):
    from rfx.stepping import uniform_loop

    monkeypatch.setattr(uniform_loop, "declared_name", lambda name: name)
    with pytest.raises(RfxRefusal, match="'upml' is only a declared one"):
        rfx.run(grid, init_materials(grid.shape), 1, boundary="upml")
