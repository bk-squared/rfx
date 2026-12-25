"""Unsupported combinations must fail even when preflight is skipped."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx import Box, Simulation
from rfx.boundaries.spec import BoundarySpec
from rfx.materials.debye import DebyePole
from rfx.materials.lorentz import LorentzPole

WINDOW = [(0, 2, None)]
BLOCK = Box((.002, .002, .001), (.006, .006, .005))
FILM = Box((.006, .002, .001), (.006, .006, .005))
LABEL = "thin_conductor[0]"


def scene(boundary="pec", **options):
    return Simulation(freq_max=10e9, domain=(.010, .008, .006), dx=.001,
                      boundary=boundary, cpml_layers=4, **options)


@pytest.mark.parametrize("windows", [
    [], [(1, 1, None)], [(1, 0, None)], [(-1, 1, None)], [(0, 1.5, None)],
    [(False, 1, None)], [(0, True, None)], [(np.bool_(False), 1, None)],
    [(0, 2, [1])], [(0, 2, [[1, 2]])], [(0, 1, 1.)], [(0, 1, [np.inf])],
    [(0, 1, [np.nan])], [(0, 1, [1+0j])], [(0, 1)],
])
def test_bad_windows(windows):
    with pytest.raises(ValueError, match="energy_windows"):
        scene().add_energy_windows("bad", windows)


@pytest.mark.parametrize("windows, loss", [(1, ()), (WINDOW, None), (WINDOW, 1)])
def test_bad_outer_arguments(windows, loss):
    with pytest.raises(ValueError, match="energy_windows"):
        scene().add_energy_windows("bad", windows, loss)


def test_traced_bounds():
    sim = scene()
    with pytest.raises(ValueError, match="concrete integers"):
        jax.make_jaxpr(lambda i: sim.add_energy_windows("bad", [(i, 2, None)]))(0)


def test_stop_exceeds_run():
    with pytest.raises(ValueError, match="stop.*n_steps"):
        scene().add_energy_windows("bad", WINDOW).run(n_steps=1, skip_preflight=True)


def test_duplicates():
    sim = scene().add_energy_windows("a", WINDOW)
    with pytest.raises(ValueError, match="duplicate.*observer"):
        sim.add_energy_windows("a", WINDOW)
    with pytest.raises(ValueError, match="duplicate.*loss"):
        sim.add_energy_windows("b", WINDOW, (LABEL, LABEL))


@pytest.mark.parametrize("label, reason", [
    ("missing", "unknown"), ("thin_conductor[7]", "unknown"), ("other", "unplaced"),
    ("insulator", "empty"), ("pec", "PEC"), ("", "nonempty"), (LABEL, "PEC"),
])
def test_loss_labels(label, reason):
    sim = scene().add_material("other", sigma=.3).add_material("insulator")
    sim.add(BLOCK, material="insulator")
    if label == LABEL:
        sim.add_thin_conductor(FILM)
    with pytest.raises(ValueError, match=reason):
        sim.add_energy_windows("bad", WINDOW, (label,)).forward(n_steps=2, skip_preflight=True)


def test_material_name_collision():
    sim = scene().add_thin_conductor(FILM, sigma_bulk=2.9e3)
    sim.add_energy_windows("a", WINDOW, (LABEL,)).add_material(LABEL, sigma=1.)
    with pytest.raises(ValueError, match="collides"):
        sim.run(n_steps=2, skip_preflight=True)


def test_overwritten_block():
    sim = scene().add_material("a", sigma=.2).add_material("b", eps_r=2.)
    sim.add(BLOCK, material="a").add(BLOCK, material="b").add_energy_windows("a", WINDOW, ("a",))
    with pytest.raises(ValueError, match="empty realized"):
        sim.run(n_steps=2, skip_preflight=True)


def test_loss_continues_into_pad():
    sim = scene("cpml").add_material("a", sigma=.2)
    sim.add(Box((0., .002, .001), (.006, .006, .005)), material="a")
    with pytest.raises(ValueError, match="absorber pad"):
        sim.add_energy_windows("a", WINDOW, ("a",)).run(n_steps=2, skip_preflight=True)


def test_impedance_sheet_continues_into_pad():
    through = Box((.006, 0., .001), (.006, .008, .005))
    sim = scene("cpml").add_thin_conductor(through, sigma_bulk=.08, surface_impedance_f0=5e9)
    with pytest.raises(ValueError, match="absorber pad"):
        sim.add_energy_windows("a", WINDOW, (LABEL,)).forward(n_steps=2, skip_preflight=True)


@pytest.mark.parametrize("entry, options, reason", [
    ("run", dict(until_decay=.01), "until_decay"),
    ("run", dict(until_identified=True), "until_identified"),
    ("run", dict(conformal_pec=True), "conformal_pec"),
    ("run", dict(subpixel_smoothing=True), "subpixel_smoothing"),
    ("forward", dict(subpixel_smoothing="full_tensor"), "subpixel_smoothing"),
    ("forward", dict(distributed=True), "distributed"),
    ("run", dict(devices=[0, 1]), "devices"),
    ("forward", dict(gradient="adjoint"), "adjoint"),
])
def test_execution_options(entry, options, reason):
    sim = scene().add_energy_windows("a", WINDOW)
    with pytest.raises(ValueError, match=f"energy_windows.*{reason}"):
        getattr(sim, entry)(n_steps=2, skip_preflight=True, **options)


@pytest.mark.parametrize("option", ["eps_override", "sigma_override", "mu_r_override", "design_box",
                                    "pec_mask_override", "pec_occupancy_override",
                                    "design_occupancy_override"])
def test_overrides(option):
    sim = scene().add_energy_windows("a", WINDOW)
    with pytest.raises(ValueError, match=f"energy_windows.*{option}"):
        sim.forward(n_steps=2, skip_preflight=True, **{option: jnp.ones((11, 9, 7))})


def test_topology_optimize():
    from rfx.topology import TopologyDesignRegion, topology_optimize
    sim = scene().add_energy_windows("a", WINDOW)
    region = TopologyDesignRegion((.002, .002, .002), (.004, .004, .004))
    with pytest.raises(NotImplementedError) as refusal:
        topology_optimize(sim, region, lambda result: 0., n_iterations=1, verbose=False, skip_preflight=True)
    assert str(refusal.value) == (
        "topology_optimize() does not carry these declared inputs and refuses them before the first "
        "time step:\n  - energy_windows\nUse run() / forward() on a model those paths support.")


def test_coaxial_gate_precedes_loss_labels():
    """Both entries refuse the coaxial port by its own gate before judging the loss labels."""
    from rfx.errors import RfxUnsupported
    from tests.contracts.test_coax_port_model_and_drive import scene as coaxial
    sim = coaxial()
    sim._boundary_spec = BoundarySpec(x="pec", y="cpml", z="cpml")
    sim.add_material("block", sigma=5e-5)
    sim.add(Box((.007, .006, .048), (.0075, .0065, .0485)), material="block")
    sim.add_energy_windows("m", WINDOW, ("block",))
    refusals = []
    for entry in ("run", "forward"):
        with pytest.raises(NotImplementedError) as refusal:
            getattr(sim, entry)(n_steps=2, skip_preflight=True)
        refusals.append(refusal.value)
    ran, forwarded = refusals
    words = "a coaxial port (add_coaxial_port) requires CPML on all six faces"
    assert type(ran) is type(forwarded) is RfxUnsupported
    assert (str(ran), str(forwarded)) == (f"run_uniform: {words}", f"fwd_uniform: {words}")


@pytest.mark.parametrize("runner", ["uniform", "graded"])
def test_internal_stop_fn(runner):
    from rfx.runners.nonuniform import run_nonuniform_path
    from rfx.runners.uniform import run_uniform
    sim = scene().add_energy_windows("a", WINDOW)
    run = run_uniform if runner == "uniform" else run_nonuniform_path
    with pytest.raises(ValueError, match="energy_windows.*stop_fn"):
        run(sim, n_steps=2, stop_fn=lambda *_: False)


@pytest.mark.parametrize("options, reason", [
    (dict(boundary="upml"), "upml"), (dict(stencil_order=4), "stencil_order"),
    (dict(boundary=BoundarySpec(x="pmc", y="pec", z="pec")), "PMC"),
])
def test_unsupported_mesh(options, reason):
    with pytest.raises(ValueError, match=f"energy_windows.*{reason}"):
        scene(**options).add_energy_windows("a", WINDOW).run(n_steps=2, skip_preflight=True)


@pytest.mark.parametrize("properties, reason", [
    (dict(debye_poles=[DebyePole(1., 1e-11)]), "Debye"),
    (dict(lorentz_poles=[LorentzPole(1e10, 1e9, 1e19)]), "Lorentz"),
    (dict(chi3=1e-6), "chi3"),
])
def test_material_laws(properties, reason):
    sim = scene().add_energy_windows("a", WINDOW)
    sim.add_material("m", **properties).add(BLOCK, material="m")
    with pytest.raises(ValueError, match=f"energy_windows.*{reason}"):
        sim.forward(n_steps=2, skip_preflight=True)


@pytest.mark.parametrize("build, reason", [
    (lambda s: s.add_refinement((.002, .004)), "subgridding"),
    (lambda s: s.add_lumped_rlc((.004, .004, .002), "ez", R=50.), "RLC"),
    (lambda s: s.add_wall_loss(faces="x_lo", sigma_bulk=5.8e7, f0=5e9), "add_wall_loss"),
    (lambda s: s.add_tfsf_source(angle_deg=20.), "Bloch"),
])
def test_other_physics(build, reason):
    sim = build(scene("cpml" if reason == "Bloch" else "pec").add_energy_windows("a", WINDOW))
    with pytest.raises(ValueError, match=f"energy_windows.*{reason}"):
        sim.run(n_steps=2, skip_preflight=True)
