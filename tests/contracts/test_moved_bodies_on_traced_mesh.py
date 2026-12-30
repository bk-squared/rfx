"""A run whose traced cell widths differ from ``nominal_profiles``: right numbers, or a refusal that stops it."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx import Box, Cylinder, GaussianPulse, PolylineWire, Simulation, Sphere
from rfx.boundaries.spec import BoundarySpec
from rfx.core.jax_utils import is_tracer
from rfx.model.graded_admission import NominalProfile

D, NX = 1e-3, 24
CELLS = np.full(NX, D)
STRETCH = np.zeros(NX)
STRETCH[3:5], STRETCH[7:9] = .5, -.5
REFUSED = "traced mesh: .*nominal_profiles="


def nodes(shift):
    return np.concatenate([[0.], np.cumsum(CELLS + shift*STRETCH)])


def dielectric(sim, x):
    sim.add_material("board", eps_r=4.)
    sim.add(Box((x[5], 0., 0.), (x[7], 14*D, 3*D)), material="board")


def metal(sim, x):
    sim.add(Box((x[5], 0., 0.), (x[7], 14*D, 2*D)), material="pec")


def between_nodes(sim, x):
    sim.add_material("board", eps_r=4.)
    sim.add(Box((x[5] + .4*D, 0., 0.), (x[7], 14*D, 3*D)), material="board")


def ball(sim, x):
    sim.add_material("board", eps_r=4.)
    sim.add(Sphere(((x[5] + x[7])/2, 7*D, 3*D), 2*D), material="board")


def sheet(sim, x):
    sim.add(Box((x[5], 3*D, 2*D), (x[7], 11*D, 2*D)), material="pec")


def film(sim, x):
    sim.add_thin_conductor(Box((x[5], 3*D, 2*D), (x[7], 11*D, 2*D)), sigma_bulk=1e3, thickness=1e-5)


def impedance_sheet(sim, x):
    sim.add_thin_conductor(Box((x[5] - .3*D, 3*D, 2*D), (x[7] + .3*D, 11*D, 2*D)), sigma_bulk=5.8e7,
                           thickness=1e-6, surface_impedance_f0=10e9)


def wire(sim, x):
    sim.add(PolylineWire(((x[7], 7*D, 0.), (x[7], 7*D, 4*D)), radius=0.), material="pec")


def pin(sim, x):
    sim.add(Cylinder((x[7], 7*D, 2*D), .4*D, 4*D, axis="z"), material="pec")


def plate(sim, x):
    sim.add(Box((x[7] + .6*D, 3*D, 0.), (x[7] + .9*D, 11*D, 4*D)), material="pec")


def plate_over_a_centre(sim, x):
    sim.add(Box((x[7] + .35*D, 3*D, 0.), (x[7] + .65*D, 11*D, 4*D)), material="pec")


def one_cell(sim, x):
    sim.add(Box((x[7], 3*D, 0.), (x[8], 11*D, 4*D)), material="pec")


def empty(sim, x):
    pass


def record(shift, body, *, entry="forward", steps=200, nominal=True, walls="pec", **options):
    """Traced widths leave the body where the nominal mesh has it; concrete ones draw it on the moved nodes."""
    traced = is_tracer(shift)
    declared = {"x": CELLS if nominal == "plain" else NominalProfile(CELLS, ((3, 5), (7, 9)))} if nominal else None
    absorber = {} if walls == "pec" else dict(cpml_layers=4)
    sim = Simulation(
        freq_max=20e9, domain=(NX*D, 14*D, 6*D), dx=D, boundary=BoundarySpec(x=walls, y="pec", z="pec"),
        dx_profile=(jnp.asarray(CELLS) if traced else CELLS) + shift*STRETCH, dt=.36*D/299792458., dt_min_cell=.55*D,
        nominal_profiles=declared if traced else None, snap="declared", **absorber)
    body(sim, nodes(0. if traced else shift))
    sim.add_source((2*D, 6*D, 3*D), "ez", waveform=GaussianPulse(f0=15e9, bandwidth=.6))
    sim.add_probe((20*D, 8*D, 3*D), "ez")
    return getattr(sim, entry)(n_steps=steps, **options).time_series[:, 0]


CALLS = {
    "jvp": lambda f, d: jax.jvp(f, (d,), (1.,)),
    "grad": lambda f, d: jax.grad(lambda x: jnp.sum(f(x)**2))(d),
    "jit": lambda f, d: jax.jit(f)(d),
    "jit of grad": lambda f, d: jax.jit(jax.grad(lambda x: jnp.sum(f(x)**2)))(d),
    "vmap": lambda f, d: jax.vmap(f)(jnp.asarray([0., d])),
}


@pytest.mark.parametrize("call", CALLS)
def test_a_face_on_another_node_stops_the_run_in_every_calling_mode(call):
    with pytest.raises(Exception, match="low face at x=0.005 m on interior node 5 .* on node 4 of the mesh"):
        jax.block_until_ready(CALLS[call](lambda d: record(d, dielectric, steps=8), .8*D))


@pytest.mark.parametrize("options", [dict(skip_preflight=True), dict(entry="run"),
                                     dict(distributed=True, skip_preflight=True)],
                         ids=["without preflight", "run", "two devices"])
def test_every_entry_applies_the_rule(options):
    with pytest.raises(Exception, match=REFUSED):
        jax.block_until_ready(jax.jit(lambda d: record(d, dielectric, steps=8, **options))(.8*D))


@pytest.mark.parametrize("body, shift", [(metal, .8), (between_nodes, -.2), (ball, .4), (film, .8), (impedance_sheet, .4)])
def test_a_body_that_changes_its_cells_is_refused(body, shift):
    with pytest.raises(Exception, match=REFUSED):
        jax.jvp(lambda d: record(d, body, steps=8), (shift*D,), (1.,))


@pytest.mark.parametrize("body, shift", [(empty, .4), (dielectric, .4), (metal, .4), (between_nodes, .4), (ball, .2),
                                         (film, .4), (impedance_sheet, .2), (sheet, .8), (wire, .8)])
def test_a_move_that_keeps_the_cells_runs_under_jit_and_equals_the_redrawn_model(body, shift):
    redrawn = np.asarray(record(shift*D, body))
    traced = np.asarray(jax.jit(lambda d: record(d, body))(shift*D))
    assert np.max(abs(traced - redrawn)) <= 1e-4*np.max(abs(redrawn))
    assert np.max(abs(np.asarray(record(0., body)) - redrawn)) > 1e-3*np.max(abs(redrawn))


@pytest.mark.parametrize("body, thing", [(pin, "Cylinder"), (plate, "Box"), (plate_over_a_centre, "Box")])
@pytest.mark.parametrize("nominal", [True, False], ids=["nominal widths", "none"])
@pytest.mark.parametrize("call", ["jvp", "jit"])
def test_metal_thinner_than_a_cell_is_refused_and_not_left_out(body, thing, nominal, call):
    with pytest.raises(Exception, match=f"PEC {thing} 'pec' is thinner than one cell|the {thing} of 'pec' holds no cell"):
        jax.block_until_ready(CALLS[call](lambda d: record(d, body, steps=8, nominal=nominal), 0.))


@pytest.mark.parametrize("options", [dict(nominal="plain"), dict(walls="cpml"), dict(walls="cpml", skip_preflight=False)],
                         ids=["plain widths", "absorber", "absorber and preflight"])
def test_a_wire_of_radius_zero_follows_its_nodes_in_every_model(options):
    options = dict(skip_preflight=True, **options) if "skip_preflight" not in options else options
    moved = np.asarray(jax.jit(lambda d: record(d, wire, **options))(.8*D))
    drawn = np.asarray(record(.8*D, wire, walls=options.get("walls", "pec")))
    assert np.abs(moved - drawn).max() < 1e-4*np.abs(drawn).max()


def test_metal_one_cell_thick_runs_without_nominal_widths():
    drawn = np.asarray(record(0., one_cell))
    assert np.abs(np.asarray(jax.jit(lambda d: record(d, one_cell, nominal=False))(0.)) - drawn).max() < 1e-4*np.abs(drawn).max()


def test_a_wire_without_nominal_widths_is_refused():
    with pytest.raises(NotImplementedError, match="PolylineWire 'pec' of radius 0 on a traced mesh needs nominal_profiles="):
        jax.jit(lambda d: record(d, wire, steps=8, nominal=False))(0.)


def test_the_nominal_mesh_is_never_refused_for_rounding():
    """A face midway between two nodes, and a ball with cell centres on its surface."""
    def body(sim, x):
        sim.add_material("board", eps_r=4.)
        sim.add(Box((x[20] + .5*D, 0., 0.), (x[22] + .5*D, 4*D, 3*D)), material="board")
        sim.add(Sphere((15.5*D, 7.5*D, 2.5*D), 2*D), material="board")

    jax.jit(lambda d: record(d, body, steps=8))(0.).block_until_ready()
