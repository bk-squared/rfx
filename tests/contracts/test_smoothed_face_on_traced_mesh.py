"""A dielectric body that ends where a traced cell width moves the mesh, with subpixel smoothing."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx import Box, Cylinder, GaussianPulse, Simulation, Sphere
from rfx._traced_refusal import TracedStructureRefusal
from rfx.boundaries.spec import Boundary, BoundarySpec
from rfx.core.jax_utils import is_tracer
from rfx.model.graded_admission import NominalProfile

D, CELLS, MOVED = 1e-3, 12, 4


def record(delta, body, smoothing=True, *, follow=False, window=None, nominal=True, boundary="pec", widths=None, mu=1.):
    traced = is_tracer(delta)
    cells = np.full(CELLS, D)
    if widths is None:
        widths = jnp.asarray(cells).at[MOVED].add(delta) if traced else cells + delta*(np.arange(CELLS) == MOVED)
    declared = {"z": NominalProfile(cells, window) if window else cells} if traced and nominal else None
    faces = BoundarySpec(x="pec", y="pec", z=boundary)
    sim = Simulation(freq_max=20e9, domain=(4*D, 4*D, CELLS*D if traced else 0.), dx=D, boundary=faces, cpml_layers=4,
                     dz_profile=widths, dt=.4*D/299792458., dt_min_cell=.8*D, nominal_profiles=declared)
    sim.add_material("board", eps_r=4., mu_r=mu)
    shift = delta if follow else 0.
    sim.add(body(lambda k: k*D + (shift if k > MOVED else 0.)), material="board")
    sim.add_source((2*D, 2*D, 2*D), "ex", waveform=GaussianPulse(f0=10e9, bandwidth=.8))
    sim.add_probe((2*D, 2*D, 3*D), "ex")
    return sim.forward(n_steps=300, skip_preflight=True, subpixel_smoothing=smoothing).time_series[:, 0]


def box(lo, hi):
    return lambda z: Box((0., 0., z(lo)), (4*D, 4*D, z(hi)))


def rod(z):
    return Cylinder((2*D, 2*D, z(5)/2), 1.4*D, z(5), axis="z")


def ball(z):
    return Sphere((2*D, 2*D, 5.3*D), 1.4*D)


def slope(body, smoothing=True, **options):
    return np.asarray(jax.jvp(lambda d: record(d, body, smoothing, **options), (0.,), (1.,))[1])


@pytest.mark.parametrize("call", [
    lambda f: jax.jvp(f, (0.,), (1.,)), lambda f: jax.grad(lambda d: jnp.sum(f(d)**2))(0.), lambda f: jax.jit(f)(0.)],
    ids=["jvp", "grad", "jit"])
@pytest.mark.parametrize("body, at", [(box(0, 5), "0.005"), (box(5, 12), "0.005"), (box(0, 5.4), "0.0054"), (rod, "0.005"),
                                      (ball, "0.0039")],
                         ids=["top on a node", "bottom on a node", "top between nodes", "rod", "ball"])
def test_a_body_that_can_move_is_refused_in_every_calling_mode(body, at, call):
    with pytest.raises(TracedStructureRefusal, match=f"'board' has a surface at z={at} m.*subpixel_smoothing=False.*traced_cells"):
        call(lambda d: record(d, body))


@pytest.mark.parametrize("options", [dict(nominal=False), dict(window=(4, 6)), dict(window=((1, 2), (9, 10))),
                                     dict(smoothing="full_tensor")],
                         ids=["no nominal mesh", "window", "behind the first window", "full tensor"])
def test_the_refusal_covers_every_way_to_declare_the_mesh(options):
    with pytest.raises(TracedStructureRefusal, match="subpixel_smoothing"):
        slope(box(0, 5), **options)


def central(body, smoothing=True, **options):
    h = 2e-2*D
    up, down = (np.asarray(record(s*h, body, smoothing, follow=True, **options)) for s in (1, -1))
    return (up - down)/(2*h)


@pytest.mark.parametrize("body", [box(0, 3), box(0, 3.4), box(0, 4)], ids=["on a node", "between nodes", "where the window starts"])
def test_a_body_before_the_window_keeps_its_smoothed_derivative(body):
    truth = central(body)
    assert np.max(abs(slope(body, window=(4, 6)) - truth)) <= 2e-2*np.max(abs(truth))


@pytest.mark.parametrize("body", [box(0, 12), lambda z: Cylinder((2*D, 2*D, z(12)/2), 1.4*D, z(12), axis="z")], ids=["box", "rod"])
def test_a_body_through_the_whole_axis_passes_into_an_absorber_and_not_to_a_metal_wall(body):
    """The absorber continues the body behind the moving wall; a metal wall leaves its drawn end behind."""
    truth = central(body, boundary="cpml")
    assert np.max(abs(slope(body, boundary="cpml") - truth)) <= 2e-2*np.max(abs(truth))
    with pytest.raises(TracedStructureRefusal, match="surface at z=0.012 m"):
        slope(body)


@pytest.mark.parametrize("wall", ["pec", "pmc"])
def test_a_box_drawn_past_a_wall_keeps_its_smoothed_derivative(wall):
    faces = Boundary(lo="pec", hi=wall)
    truth = central(box(-2, 14), boundary=faces)
    assert np.max(abs(slope(box(-2, 14), boundary=faces) - truth)) <= 2e-2*np.max(abs(truth))
    with pytest.raises(TracedStructureRefusal, match="'board' has a surface at z=0.014 m"):
        jax.jvp(lambda d: record(d + 2.1*D, box(-2, 14), nominal=False, boundary=faces), (0.,), (1.,))


@pytest.mark.parametrize("faces, body", [(("pec", "pmc"), box(-2, 14)), (("pmc", "cpml"), box(-2, 12))], ids=["past it", "from it"])
def test_a_magnetic_box_at_a_magnetic_wall_is_refused_by_name(faces, body):
    with pytest.raises(TracedStructureRefusal, match="'board' has mu_r other than 1 and passes a magnetic wall of the z axis"):
        slope(body, boundary=Boundary(lo=faces[0], hi=faces[1]), mu=2.)


def test_a_curved_surface_that_passes_the_end_of_the_axis_is_refused():
    with pytest.raises(TracedStructureRefusal, match="the Sphere of 'board'"):
        slope(lambda z: Sphere((2*D, 2*D, 6*D), 7*D), boundary="cpml")


def test_a_radius_hidden_by_jit_is_refused():
    def both(delta, radius):
        return record(delta, lambda z: Sphere((2*D, 2*D, 5.3*D), radius))

    with pytest.raises(TracedStructureRefusal, match="an end that cannot be read here"):
        jax.jit(lambda radius: jax.jvp(lambda d: both(d, radius), (0.,), (1.,)))(1.4*D)


@pytest.mark.parametrize("low", [0, -2])
@pytest.mark.parametrize("call", [lambda f: jax.jvp(f, (0.,), (1.,))[0], lambda f: jax.jit(f)(0.)], ids=["jvp", "jit"])
def test_a_body_drawn_to_the_low_absorber_solves_the_same_model_in_every_calling_mode(low, call):
    def run(delta):
        return record(delta, box(low, 12), boundary="cpml")

    numbers = np.asarray(run(0.))
    assert np.max(abs(np.asarray(call(run)) - numbers)) <= 1e-4*np.max(abs(numbers))


def test_a_body_in_the_low_absorber_moves_with_the_first_cell():
    with pytest.raises(TracedStructureRefusal, match="has a surface at z=-0.002 m"):
        slope(box(-2, -1), boundary="cpml")


@pytest.mark.parametrize("cells, width, declared, top, at_absorber", [
    (8, 1.25, 10., 8.75, "'board' has a surface at z=0.00875 m"), (12, 1.0334, 12.4, 12., "'board' has a surface at z=0.012 m"),
    (12, 1., 10., 10., "the cells end at z=0.012 m .* the Box of 'board'"),
    (12, 1., 10., 11., "the cells end at z=0.012 m .* the Box of 'board'")],
                         ids=["cells wider than dx", "body short of the domain", "profile past the domain", "body past the domain"])
@pytest.mark.parametrize("boundary", ["pec", "cpml"])
def test_the_end_of_the_axis_is_the_declared_one(cells, width, declared, top, at_absorber, boundary):
    def run(delta):
        sim = Simulation(freq_max=20e9, domain=(4*D, 4*D, declared*D), dx=D, dt=.4*D/299792458., dt_min_cell=.8*D, cpml_layers=4,
                         boundary=BoundarySpec(x="pec", y="pec", z=boundary), dz_profile=jnp.full(cells, width*D).at[4].add(delta))
        sim.add_material("board", eps_r=4.)
        sim.add(Box((0., 0., 0.), (4*D, 4*D, top*D)), material="board")
        sim.add_probe((2*D, 2*D, 0.), "ez")
        return sim.forward(n_steps=2, skip_preflight=True, subpixel_smoothing=True).time_series

    refusal = at_absorber if boundary == "cpml" else f"'board' has a surface at z={top*D:.9g} m"
    with pytest.raises(TracedStructureRefusal, match=refusal):
        jax.jvp(run, (0.,), (1.,))


def test_nominal_widths_that_the_run_has_left_behind_are_refused():
    def run(delta):
        return record(delta + 1.2*D, box(-2, 12), boundary="cpml")

    with pytest.raises(TracedStructureRefusal, match="high face at z=0.012 m on interior node 12 .* on node 11 "):
        jax.jvp(run, (0.,), (1.,))


def test_without_smoothing_the_derivative_is_that_of_the_thicker_body():
    truth = central(box(0, 5), False)
    assert np.max(abs(slope(box(0, 5), False) - truth)) <= 2e-2*np.max(abs(truth))


def by_width(cells, body=box(0, 3), smoothing=True, boundary="pec"):
    return 1e6*jnp.sum(record(cells[0], body, smoothing, window=(4, 6), widths=cells, boundary=boundary)**2)


@pytest.mark.parametrize("smoothing, body", [(True, box(0, 3)), ("full_tensor", lambda z: Sphere((2*D, 2*D, 2*D), 1.4*D))],
                         ids=["layer", "ball in full tensor"])
@pytest.mark.parametrize("call", [lambda f, w, t: jax.jvp(f, (w,), (t,)), lambda f, w, t: jax.jit(lambda t: jax.jvp(f, (w,), (t,)))(t)],
                         ids=["jvp", "jit"])
def test_a_forward_derivative_by_a_cell_under_a_smoothed_body_is_refused(call, smoothing, body):
    widths = jnp.full(CELLS, D)
    with pytest.raises(Exception, match="asks for a change of cell 1, which lies outside traced_cells"):
        jax.block_until_ready(call(lambda w: by_width(w, body, smoothing), widths, jnp.zeros(CELLS).at[1].set(1.)))
        jax.effects_barrier()


@pytest.mark.parametrize("body, held, boundary", [(box(0, 3), 3, "pec"), (box(0, 2.4), 3, "pec"), (box(1, 12), 1, "cpml"),
                                                  (box(0, 12), 0, "cpml")],
                         ids=["on a node", "between nodes", "into the absorber", "whole axis"])
def test_a_reverse_derivative_marks_the_cells_that_hold_a_smoothed_body(body, held, boundary):
    grad = np.asarray(jax.grad(lambda w: by_width(w, body, boundary=boundary))(jnp.full(CELLS, D)))
    assert np.all(np.isnan(grad[:held])) and np.all(np.isfinite(grad[held:])) and np.all(grad[held:-1] != 0)


def test_a_single_precision_run_keeps_its_derivatives_where_jax_allows_double():
    widths, change = jnp.full(CELLS, D, jnp.float32), jnp.zeros(CELLS, jnp.float32).at[MOVED].set(1.)
    truth = jax.jvp(by_width, (widths,), (change,))[1]
    with jax.enable_x64(True):
        for call in (lambda t: jax.jvp(by_width, (widths,), (t,))[1], jax.jit(lambda t: jax.jvp(by_width, (widths,), (t,))[1])):
            assert abs(call(change) - truth) <= 1e-3*abs(truth)


def test_a_design_that_adds_to_the_moving_cells_keeps_its_reverse_derivative():
    widths = jnp.full(CELLS, D)
    back = jax.grad(lambda d: by_width(widths.at[MOVED].add(d)))(0.)
    ahead = jax.jvp(lambda d: by_width(widths.at[MOVED].add(d)), (0.,), (1.,))[1]
    assert np.isfinite(back) and abs(back - ahead) <= 1e-3*abs(ahead)
    assert np.all(np.isfinite(jax.grad(lambda w: by_width(w, smoothing=False))(widths)))
