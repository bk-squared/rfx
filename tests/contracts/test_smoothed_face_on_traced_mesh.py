"""A dielectric body that ends where a traced cell width moves the mesh, with subpixel smoothing."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx import Box, Cylinder, GaussianPulse, Simulation, Sphere
from rfx._traced_refusal import TracedStructureRefusal
from rfx.core.jax_utils import is_tracer
from rfx.model.graded_admission import NominalProfile

D, CELLS, MOVED = 1e-3, 12, 4


def record(delta, body, smoothing=True, *, follow=False, window=None, nominal=True, entry="forward"):
    traced = is_tracer(delta)
    cells = np.full(CELLS, D)
    widths = jnp.asarray(cells).at[MOVED].add(delta) if traced else cells + delta*(np.arange(CELLS) == MOVED)
    declared = {"z": NominalProfile(cells, window) if window else cells} if traced and nominal else None
    sim = Simulation(freq_max=20e9, domain=(4*D, 4*D, CELLS*D if traced else 0.), dx=D, boundary="pec",
                     dz_profile=widths, dt=.4*D/299792458., dt_min_cell=.8*D, nominal_profiles=declared)
    sim.add_material("board", eps_r=4.)
    shift = delta if follow else 0.
    sim.add(body(lambda k: k*D + (shift if k > MOVED else 0.)), material="board")
    sim.add_source((2*D, 2*D, 2*D), "ex", waveform=GaussianPulse(f0=10e9, bandwidth=.8))
    sim.add_probe((2*D, 2*D, 3*D), "ex")
    return getattr(sim, entry)(n_steps=300, skip_preflight=True, subpixel_smoothing=smoothing).time_series[:, 0]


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
    with pytest.raises(TracedStructureRefusal, match=f"'board' ends at z={at} m.*subpixel_smoothing=False.*traced_cells"):
        call(lambda d: record(d, body))


@pytest.mark.parametrize("options", [dict(nominal=False), dict(window=(4, 6)), dict(window=((1, 2), (9, 10))),
                                     dict(smoothing="full_tensor")],
                         ids=["no nominal mesh", "window", "behind the first window", "full tensor"])
def test_the_refusal_covers_every_way_to_declare_the_mesh(options):
    with pytest.raises(TracedStructureRefusal, match="subpixel_smoothing"):
        slope(box(0, 5), **options)


def central(body, smoothing=True):
    h = 5e-3*D
    return (np.asarray(record(h, body, smoothing, follow=True)) - np.asarray(record(-h, body, smoothing, follow=True)))/(2*h)


@pytest.mark.parametrize("body", [box(0, 3), box(0, 3.4), box(0, 4)], ids=["on a node", "between nodes", "where the window starts"])
def test_a_body_before_the_window_keeps_its_smoothed_derivative(body):
    truth = central(body)
    assert np.max(abs(slope(body, window=(4, 6)) - truth)) <= 2e-2*np.max(abs(truth))


def test_without_smoothing_the_derivative_is_that_of_the_thicker_body():
    truth = central(box(0, 5), False)
    assert np.max(abs(slope(box(0, 5), False) - truth)) <= 2e-2*np.max(abs(truth))
