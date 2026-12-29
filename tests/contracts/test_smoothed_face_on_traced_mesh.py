"""A flat dielectric face on a node that a traced cell width moves, with subpixel smoothing."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx import Box, Cylinder, GaussianPulse, Simulation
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


def slope(body, smoothing=True, **options):
    return np.asarray(jax.jvp(lambda d: record(d, body, smoothing, **options), (0.,), (1.,))[1])


@pytest.mark.parametrize("call", [
    lambda f: jax.jvp(f, (0.,), (1.,)), lambda f: jax.grad(lambda d: jnp.sum(f(d)**2))(0.), lambda f: jax.jit(f)(0.)],
    ids=["jvp", "grad", "jit"])
@pytest.mark.parametrize("body", [box(0, 5), box(5, 12), rod], ids=["top", "bottom", "rod"])
def test_a_face_on_a_moving_node_is_refused_in_every_calling_mode(body, call):
    with pytest.raises(TracedStructureRefusal, match="'board' ends at z=0.005 m.*subpixel_smoothing=False"):
        call(lambda d: record(d, body))


@pytest.mark.parametrize("options", [dict(nominal=False), dict(window=(4, 6)), dict(smoothing="full_tensor")],
                         ids=["no nominal mesh", "window", "full tensor"])
def test_the_refusal_covers_every_way_to_declare_the_mesh(options):
    with pytest.raises(TracedStructureRefusal, match="subpixel_smoothing"):
        slope(box(0, 5), **options)


@pytest.mark.parametrize("body, options", [(box(0, 3), dict(window=(4, 6))), (box(0, 5.4), {}), (box(0, 4), dict(window=(4, 6)))],
                         ids=["before the window", "between nodes", "where the window starts"])
def test_a_face_that_no_node_leaves_behind_keeps_its_smoothed_derivative(body, options):
    h = 2e-3*D
    central = (np.asarray(record(h, body)) - np.asarray(record(-h, body)))/(2*h)
    assert np.max(abs(slope(body, **options) - central)) <= 2e-2*np.max(abs(central))


def test_without_smoothing_the_derivative_is_that_of_the_thicker_body():
    h = 2e-3*D
    central = (np.asarray(record(h, box(0, 5), False, follow=True)) - np.asarray(record(-h, box(0, 5), False, follow=True)))/(2*h)
    assert np.max(abs(slope(box(0, 5), False) - central)) <= 2e-2*np.max(abs(central))
