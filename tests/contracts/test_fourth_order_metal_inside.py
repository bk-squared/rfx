"""``stencil_order=4`` beside metal inside the box: a closed sheet separates its two sides."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx import Box, CustomWaveform, GaussianPulse, Simulation
from rfx.boundaries.spec import BoundarySpec
from rfx.core.yee import CurlBoundary, _diff_bwd_o, _diff_fwd_o
from tests._x64_compat import enable_x64

PULSE = GaussianPulse(f0=9e9, bandwidth=.8)


@pytest.mark.parametrize("entry", ["run", "forward"])
@pytest.mark.parametrize("metal", ["sheet", "film", "one cell"])
def test_no_field_behind_closed_metal(entry, metal):
    sim = Simulation(freq_max=15e9, domain=(.04, .02, .02), dx=.002, boundary="pec", stencil_order=4)
    if metal == "film":
        sim.add_thin_conductor(Box((.02, 0, 0), (.02, .02, .02)), sigma_bulk=5.8e7)
    else:
        sim.add(Box((.02, 0, 0), (.02 if metal == "sheet" else .022, .02, .02)), material="pec")
    sim.add_source((.018, .01, .01), "ez", waveform=PULSE)
    sim.add_probe((.018, .008, .01), "ez")
    sim.add_probe((.024, .01, .01), "ez")
    front, behind = np.abs(np.asarray(getattr(sim, entry)(n_steps=600, skip_preflight=True).time_series)).max(0)
    assert front > 0 and behind == 0


@pytest.mark.parametrize("axis", range(3))
def test_two_sheets_close_a_periodic_cell_on_every_axis(axis):
    size = [.006] * 3
    size[axis] = .024
    sim = Simulation(domain=tuple(size), dx=.001, freq_max=15e9, stencil_order=4,
                     boundary=BoundarySpec(x="periodic", y="periodic", z="periodic"))
    for at in (.006, .018):
        low, high = [0.] * 3, [.006] * 3
        low[axis] = high[axis] = at
        sim.add(Box(tuple(low), tuple(high)), material="pec")
    tangent = "e" + "xyz"[(axis + 1) % 3]
    for at in (.007, .005, .019):
        point = [.003] * 3
        point[axis] = at
        if at == .007:
            sim.add_source(tuple(point), tangent, waveform=PULSE)
        sim.add_probe(tuple(point), tangent)
    front, *behind = np.abs(np.asarray(sim.run(n_steps=600, skip_preflight=True).time_series)).max(0)
    assert front > 0 and behind == [0, 0]


@pytest.mark.parametrize("wrap", [False, True])
@pytest.mark.parametrize("axis", range(3))
def test_the_cut_differences_are_negative_transposes(axis, wrap):
    n = 12
    nodes = n if wrap else n + 1
    name = "xyz"[axis]
    wall = CurlBoundary(frozenset() if wrap else frozenset({name + "_lo", name + "_hi"}), frozenset(),
                        tuple(wrap or i != axis for i in range(3)))
    share = np.random.default_rng(3).random(nodes)
    share[[3, 7]] = 0.

    def matrix(difference):
        rows = jnp.moveaxis(jnp.asarray(np.eye(nodes)[:, :, None]), 0, axis)
        free = jnp.moveaxis(jnp.broadcast_to(jnp.asarray(share)[:, None, None], (nodes, nodes, 1)), 0, axis)
        return np.moveaxis(np.asarray(difference(rows, axis, wall.periodic, 4, boundary=wall, free=free)), axis, 0)[:, :, 0]

    with enable_x64():
        forward, backward = matrix(_diff_fwd_o)[:n], matrix(_diff_bwd_o)[:, :n]
    np.testing.assert_allclose(backward, -forward.T, rtol=0, atol=1e-14)
    assert np.all(forward[3:7][:, [i for i in range(nodes) if not 3 <= i <= 7]] == 0)


@pytest.mark.parametrize("entry", ["run", "forward"])
@pytest.mark.parametrize("thickness", [0., .001])
def test_source_and_probe_can_be_exchanged_through_an_iris(entry, thickness):
    def wave(t):
        u = t / .5e-9
        return jnp.where(u < 1., 1.e-6 * jnp.sin(jnp.pi * u) ** 4 * jnp.cos(2 * jnp.pi * 7e9 * t), 0.)

    def response(source, probe):
        sim = Simulation(domain=(.03, .012, .024), dx=.001, boundary="pec", freq_max=12e9,
                         stencil_order=4, precision="float64", snap="declared")
        sim.add(Box((.012, 0, 0), (.012 + thickness, .012, .012)), material="pec")
        sim.add_source(source, "ey", amplitude_kind="current", waveform=CustomWaveform(wave))
        sim.add_probe(probe, "ey")
        return np.asarray(getattr(sim, entry)(n_steps=1000, skip_preflight=True).time_series[:, 0])

    left, right = (.011, .006, .005), (.015, .005, .013)
    with enable_x64():
        there, back = response(left, right), response(right, left)
    peak = np.max(np.abs(there))
    assert np.isfinite(peak) and peak > 0
    assert np.max(np.abs(there - back)) <= 1.e-9 * peak


def test_occupancy_closes_the_box_and_has_the_right_gradient():
    with enable_x64():
        sim = Simulation(freq_max=15e9, domain=(.024, .012, .012), dx=.001, boundary="pec",
                         stencil_order=4, precision="float64")
        sim.add_source((.006, .006, .006), "ez", waveform=PULSE)
        sim.add_probe((.018, .006, .006), "ez")
        layer = np.zeros(sim._build_grid().shape)
        layer[12] = 1.

        def behind(level):
            return sim.forward(n_steps=600, pec_occupancy_override=level * jnp.asarray(layer),
                               skip_preflight=True).time_series[:, 0]

        def energy(level):
            return jnp.sum(behind(level) ** 2)

        assert np.all(np.asarray(behind(1.)) == 0)
        reverse = float(jax.grad(energy)(.4))
        central = float((energy(.4 + 1e-5) - energy(.4 - 1e-5)) / 2e-5)
    assert abs(reverse - central) <= 1e-6 * abs(central)
