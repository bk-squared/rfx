"""Inductors and series elements on edges smoothed with the full tensor stay passive and reciprocal.

The current of a solved element enters the field through the symmetric matrix that the curl enters
through. So a source and a receiver can change places, and a lossless element cannot feed the field.
"""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx import CustomWaveform, Cylinder, GaussianPulse, Simulation, Sphere
from rfx.boundaries.spec import BoundarySpec
from rfx.errors import RfxUnsupported
from tests._x64_compat import enable_x64

ELEMENTS = {
    "inductor": dict(L=3e-9, topology="parallel"),
    "parallel RLC": dict(R=400., L=3e-9, C=.1e-12, topology="parallel"),
    "series RL": dict(R=30., L=3e-9, topology="series"),
    "series RC": dict(R=30., C=.2e-12, topology="series"),
}
WIDTHS = np.array([1., 1., .9, 1.1, 1., .8, 1., 1.2, 1., 1., 1.1, .9, 1., 1.])


def box(elements, *, graded=False, eps_r=6.):
    """A closed box of 14 cells with a dielectric sphere; elements by cell and component."""
    dx = .001
    sim = Simulation(domain=(.014,) * 3, dx=dx, freq_max=9e9, boundary="pec", precision="float64",
                     **(dict(dx_profile=WIDTHS * dx) if graded else {}))
    sim.add_material("m", eps_r=eps_r)
    sim.add(Sphere((.007,) * 3, .00332), material="m")
    grid = sim._build_nonuniform_grid() if graded else sim._build_grid()
    at = lambda cell: tuple(float(grid.node_of(axis, index)) for axis, index in enumerate(cell))
    for cell, component, values in elements:
        sim.add_lumped_rlc(at(cell), component, **values)
    return sim, at, float(grid.dt)


def response(element, drive, read, *, graded=False, entry="forward", henry=None, steps=900):
    sim, at, dt = box([((9, 9, 7), "ex", ELEMENTS[element])] if element else [], graded=graded)
    sim.add_source(at(drive[0]), drive[1], amplitude_kind="current", waveform=CustomWaveform(
        lambda t: 1e-9 * jnp.where(t < 2.5 * dt, 1., jnp.where(t < 5.5 * dt, -1., 0.))))
    sim.add_probe(at(read[0]), read[1])
    extra = {} if henry is None else dict(rlc_values_override={0: {"L": henry}})
    return getattr(sim, entry)(n_steps=steps, subpixel_smoothing="full_tensor", skip_preflight=True, **extra).time_series[:, 0]


PLACES = ((11, 11, 7), "ey"), ((2, 9, 4), "ex")


@pytest.mark.parametrize("entry", ["run", "forward"])
@pytest.mark.parametrize("graded", [False, True], ids=["uniform", "graded"])
@pytest.mark.parametrize("element", ELEMENTS)
def test_source_and_receiver_change_places(element, graded, entry):
    with enable_x64():
        there, back = (np.asarray(response(element, *pair, graded=graded, entry=entry)) for pair in (PLACES, PLACES[::-1]))
        assert np.abs(there).max() > 0
        assert np.abs(there - back).max() < 1e-10 * np.abs(there).max()


def test_gradient_in_the_inductance_agrees_when_the_places_change():
    with enable_x64():
        energy = lambda henry, pair: 1e12 * jnp.sum(response("inductor", *pair, henry=henry) ** 2)
        slopes = [float(jax.grad(energy)(3e-9, pair)) for pair in (PLACES, PLACES[::-1])]
        assert slopes[0] != 0 and slopes[0] == pytest.approx(slopes[1], rel=1e-8)


@pytest.mark.parametrize("ohm", [0., 10.])
def test_an_inductor_at_a_dielectric_face_does_not_feed_the_cavity(ohm):
    """2 nH, alone or behind 10 ohm, beside a dielectric rod in a closed box: after one impulse the level stays."""
    with enable_x64():
        dx = .001
        sim = Simulation(domain=(20 * dx, 15 * dx, dx), dx=dx, precision="float64", freq_max=8e9,
                         boundary=BoundarySpec(x="pec", y="pec", z="periodic"))
        sim.add_material("rod", eps_r=8.)
        sim.add(Cylinder((.0087, .0079, 0.), .0042, dx, "z"), material="rod")
        sim.add_lumped_rlc((6 * dx, 4 * dx, 0.), "ey", L=2e-9, **(dict(R=ohm, topology="series") if ohm else dict(topology="parallel")))
        sim.add_source((16 * dx, 4 * dx, 0.), "ex", amplitude_kind="field", waveform=lambda t: jnp.where(t < 1e-13, 1., 0.))
        sim.add_probe((3 * dx, 11 * dx, 0.), "ey")
        record = np.asarray(sim.run(n_steps=12000, subpixel_smoothing="full_tensor", skip_preflight=True).time_series)[6000:, 0]
        level = np.sqrt(np.mean(record.reshape(3, -1) ** 2, axis=1))
        assert 0 < level.max() < 1.1 * level[0], level


def test_two_solved_elements_on_coupled_edges_are_refused():
    with enable_x64():
        pair = lambda other, **eps: box([((9, 9, 7), "ex", ELEMENTS["inductor"]), (*other, ELEMENTS["series RL"])], **eps)[0]
        run = lambda sim: sim.run(n_steps=2, subpixel_smoothing="full_tensor", skip_preflight=True)
        with pytest.raises(RfxUnsupported, match="ey edge of cell"):
            run(pair(((9, 9, 7), "ey")))
        run(pair(((11, 9, 7), "ey")))
        run(pair(((9, 9, 7), "ey"), eps_r=1.))


FACE, AIR = ((9, 9, 7), "ex"), ((2, 9, 4), "ex")


@pytest.mark.parametrize("entry", ["run", "forward"])
@pytest.mark.parametrize("graded", [False, True], ids=["uniform", "graded"])
@pytest.mark.parametrize("element", [None, "series RL"])
def test_a_current_at_the_dielectric_face_and_a_receiver_change_places(element, graded, entry):
    """The current stands on an edge the tensor couples, and with an element on the edge the element also takes its part."""
    with enable_x64():
        there, back = (np.asarray(response(element, *pair, graded=graded, entry=entry)) for pair in ((FACE, AIR), (AIR, FACE)))
        assert np.abs(there).max() > 0
        assert np.abs(there - back).max() < 1e-10 * np.abs(there).max()


@pytest.mark.parametrize("graded", [False, True], ids=["uniform", "graded"])
def test_a_driven_port_at_the_dielectric_face_and_one_in_air_change_places(graded):
    """Two equal ports: each reads the same voltage, field times edge length, when the other is driven."""
    with enable_x64():
        read = []
        for driven in (0, 1):
            sim, at, _ = box([], graded=graded)
            for n, (cell, component) in enumerate((FACE, AIR)):
                sim.add_port(at(cell), component, impedance=50., excite=n == driven, waveform=GaussianPulse(f0=5e9, bandwidth=.8))
            other, component = (FACE, AIR)[1 - driven]
            sim.add_probe(at(other), component)
            length = at((other[0] + 1, *other[1:]))[0] - at(other)[0]
            read.append(length * np.asarray(
                sim.run(n_steps=900, subpixel_smoothing="full_tensor", skip_preflight=True).time_series)[:, 0])
        there, back = read
        assert np.abs(there).max() > 0
        assert np.abs(there - back).max() < 1e-10 * np.abs(there).max()


@pytest.mark.parametrize("graded", [False, True], ids=["uniform", "graded"])
def test_a_field_source_sets_its_own_edge_only(graded):
    """After the first step a current has moved the coupled edges too, a source declared as a field has not."""
    with enable_x64():
        first = {}
        for kind, size in (("field", 1.), ("current", 1e-9)):
            sim, at, dt = box([], graded=graded)
            sim.add_source(at(FACE[0]), "ex", amplitude_kind=kind, waveform=lambda t, size=size: size * jnp.where(t < .5 * dt, 1., 0.))
            for component in ("ex", "ey", "ez"):
                sim.add_probe(at(FACE[0]), component)
            first[kind] = np.asarray(sim.run(n_steps=1, subpixel_smoothing="full_tensor", skip_preflight=True).time_series)[0]
        np.testing.assert_allclose(first["field"], [1., 0., 0.], atol=1e-14)
        assert np.abs(first["current"][1:]).max() > 1e-3 * abs(first["current"][0]) > 0
