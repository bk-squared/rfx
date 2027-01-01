"""A current source on the edge of a solved lumped element drives the element too.

From rest, a current moment M on an edge of length d and dual area A gives after one step
E = (M / (d A)) / (eps / dt + sigma / 2 + d / (2 A Z)), where Z is the element's impedance
over one step: R + 2 L / dt + dt / (2 C) in series, 2 L / dt for an inductor beside the
folded R and C. The element and its edge are one linear reciprocal circuit, so the source
and the receiver can also change places. A Debye pole answers the field a step ends with, so it
adds eps0 delta_eps / (2 tau + dt) to the conductance that the source and the element share.
"""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx import Box, CustomWaveform, DebyePole, Simulation
from tests._multi_device_scene import host_devices
from tests._x64_compat import enable_x64

EPS_0 = 8.8541878128e-12
MOMENT = 1e-9
ELEMENTS = {
    "series RLC": dict(R=25., L=.8e-9, C=.4e-12, topology="series"),
    "series RC": dict(R=15., C=.5e-12, topology="series"),
    "inductor": dict(L=1e-9, topology="series"),
    "parallel RLC": dict(R=80., L=1e-9, C=.2e-12, topology="parallel"),
}
POLE = DebyePole(delta_eps=30., tau=8.3e-12)
WIDTHS = np.array([1., 1., .8, 1.2, .9, 1.1, 1., 1.])


def scene(element, waveform, drive, read, *, dx=.002, graded=False, component="ex", precision="float64",
          poles=None):
    widths = dict(dx_profile=WIDTHS * dx) if graded else {}
    sim = Simulation(domain=(8 * dx, 6 * dx, 5 * dx), dx=dx, freq_max=6e9, boundary="pec", precision=precision, **widths)
    sim.add_material("lossy", eps_r=2.25, sigma=.75, debye_poles=poles)
    sim.add(Box((0.,) * 3, (8 * dx, 6 * dx, 5 * dx)), material="lossy")
    grid = sim._build_nonuniform_grid() if graded else sim._build_grid()
    at = lambda cell: tuple(float(grid.node_of(axis, index)) for axis, index in enumerate(cell))
    sim.add_lumped_rlc(at((3, 2, 2)), component, **ELEMENTS[element])
    sim.add_source(at(drive), component, waveform=CustomWaveform(waveform), amplitude_kind="current")
    sim.add_probe(at(read), component)
    return sim, grid


def first_field(element, dt, d, area, poles=None):
    part = ELEMENTS[element]
    conductance = .75 / 2 + 2.25 * EPS_0 / dt + sum(EPS_0 * p.delta_eps / (2 * p.tau + dt) for p in poles or ())
    if part["topology"] == "parallel":
        conductance += d / area * (1 / (2 * part["R"]) + part["C"] / dt)
        impedance = 2 * part["L"] / dt
    else:
        impedance = part.get("R", 0.) + 2 * part.get("L", 0.) / dt + (dt / (2 * part["C"]) if "C" in part else 0.)
    return MOMENT / (d * area) / (conductance + d / (2 * area * impedance))


@pytest.mark.parametrize("poles", [None, [POLE]], ids=["plain", "debye"])
@pytest.mark.parametrize("entry", ["run", "forward"])
@pytest.mark.parametrize("graded", [False, True], ids=["uniform", "graded"])
@pytest.mark.parametrize("element", ELEMENTS)
def test_first_step_from_rest(element, graded, entry, poles):
    with enable_x64():
        for component in ("ex", "ey", "ez"):
            for dx in (.002, .0015, .001):
                sim, grid = scene(element, lambda t: MOMENT * jnp.ones_like(t), (3, 2, 2), (3, 2, 2),
                                  dx=dx, graded=graded, component=component, poles=poles)
                width, dual = (WIDTHS[3] * dx, (WIDTHS[2] + WIDTHS[3]) / 2 * dx) if graded else (dx, dx)
                d, area = (width, dx * dx) if component == "ex" else (dx, dx * dual)
                got = float(getattr(sim, entry)(n_steps=1, skip_preflight=True).time_series[0, 0])
                assert got == pytest.approx(first_field(element, float(grid.dt), d, area, poles), rel=1e-6), (component, dx)


@pytest.mark.parametrize("graded", [False, True], ids=["uniform", "graded"])
def test_a_steady_current_in_water_meets_the_declared_resistance(graded):
    """50 ohm with 1 nH beside a constant current source: once settled, the element carries all of it."""
    mesh = dict(dz_profile=np.full(6, 1e-3)) if graded else {}
    sim = Simulation(freq_max=2.5e9, domain=(6e-3,) * 3, dx=1e-3, boundary="pec", **mesh)
    sim.add(Box((-1.,) * 3, (1.,) * 3), material="water_20c")
    sim.add_lumped_rlc((3e-3,) * 3, "ez", R=50., L=1e-9, topology="series")
    sim.add_source((3e-3,) * 3, "ez", amplitude_kind="current", waveform=lambda t: MOMENT * jnp.ones_like(t))
    sim.add_probe((3e-3,) * 3, "ez")
    field = float(sim.run(n_steps=4000).time_series[-1, 0])
    assert field == pytest.approx(50. * MOMENT / 1e-3 ** 2, rel=1e-3)


@pytest.mark.parametrize("element", ["series RLC", "series RC", "parallel RLC"])
def test_first_step_derivative_in_the_resistance(element):
    with enable_x64():
        sim, grid = scene(element, lambda t: MOMENT * jnp.ones_like(t), (3, 2, 2), (3, 2, 2))
        value = lambda r: sim.forward(n_steps=1, skip_preflight=True, rlc_values_override={0: {"R": r}}).time_series[0, 0]
        part, dt, d = ELEMENTS[element], float(grid.dt), .002
        solved = 2 * part.get("L", 0.) / dt + (dt / (2 * part["C"]) if "C" in part else 0.)
        slope = (1 / (2 * d * part["R"] ** 2) if part["topology"] == "parallel" else 1 / (2 * d * (part["R"] + solved) ** 2))
        field = first_field(element, dt, d, d * d)
        assert float(jax.grad(value)(part["R"])) == pytest.approx(field ** 2 * d ** 3 / MOMENT * slope, rel=1e-6)


def spectrum(params, element, drive, read, steps, graded):
    sim, grid = scene(element, lambda t: MOMENT * jnp.where(t < 2e-12, 1., jnp.where(t < 5.7e-12, -1., 0.)),
                      drive, read, graded=graded)
    override = {} if graded else dict(rlc_values_override={0: {"R": ELEMENTS[element]["R"] * jnp.exp(params)}})
    record = sim.forward(n_steps=steps, skip_preflight=True, **override).time_series[:, 0]
    phase = jnp.exp(-2j * jnp.pi * jnp.asarray([1.5e9, 2.75e9, 4e9])[:, None] * grid.dt * (1 + jnp.arange(steps)))
    return phase @ record


@pytest.mark.parametrize("graded", [False, True], ids=["uniform", "graded"])
def test_source_and_receiver_change_places(graded):
    with enable_x64():
        a, b = (3, 2, 2), (3, 4, 3)
        there, back = (spectrum(0., "series RLC", *pair, 1600, graded) for pair in ((a, b), (b, a)))
        np.testing.assert_allclose(there, back, rtol=1e-10)
        if not graded:
            power = lambda p, pair: jnp.log(jnp.abs(spectrum(p, "series RLC", *pair, 1600, graded)) ** 2)
            slopes = [jax.jacrev(power)(0., pair) for pair in ((a, b), (b, a))]
            assert np.abs(slopes[0]).max() > 1e-3
            np.testing.assert_allclose(*slopes, atol=1e-9)


@pytest.mark.distributed
@pytest.mark.parametrize("poles", [None, [POLE]], ids=["plain", "debye"])
@pytest.mark.parametrize("graded", [False, True], ids=["uniform", "graded"])
def test_first_step_on_two_devices(graded, poles):
    devices = host_devices(2)
    sim, grid = scene("series RLC", lambda t: MOMENT * jnp.ones_like(t), (3, 2, 2), (3, 2, 2),
                      graded=graded, precision="float32", poles=poles)
    width = (WIDTHS[3] if graded else 1.) * .002
    got = float(sim.run(n_steps=1, devices=devices, skip_preflight=True).time_series[0, 0])
    assert got == pytest.approx(first_field("series RLC", float(grid.dt), width, .002 ** 2, poles), rel=1e-5)
