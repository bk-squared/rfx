"""The derivative of a Drude map at zero density, against the discrete Drude equation.

A current pulse fills one edge in the first step. In the second step the
polarization of a pole at rest is eps_0 d (w dt)^2 E / (1 + gamma dt / 2), so the
normalized field below has the derivative -1 in the density d at that edge.
"""
import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx import Box, LorentzPoleMap, Simulation, drude_pole, drude_pole_map
from rfx.boundaries.spec import BoundarySpec
from tests._x64_compat import enable_x64

W = 2 * math.pi * 5e9


def second_field(d, declaration, graded, dx=.001, precision="float64"):
    widths = np.array([1., 1., 1., .8, 1.2, 1.]) * .001
    sim = Simulation(domain=(.006,) * 3, dx=dx, freq_max=6e9, boundary="pec", precision=precision,
                     **(dict(dx_profile=widths) if graded else {}))
    gamma = 0.
    if declaration == "scalar":
        pole = drude_pole(W, 0., density=d)
    elif declaration == "empty":
        pole = drude_pole_map(W, 0., density=lambda x, y, z: d + 0 * x)
    elif declaration == "si":
        pole = LorentzPoleMap(0., 0., lambda x, y, z: W ** 2 * d + 0 * x)
    else:
        gamma = 4 * W
        pole = drude_pole_map(W, lambda x, y, z: jnp.where(x > .005, 0., gamma),
                              density=lambda x, y, z: jnp.where(x > .005, 1., d))
    sim.add_material("plasma", eps_r=2., lorentz_poles=[pole])
    sim.add(Box((0.,) * 3, (.006,) * 3), material="plasma")
    sim.add_source((.003,) * 3, "ez", amplitude_kind="current",
                   waveform=lambda t: jnp.where(t == 0, 1.e-6, 0.))
    sim.add_probe((.003,) * 3, "ez")
    dt = sim.freeze_mesh().dt
    e = sim.forward(n_steps=2, skip_preflight=True).time_series[:, 0]
    return (e[1] / e[0]) * (1 + gamma * dt / 2) / ((W * dt) ** 2 / 2.)


@pytest.mark.parametrize("graded", [False, True], ids=["uniform", "graded"])
@pytest.mark.parametrize("declaration", ["scalar", "empty", "si", "partly_empty"])
def test_derivative_at_zero_density(declaration, graded):
    with enable_x64():
        f = lambda d: second_field(d, declaration, graded)
        assert float(jax.grad(f)(0.)) == pytest.approx(-1., abs=1e-6)
        assert float(jax.jvp(f, (0.,), (1.,))[1]) == pytest.approx(-1., abs=1e-6)


def test_derivative_at_zero_density_in_single_precision():
    assert float(jax.grad(lambda d: second_field(d, "si", False, precision="float32"))(0.)) == pytest.approx(-1., abs=1e-3)


@pytest.mark.parametrize("dx", [.00075, .0005])
def test_derivative_at_zero_density_on_finer_meshes(dx):
    with enable_x64():
        for declaration in ("empty", "partly_empty"):
            assert float(jax.grad(lambda d: second_field(d, declaration, False, dx))(0.)) == pytest.approx(-1., abs=1e-6)


def transmitted_slope(dx):
    """JVP at zero density of the field behind a 12 mm slab lit by a current sheet, and its closed form.

    To first order each layer of the slab carries eps_0 w^2 times the incident
    pulse convolved with exp(-gamma t) and radiates -Z_0 / 2 of it forward.
    """
    w, gamma, width, cell = 2 * math.pi * 12e9, 2 * math.pi * 1.5e9, 90e-12, .003
    pulse = lambda t, xp: xp.sin(math.pi * xp.clip(t / width, 0., 1.)) ** 4

    def field(d):
        sim = Simulation(freq_max=35e9, domain=(cell, cell, .120), dx=dx, precision="float64",
                         boundary=BoundarySpec(x="periodic", y="periodic", z="pec"))
        sim.add_material("film", eps_r=1., lorentz_poles=[
            drude_pole_map(w, gamma, density=lambda x, y, z: d + 0 * z)])
        sim.add(Box((0., 0., .054), (cell, cell, .066)), material="film")
        grid = sim.freeze_mesh()
        for i, j in np.ndindex(*grid.shape[:2]):
            sim.add_source((grid.node_of(0, i), grid.node_of(1, j), .042), "ex", amplitude_kind="current",
                           waveform=lambda t: 2 * dx ** 2 / 376.730313668 * pulse(t, jnp))
        sim.add_probe((0., 0., .078), "ex")
        steps = round(245e-12 / grid.dt)
        return sim.forward(n_steps=steps, skip_preflight=True).time_series[:, 0], (np.arange(steps) + .5) * grid.dt

    slope = np.asarray(jax.jvp(lambda d: field(d)[0], (0.,), (1.,))[1])
    times = field(0.)[1] - .036 / 299792458.
    fine = np.linspace(0., 245e-12, 20001)
    step = fine[1]
    inner = np.exp(gamma * fine) * pulse(fine, np)
    total = np.r_[0., np.cumsum((inner[1:] + inner[:-1]) / 2) * step] * np.exp(-gamma * fine)
    return slope, -.012 * w ** 2 / (2 * 299792458.) * np.interp(times, fine, total, left=0.)


def test_transmission_through_a_slab_filled_from_empty():
    with enable_x64():
        errors = []
        for dx in (.001, .00075, .0005):
            slope, exact = transmitted_slope(dx)
            errors.append(np.abs(slope - exact).max() / np.abs(exact).max())
    assert errors[0] < .01 and errors[0] > errors[1] > errors[2], errors
