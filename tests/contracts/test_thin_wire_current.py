"""A current moment on a radial edge of a round wire."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx import Box, DebyePole, PolylineWire, Simulation
from rfx.core.yee import EPS_0
from rfx.vmap_sweep import vmap_material_sweep
from tests.admission import solve


def _scene(eps, graded, poles, radius=50e-6):
    profile = .001 * np.r_[.9, 1.1, np.ones(10)] if graded else None
    sim = Simulation(8e9, (.012,) * 3, dx=.001, boundary="pec", snap="declared", dz_profile=profile)
    medium = dict(debye_poles=[DebyePole(delta_eps=4., tau=2e-12)]) if poles else {}
    sim.add_material("host", eps_r=eps, **medium)
    sim.add(Box((0.,) * 3, (.012,) * 3), material="host")
    sim.add(PolylineWire(((.006, .006, 0.), (.006, .006, .012)), radius), material="pec")
    point = (.0065, .006, .006)
    sim.add_source(point, "ex", amplitude_kind="current", waveform=lambda t: jnp.where(t < 1e-13, 1., 0.))
    sim.add_probe(point, "ex")
    return sim


def _expected(dt, eps, poles):
    radius = np.exp(-np.euler_gamma) * .001 / np.sqrt(8.)
    divisor = 1 + 2 / np.pi * np.log(radius / 50e-6)
    storage = eps + (4 * dt / (4e-12 + dt) if poles else 0.)
    return dt * divisor / (EPS_0 * storage * 1e-9)


@pytest.mark.parametrize("graded", [False, True])
@pytest.mark.parametrize("poles", [False, True])
@pytest.mark.parametrize("entry", ["R", "F", "R2", "F2", "jit", "vmap", "sweep"])
def test_first_ex_beside_wire(entry, graded, poles):
    suffix = "g" if graded else "u"
    sim = _scene(2., graded, poles)
    dt = sim._build_realized_grid().dt

    def first(eps):
        return solve(_scene(eps, graded, poles), "F" + suffix).time_series[0, 0]

    if entry == "sweep":
        actual = vmap_material_sweep(sim, "host.eps_r", [2., 4.], n_steps=2).time_series[:, 0, 0]
    elif entry == "vmap":
        actual = jax.vmap(first)(jnp.array([2., 4.]))
    elif entry == "jit":
        actual = jax.jit(first)(2.)
    else:
        actual = solve(sim, entry + suffix, skip_preflight=False).time_series[0, 0]
    eps = np.array([2., 4.]) if entry in ("sweep", "vmap") else 2.
    reference = _expected(dt, eps, poles)
    np.testing.assert_array_max_ulp(np.asarray(actual), np.float32(reference), maxulp=3)
    if entry in ("jit", "vmap", "sweep", "R2", "F2"):
        plain = np.array([first(float(e)) for e in np.atleast_1d(eps)], dtype=float)
        tolerance = 1.2e-7 * plain if poles else 9 * np.spacing(np.float32(plain))
        assert np.all(np.abs(np.asarray(actual, dtype=float) - plain) <= tolerance), (actual, plain)


@pytest.mark.parametrize("wire,eps", [(False, 4.4), (True, 3.8)])
def test_graded_debye_port_without_wire_correction(wire, eps):
    def record(value):
        sim = Simulation(10e9, (.008,) * 3, dx=.001, boundary="pec", snap="declared",
                         dz_profile=.001 * np.r_[.9, 1.1, np.ones(6)])
        sim.add_material("host", eps_r=value, debye_poles=[DebyePole(4., 2e-12)])
        sim.add(Box((0.,) * 3, (.008,) * 3), material="host")
        probe = (.004, .004, .0035)
        sim.add_port((.004, .004, .003) if wire else probe, "ez", impedance=50.,
                     waveform=lambda t: jnp.where(t == 0, 1., 0.), **({"extent": .002} if wire else {}))
        sim.add_probe(probe, "ez")
        return solve(sim, "Fg", n_steps=24).time_series[:, 0]

    plain = np.asarray(record(eps), dtype=float)
    compiled = np.asarray(jax.jit(record)(eps))
    assert plain[0] > 0.
    assert np.all(np.abs(compiled - plain) <= 1.2e-7 * np.cumsum(np.abs(plain)))


def test_debye_wire_field_record():
    def record(eps):
        sim = _scene(eps, False, True, radius=95e-6)
        return sim.forward(n_steps=24, checkpoint=False, skip_preflight=True).time_series[:, 0]

    plain = np.asarray(record(1.9), dtype=float)
    assert plain.shape == (24,) and plain[0] > 0.
    limit = 1.2e-7 * np.cumsum(np.abs(plain))
    for result in (jax.jit(record)(1.9), jax.jvp(record, (1.9,), (1.,))[0],
                   jax.vmap(record)(jnp.array([1.9, 3.]))[0]):
        assert np.all(np.abs(np.asarray(result) - plain) <= limit)


@pytest.mark.parametrize("radius,eps", [(90e-6, 5.513711452484131), (161e-6, 4.6243438720703125),
                                        (84e-6, 2.365389108657837)])
def test_lossy_pole_wire_current(radius, eps):
    from rfx import lorentz_pole

    debye, lorentz = DebyePole(4., 2e-12), lorentz_pole(1.2, 2 * np.pi * 17e9, 2e10)
    poles = {90e-6: dict(debye_poles=[debye]), 161e-6: dict(lorentz_poles=[lorentz]),
             84e-6: dict(debye_poles=[DebyePole(8.23, 1.52e-12)], lorentz_poles=[lorentz])}[radius]

    def record(value):
        sim = Simulation(8e9, (.012,) * 3, dx=.001, boundary="pec", snap="declared")
        sim.add_material("host", eps_r=value, sigma=.043 if radius == 84e-6 else .071, **poles)
        sim.add(Box((0.,) * 3, (.012,) * 3), material="host")
        sim.add(PolylineWire(((0., .006, .006), (.012, .006, .006)), radius), material="pec")
        edge = (.006, .0065, .006)
        sim.add_source(edge, "ey", amplitude_kind="current", waveform=lambda t: jnp.where(t == 0, 1., 0.))
        sim.add_probe(edge, "ey")
        return sim.forward(n_steps=24, checkpoint=False, skip_preflight=True).time_series[:, 0]

    plain = np.asarray(record(eps), dtype=float)
    limit = 1.2e-7 * np.cumsum(np.abs(plain))
    for result in (jax.jit(record)(eps), jax.jvp(record, (eps,), (1.,))[0],
                   jax.vmap(record)(jnp.array([eps, 2.]))[0]):
        assert np.all(np.abs(np.asarray(result) - plain) <= limit)


@pytest.mark.parametrize("wire", [False, True])
@pytest.mark.parametrize("eps,strength,mixed", [
    (1.2297368049621582, 1.7024718523025513, False), (4.601876735687256, 2.0487020015716553, True)])
def test_traced_pole_strength_gives_the_plain_record(eps, strength, mixed, wire):
    """Every product of the pole factors is rounded as in a plain call, with a wire beside the edge and without."""
    from rfx import lorentz_pole

    def record(value, delta):
        extra = dict(lorentz_poles=[lorentz_pole(1.2, 2 * np.pi * 17e9, 2e10)]) if mixed else {}
        sim = Simulation(8e9, (.012,) * 3, dx=.001, boundary="pec", snap="declared")
        sim.add_material("host", eps_r=value, sigma=.043, debye_poles=[DebyePole(delta, 1.52e-12)], **extra)
        sim.add(Box((0.,) * 3, (.012,) * 3), material="host")
        if wire:
            sim.add(PolylineWire(((0., .006, .006), (.012, .006, .006)), 84e-6), material="pec")
        edge = (.006, .0065, .006)
        sim.add_source(edge, "ey", amplitude_kind="current", waveform=lambda t: jnp.where(t == 0, 1., 0.))
        sim.add_probe(edge, "ey")
        return sim.forward(n_steps=5, checkpoint=False, skip_preflight=True).time_series[:, 0]

    plain = np.asarray(record(eps, strength), dtype=float)
    compiled = np.asarray(jax.jit(record)(eps, strength), dtype=float)
    assert compiled[0] == plain[0] > 0.
    assert np.all(np.abs(compiled - plain) <= .5 * 1.2e-7 * np.cumsum(np.abs(plain)))
