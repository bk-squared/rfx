"""``slab_coefficients`` under an oblique Bloch wave against the complex Airy solution at the angle of each bin."""

from functools import lru_cache

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import rfx
from rfx.grid import C0

EPS_0 = 8.8541878128e-12
EPS_R, SIGMA, THICKNESS, F0 = 2.2, 1e-3, 10e-3, 10.73e9
FACES = (30e-3, 30e-3 + THICKNESS)
PLANES = {"low": 20e-3, "high": 52e-3}
FREQS = np.arange(7.4e9, 14.01e9, .2e9)
FORWARD, BACKWARD = ({"reflected": a, "transmitted": b, "faces": FACES} for a, b in (("low", "high"), ("high", "low")))


def airy(polarization, eps_r=EPS_R):
    """T over the empty cell and R of the E component along the slab, at 30 degrees at F0."""
    sine = .5 * F0 / FREQS
    k0 = 2 * np.pi * FREQS / C0
    eps = eps_r - 1j * SIGMA / (2 * np.pi * FREQS * EPS_0)
    air, slab = np.sqrt(1 - sine ** 2), np.sqrt(eps - sine ** 2)
    outside, inside = (air, slab / eps) if polarization == "p" else (1 / air, 1 / slab)
    r = (inside - outside) / (inside + outside)
    q = np.exp(-1j * k0 * slab * THICKNESS)
    turns = 1 - (r * q) ** 2
    return (1 - r ** 2) * q / turns * np.exp(1j * k0 * air * THICKNESS), r * (1 - q ** 2) / turns


def scene(slab, polarization="ez", dx=1e-3, angle=30., direction="+x", component=None, freqs=FREQS, phi=0.):
    width = 2 * dx
    sim = rfx.Simulation(freq_max=14e9, domain=(70e-3, width, width), dx=dx, cpml_layers=round(20e-3 / dx),
                         boundary=dict(x="cpml", y="periodic", z="periodic"))
    if slab:
        sim.add_material("slab", eps_r=EPS_R, sigma=SIGMA)
        sim.add(rfx.Box((FACES[0], 0., 0.), (FACES[1], width, width)), material="slab")
    sim.add_tfsf_source(f0=F0, bandwidth=.148, polarization=polarization, angle_deg=angle, phi_deg=phi,
                        direction=direction)
    component = component or {"p": "ey", "s": "ez"}.get(polarization, polarization)
    for name, x in PLANES.items():
        sim.add_dft_plane_probe(axis="x", coordinate=x, component=component, freqs=jnp.asarray(freqs), name=name)
        sim.add_probe((x, 0., 0.), component)
    return sim


def steps(sim):
    return int(np.ceil(10e-9 / float(sim._build_grid().dt)))


@lru_cache(maxsize=None)
def pair(polarization, dx=1e-3, angle=30., direction="+x"):
    runs = []
    for slab in (True, False):
        sim = scene(slab, polarization, dx, angle, direction)
        runs.append(sim.run(n_steps=steps(sim), skip_preflight=True))
        assert runs[-1].settling_witness["status"] == "pass", runs[-1].settling_witness["reason"]
    return runs


@pytest.mark.parametrize("polarization", ["ez", "p"])
def test_both_coefficients_converge_to_airy_at_each_bins_angle(polarization):
    """Measured at 1 and 0.5 mm: T 0.0182 and 0.0045, R 0.0101 and 0.0025. TE and TM differ by up to 0.15 in T and 0.38 in R."""
    want = airy(polarization)
    errors = []
    for dx in (1e-3, .5e-3):
        out = rfx.slab_coefficients(*pair(polarization, dx), **FORWARD)
        errors.append([np.max(np.abs(np.asarray(got) - ref)) for got, ref in zip(out[1:3], want)])
    assert np.all(np.array(errors[1]) < np.array(errors[0]) / 3) and np.max(errors[1]) < 6e-3, errors


@pytest.mark.parametrize("angle,direction,ends", [(-30., "+x", FORWARD), (30., "-x", BACKWARD)])
def test_the_angle_keeps_its_declared_sign(angle, direction, ends):
    first = rfx.slab_coefficients(*pair("p"), **FORWARD)
    other = rfx.slab_coefficients(*pair("p", angle=angle, direction=direction), **ends)
    np.testing.assert_allclose(other.angle_deg, np.degrees(np.arcsin(np.sign(angle) * .5 * F0 / FREQS)), atol=1e-3)
    for a, b in zip(first[1:3], other[1:3]):
        np.testing.assert_allclose(a, b, atol=1e-4, rtol=0.)


def test_te_in_the_xz_plane_is_te_in_the_xy_plane():
    for a, b in zip(rfx.slab_coefficients(*pair("ez"), **FORWARD)[1:3],
                    rfx.slab_coefficients(*pair("ey"), **FORWARD)[1:3]):
        np.testing.assert_allclose(a, b, atol=1e-4, rtol=0.)


@pytest.mark.parametrize("polarization", ["ez", "p"])
def test_the_gradient_of_both_coefficients_follows_airy(polarization):
    dx = .5e-3
    full, empty = scene(True, polarization, dx), scene(False, polarization, dx)
    n = steps(full)
    reference = empty.forward(n_steps=n, skip_preflight=True)
    eps = full._assemble_materials(full._build_grid())[0].eps_r

    def both(scale):
        out = rfx.slab_coefficients(full.forward(eps_override=jnp.where(eps > 1.5, eps * scale, eps), n_steps=n,
                                                 skip_preflight=True), reference, **FORWARD)
        return out.transmission, out.reflection

    slopes = jax.jvp(both, (jnp.float32(1.),), (jnp.float32(1.),))[1]
    for slope, high, low in zip(slopes, *(airy(polarization, EPS_R * (1 + s)) for s in (1e-3, -1e-3))):
        want = (high - low) / 2e-3
        assert np.max(np.abs(np.asarray(slope) - want)) < .02 * np.max(np.abs(want))


def short(**options):
    return scene(False, **options).run(n_steps=40, skip_preflight=True)


def test_what_the_reader_cannot_read_is_refused():
    turned = short(polarization="p", phi=25.)
    with pytest.raises(NotImplementedError, match="takes phi_deg=0 only"):
        rfx.slab_coefficients(turned, turned, **FORWARD)
    low = short(freqs=np.array([5e9, 10e9]))
    with pytest.raises(ValueError, match="at 5 GHz the wave runs along the slab or decays.*above 5.365 GHz"):
        rfx.slab_coefficients(low, low, **FORWARD)
    just_below = short(freqs=np.array([5.364e9, 10e9]))
    with pytest.raises(ValueError, match="at 5.364 GHz the wave runs along the slab or decays"):
        rfx.slab_coefficients(just_below, just_below, **FORWARD)
    with pytest.raises(ValueError, match="tilt is"):
        rfx.slab_coefficients(short(angle=31.), short(), **FORWARD)
    crossed = short(polarization="p", component="ez")
    with pytest.raises(ValueError, match="not one plane wave"):
        rfx.slab_coefficients(crossed, crossed, **FORWARD)


def test_a_traced_angle_is_refused():
    sim, reference = scene(True), scene(False).forward(n_steps=40, skip_preflight=True)

    def transmission(angle):
        out = sim.forward(n_steps=40, skip_preflight=True, tfsf_angle_override=angle)
        return rfx.slab_coefficients(out, reference, **FORWARD).transmission

    with pytest.raises(NotImplementedError, match="this one is traced"):
        jax.jvp(transmission, (jnp.float32(30.),), (jnp.float32(1.),))
