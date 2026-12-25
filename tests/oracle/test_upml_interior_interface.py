"""Internal interfaces, with the pad outside the domain of dependence."""

import jax.numpy as jnp
import numpy as np
import pytest

from rfx import Box, Simulation
from rfx.boundaries.spec import BoundarySpec
from rfx.boundaries.upml import init_upml
from rfx.core.yee import MaterialArrays
from rfx.grid import Grid


C = 299792458.
EPS0 = 8.8541878128e-12


@pytest.mark.parametrize("entry", ["run", "forward"])
@pytest.mark.parametrize("eps, sigma", [(4., 0.), (1., 1.)])
def test_return_to_air_through_one_interface_edge(entry, eps, sigma):
    """The diagonal of the squared vacuum curl-curl stencil is 4² + 12."""
    h = .001
    sim = Simulation(domain=(.008, .008, .060), dx=h, freq_max=6e9, cpml_layers=12,
                     boundary=BoundarySpec(x="periodic", y="periodic", z="upml"))
    sim.add_material("layer", eps_r=eps, sigma=sigma)
    sim.add(Box((0., 0., .024), (.008, .008, .036)), material="layer")
    for z in (.023, .037):
        point = (.004, .004, z)
        sim.add_source(point, "ex", amplitude_kind="field",
                       waveform=lambda t: jnp.where(t == 0., 1., 0.))
        sim.add_probe(point, "ex")
    result = (sim.run(n_steps=6, compute_s_params=False) if entry == "run"
              else sim.forward(n_steps=6))
    traces = np.asarray(result.time_series)
    dt = float(result.dt)
    q = (C * dt / h) ** 2
    mass = (1 + eps) / 2 + sigma * dt / (4 * EPS0)
    third = 1 - 12 * q + q**2 * (27 + 1 / mass)
    tol = 9 * np.spacing(np.float32(1.))
    assert traces.shape == (6, 2)
    assert np.isfinite(traces).all()
    np.testing.assert_allclose(traces[:, 0], traces[:, 1], atol=tol, rtol=0.)
    for values in traces.T:
        np.testing.assert_allclose(values[:3], [1., 1 - 4*q, third], atol=tol, rtol=0.)


def _reflection(kernel, normal, node, sign, pitch, phase, k_air, k_layer):
    """Eliminate H from two Faraday rows and solve the shared Ampere row.

    One step multiplies E and the staggered H by phase. The coordinate
    increases from air to layer, so reversing it changes both curl signs.
    """
    e = "e" + "xyz"[(normal + 1) % 3]
    b = "h" + "xyz"[(normal + 2) % 3]

    def read(name, index):
        site = [0, 0, 0]
        site[normal] = index
        return float(getattr(kernel, name)[tuple(site)])

    def faraday(index):
        return read("db_" + b, index) / (phase - read("da_" + b, index))

    left = faraday(node - int(sign > 0))
    right = faraday(node - int(sign < 0))
    ca, cb = read("ca_" + e, node), read("cb_" + e, node)

    def residual(r):
        before = np.exp(1j * k_air) + r * np.exp(-1j * k_air)
        interface = 1 + r
        after = interface * np.exp(-1j * k_layer)
        jump = right * (after - interface) - left * (interface - before)
        return (phase - ca) * interface - phase * cb * jump / pitch**2

    incident = residual(0.)
    return -incident / (residual(1.) - incident)


@pytest.mark.parametrize("normal", range(3))
def test_centered_matched_interface_on_both_faces(normal):
    """The discrete mismatch is real, even under reflection and quadratic in h."""
    freq = np.linspace(4e9, 6e9, 41)
    axis = "xyz"[normal]
    previous = None
    for h in (.00075, .00060, .000375):
        domain = [.003] * 3
        domain[normal] = .012
        grid = Grid(freq_max=6e9, domain=tuple(domain), dx=h, cpml_layers=4,
                    cpml_axes=axis, periodic_axes="xyz".replace(axis, ""))
        lo, hi = (grid.index_of(axis, x) for x in (.003, .009))
        np.testing.assert_allclose([grid.node_of(axis, i) for i in (lo, hi)],
                                   [.003, .009], atol=1e-12, rtol=0.)
        block = [slice(None)] * 3
        block[normal] = slice(lo, hi)
        values = jnp.ones(grid.shape, dtype=jnp.float32).at[tuple(block)].set(4.)
        mats = MaterialArrays(values, jnp.zeros_like(values), values)
        kernel = init_upml(grid, mats, axes=axis)
        phase = np.exp(2j * np.pi * freq * grid.dt)
        u = np.sin(np.pi * freq * grid.dt) / (C * grid.dt / h)
        c1, c2 = np.sqrt(1 - u**2), np.sqrt(1 - 16*u**2)
        expected = (c1 - c2) / (c1 + c2)
        curves = np.stack([
            _reflection(kernel, normal, i, sign, h, phase,
                        2 * np.arcsin(u), 2 * np.arcsin(4*u))
            for i, sign in ((lo, 1), (hi, -1))
        ])
        for curve in curves:
            np.testing.assert_allclose(curve, expected, rtol=0., atol=2e-6)
        if previous is not None:
            assert np.all(np.abs(curves) < np.abs(previous))
        previous = curves
