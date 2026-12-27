"""Material rows inside a ``boundary="upml"`` model: interior interfaces and magnetic walls."""

import jax.numpy as jnp
import numpy as np
import pytest

from rfx import Box, GaussianPulse, Simulation
from rfx.boundaries.spec import BoundarySpec


C = 299792458.
EPS0 = 8.8541878128e-12
MU0 = 1.25663706212e-6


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


@pytest.mark.parametrize("entry", ["run", "forward"])
@pytest.mark.parametrize("wall", "xyz")
def test_material_fills_the_edges_on_both_magnetic_walls(entry, wall):
    """One curl H step on a wall edge, whose outer H is the odd image of the inner one.

    Only the edge one cell inside the wall holds a field, so the wall edge reads
    2 (dt/h)^2 / (mu0 (eps0 eps_r + sigma dt / 2)) at the second sample.
    """
    h, eps, sigma = 1e-3, 5.5, 0.05
    axis = "xyz".index(wall)
    normal, along = (axis + 1) % 3, (axis + 2) % 3
    faces = dict.fromkeys("xyz", "periodic")
    faces[wall], faces["xyz"[normal]] = "pmc", "upml"
    size = [0.0] * 3
    size[axis], size[normal], size[along] = 0.008, 0.016, 0.002
    sim = Simulation(domain=tuple(size), dx=h, freq_max=10e9, cpml_layers=8,
                     boundary=BoundarySpec(**faces))
    sim.add_material("glass", eps_r=eps, sigma=sigma)
    sim.add(Box((0, 0, 0), tuple(size)), material="glass")
    component = "e" + "xyz"[along]

    def at(position):
        point = [0.0] * 3
        point[axis], point[normal] = position, size[normal] / 2
        return tuple(point)

    for position in (h, size[axis] - h):
        sim.add_source(at(position), component, amplitude_kind="field",
                       waveform=lambda t: jnp.where(t == 0.0, 1.0, 0.0))
    for position in (0.0, size[axis]):
        sim.add_probe(at(position), component)
    result = (sim.run(n_steps=2, compute_s_params=False) if entry == "run"
              else sim.forward(n_steps=2))
    dt = float(result.dt)
    expected = 2 * (dt / h) ** 2 / (MU0 * (EPS0 * eps + sigma * dt / 2))
    np.testing.assert_allclose(np.asarray(result.time_series)[1], expected,
                               atol=9 * np.spacing(np.float32(1.0)), rtol=0.0)


@pytest.mark.parametrize("dx", [1e-3, 0.5e-3, 0.25e-3])
def test_receivers_mirrored_between_magnetic_walls_agree(dx):
    """A uniform sheet between two magnetic walls has a mirror plane midway between them.

    Mirrored updates round in another order, so the bar grows with the running sum of the field.
    """
    lx, ly, lz = 0.010, 2 * dx, 0.040
    sim = Simulation(domain=(lx, ly, lz), dx=dx, cpml_layers=10, freq_max=10e9,
                     boundary=BoundarySpec(x="pmc", y="periodic", z="upml"))
    sim.add_material("glass", eps_r=5.5, sigma=0.05)
    sim.add(Box((0, 0, 0), (lx, ly, lz)), material="glass")
    for i in range(round(lx / dx) + 1):
        for j in range(2):
            sim.add_source((i * dx, j * dx, 0.010), "ey", amplitude_kind="field",
                           waveform=GaussianPulse(f0=5e9, bandwidth=0.8))
    for x in (0.0, 0.002, lx - 0.002, lx):
        sim.add_probe((x, 0.0, 0.028), "ey")
    steps = round(0.8e-9 / (0.99 * dx / (C * 3 ** 0.5)))
    traces = np.asarray(sim.run(n_steps=steps, skip_preflight=True).time_series)
    peak = np.abs(traces).max()
    assert peak > 1e-3
    tol = 1.2e-7 * np.cumsum(np.abs(traces).max(axis=1)) + 9 * np.spacing(np.float32(peak))
    assert np.all(np.abs(traces[:, 0] - traces[:, 3]) <= tol)
    assert np.all(np.abs(traces[:, 1] - traces[:, 2]) <= tol)
