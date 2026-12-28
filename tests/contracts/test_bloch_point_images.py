"""The storage index of a Bloch sample repeats, its physical phase advances."""
from collections import namedtuple
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx import Simulation
from rfx.grid import Grid
from rfx.measurement.oblique import reconstruct_oblique_physical
from rfx.simulation import make_probe


@pytest.mark.parametrize("axis,component", [("y", "ez"), ("z", "ey")])
@pytest.mark.parametrize("turn", [-1, 0, 1])
def test_image_quadrature(axis, component, turn):
    h = .002
    length = 8*h
    grid = Grid(freq_max=8e9, domain=(.08, length, length), dx=h,
                cpml_layers=8, periodic_axes="yz")
    positions = [(.04, u, h) if axis == "y" else (.04, h, u)
                 for u in (length, 0., length-h/4)]
    probes = [make_probe(grid, p, component) for p in positions]
    cfg = SimpleNamespace(transverse_axis=axis, k_transverse=turn*np.pi/(2*length), azimuth=None)
    data = jnp.array([[1+2j]*3, [-4+3j]*3])
    raw = namedtuple("Raw", "state time_series dft_planes")(None, data, None)
    physical = reconstruct_oblique_physical(raw, cfg, grid, probes)
    origin = np.array([1., -4.])
    image = turn*np.array([2., 3.]) if turn else origin
    np.testing.assert_allclose(physical.time_series, np.stack([image, origin, image], axis=1),
                               atol=2e-6, rtol=0.)


def _vacuum(component, theta, n, wavelengths):
    wave = .048
    h = wave/n
    span = wavelengths*wave
    shape = (span, wave/4) if component == "ez" else (wave/4, span)
    sim = Simulation(freq_max=8e9, domain=(2*wave, *shape), dx=h, cpml_layers=10,
                     boundary={"x": "cpml", "y": "periodic", "z": "periodic"})
    sim.add_tfsf_source(f0=299792458./wave, bandwidth=.14, angle_deg=theta,
                        method="bloch", polarization=component)
    for u in (0., span/4, span-h, span-h/2, span-h/4, span):
        pos = (wave, u, wave/8) if component == "ez" else (wave, wave/8, u)
        sim.add_probe(pos, component)
    grid = sim.freeze_mesh()
    assert grid.shape[1 if component == "ez" else 2] == n*wavelengths
    return sim


@pytest.mark.parametrize("component,theta,n", [
    ("ez", 30., 16), ("ey", -30., 16), ("ez", -30., 24), ("ey", 30., 24),
    ("ez", 30., 32), ("ey", -30., 32), ("ez", 0., 16),
])
def test_periodic_endpoints_in_both_entries(component, theta, n):
    sim = _vacuum(component, theta, n, 1)
    run = sim.run(n_steps=55*n, compute_s_params=False)
    forward = sim.forward(n_steps=55*n, checkpoint=False)
    scale = np.max(np.abs(np.asarray(run.time_series)[:, 0]))
    assert np.isfinite(scale) and scale > 0.
    for result in (run, forward):
        low, _, last, tie, near, high = np.asarray(result.time_series).T
        target = -low if theta else low
        np.testing.assert_allclose(tie, last, atol=2e-5*scale, rtol=0.)
        np.testing.assert_allclose(near, target, atol=2e-5*scale, rtol=0.)
        np.testing.assert_allclose(high, target, atol=2e-5*scale, rtol=0.)
    np.testing.assert_allclose(forward.time_series, run.time_series, atol=2e-5*scale, rtol=0.)


@pytest.mark.parametrize("component,theta", [("ez", 30.), ("ey", -30.)])
def test_angle_derivative_across_a_full_turn(component, theta):
    sim = _vacuum(component, theta, 16, 2)

    def fields(angle):
        return sim.forward(n_steps=880, tfsf_angle_override=angle,
                           checkpoint=False).time_series

    x, dx = jax.jvp(fields, (theta,), (1.,))
    reference = np.sign(theta)*4*np.pi*np.cos(np.pi/6)*np.pi/180*np.asarray(x[:, 1])
    observed = np.asarray(dx[:, -1] - dx[:, 0])
    norm = np.linalg.norm(reference)
    assert np.isfinite(norm) and norm > 0.
    assert np.linalg.norm(observed - reference) <= 1e-4*norm
