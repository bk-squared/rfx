"""Finite-record checks of the signed Ez source and its reflected target."""

import jax.numpy as jnp
import numpy as np
from scipy.optimize import brentq

import rfx
from rfx.core.yee import MaterialArrays


def test_signed_incidence_in_vacuum():
    h, f, steps = .075/32, 4e9, 5120
    y = np.linspace(-.0375, .0375, 9)
    profiles = []
    for angle in (-30., 30.):
        sim = rfx.Simulation(freq_max=7e9, domain=(.1125, .15, .01875), dx=h,
                             boundary="cpml", cpml_layers=9)
        sim.add_tfsf_source(f0=f, bandwidth=.14, polarization="ez", angle_deg=angle,
                            method="methodB", waveform="modulated_gaussian", margin=6)
        for u in y:
            sim.add_probe((.05625, .075+u, .009375), "ez")
        result = sim.run(n_steps=steps, compute_s_params=False)
        assert result.grid.shape == (67, 83, 27)
        assert [result.grid.index_of("y", .075+u) for u in y] == list(range(25, 58, 4))
        dt = float(result.dt)
        ct, st = np.cos(np.radians(angle)), np.sin(np.radians(angle))
        rhs = (np.sin(np.pi*f*dt)*h/(299792458.*dt))**2
        k = brentq(lambda q: np.sin(q*ct*h/2)**2 + np.sin(q*st*h/2)**2 - rhs, 0., np.pi/h)
        expected = np.exp(-1j*k*y*st)
        traces = np.asarray(result.time_series)
        other = np.asarray(sim.forward(n_steps=steps).time_series)
        peak = np.max(np.abs(traces))
        assert np.isfinite(peak) and peak > 0
        np.testing.assert_allclose(other, traces, rtol=0, atol=9*np.spacing(np.float32(peak)))
        for record in (traces, other):
            w = np.exp(-2j*np.pi*f*np.arange(steps)*dt) @ record
            assert np.isfinite(w).all() and np.min(np.abs(w)) > 0
            shape = w/w[4]
            assert 20*np.log10(np.max(np.abs(w))/np.min(np.abs(w))) < .05
            assert np.max(np.abs(np.angle(shape/expected, deg=True))) < 1.
            assert np.max(np.abs(shape-expected)) < .02
        profiles.append(shape)
    np.testing.assert_allclose(profiles[0], profiles[1][::-1], rtol=0, atol=.02)


def test_mirrored_plate_main_lobe():
    h = .002
    grid = rfx.Grid(freq_max=9e9, domain=(.12, .18, .012), dx=h, cpml_layers=10,
                    cpml_axes="xy", periodic_axes="z")
    assert grid.shape == (81, 111, 6)
    i, j = grid.nx//2, grid.ny//2
    one = jnp.ones(grid.shape)
    metal = jnp.zeros_like(one).at[i, j-30:j+30, :].set(1.e7)
    freqs = np.linspace(4.8e9, 5.2e9, 5)
    levels = []
    for sign in (1, -1):
        sigma = metal if sign == 1 else metal[:, ::-1, :]
        phi = np.pi - sign*np.radians(np.arange(24., 37., 2.))
        result = rfx.compute_rcs(grid, MaterialArrays(one, sigma, one), 2400, f0=5e9,
                                 bandwidth=.65, theta_inc=sign*30., polarization="ez",
                                 theta_obs=np.array([np.pi/2]), phi_obs=np.sort(phi), freqs=freqs,
                                 cpml_layers=10, tfsf_margin=8, ntff_offset=2,
                                 subtract_incident_reference=True)
        curve = np.asarray(result.rcs_dbsm)[:, 0, :]
        assert curve.shape == (len(freqs), len(phi))
        assert np.all(np.isfinite(curve))
        assert np.all(np.asarray(result.rcs_linear)[:, 0, 3] > 0)
        levels.append(curve[:, ::-1] if sign == 1 else curve)
    np.testing.assert_allclose(levels[0], levels[1], rtol=0, atol=2.)
