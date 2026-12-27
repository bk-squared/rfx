"""Under ``kottke_pec`` a radius-0 PEC wire is realized on its own edges, as without smoothing."""

import jax.numpy as jnp
import numpy as np
import pytest

from rfx import GaussianPulse, PolylineWire, Simulation
from rfx.geometry.smoothing import compute_inv_eps_tensor_diag


@pytest.mark.parametrize("span", [(0.0, 3.5e-3), (0.5e-3, 4.5e-3), (0.5e-3, 6.5e-3), (2.0e-3, 9.0e-3)])
def test_filament_writes_no_inverse_permittivity_zero(span):
    sim = Simulation(freq_max=20e9, domain=(12e-3, 12e-3, 4e-3), dx=0.5e-3,
                     boundary="cpml", cpml_layers=8)
    grid = sim._build_grid()
    wire = PolylineWire(((6e-3, span[0], 2e-3), (6e-3, span[1], 2e-3)), radius=0.)
    bare = compute_inv_eps_tensor_diag(grid, [], [], dtype=jnp.float32)
    built = compute_inv_eps_tensor_diag(grid, [], [wire], dtype=jnp.float32)
    for component, reference in zip(built, bare):
        np.testing.assert_array_equal(np.asarray(component), np.asarray(reference))


def _dipole():
    length, n = 47.5e-3, 19
    dx = length / n
    lat = round(30e-3 / dx)
    sim = Simulation(freq_max=6e9, domain=(2 * lat * dx, 2 * lat * dx, (2 * lat + n) * dx),
                     dx=dx, boundary="cpml", cpml_layers=10)
    xc, z_lo = lat * dx, lat * dx
    z_port, z_hi = (lat + (n - 1) // 2) * dx, (lat + n) * dx
    sim.add(PolylineWire(((xc, xc, z_lo), (xc, xc, z_port)), radius=0.), material="pec")
    sim.add(PolylineWire(((xc, xc, z_port + dx), (xc, xc, z_hi)), radius=0.), material="pec")
    sim.add_port(position=(xc, xc, z_port), component="ez", impedance=50.0,
                 waveform=GaussianPulse(f0=3e9, bandwidth=0.8))
    return sim


def test_one_cell_gap_dipole_matches_no_smoothing():
    freqs = np.linspace(1.5e9, 4.5e9, 61)
    s11 = [np.asarray(_dipole().run(n_steps=600, compute_s_params=True, s_param_freqs=freqs,
                                    skip_preflight=True, **options).s_params)[0, 0]
           for options in ({}, {"subpixel_smoothing": "kottke_pec"})]
    assert np.max(np.abs(s11[1] - s11[0])) <= 1e-4 * np.max(np.abs(s11[0]))


def test_forward_holds_the_dipole_as_without_smoothing():
    records = []
    for options in ({}, {"subpixel_smoothing": "kottke_pec"}):
        sim = _dipole()
        sim.add_probe((45e-3, 30e-3, 53.75e-3), "ez")
        records.append(np.asarray(sim.forward(n_steps=600, skip_preflight=True, **options).time_series))
    assert np.max(np.abs(records[1] - records[0])) <= 1e-4 * np.max(np.abs(records[0]))
