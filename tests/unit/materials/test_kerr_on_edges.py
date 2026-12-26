"""The Kerr law reads the finished values of each edge: at metal, on a surface, at a magnetic wall, on a cut edge.

Each structure is compared with one that must hold the same field, so a wrong value on one edge shows at full size.
"""
import jax.numpy as jnp
import numpy as np
import pytest

from rfx import Box, Simulation
from rfx.boundaries.spec import Boundary, BoundarySpec

MM = 1e-3
C0, ETA0 = 299792458.0, 376.730313668


def _pulse(t):
    return jnp.exp(-((t - .4e-9) / .12e-9) ** 2) * jnp.cos(2 * jnp.pi * 6e9 * (t - .4e-9))


def _plate_line(z, height=4 * MM, chi3=.3):
    """A wave along x with E along z, uniform over the height, in a line filled with one Kerr medium."""
    snap = {} if height == 4 * MM else dict(snap="declared")
    sim = Simulation(freq_max=15e9, domain=(80 * MM, 3 * MM, height), dx=MM, cpml_layers=10,
                     boundary=BoundarySpec(x="cpml", y="periodic", z=z), **snap)
    sim.add_material("medium", eps_r=2., chi3=chi3)
    sim.add(Box((-1, -1, -1), (1, 1, 1)), material="medium")
    for j in range(3):
        for k in range(4):
            sim.add_source((20 * MM, j * MM, (k + .5) * MM), "ez", amplitude_kind="current",
                           waveform=lambda t: 2 * 2 ** .5 / ETA0 * MM ** 2 * _pulse(t))
    for k in range(4):
        sim.add_probe((60 * MM, MM, (k + .5) * MM), "ez")
    return np.asarray(sim.run(n_steps=700, skip_preflight=True).time_series, float)


def test_metal_plates_carry_the_wave_of_the_open_medium():
    """E is normal to the plates and uniform, so the plates change nothing, at any strength."""
    open_medium, line, linear = _plate_line("periodic"), _plate_line("pec"), _plate_line("periodic", chi3=0.)
    peak = np.abs(open_medium).max()
    np.testing.assert_allclose(line, open_medium, rtol=0, atol=1e-5 * peak)
    assert np.abs(open_medium - linear).max() > .5 * peak


def test_a_conformal_plate_inside_a_cell_carries_the_wave_of_the_open_medium():
    """The upper plate leaves 0.6 of the last row free; that row's array holds the field times 0.6."""
    open_medium = _plate_line("periodic")
    line = _plate_line(Boundary(lo="pec", hi="pec", conformal=True), height=3.6 * MM)
    peak = np.abs(open_medium).max()
    np.testing.assert_allclose(line, open_medium * [1., 1., 1., .6], rtol=0, atol=1e-5 * peak)


def _slab(place, high="cpml", length=60 * MM, chi3=.3, both=False):
    """A plane wave along z through a Kerr slab; ``place`` maps a position to the one drawn."""
    sim = Simulation(freq_max=15e9, domain=(3 * MM, 3 * MM, length), dx=MM, cpml_layers=10,
                     boundary=BoundarySpec(x="periodic", y="periodic", z=Boundary(lo="cpml", hi=high)))
    sim.add_material("medium", eps_r=4., chi3=chi3)
    lo, hi = sorted((place(25 * MM), place((35 if both else 30) * MM)))
    sim.add(Box((-1, -1, lo), (1, 1, hi)), material="medium")
    for z in (15 * MM, 45 * MM) if both else (15 * MM,):
        for i in range(3):
            for j in range(3):
                sim.add_source((i * MM, j * MM, place(z)), "ex", amplitude_kind="current",
                               waveform=lambda t: 2 / ETA0 * MM ** 2 * _pulse(t))
    for z in (20 * MM, 28 * MM):
        sim.add_probe((0, 0, place(z)), "ex")
    return np.asarray(sim.run(n_steps=700, skip_preflight=True).time_series, float)


def test_the_mirror_image_of_a_kerr_slab_holds_the_mirrored_field():
    slab, mirrored, linear = _slab(lambda z: z), _slab(lambda z: 60 * MM - z), _slab(lambda z: z, chi3=0.)
    peak = np.abs(slab).max(axis=0)
    np.testing.assert_array_less(np.abs(slab - mirrored).max(axis=0), 1e-5 * peak)
    np.testing.assert_array_less(.01 * peak, np.abs(slab - linear).max(axis=0))


def test_a_magnetic_wall_through_the_middle_of_a_kerr_slab_halves_the_model():
    whole = _slab(lambda z: z, both=True)
    half = _slab(lambda z: z, high="pmc", length=30 * MM)
    np.testing.assert_allclose(half, whole, rtol=0, atol=1e-5 * np.abs(whole).max())


def _transmitted(cells, chi3, freq=5e9, thickness=10 * MM):
    """The steady 5 GHz field behind a slab of eps_r 2.25 under a wave of 1 V/m."""
    d = thickness / cells
    sim = Simulation(freq_max=15e9, domain=(3 * d, 3 * d, 60 * MM), dx=d, cpml_layers=4 * cells,
                     boundary=BoundarySpec(x="periodic", y="periodic", z="cpml"))
    sim.add_material("medium", eps_r=2.25, chi3=chi3)
    sim.add(Box((-1, -1, 24 * MM), (1, 1, 24 * MM + thickness)), material="medium")
    for i in range(3):
        for j in range(3):
            sim.add_source((i * d, j * d, 10 * MM), "ex", amplitude_kind="current", waveform=lambda t: (
                2 / ETA0 * d ** 2 * (1 - jnp.exp(-(t / 4e-10) ** 2)) * jnp.sin(2 * jnp.pi * freq * t)))
    sim.add_probe((0, 0, 50 * MM), "ex")
    dt = float(sim._build_grid().dt)
    record = np.asarray(sim.run(n_steps=int(3.6e-9 / dt), skip_preflight=True).time_series, float)[:, 0]
    t = (np.arange(record.size) + 1) * dt
    late = t > t[-1] - 5 / freq
    basis = [f(2 * np.pi * k * freq * t[late]) for k in (1, 3) for f in (np.cos, np.sin)]
    cos, sin = np.linalg.lstsq(np.stack(basis, axis=1), record[late], rcond=None)[0][:2]
    return cos - 1j * sin


def test_the_phase_a_weak_kerr_slab_adds_meets_first_order_theory():
    """dt/t = (j k0/2) int (3/4) chi3 |E_L|^2 E_L E_R dz / t, with the linear fields of a wave from each side."""
    chi3, n, thickness = .01, 1.5, 10 * MM
    k0, z = 2 * np.pi * 5e9 / C0, np.linspace(0, thickness, 4001)
    r = (1 - n) / (1 + n)
    left = 2 / (1 + n) / (1 - r * r * np.exp(2j * k0 * n * thickness)) * (
        np.exp(1j * k0 * n * z) - r * np.exp(1j * k0 * n * (2 * thickness - z)))
    density = .75 * chi3 * np.abs(left) ** 2 * left * left[::-1]
    want = (.5j * k0 * np.sum((density[1:] + density[:-1]) / 2) * (z[1] - z[0]) / left[-1]).imag
    error = [abs(np.angle(_transmitted(cells, chi3) / _transmitted(cells, 0.))) / want - 1 for cells in (5, 10, 20)]
    assert abs(error[0]) < .04 and abs(error[1]) < .01 and abs(error[2]) < .004, error
