"""A lossy metal solid shows its declared surface resistance on every mesh, and each of its faces once."""
import numpy as np
import pytest

from rfx import Box, CustomWaveform, Simulation
from rfx.boundaries.spec import Boundary, BoundarySpec
from rfx.model.conductors import realized_conductors
from rfx.model.wall_loss import build_wall_operator
from tests._x64_compat import enable_x64

ETA0 = 376.730313668
MU0 = 4e-7 * np.pi
F0 = 10e9
RS = 8.0
SIGMA = np.pi * F0 * MU0 / RS ** 2
FREQS = np.array([2.0, 5.0, 10.0, 15.0, 20.0]) * 1e9


def spectrum(dx, kind, graded):
    cells = round(28e-3 / dx)
    profile = {"dz_profile": np.full(4, dx)} if graded else {}
    sim = Simulation(freq_max=20e9, domain=(cells * dx, 4 * dx, 4 * dx), dx=dx, cpml_layers=16, snap="declared",
                     boundary=BoundarySpec(x="cpml", y="periodic", z="periodic"), **profile)
    if kind != "empty":
        metal = Box((20e-3, -1.0, -1.0), (24e-3, 1.0, 1.0))
        sim.add(metal, material="pec")
        if kind == "lossy":
            sim.add_wall_loss(shape=metal, sigma_bulk=SIGMA, f0=F0)
    sim.add_source((8e-3, 2 * dx, 2 * dx), "ez")
    sim.add_probe((12e-3, 2 * dx, 2 * dx), "ez")
    dt = float(sim._build_realized_grid().dt)
    steps = round(2.5e-9 / dt)
    series = np.asarray(sim.run(n_steps=steps, skip_preflight=True).time_series, dtype=np.float64)[:, 0]
    return np.exp(-2j * np.pi * FREQS[:, None] * np.arange(steps) * dt) @ series


@pytest.mark.parametrize("graded", [False, True], ids=["uniform", "graded"])
def test_wave_on_a_lossy_slab_meets_the_declared_resistance_on_every_mesh(graded):
    """Main reads 0.39 to 0.99 of it on 0.4 mm and 0.13 to 0.95 on 0.2 mm: the field enters the first metal cell."""
    for dx in (4e-4, 2e-4):
        empty, metal, lossy = (spectrum(dx, kind, graded) for kind in ("empty", "pec", "lossy"))
        ratio = (lossy - empty) / (metal - empty)
        impedance = ETA0 * (1 - ratio) / (1 + ratio)
        assert impedance.real == pytest.approx(np.full(5, RS), rel=1e-2), dx
        assert np.abs(impedance.imag).max() < 0.06 * RS, dx


@pytest.mark.parametrize("graded", [False, True], ids=["uniform", "graded"])
def test_a_strip_carries_each_face_once(graded):
    """Over a cross-section the conductance is perimeter / Rs; main counts the four outer rows twice."""
    dx = 0.5e-3
    widths = np.array([dx] * 4 + [0.4e-3, 0.3e-3, 0.3e-3, 0.4e-3] + [dx] * 4)
    kwargs = dict(dy_profile=widths) if graded else {}
    span = float(widths.sum()) if graded else 12 * dx
    sim = Simulation(freq_max=10e9, domain=(6 * dx, span, 10 * dx), dx=dx, boundary="pec", snap="declared", **kwargs)
    nodes = np.concatenate(([0.0], np.cumsum(widths))) if graded else np.arange(13) * dx
    y0, y1, z0, z1 = float(nodes[3]), float(nodes[7]), 4 * dx, 6 * dx
    strip = Box((0.0, y0, z0), (6 * dx, y1, z1))
    sim.add(strip, material="pec")
    sim.add_wall_loss(shape=strip, sigma_bulk=SIGMA, f0=F0)
    grid = sim._build_nonuniform_grid() if graded else sim._build_grid()
    root = realized_conductors(sim, grid, nonuniform=graded)
    density = np.asarray(build_wall_operator(sim, root, None, lane="contract").sigma_sheet[0], dtype=np.float64)[2]
    area = np.asarray(grid.duals("y"))[:, None] * np.asarray(grid.duals("z"))[None, :]
    assert float((density * area).sum()) == pytest.approx(2 * ((y1 - y0) + (z1 - z0)) / RS, rel=1e-5)


def strip_operator(kind):
    dx, cells = 0.5e-3, 12 if kind == "whole" else 6
    y0, y1 = {"whole": (4, 8), "lo": (0, 2), "hi": (4, 6)}[kind]
    walls = {"whole": "pec", "lo": Boundary(lo="pmc", hi="pec"), "hi": Boundary(lo="pec", hi="pmc")}[kind]
    sim = Simulation(freq_max=10e9, domain=(6 * dx, cells * dx, 10 * dx), dx=dx, snap="declared", precision="float64",
                     boundary=BoundarySpec(x="pec", y=walls, z="pec"))
    strip = Box((0.0, y0 * dx, 4 * dx), (6 * dx, y1 * dx, 6 * dx))
    sim.add(strip, material="pec")
    sim.add_wall_loss(shape=strip, sigma_bulk=SIGMA, f0=F0)
    centre = {"whole": 6, "lo": 0, "hi": 6}[kind]
    sim.add_source((3 * dx, centre * dx, 2 * dx), "ez", amplitude_kind="field")
    for y in (centre, centre + (2 if kind == "lo" else -2)):
        sim.add_probe((2 * dx, y * dx, 7 * dx), "ez")
    root = realized_conductors(sim, sim._build_grid(), nonuniform=False)
    return sim, build_wall_operator(sim, root, None, lane="contract")


@pytest.mark.parametrize("side, first", [("lo", 6), ("hi", 0)])
def test_half_a_strip_at_a_magnetic_wall_is_half_the_strip(side, first):
    """The cut is no face. Main gave it one: 9.5 units of conductance in place of 6."""
    with enable_x64():
        sim, half = strip_operator(side)
        twin, whole = strip_operator("whole")
        for component in range(3):
            rows = 6 if component == 1 else 7
            np.testing.assert_allclose(half.sigma_sheet[component][:, :rows],
                                       whole.sigma_sheet[component][:, first:first + rows], rtol=1e-6)
            rows = 7 if component == 1 else 6
            np.testing.assert_array_equal(half.inner_h[component][:, :rows], whole.inner_h[component][:, first:first + rows])
        a, b = (np.asarray(s.run(n_steps=400, skip_preflight=True).time_series) for s in (sim, twin))
    assert np.abs(b).max() > 0
    np.testing.assert_allclose(a, b, atol=1e-9 * np.abs(b).max())


@pytest.mark.parametrize("entry", ["run", "forward"])
@pytest.mark.parametrize("graded", [False, True], ids=["uniform", "graded"])
def test_a_lumped_port_opens_its_edge_of_a_lossy_solid_as_of_a_perfect_one(graded, entry):
    """With a surface resistance near zero the port sees the perfect metal; with a real one it does not."""
    widths = np.array([1.0, 1.0, 1.1, 0.9, 1.2, 1.0, 1.0, 1.0, 1.0]) * 1e-3 if graded else np.full(9, 1e-3)
    span, x = float(widths.sum()), float(widths[:4].sum())

    def record(sigma):
        sim = Simulation(domain=(span, 9e-3, 9e-3), dx=1e-3, freq_max=10e9, boundary="pec", precision="float64",
                         **({"dx_profile": widths} if graded else {}))
        metal = Box((0.0, 0.0, 0.0), (span, 9e-3, 3e-3))
        sim.add(metal, material="pec")
        if sigma:
            sim.add_wall_loss(shape=metal, sigma_bulk=sigma, f0=5e9)
        sim.add_port((x, 4e-3, 3e-3), "ey", impedance=50.0, waveform=CustomWaveform(lambda t: 1.0 + 0.0 * t))
        sim.add_probe((x, 4e-3, 4e-3), "ey")
        return np.asarray(getattr(sim, entry)(n_steps=60, skip_preflight=True).time_series)[:, 0]

    with enable_x64():
        perfect, near, lossy = record(0.0), record(1e30), record(5.8e3)
    assert np.abs(near - perfect).max() < 1e-9 * np.abs(perfect).max()
    assert np.abs(lossy - perfect).max() > 1e-3 * np.abs(perfect).max()


@pytest.mark.parametrize("entry", ["run", "forward"])
def test_a_coax_line_stays_open_through_a_plate_when_another_solid_is_lossy(entry):
    """The port clears its bore through the plate, so no field may be held there."""
    def record(sigma):
        sim = Simulation(freq_max=10e9, domain=(.012, .012, .052), dx=.0005, boundary="cpml", cpml_layers=4,
                         snap="declared")
        sim.add_coaxial_port((.006, .006, .002), pin_length=0.0)
        sim.add(Box((.001, .001, .024), (.011, .011, .026)), material="pec")
        other = Box((.001, .001, .044), (.003, .003, .046))
        sim.add(other, material="pec")
        if sigma:
            sim.add_wall_loss(shape=other, sigma_bulk=sigma, f0=5e9)
        only_fields = {"compute_s_params": False} if entry == "run" else {}
        result = getattr(sim, entry)(n_steps=400, skip_preflight=True, **only_fields)
        return np.asarray(result.sparam_time_records[0].samples)

    perfect, near = record(0.0), record(1e30)
    peak = np.abs(perfect).max(axis=0)
    assert np.all(peak > 0) and np.all(np.abs(near - perfect).max(axis=0) <= 1e-4 * peak)
