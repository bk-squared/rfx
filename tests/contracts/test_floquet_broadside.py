"""Normal incidence in an empty periodic cell."""

from itertools import product

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx import Box, Simulation
from rfx.boundaries.spec import BoundarySpec
from rfx.core.yee import EPS_0, MU_0
from rfx.errors import RfxRefusal
from rfx.sources.sources import GaussianPulse

C0 = 1 / float(np.sqrt(EPS_0 * MU_0))


def cell(axis, *, point_sheet=False, precision="float32"):
    a = "xyz".index(axis)
    component = ("ey", "ex", "ex")[a]
    faces = dict.fromkeys("xyz", "periodic")
    faces[axis] = "cpml"
    domain = [.004, .006]
    domain.insert(a, .018)
    sim = Simulation(freq_max=10e9, domain=tuple(domain), dx=.001,
                     boundary=BoundarySpec(**faces), cpml_layers=16, snap="declared",
                     precision=precision, pec_occupancy_model="edge_keep")

    def position(u, v, z):
        point = [u, v]
        point.insert(a, z)
        return tuple(point)

    if point_sheet:
        pulse = GaussianPulse(f0=5e9, bandwidth=.5, amplitude=.75)
        for u, v in product((0., .001, .002, .003), (0., .001, .002, .003, .004, .005)):
            sim.add_source(position(u, v, .006), component, waveform=pulse,
                           amplitude_kind="field")
    else:
        sim.add_floquet_port(.006, axis=axis, f0=5e9, bandwidth=.5, amplitude=.75)
    for z in (.006, .009):
        for u, v in ((0., 0.), (.002, .003), (.003, .005)):
            sim.add_probe(position(u, v, z), component)
    return sim


@pytest.mark.parametrize("axis,component", [("x", "ey"), ("y", "ex"), ("z", "ex")])
def test_floquet_launches_the_constant_mode(axis, component):
    sim = cell(axis)
    first = sim.run(n_steps=2, compute_s_params=False)
    k = first.grid.index_of(axis, .006)
    plane = np.take(np.asarray(getattr(first.state, component)), k, axis="xyz".index(axis))
    assert plane.shape == (4, 6)
    assert np.isfinite(plane).all() and np.count_nonzero(plane) == 24
    np.testing.assert_array_equal(plane, np.full((4, 6), plane[0, 0]))

    expected = cell(axis, point_sheet=True).run(n_steps=240, compute_s_params=False)
    launched = sim.run(n_steps=240, compute_s_params=False)
    forward = sim.forward(n_steps=240)
    traces = np.asarray(launched.time_series)
    assert np.isfinite(traces).all() and np.max(abs(traces[:, 3])) > 0
    np.testing.assert_array_equal(traces, forward.time_series)
    np.testing.assert_array_equal(traces, expected.time_series)
    for i in (0, 3):
        np.testing.assert_array_equal(traces[:, i], traces[:, i + 1])
        np.testing.assert_array_equal(traces[:, i], traces[:, i + 2])


@pytest.mark.parametrize("entry", ["run", "forward"])
def test_floquet_refuses_a_partially_shorted_plane(entry):
    sim = cell("z")
    sim.add(Box((.001, .001, .006), (.003, .002, .006)), material="pec")
    with pytest.raises(RfxRefusal, match="Floquet port needs a plane without metal"):
        getattr(sim, entry)(n_steps=2)


def test_transverse_translation_preserves_arrival_and_drive_membership():
    from rfx.measurement.record_end import injection_end
    from rfx.probes.settling import drive_cells, source_dominated_columns

    sim = cell("z")
    grid = sim._build_realized_grid()
    occupied = drive_cells(grid, sim=sim)
    assert source_dominated_columns(grid, sim._probes, occupied) == {0, 1, 2}
    ends = [injection_end(1200, grid.dt, records=[probe], grid=grid, sim=sim)
            for probe in sim._probes]
    assert None not in ends
    assert ends[0] == ends[1] == ends[2] < ends[3] == ends[4] == ends[5]


def test_decay_loop_drives_the_same_plane_as_explicit_sources():
    loop = dict(until_decay=0., decay_max_steps=240, compute_s_params=False)
    expected = cell("z", point_sheet=True).run(**loop)
    driven = cell("z").run(**loop)
    np.testing.assert_array_equal(driven.time_series, expected.time_series)


@pytest.mark.parametrize("entry", ["run", "forward"])
def test_sheet_and_point_add_only_on_the_shared_edge(entry):
    with jax.enable_x64():
        sim = cell("z", precision="float64")
        sim.add_source((0., 0., .006), "ex", amplitude_kind="field",
                       waveform=GaussianPulse(f0=5e9, bandwidth=.5, amplitude=.375))
        shared, other, last = np.asarray(getattr(sim, entry)(n_steps=2).time_series)[-1, :3]
        assert other != 0
        np.testing.assert_allclose([shared, last], [1.5 * other, other], rtol=1e-13, atol=0.)


def test_sheet_rejects_off_center_occupancy():
    sim = cell("z")
    grid = sim.freeze_mesh()
    occupied = jnp.zeros(grid.shape).at[1, 1, grid.index_of("z", .006)].set(.5)
    with pytest.raises(RfxRefusal, match="Floquet port needs a plane without metal"):
        sim.forward(n_steps=2, pec_occupancy_override=occupied)


def test_design_box_cannot_cover_an_off_center_drive_edge():
    sim = cell("z")
    corner = (.001, .001, .006)
    with pytest.raises(ValueError, match="holds source cell"):
        sim.forward(n_steps=2, design_box=(corner, corner),
                    design_eps_override=jnp.full((1, 1, 1), 2.))


def test_the_launched_wave_has_the_closed_form_strength_and_delay():
    """A field s added per step on a plane radiates s/(2S) each way, S = c dt/dx, half a step late."""
    dx, away = 1e-3, 8e-3
    sim = Simulation(freq_max=10e9, domain=(4 * dx, 6 * dx, .030), dx=dx, cpml_layers=16,
                     boundary=BoundarySpec(x="periodic", y="periodic", z="cpml"))
    sim.add_floquet_port(.012, axis="z", f0=5e9, bandwidth=.5, amplitude=.75)
    for z in (.012 + away, .012 - away):
        sim.add_probe((0., 0., z), "ex")
    dt = sim._build_realized_grid().dt
    steps = int(1.2e-9 / dt)
    record = np.asarray(sim.run(n_steps=steps, compute_s_params=False).time_series)
    pulse = GaussianPulse(f0=5e9, bandwidth=.5, amplitude=.75)
    late = (jnp.arange(steps) + .5) * dt - away / C0
    wave = np.asarray(jax.vmap(pulse)(late)) / (2 * C0 * dt / dx)
    assert np.max(abs(record - wave[:, None])) < 1e-3 * np.max(abs(wave))


def test_a_density_on_the_plane_has_the_gradient_of_the_same_sources():
    """Each edge carries the derivative of its own conductor weight, as single sources do."""
    def slope(point_sheet):
        sim = cell("z", point_sheet=point_sheet)
        grid = sim.freeze_mesh()
        k = grid.index_of("z", .006)

        def energy(density):
            occupied = jnp.zeros(grid.shape).at[:, :, k].set(density)
            series = sim.forward(n_steps=120, pec_occupancy_override=occupied).time_series
            return jnp.sum(series[:, 3] ** 2)
        return np.asarray(jax.grad(energy)(jnp.zeros(grid.shape[:2])))

    plane, points = slope(False), slope(True)
    assert np.all(points != 0)
    np.testing.assert_allclose(plane, points, rtol=0, atol=1e-5 * np.max(abs(points)))
