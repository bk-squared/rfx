"""A current on an impedance sheet acts through the sheet's own law, as the curl of H does.

One sheet edge is stepped by ``E' = A E + B (curl H - J)``, ``B = (1 - exp(-x)) / sigma``, ``sigma = 1 / (Rs h)``,
``x = sigma dt / eps0``. Everything here follows from that line: the first step from rest, reciprocity, an element
on the edge, and the absorber's current where a sheet runs into it.
"""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx import Box, GaussianPulse, Simulation
from rfx.boundaries.spec import BoundarySpec

EPS_0, MU_0 = 8.8541878128e-12, 4e-7 * np.pi
H, F0, MOMENT = 1e-3, 3e9, 1e-6
COPPER, CARD = 5.8e7, np.pi * F0 * MU_0 / 377.0 ** 2
STEP = np.array([1.0, 1.0, 1.2, 1.5, 1.2, 1.0, 1.0, 1.0]) * H


def _resistance(sigma):
    return np.sqrt(np.pi * F0 * MU_0 / sigma)


def _scene(sigma, *, graded=False, component="ex", waveform=None, source=None, probe=None):
    """A PEC box with a full sheet; ``source`` and ``probe`` are (x, y, node along z), by default on the sheet."""
    profile = {"dz_profile": STEP} if graded else {}
    sim = Simulation(domain=(.006, .006, float(STEP.sum()) if graded else .009), dx=H, freq_max=6e9,
                     boundary="pec", **profile)
    grid = sim._build_realized_grid()

    def place(point):
        x, y, node = point or (.003, .003, 3)
        return x, y, float(grid.node_of(2, node))

    plane = place(None)[2]
    if sigma:
        sim.add_thin_conductor(Box((0., 0., plane), (.006, .006, plane)), sigma_bulk=sigma, surface_impedance_f0=F0)
    sim.add_source(place(source), component, waveform=waveform or (lambda t: MOMENT * jnp.ones_like(t)),
                   amplitude_kind="current")
    sim.add_probe(place(probe or source), component)
    return sim


def _widths(sim, component):
    from rfx.model.source_coefficients import current_source_volume
    from rfx._internal import _grid_metric
    grid = sim._build_realized_grid()
    spec = sim._ports[-1]
    cell = _grid_metric.field_index(grid, spec.position, component)
    if not hasattr(grid, "dx_arr"):
        return grid.dt, H, H ** 3
    dz = np.asarray(grid.dz)
    return grid.dt, .5 * float(dz[cell[2] - 1] + dz[cell[2]]), float(current_source_volume(grid, cell, component)[0])


def _first(sim, forward):
    run = sim.forward if forward else lambda **k: sim.run(compute_s_params=False, **k)
    return float(np.asarray(run(n_steps=1, skip_preflight=True).time_series)[0, 0])


@pytest.mark.parametrize("forward", [False, True], ids=["run", "forward"])
@pytest.mark.parametrize("graded", [False, True], ids=["uniform", "graded"])
@pytest.mark.parametrize("sigma", [COPPER, CARD], ids=["copper", "card"])
@pytest.mark.parametrize("component", ["ex", "ey"])
def test_first_step_follows_the_sheets_law(sigma, component, graded, forward):
    sim = _scene(sigma, graded=graded, component=component)
    dt, dual, volume = _widths(sim, component)
    loss = 1.0 / (_resistance(sigma) * dual)
    expected = -np.expm1(-loss * dt / EPS_0) / loss * MOMENT / volume
    assert abs(_first(sim, forward)) == pytest.approx(expected, rel=2e-5)


@pytest.mark.parametrize("graded", [False, True], ids=["uniform", "graded"])
def test_the_normal_component_does_not_see_the_sheet(graded):
    values = [_first(_scene(sigma, graded=graded, component="ez"), True) for sigma in (COPPER, None)]
    assert values[0] == values[1] != 0.0


@pytest.mark.parametrize("graded", [False, True], ids=["uniform", "graded"])
@pytest.mark.parametrize("sigma", [COPPER, CARD], ids=["copper", "card"])
def test_source_and_probe_are_interchangeable(sigma, graded):
    """In float32 the bar is 1e-3: the field at the source, which sets the rounding, is about 100 times the one read."""
    ends = (.003, .003, 3), (.002, .004, 6)
    traces = [np.asarray(_scene(sigma, graded=graded, waveform=GaussianPulse(f0=F0, bandwidth=.8), source=a, probe=b)
                         .forward(n_steps=400, skip_preflight=True).time_series)[:, 0] for a, b in (ends, ends[::-1])]
    np.testing.assert_allclose(traces[0], traces[1], rtol=0, atol=1e-3 * np.abs(traces[1]).max())


@pytest.mark.parametrize("forward", [False, True], ids=["run", "forward"])
@pytest.mark.parametrize("sigma", [COPPER, CARD], ids=["copper", "card"])
def test_an_inductor_on_the_sheet_shares_the_current(sigma, forward):
    sim = _scene(sigma)
    position = sim._ports[-1].position
    sim.add_lumped_rlc(position, "ex", R=0., L=1e-9, C=0., topology="parallel")
    dt, dual, volume = _widths(sim, "ex")
    loss = 1.0 / (_resistance(sigma) * dual)
    sheet = -loss / np.expm1(-loss * dt / EPS_0)
    expected = MOMENT / volume / (sheet + 1.0 / (2.0 * H * 2e-9 / dt))
    assert abs(_first(sim, forward)) == pytest.approx(expected, rel=2e-5)


@pytest.mark.parametrize("graded", [False, True], ids=["uniform", "graded"])
@pytest.mark.parametrize("load", [dict(R=.25), dict(C=100e-12)], ids=["R", "C"])
def test_a_load_acts_on_its_own_component_only(load, graded):
    """The first Ex on the sheet comes from one curl H: loads on Ey and Ez change nothing, one on Ex enters its law."""
    def first(axis):
        sim = _scene(CARD, graded=graded, waveform=lambda t: jnp.where(t < 1e-14, MOMENT, 0.),
                     source=(.003, .003, 2), probe=(.003, .003, 3))
        position = sim._probes[-1].position
        if axis:
            sim.add_lumped_rlc(position, axis, topology="parallel", **load)
        trace = np.asarray(sim.run(n_steps=2, compute_s_params=False, skip_preflight=True).time_series)[:, 0]
        return float(trace[1]), sim._build_realized_grid()

    bare, grid = first(None)
    assert bare != 0.0 and first("ey")[0] == bare and first("ez")[0] == bare
    dual = H if not graded else .5 * float(np.asarray(grid.dz)[grid.pad_z_lo + 2] + np.asarray(grid.dz)[grid.pad_z_lo + 3])
    area = H * dual
    sheet, extra = 1.0 / (_resistance(CARD) * dual), H / (load["R"] * area) if "R" in load else 0.0
    eps = EPS_0 + (load["C"] * H / area if "C" in load else 0.0)

    def gain(sigma, eps):
        return -np.expm1(-sigma * grid.dt / eps) / sigma

    assert first("ex")[0] / bare == pytest.approx(gain(sheet + extra, eps) / gain(sheet, EPS_0), rel=2e-5)


def _records(sim, devices, **options):
    if devices > 1:
        options.update(distributed=True, devices=jax.devices()[:devices])
    return np.asarray(sim.forward(n_steps=60, skip_preflight=True, **options).time_series)


@pytest.mark.parametrize("graded, override", [(False, False), (True, False), (True, True)],
                         ids=["uniform", "graded", "graded-override"])
def test_several_devices_drive_the_sheet_alike(graded, override):
    if len(jax.devices()) < 2:
        pytest.skip("needs two CPU devices")
    sim = _scene(CARD, graded=graded, waveform=lambda t: MOMENT * jnp.exp(-((t - 2e-11) / 8e-12) ** 2))
    options = {"sigma_override": jnp.full(sim._build_realized_grid().shape, .02)} if override else {}
    one, two = (_records(sim, count, **options) for count in (1, 2))
    np.testing.assert_allclose(two, one, rtol=0, atol=2e-6 * np.abs(one).max())


def test_a_card_that_runs_into_the_absorber_ends_without_an_echo():
    """Against the same card made longer: what comes back from its end, over the wave that passes the probe."""
    traces = []
    for length in (.03, .15):
        sim = Simulation(domain=(length, .002, .02), dx=H, freq_max=15e9, cpml_layers=10,
                         boundary=BoundarySpec(x="cpml", y="periodic", z="cpml"))
        sim.add_thin_conductor(Box((0., 0., .01), (length, .002, .01)), sigma_bulk=CARD, surface_impedance_f0=F0)
        sim.add_source((.006, .001, .012), "ey", waveform=GaussianPulse(f0=8e9, bandwidth=.8),
                       amplitude_kind="current")
        sim.add_probe((.012, .001, .011), "ey")
        traces.append(np.asarray(sim.run(n_steps=400).time_series)[:, 0])
    assert np.abs(traces[0] - traces[1]).max() < 1e-2 * np.abs(traces[1]).max()
