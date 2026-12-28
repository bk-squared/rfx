"""A PEC wire with a radius keeps the ordinary time step stable whatever it is joined to."""
import numpy as np
import pytest

from rfx import Box, GaussianPulse, PolylineWire, Simulation
from rfx.boundaries.spec import BoundarySpec

mm = 1e-3
STEM = ((4., 4., 1.), (4., 4., 4.))


def _wire(sim, points, radius):
    sim.add(PolylineWire(tuple(tuple(v * mm for v in p) for p in points), radius=radius), material="pec")


def _arm(sim, radius):
    _wire(sim, ((1., 4., 4.), (7., 4., 4.)), radius)


def _bend(sim, radius):
    _wire(sim, ((4., 4., 4.), (7., 4., 4.)), radius)


def _lattice_arm(sim, radius):
    _wire(sim, ((1., 4., 4.), (7., 4., 4.)), 0.)


def _other_arm(sim, radius):
    _wire(sim, ((1., 4., 4.), (7., 4., 4.)), .1 * mm)


def _load(sim, radius):
    sim.add_lumped_rlc((4.5 * mm, 4 * mm, 4 * mm), "ex", R=50.)


def _capacitor(sim, radius):
    sim.add_lumped_rlc((4.5 * mm, 4 * mm, 4 * mm), "ex", C=1e-6, topology="parallel")


def _pin(sim, radius):
    sim.add_port((4 * mm, 4 * mm, 3 * mm), "ex", impedance=50., extent=mm, radius=min(radius, .19 * mm))


def _sheet(sim, radius):
    sim.add(Box((mm, 4 * mm, 4 * mm), (7 * mm, 7 * mm, 4 * mm)), material="pec")


def _block(sim, radius):
    sim.add(Box((mm, 4 * mm, 4 * mm), (7 * mm, 7 * mm, 7 * mm)), material="pec")


def _alone(sim, radius):
    pass


@pytest.mark.parametrize("graded", [False, True])
@pytest.mark.parametrize("radius", [5e-6, .18 * mm])
@pytest.mark.parametrize("join", [_alone, _arm, _bend, _lattice_arm, _other_arm, _load, _capacitor, _pin, _sheet, _block])
def test_a_joined_wire_stays_bounded(join, radius, graded):
    if join is _pin and graded:
        pytest.skip("a pin with a radius needs a square transverse mesh")
    profile = np.array([1., 1.2, 1., .8, 1., 1.2, 1., .8]) * mm if graded else None
    sim = Simulation(40e9, (8 * mm,) * 3, dx=mm, boundary="pec", snap="declared", dx_profile=profile)
    _wire(sim, STEM, radius)
    join(sim, radius)
    pulse = GaussianPulse(40e9, .9)
    for position, component in (((4., 3.5, 4.), "ey"), ((4.5, 3., 4.), "ex"), ((5., 4., 3.5), "ez")):
        sim.add_source(tuple(v * mm for v in position), component, waveform=pulse)
        sim.add_probe(tuple(v * mm for v in position), component)
    record = np.abs(np.asarray(sim.run(n_steps=500, compute_s_params=False, skip_preflight=True).time_series))
    assert np.all(np.isfinite(record)) and record[250:].max() < 5 * record[:250].max()


@pytest.mark.parametrize("length", [1., 4.])
@pytest.mark.parametrize("pitch", [2, 3])
def test_periodic_wire_arrays_stay_bounded(pitch, length):
    sim = Simulation(10e9, (6 * mm, 6 * mm, 4 * length * mm), dx=mm, dz_profile=np.full(4, length * mm),
                     boundary=BoundarySpec(x="periodic", y="periodic", z="pec"))
    for x in range(0, 6, pitch):
        for y in range(0, 6, pitch):
            _wire(sim, ((x, y, 0.), (x, y, 4 * length)), .1985 * mm)
    pulse = GaussianPulse(20e9, .9)
    for position, component in (((1., 1., .5 * length), "ez"), ((1., .5, length), "ey"), ((1., 0., .5 * length), "ez")):
        sim.add_source(tuple(v * mm for v in position), component, waveform=pulse)
        sim.add_probe(tuple(v * mm for v in position), component)
    record = np.abs(np.asarray(sim.run(n_steps=800, compute_s_params=False, skip_preflight=True).time_series))
    assert np.all(np.isfinite(record)) and record[400:].max() < 5 * record[:400].max()


@pytest.mark.parametrize("length", [1, 3])
def test_a_free_wire_on_flat_cells_stays_bounded(length):
    sim = Simulation(30e9, (8 * mm, 8 * mm, 4 * mm), dx=mm, boundary="pec", dz_profile=np.full(8, .5 * mm))
    _wire(sim, ((4., 4., 1.5), (4., 4., 1.5 + .5 * length)), 5e-6)
    sim.add_source((4 * mm, 4.5 * mm, 2 * mm), "ey", waveform=GaussianPulse(30e9, .9))
    sim.add_probe((4 * mm, 4.5 * mm, 2 * mm), "ey")
    record = np.abs(np.asarray(sim.run(n_steps=500, compute_s_params=False, skip_preflight=True).time_series))
    assert np.all(np.isfinite(record)) and record[250:].max() < 5 * record[:250].max()


@pytest.mark.parametrize("graded", [False, True])
@pytest.mark.parametrize("radius", [50e-6, 198.5e-6])
@pytest.mark.parametrize("offset,width,z", [(0, 2, 1), (.5, 2, 1), (1, 2, 1), (2, 4, 2), (0, 1, 0)])
def test_wire_between_magnetic_walls(offset, width, z, radius, graded):
    import jax.numpy as jnp

    profile = np.array([.99, 1.01] + [1.] * 10) * mm if graded else None
    sim = Simulation(20e9, (.012, width * mm, width * mm), dx=mm, dx_profile=profile,
                     boundary=dict(x="pec", y="pmc", z="pmc"))
    _wire(sim, ((0, offset, z), (12, offset, z)), radius)
    position = (.0055, mm if offset < 1 else (offset - 1) * mm, z * mm)
    sim.add_source(position, "ex", amplitude_kind="field", waveform=lambda t: jnp.where(t < 1e-13, 1., 0.))
    sim.add_probe(position, "ex")
    record = np.abs(np.asarray(sim.run(n_steps=2000, compute_s_params=False).time_series))
    assert record[0, 0] == 1. and np.isfinite(record).all() and record.max() < 5.
