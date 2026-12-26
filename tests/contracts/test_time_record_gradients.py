"""Port and plane time records differentiate as the field probes do (#2627).

One source drives a linear model with amplitude a, so every record scales with a and
f = sum of squares has the exact slope 2 f / a. A zero slope cannot pass, because f > 0.
"""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx import CustomWaveform, GaussianPulse, Simulation
from tests._multi_device_scene import host_devices
from tests.contracts.test_coax_port_model_and_drive import scene as coax_scene

MM = 1e-3
STEPS = 60
AMPLITUDE = 1.3
BAR = 1e-4


def scene(amplitude, *, kind="lumped", graded=False, plane=False, waveform=None,
          probe=True):
    profile = {}
    if graded:
        widths = np.ones(12) * MM
        widths[7:9] = .9 * MM, 1.1 * MM
        profile = dict(dx_profile=widths)
    sim = Simulation(domain=(12 * MM, 8 * MM, 8 * MM), dx=MM, freq_max=15e9,
                     boundary="cpml", cpml_layers=2, **profile)
    sim.add_port((4 * MM, 4 * MM, 3 * MM), "ez", impedance=50.,
                 extent=2 * MM if kind == "wire" else None,
                 waveform=waveform or CustomWaveform(lambda t: amplitude * jnp.cos(2e10 * t)))
    if probe:
        sim.add_probe((4 * MM, 4 * MM, 3 * MM), "ez")
    if plane:
        sim.add_dft_plane_probe(axis="x", coordinate=6 * MM, component="ez",
                                freqs=jnp.asarray([5e9]), name="cut")
        sim._time_recorded_dft_planes = {"cut"}
    return sim


def solve(amplitude, *, entry="forward", devices=None, **options):
    sim = scene(amplitude, **options)
    if entry == "run":
        placed = {} if devices is None else dict(devices=devices)
        return sim.run(n_steps=STEPS, skip_preflight=True, compute_s_params=False, **placed)
    placed = {} if devices is None else dict(devices=devices, distributed=True)
    return sim.forward(n_steps=STEPS, skip_preflight=True, **placed)


def energies(result, *, plane=False):
    squares = {"probe": jnp.sum(result.time_series ** 2)}
    for record in result.sparam_time_records:
        for channel in record.channels:
            squares[channel] = jnp.sum(record[channel] ** 2)
    if plane:
        squares["plane"] = jnp.sum(jnp.abs(result.dft_time_records["cut"]) ** 2)
    return squares


def assert_exact_slopes(read, expected):
    values, pullback = jax.vjp(read, jnp.float32(AMPLITUDE))
    assert expected <= set(values), sorted(values)
    zero = jax.tree.map(jnp.zeros_like, values)
    for name, value in values.items():
        slope, = pullback({**zero, name: jnp.ones_like(value)})
        exact = 2 * float(value) / AMPLITUDE
        assert exact > 0, name
        assert abs(float(slope) - exact) <= BAR * exact, (name, float(slope), exact)


CHANNELS = {"lumped": {"V", "I"}, "wire": {"V", "I", "V_port"}}


@pytest.mark.parametrize("graded", [False, True], ids=["uniform", "graded"])
@pytest.mark.parametrize("kind", ["lumped", "wire"])
@pytest.mark.parametrize("entry", ["forward", "run"])
def test_one_device_records(entry, kind, graded):
    assert_exact_slopes(
        lambda a: energies(solve(a, entry=entry, kind=kind, graded=graded, plane=True), plane=True),
        {"probe", "plane"} | CHANNELS[kind])


@pytest.mark.distributed
@pytest.mark.parametrize("graded", [False, True], ids=["uniform", "graded"])
@pytest.mark.parametrize("kind", ["lumped", "wire"])
def test_two_device_records(kind, graded):
    devices = host_devices(2)
    assert_exact_slopes(
        lambda a: energies(solve(a, kind=kind, graded=graded, devices=devices)),
        {"probe"} | CHANNELS[kind])


@pytest.mark.distributed
def test_two_device_plane_record():
    devices = host_devices(2)
    assert_exact_slopes(
        lambda a: energies(solve(a, entry="run", graded=True, devices=devices, plane=True), plane=True),
        {"probe", "plane"})


@pytest.mark.parametrize("graded", [False, True], ids=["uniform", "graded"])
def test_coaxial_plane_voltages(graded):
    def read(amplitude):
        sim = coax_scene(**({"dx_profile": np.full(24, .5 * MM)} if graded else {}))
        sim._coaxial_ports[0] = sim._coaxial_ports[0]._replace(
            excitation=CustomWaveform(lambda t: amplitude * jnp.cos(2e10 * t)))
        record, = sim.forward(n_steps=400, skip_preflight=True,
                              port_s11_freqs=jnp.asarray([5e9])).sparam_time_records
        return {name: jnp.sum(record[name] ** 2) for name in (record.channels[0], record.channels[-1])}

    assert_exact_slopes(read, {"V:0"})


@pytest.mark.parametrize("graded", [False, True], ids=["uniform", "graded"])
def test_settling_report_keeps_its_value_under_grad(graded):
    freqs = jnp.asarray([5e9, 8e9])
    reports = []

    def read(eps_r):
        sim = scene(1., graded=graded, probe=False, waveform=GaussianPulse(f0=8e9, bandwidth=1.))
        shape = (sim._build_nonuniform_grid() if graded else sim._build_grid()).shape
        eps = jnp.ones(shape, jnp.float32).at[9, 5, 5].set(eps_r)
        result = sim.forward(n_steps=600, skip_preflight=True, eps_override=eps, port_s11_freqs=freqs)
        reports.append(result.settling_witness)
        return jnp.sum(jnp.abs(result.s_params) ** 2)

    read(jnp.float32(1.5))
    assert float(jax.grad(read)(jnp.float32(1.5))) != 0
    plain, traced = reports
    assert plain["scored_port_record_ids"] == traced["scored_port_record_ids"] == ["port:0:mode:0"]
    assert np.isfinite(plain["db"]), plain["reason"]
    assert plain["status"] == traced["status"]
    assert abs(plain["db"] - traced["db"]) <= .1
