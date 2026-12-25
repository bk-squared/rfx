"""The first signal across a graded slab boundary includes the load derivative."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx import CustomWaveform, Simulation
from rfx._internal._grid_metric import field_index
from rfx.core.yee import EPS_0, MU_0
from tests._multi_device_scene import host_devices


def first_arrival(shape, dt, eps_r, conductivity):
    """One Faraday difference followed by the first trapezoidal RL update."""
    h = 1e-3
    area = .95e-6
    eps = EPS_0 * eps_r
    impedance = 15. + 2 * 30e-12 / dt
    denominator = area * eps + dt * h / (2 * impedance)
    source = 1e-9 * dt / (eps * h**3)
    arrival = source * h * dt**2 / (MU_0 * .9e-3 * denominator)
    gradient = np.zeros(shape)
    gradient[2:4, 1:3, 2] -= arrival / eps_r * np.array([[1.1], [.9]]) / 4
    gradient[3:5, 1:3, 2] -= arrival * area * EPS_0 / denominator * np.array([[.9], [1.]]) / 3.8
    if conductivity:
        gradient *= dt / (2 * EPS_0)
    return arrival, gradient


@pytest.mark.distributed
@pytest.mark.parametrize("count", [2, 3])
@pytest.mark.parametrize("override", ["eps_override", "sigma_override"])
def test_local_rl_gradient_matches_first_arrival_and_sharded(count, override, record_property):
    devices = host_devices(count)
    dt = 1.3e-12
    profile = [.001, .001, .0011, .0009] + [.001] * (4 * count - 6)
    sim = Simulation(domain=(len(profile) * .001, .004, .004), dx=.001, dt=dt,
                     dx_profile=profile, boundary="pec", freq_max=8e9)
    source, load = (.0031, .002, .002), (.004, .002, .002)
    sim.add_source(source, "ez", amplitude_kind="current",
                   waveform=CustomWaveform(lambda t: jnp.where(t == 0, 1e-9, 0.)))
    sim.add_lumped_rlc(load, "ez", R=15., L=30e-12, topology="series")
    sim.add_probe(load, "ez")
    grid = sim._build_nonuniform_grid()
    padded, _ = sim.distributed_override_layout(devices)
    assert grid.shape == (4 * count - 1, 5, 5) and padded == (4 * count, 5, 5)
    assert tuple(field_index(grid, source, "ez")) == (3, 2, 2)
    assert tuple(field_index(grid, load, "ez")) == (4, 2, 2)

    def receive(x):
        return sim.forward(n_steps=3, distributed=True, devices=devices, checkpoint=False,
                           **{override: x}).time_series[1, 0]

    conductivity = override == "sigma_override"
    expected, gradient = first_arrival(grid.shape, dt, 1. if conductivity else 2., conductivity)
    local = jnp.full(grid.shape, 0. if conductivity else 2., dtype=jnp.float32)
    sharded = sim.shard_distributed_override(local, devices, pad_value=0. if conductivity else 1.)
    evaluate = jax.value_and_grad(receive)
    value, actual = evaluate(local)
    other_value, other = evaluate(sharded)
    assert actual.sharding == local.sharding
    assert other.sharding == sharded.sharding
    np.testing.assert_allclose([float(value), float(other_value)], expected, rtol=0,
                               atol=9 * np.spacing(np.float32(expected)))
    tol = 9 * np.spacing(np.float32(np.max(np.abs(gradient))))
    actual, other = np.asarray(actual), np.asarray(other)
    assert actual.shape == grid.shape and other.shape == padded
    np.testing.assert_array_equal(other[grid.shape[0]:], 0.)
    other = other[:grid.shape[0]]
    record_property("arrival", float(value))
    record_property("uniform_derivative", float(actual.sum()))
    record_property("cell_derivatives", actual[2:5, 1:3, 2].tolist())
    record_property("max_error", float(np.max(np.abs(actual - gradient))))
    record_property("layout_difference", float(np.max(np.abs(actual - other))))
    record_property("tolerance", float(tol))
    np.testing.assert_allclose(actual, gradient, rtol=0, atol=tol)
    np.testing.assert_allclose(other, gradient, rtol=0, atol=tol)
    np.testing.assert_allclose(actual, other, rtol=0, atol=tol)


@pytest.mark.distributed
@pytest.mark.parametrize("override", ["eps_override", "sigma_override"])
def test_uniform_rl_gradient_returns_to_input_device(override):
    devices = host_devices(2)
    sim = Simulation(domain=(.012, .008, .008), dx=.001, boundary="pec", freq_max=8e9)
    sim.add_source((.004,) * 3, "ez", amplitude_kind="current",
                   waveform=CustomWaveform(lambda t: jnp.where(t == 0, 1e-9, 0.)))
    load = (.005, .004, .004)
    sim.add_lumped_rlc(load, "ez", R=15., L=30e-12, topology="series")
    sim.add_probe(load, "ez")
    x = jnp.full(sim._build_grid().shape, 2. if override == "eps_override" else 0.)

    def probe(x, **options):
        return sim.forward(n_steps=4, checkpoint=False, **{override: x}, **options).time_series[-1, 0]

    gradient = jax.grad(probe)
    expected = gradient(x)
    actual = gradient(x, distributed=True, devices=devices)
    assert actual.sharding == x.sharding
    peak = np.max(np.abs(expected))
    assert peak > 0
    np.testing.assert_allclose(actual, expected, rtol=0, atol=9 * np.spacing(np.float32(peak)))
