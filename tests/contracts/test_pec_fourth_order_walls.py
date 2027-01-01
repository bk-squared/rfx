"""``stencil_order=4`` between PEC walls: a closed empty box is reciprocal and lossless."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx import CustomWaveform, Simulation
from rfx.boundaries.pec import apply_pec_faces
from rfx.core.yee import CurlBoundary, MaterialArrays, _diff_bwd_o, _diff_fwd_o, init_state
from rfx.stepping.yee import update_e, update_h
from tests._x64_compat import enable_x64

EPS = 8.8541878128e-12
MU = 1.25663706212e-6


def walls(axis):
    name = "xyz"[axis]
    return CurlBoundary(frozenset({name + "_lo", name + "_hi"}), frozenset(), tuple(i != axis for i in range(3)))


@pytest.mark.parametrize("axis", range(3))
@pytest.mark.parametrize("n", [1, 2, 3, 12])
def test_the_two_differences_are_negative_transposes(n, axis):
    wall = walls(axis)
    eye = np.eye(n + 1)
    magnetic = eye[:, :n].copy()
    magnetic[-1] = 1.e8

    def apply(difference, matrix):
        rows = jnp.moveaxis(jnp.asarray(matrix[:, :, None]), 0, axis)
        out = difference(rows, axis, wall.periodic, 4, boundary=wall)
        return np.moveaxis(np.asarray(out), axis, 0)[:, :, 0]

    with enable_x64():
        forward, backward = apply(_diff_fwd_o, eye), apply(_diff_bwd_o, magnetic)
    first = np.diff(eye[:, 1:-1], axis=0)
    np.testing.assert_allclose(forward[:-1, 1:-1], first @ (np.eye(n - 1) + first.T @ first / 24.), rtol=0, atol=1e-14)
    np.testing.assert_allclose(forward[:-1] @ np.ones(n + 1), 0., rtol=0, atol=1e-14)
    np.testing.assert_allclose(backward, -forward[:-1].T, rtol=0, atol=1e-14)


@pytest.mark.parametrize("entry", ["run", "forward"])
def test_low_and_high_wall_are_mirror_images(entry):
    with enable_x64():
        sim = Simulation(domain=(.012,) * 3, dx=.001, boundary="pec", freq_max=12e9,
                         stencil_order=4, precision="float64")
        for z in (.001, .011):
            sim.add_source((.006, .006, z), "ex", amplitude_kind="field",
                           waveform=CustomWaveform(lambda t: jnp.where(t == 0., 1., 0.)))
            sim.add_probe((.006, .006, z), "ex")
        result = getattr(sim, entry)(n_steps=2)
        data = np.asarray(result.time_series)
        second = 1 - (float(result.dt) / .001) ** 2 * (1433 / 288) / (EPS * MU)
    np.testing.assert_array_equal(data[0], [1., 1.])
    np.testing.assert_allclose(data[1], [second, second], rtol=0, atol=2.e-13)


@pytest.mark.parametrize("entry", ["run", "forward"])
@pytest.mark.parametrize("edge", [.001, .023])
@pytest.mark.parametrize("lossy", [False, True])
def test_source_and_probe_can_be_exchanged(entry, edge, lossy):
    def wave(t):
        u = t / .5e-9
        return jnp.where(u < 1., 1.e-6 * jnp.sin(jnp.pi * u) ** 4 * jnp.cos(2 * jnp.pi * 7e9 * t), 0.)

    def response(source, probe):
        sim = Simulation(domain=(.03, .006, .024), dx=.001, boundary="pec", freq_max=12e9,
                         stencil_order=4, precision="float64")
        if lossy:
            sim.add_wall_loss(faces=("z_lo", "z_hi"), sigma_bulk=5.8e4, f0=7e9)
        sim.add_source((.015, .003, source), "ey", amplitude_kind="current", waveform=CustomWaveform(wave))
        sim.add_probe((.015, .003, probe), "ey")
        return np.asarray(getattr(sim, entry)(n_steps=1500).time_series[:, 0])

    with enable_x64():
        there, back = response(edge, .012), response(.012, edge)
    peak = np.max(np.abs(there))
    assert np.isfinite(peak) and peak > 0
    assert np.max(np.abs(there - back)) <= 1.e-9 * peak


@pytest.mark.parametrize("order", [2, 4])
@pytest.mark.parametrize("sign", [-1., 1.])
def test_stored_energy_equals_the_work_of_the_drives(order, sign):
    wall, h, duration = walls(0), .001, 24.e-9
    dt = .99 * h / (299792458. * np.sqrt(3)) * (.857 if order == 4 else 1.)
    shape = (49, 1, 1)
    options = dict(periodic=wall.periodic, stencil_order=order, boundary=wall, high_wall=(True, False, False))
    with enable_x64():
        one = jnp.ones(shape, dtype=jnp.float64)
        vacuum = MaterialArrays(one, jnp.zeros_like(one), one)
        t = jnp.arange(int(np.ceil(duration / dt)) + 1, dtype=jnp.float64) * dt
        window = jnp.where(t < duration, jnp.sin(jnp.pi * t / duration) ** 4, 0.)
        phase = 2 * jnp.pi * 4.5e9 * t
        sites = jnp.array([24, 47])

        def step(state, increment):
            half = update_h(state, vacuum, dt, h, **options)
            new = apply_pec_faces(update_e(half, vacuum, dt, h, **options), wall.pec_faces)
            ey = new.ey.at[sites, 0, 0].add(increment)
            energy = .5 * h ** 3 * (EPS * jnp.sum(state.ey ** 2) + MU * jnp.sum(state.hz * half.hz))
            work = h ** 3 * EPS * jnp.dot(increment, .5 * (ey[sites, 0, 0] + state.ey[sites, 0, 0]))
            return new._replace(ey=ey), (energy, work)

        drives = jnp.stack([window * jnp.cos(phase), sign * window * jnp.sin(phase)], axis=1)
        _, (energy, work) = jax.lax.scan(step, init_state(shape, field_dtype=jnp.float64), drives)
        energy, work = np.asarray(energy), np.asarray(work)
    assert energy.max() > 0
    assert np.max(np.abs(energy[1:] - energy[0] - np.cumsum(work[:-1]))) <= 1.e-9 * energy.max()


@pytest.mark.parametrize("order", [2, 4])
def test_lossy_walls_damp_the_box_at_the_closed_form_rate(order):
    side, height, sigma = .024, .012, 5.8e4
    f0 = 299792458. / np.sqrt(2) / side
    rs = np.sqrt(np.pi * f0 * MU / sigma)
    q = (np.pi * np.sqrt(2) * side) ** 3 * height * np.sqrt(MU / EPS) / (
        2 * np.pi ** 2 * rs * (4 * side ** 3 * height + 2 * side ** 4))

    def wave(t):
        u = t / .6e-9
        return jnp.where(u < 1., jnp.sin(jnp.pi * u) ** 4 * jnp.cos(2 * jnp.pi * f0 * t), 0.)

    with enable_x64():
        sim = Simulation(domain=(side, height, side), dx=.0015, boundary="pec", freq_max=12e9,
                         stencil_order=order, precision="float64")
        sim.add_wall_loss(faces=("x_lo", "x_hi", "y_lo", "y_hi", "z_lo", "z_hi"), sigma_bulk=sigma, f0=f0)
        sim.add_source((.012, .00525, .012), "ey", waveform=CustomWaveform(wave))
        sim.add_probe((.012, .00525, .012), "ey")
        result = sim.run(n_steps=6000)
        dt, record = float(result.dt), np.asarray(result.time_series[:, 0])
    t = np.arange(len(record)) * dt
    assert t[-1] >= .7e-9 + 120 / f0
    window = lambda start: (t >= start) & (t < start + 60 / f0)
    amplitude = [np.abs(np.sum(record[window(s)] * np.hanning(window(s).sum())
                               * np.exp(-2j * np.pi * f0 * t[window(s)]))) for s in (.7e-9, .7e-9 + 60 / f0)]
    measured = np.pi * f0 * (60 / f0) / np.log(amplitude[0] / amplitude[1])
    assert abs(q / measured - 1) < .02, (q, measured)
