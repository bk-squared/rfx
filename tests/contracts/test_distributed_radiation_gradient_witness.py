"""One dielectric parameter, all angular and flux derivatives, three record lengths."""
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx import Simulation, compute_far_field_jax, directivity, flux_spectrum
from rfx.antenna import ETA_0, _total_radiated_power
from rfx.geometry.rasterize_grid import coords_from_nonuniform_grid
from rfx.measurement._radiated_power import integrate_radiated_power
from rfx.ringdown import gradient_witness
from rfx.sources.sources import GaussianPulse
from tests._multi_device_scene import host_devices


BINS = np.array([8e9, 11e9, 14e9])
THETA = np.linspace(0, np.pi, 19)
PHI = np.linspace(0, 2 * np.pi, 36, endpoint=False)
STEPS = (384, 512, 768)


def _scene():
    dx = np.r_[np.ones(10), .96, 1.04, 1.04, .96, np.ones(10)] * 1e-3
    sim = Simulation(freq_max=15e9, domain=(.024, .018, .018), dx=1e-3,
                     dx_profile=dx, boundary='cpml', cpml_layers=4)
    pulse = GaussianPulse(f0=12e9, bandwidth=1., cutoff=5.)
    sim.add_source((.009, .008, .009), 'ez', amplitude_kind='current', waveform=pulse)
    sim.add_ntff_box((.006, .006, .006), (.018, .012, .012), freqs=BINS)
    sim.add_flux_monitor(axis='y', coordinate=.013, freqs=BINS, name='flux')
    report = sim.preflight()
    print(report.format(), file=sys.stderr)
    assert report.ok
    grid = sim._build_nonuniform_grid()
    drive = np.abs(np.asarray(pulse(jnp.arange(STEPS[0]) * grid.dt)))
    tail = drive[STEPS[0] // 2:].max() / drive.max()
    assert tail <= 1e-6
    coords = coords_from_nonuniform_grid(grid)
    x, y, z = np.ix_(coords.x, coords.y, coords.z)
    block = ((x > .0105) & (x < .0145) & (y > .0075) & (y < .0105)
             & (z > .0075) & (z < .0105))
    seam = (grid.shape[0] + 1) // 2
    counts = [part.sum() for part in np.split(block, [seam])]
    print(grid.shape, 'dielectric cells', counts, 'drive tail', tail, file=sys.stderr)
    assert block.shape == grid.shape and min(counts) > 0
    return sim, jnp.asarray(block)


def _gradients(sim, block, steps, devices):
    options = dict(distributed=True, devices=devices) if devices else {}

    def observables(eps):
        result = sim.forward(eps_override=jnp.where(block, eps, 1.), n_steps=steps,
                             checkpoint=False, skip_preflight=True, **options)
        ff = compute_far_field_jax(result.ntff_data, result.ntff_box, result.grid, THETA, PHI)
        intensity = (jnp.abs(ff.E_theta)**2 + jnp.abs(ff.E_phi)**2) / (2 * ETA_0)
        power = integrate_radiated_power(intensity, THETA, PHI, jax_trapezoid=True)
        peak = jnp.max(intensity, axis=(1, 2))
        dbi = 10 * (jnp.log10(4 * jnp.pi * peak) - jnp.log10(power))
        return ff, power, dbi, flux_spectrum(result.flux_monitors['flux'])

    value, gradient = jax.jvp(observables, (jnp.float32(1.6),), (jnp.float32(1.),))
    ff, power, dbi, _ = value
    np.testing.assert_array_equal(ff.freqs, BINS.astype(np.float32))
    np.testing.assert_allclose(power, _total_radiated_power(ff), rtol=1e-4)
    np.testing.assert_allclose(dbi, directivity(ff), rtol=1e-4)
    field, dp, dd, df = gradient
    return dict(theta=field.E_theta, phi=field.E_phi, power=dp, directivity=dd, flux=df)


@pytest.mark.distributed
def test_longer_record_radiation_gradients():
    devices = host_devices(2)
    sim, block = _scene()
    gradients = {}
    for n, target in ((1, None), (2, devices)):
        for steps in STEPS:
            row = _gradients(sim, block, steps, target)
            gradients[n, steps] = jax.tree.map(np.asarray, row)
            for name, array in gradients[n, steps].items():
                assert array.shape[0] == len(BINS) and np.isfinite(array).all(), (n, steps, name)
                peaks = np.abs(array.reshape(len(BINS), -1)).max(axis=1)
                assert (peaks > 0).all(), (n, steps, name)
                print(n, steps, name, peaks, file=sys.stderr)

    failures = []
    for n in (1, 2):
        for steps in STEPS[:-1]:
            for name, short in gradients[n, steps].items():
                long = gradients[n, STEPS[-1]][name]
                w = gradient_witness(short, long, against='longer_record', bin_axis=0, bar=.01)
                print('length', n, steps, name, w.value, file=sys.stderr)
                if not (w.judged and w.ok):
                    failures.append((n, steps, name, w))
    for steps in STEPS:
        for name, one in gradients[1, steps].items():
            two = gradients[2, steps][name]
            axes = tuple(range(1, one.ndim))
            ratio = np.max(np.abs(two - one), axis=axes) / np.max(np.abs(one), axis=axes)
            print('devices', steps, name, ratio, file=sys.stderr)
            if not (ratio <= 1e-4).all():
                failures.append((steps, name, ratio))
    assert not failures, failures
