"""Check a moving node's field derivatives against two longer records."""

import jax
import jax.numpy as jnp
import numpy as np

from rfx import GaussianPulse, Simulation
from rfx.measurement.dft import transform
from rfx.runners.nonuniform import pos_to_nu_index


def test_traced_width_probe_and_plane_against_longer_records():
    """The probe and plane follow one x node. Its adjacent cells keep their total length."""
    nominal = np.full(16, .001)
    nominal[9:11] = (.0011, .0009)
    freqs = np.array([6e9, 8e9, 10e9])
    pixel = (.0101, .007, .008)

    def read(delta, n):
        widths = jnp.asarray(nominal, dtype=jnp.float32).at[9].add(delta).at[10].add(-delta)
        sim = Simulation(freq_max=15e9, domain=(.016,) * 3, dx=.001,
                         dx_profile=widths, nominal_profiles={'x': nominal},
                         boundary='cpml', cpml_layers=5, dt=1.4e-12, dt_min_cell=.00085)
        sim.add_source((.005, .008, .008), 'ez', waveform=GaussianPulse(f0=10e9, bandwidth=.8),
                       amplitude_kind='current')
        sim.add_vector_probe((.0101, .008, .008))
        sim.add_dft_plane_probe(axis='x', coordinate=pixel[0], component='ez',
                                freqs=freqs, name='plane')
        result = sim.forward(n_steps=n, checkpoint=False)
        plane = result.dft_planes['plane']
        _, y, z = pos_to_nu_index(result.grid, pixel)
        signal = result.time_series[:, 2]
        return signal[159], transform(signal, freqs, result.dt, 'E'), plane.accumulator[:, y, z]

    def derivative(n):
        _, slopes = jax.jvp(lambda d: read(d, n), (jnp.float32(0.),), (jnp.float32(1.),))
        assert slopes[1].shape == slopes[2].shape == freqs.shape
        for slope in slopes:
            assert np.isfinite(slope).all()
            assert np.all(np.abs(slope) > 0.)
        return slopes

    short = derivative(512)
    for steps in (768, 1152):
        long = derivative(steps)
        for earlier, later in zip(short, long):
            np.testing.assert_allclose(earlier, later, rtol=.01, atol=0.)
        short = long
