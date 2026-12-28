"""Final fields of a several-device run are one copy, equal to one device."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx import Simulation
from rfx.sources.sources import GaussianPulse

pytestmark = pytest.mark.distributed
FIELDS = ('ex', 'ey', 'ez', 'hx', 'hy', 'hz')
DX = 1e-3


def run(graded, devices, cells):
    profile = {'dx_profile': np.full(cells, DX), 'dz_profile': np.linspace(DX, 1.2 * DX, 8)} if graded else {}
    height = float(np.sum(profile['dz_profile'])) if graded else 8 * DX
    sim = Simulation(freq_max=10e9, domain=(cells * DX, 8 * DX, height), dx=DX,
                     boundary='cpml', cpml_layers=4, precision='float32', **profile)
    centre = (cells // 2 * DX, 4 * DX, 4 * DX)
    sim.add_source(centre, 'ez', amplitude_kind='current', waveform=GaussianPulse(f0=5e9, bandwidth=.8))
    sim.add_probe(centre, 'ez')
    kwargs = {} if devices is None else {'devices': devices}
    return sim.run(n_steps=60, skip_preflight=True, compute_s_params=False, **kwargs)


@pytest.mark.parametrize('graded', [False, True], ids=['uniform', 'graded'])
@pytest.mark.parametrize('count,cells', [(2, 12), (2, 13), (3, 12), (3, 13), (3, 14)])
def test_final_fields_are_one_copy_equal_to_one_device(graded, count, cells):
    devices = jax.devices('cpu')[:count]
    if len(devices) < count:
        pytest.skip(f'needs {count} devices')
    one, several = run(graded, None, cells), run(graded, devices, cells)
    whole = sum(getattr(one.state, name).nbytes for name in FIELDS)
    held = sum(shard.data.nbytes for name in FIELDS
               for shard in getattr(several.state, name).addressable_shards)
    assert held == whole
    for family in ('e', 'h'):
        peak = max(float(np.max(np.abs(getattr(one.state, family + axis)))) for axis in 'xyz')
        assert peak > 0
        for axis in 'xyz':
            expected = np.asarray(getattr(one.state, family + axis))
            actual = np.asarray(getattr(several.state, family + axis))
            assert actual.shape == expected.shape
            assert np.max(np.abs(actual - expected)) <= 1e-4 * peak


@pytest.mark.parametrize('graded', [False, True], ids=['uniform', 'graded'])
@pytest.mark.parametrize('cells', [12, 13])
def test_final_fields_combine_with_the_other_results(graded, cells):
    devices = jax.devices('cpu')[:2]
    if len(devices) < 2:
        pytest.skip('needs 2 devices')

    def read(result):
        scaled = result.state.ez / jnp.max(jnp.abs(result.time_series))
        energy = jax.jit(lambda state: jnp.sum(state.ex ** 2 + state.ey ** 2 + state.ez ** 2) + state.step)(result.state)
        return np.asarray(scaled), float(energy)

    (one, one_energy), (several, several_energy) = read(run(graded, None, cells)), read(run(graded, devices, cells))
    assert np.max(np.abs(one)) > 0
    assert np.max(np.abs(several - one)) <= 1e-4 * np.max(np.abs(one))
    assert abs(several_energy - one_energy) <= 1e-4 * one_energy
