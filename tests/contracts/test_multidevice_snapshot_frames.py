"""Full field frames of a several-device run are one copy, equal to one device."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx import Simulation, SnapshotSpec
from rfx.animation import save_field_animation
from rfx.checkpoint import load_snapshots, save_snapshots
from rfx.sources.sources import GaussianPulse

pytestmark = pytest.mark.distributed
DX = 1e-3
SPEC = SnapshotSpec(interval=5, components=('ex', 'ez', 'hy'))
CASES = [(2, 12), (2, 13), (3, 12), (3, 13), (3, 14)]


def scene(graded, cells):
    profile = {'dx_profile': np.full(cells, DX), 'dz_profile': np.linspace(DX, 1.2 * DX, 8)} if graded else {}
    height = float(np.sum(profile['dz_profile'])) if graded else 8 * DX
    sim = Simulation(freq_max=10e9, domain=(cells * DX, 8 * DX, height), dx=DX,
                     boundary='cpml', cpml_layers=4, precision='float32', **profile)
    centre = (cells // 2 * DX, 4 * DX, 4 * DX)
    sim.add_source(centre, 'ez', amplitude_kind='current', waveform=GaussianPulse(f0=5e9, bandwidth=.8))
    sim.add_probe(centre, 'ez')
    return sim


def cpus(count):
    devices = jax.devices('cpu')[:count]
    if len(devices) < count:
        pytest.skip(f'needs {count} devices')
    return devices


def run(graded, cells, devices=None):
    kwargs = {} if devices is None else {'devices': devices}
    return scene(graded, cells).run(n_steps=60, snapshot=SPEC, skip_preflight=True,
                                    compute_s_params=False, **kwargs)


@pytest.mark.parametrize('graded', [False, True], ids=['uniform', 'graded'])
@pytest.mark.parametrize('count,cells', CASES)
def test_frames_are_one_copy_equal_to_one_device(graded, count, cells):
    one, several = run(graded, cells), run(graded, cells, cpus(count))
    assert set(several.snapshots) == set(SPEC.components)
    for name in SPEC.components:
        expected, frames = np.asarray(one.snapshots[name]), several.snapshots[name]
        assert frames.shape == expected.shape and frames.dtype == expected.dtype
        assert sum(shard.data.nbytes for shard in frames.addressable_shards) == expected.nbytes
        peak = np.max(np.abs(expected))
        assert peak > 0
        assert np.max(np.abs(np.asarray(frames) - expected)) <= 9 * np.spacing(np.float32(peak))


@pytest.mark.parametrize('graded', [False, True], ids=['uniform', 'graded'])
@pytest.mark.parametrize('count,cells', [(2, 13), (2, 12), (3, 13)])
def test_gradient_of_the_frames_matches_one_device(graded, count, cells):
    devices = cpus(count)
    sim = scene(graded, cells)
    shape = sim._build_nonuniform_grid().shape if graded else sim._build_grid().shape
    weights = np.random.default_rng(4891).normal(size=(4,) + shape).astype(np.float32)

    def gradient(**kwargs):
        def loss(eps):
            frames = sim.forward(eps_override=eps, n_steps=20, snapshot=SPEC, skip_preflight=True, **kwargs).snapshots
            return sum(jnp.sum(weights * frames[name] ** 2) / scale[name] for name in SPEC.components)
        return np.asarray(jax.grad(loss)(jnp.full(shape, 2., jnp.float32)))

    frames = sim.forward(eps_override=jnp.full(shape, 2., jnp.float32), n_steps=20, snapshot=SPEC,
                         skip_preflight=True).snapshots
    scale = {name: float(np.max(np.abs(np.asarray(frames[name])))) ** 2 for name in SPEC.components}
    one, several = gradient(), gradient(distributed=True, devices=devices)
    assert np.max(np.abs(one)) > 0
    assert np.max(np.abs(several - one)) <= 1e-4 * np.max(np.abs(one))


@pytest.mark.parametrize('cells', [12, 13])
def test_frames_are_read_as_one_device_frames(cells, tmp_path):
    one, several = run(False, cells), run(False, cells, cpus(2))
    energy = jax.jit(lambda result, probe: sum(jnp.sum(a ** 2) for a in result.values()) + jnp.max(probe))
    a, b = (float(energy(r.snapshots, r.time_series)) for r in (one, several))
    assert abs(a - b) <= 1e-4 * abs(a)
    save_snapshots(tmp_path / 'frames.h5', several.snapshots)
    loaded, _ = load_snapshots(tmp_path / 'frames.h5')
    for name in SPEC.components:
        np.testing.assert_array_equal(np.asarray(loaded[name]), np.asarray(several.snapshots[name]))
    path = tmp_path / 'frames.gif'
    save_field_animation(several, str(path), component='ez')
    assert path.stat().st_size > 0
