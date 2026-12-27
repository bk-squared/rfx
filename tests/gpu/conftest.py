"""Require real local devices on the default backend for every reference run."""
import jax
import pytest


def local_gpus(count):
    devices = jax.local_devices()
    if len(devices) < count or any(d.platform != 'gpu' for d in devices):
        pytest.skip(f'needs {count} local GPUs on the default backend')
    assert jax.process_count() == 1
    return devices[:count]


@pytest.fixture(scope='module')
def gpu_pair():
    return local_gpus(2)


@pytest.fixture(scope='module')
def gpu_triple():
    return local_gpus(3)
