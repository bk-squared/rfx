"""A graded run beside a magnetic wall refuses current moments by name, on two devices as on one.

An electric-current monitor cannot see the magnetic surface current of a PMC face.
"""
import numpy as np
import pytest

from rfx import Simulation
from rfx.boundaries.spec import Boundary, BoundarySpec
from tests._multi_device_scene import host_devices
from tests.unit.runners._graded_records_scene import record


@pytest.mark.parametrize('entry', ['run', 'forward'])
def test_pmc_moments_refusal(entry):
    sim = Simulation(freq_max=15e9, domain=(15e-3, 9e-3, 10.1e-3), dx=1e-3,
        dz_profile=np.r_[1e-3, np.linspace(.85e-3, 1.15e-3, 8), 1e-3],
        boundary=BoundarySpec(x=Boundary('pec', 'pmc'), y='pec', z='pec'))
    sim.add_source((5.1e-3, 2.7e-3, 4.3e-3), 'ez', amplitude_kind='field')
    sim.add_current_moment_monitor((2e-3, 1e-3, 1e-3), (12e-3, 7e-3, 8e-3),
                                  block_size=2e-3, freqs=[3e9])
    kwargs = dict(n_steps=4, skip_preflight=True, devices=host_devices(2))
    if entry == 'forward':
        kwargs['distributed'] = True
    with pytest.raises(NotImplementedError) as failure:
        getattr(sim, entry)(**kwargs)
    message = str(failure.value)
    assert 'current-moment' in message and 'PMC' in message, message
    record('pmc_refusal', dict(record='moments', entry=entry), dict(message=message))
