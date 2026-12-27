"""On a uniform grid the several-device time loop writes into the buffers of its starting fields."""
import jax
import numpy as np
import pytest

import rfx.stepping.slab_wrap as slab_wrap
from rfx import Simulation
from rfx.sources.sources import GaussianPulse

DX = 1e-3


def model(graded, boundary='cpml'):
    extra = {'cpml_layers': 4} if boundary == 'cpml' else {}
    if graded:
        extra['dz_profile'] = np.r_[np.full(8, DX), np.full(8, .8 * DX), np.full(8, DX)]
    height = float(np.sum(extra['dz_profile'])) if graded else .02
    sim = Simulation(freq_max=10e9, domain=(.024, .016, height), dx=DX, boundary=boundary,
                     precision='float32', **extra)
    centre = (.012, .008, .008)
    sim.add_source(centre, 'ez', amplitude_kind='current', waveform=GaussianPulse(f0=5e9, bandwidth=.8))
    sim.add_probe(centre, 'ez')
    return sim


@pytest.mark.parametrize('boundary', ('cpml', 'pec'))
@pytest.mark.parametrize('graded', (False, True), ids=('uniform', 'graded'))
def test_start_is_reused_and_result_unchanged(graded, boundary, monkeypatch):
    devices = jax.devices()[:2]
    original, starts = slab_wrap.run_steps, []

    def watched(carry, *args, **kwargs):
        starts.append(carry['fdtd'].ex)
        return original(carry, *args, **kwargs)

    def kept(carry, *args, **kwargs):
        return original(jax.tree.map(lambda a: a.copy(), carry), *args, **kwargs)

    import rfx.runners._distributed_nu_wrapped as graded_loop
    results = []
    for loop in (kept, watched):
        monkeypatch.setattr(slab_wrap, 'run_steps', loop)
        monkeypatch.setattr(graded_loop, 'run_steps', loop)
        results.append(model(graded, boundary).run(n_steps=30, devices=devices, skip_preflight=True,
                                                   compute_s_params=False))
    assert len(starts) == 1 and starts[0].is_deleted() == (not graded)
    kept_result, reused = results
    assert np.any(reused.time_series)
    np.testing.assert_array_equal(kept_result.time_series, reused.time_series)
    for name in ('ex', 'ey', 'ez', 'hx', 'hy', 'hz'):
        np.testing.assert_array_equal(getattr(kept_result.state, name), getattr(reused.state, name))
