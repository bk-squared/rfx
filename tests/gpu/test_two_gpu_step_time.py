"""Two GPUs take a time step in clearly less time than one."""
import time

import jax
import numpy as np
import pytest

from rfx import Box, GaussianPulse, Simulation

pytestmark = pytest.mark.multi_gpu


def _step_seconds(devices, graded, short=100, extra=2000):
    def call(steps):
        kwargs, height = {}, .2
        if graded:
            cells = np.full(200, 1e-3)
            cells[66:100] = .8e-3
            kwargs, height = dict(dz_profile=cells), float(cells.sum())
        sim = Simulation(freq_max=10e9, domain=(.2, .2, height), dx=1e-3,
                         boundary="cpml", cpml_layers=8, **kwargs)
        sim.add_material("block", eps_r=4., sigma=.02)
        sim.add(Box((.09, .06, .06), (.12, .14, .09)), material="block")
        sim.add_source((.084, .1, .11), "ez", waveform=GaussianPulse(f0=5e9))
        sim.add_probe((.106, .1, .11), "ez")
        start = time.perf_counter()
        result = sim.run(n_steps=steps, devices=devices, skip_preflight=True, compute_s_params=False)
        jax.block_until_ready((result.time_series, result.state.ez, result.state.hz))
        return time.perf_counter() - start, np.asarray(result.time_series)

    call(short)
    samples = []
    for _ in range(3):
        before, _ = call(short)
        after, record = call(short + extra)
        samples.append((after - before) / extra)
    return float(np.median(samples)), record


@pytest.mark.parametrize("graded", [False, True])
def test_two_gpus_shorten_the_step(gpu_pair, graded, record_property):
    """Half the cells per GPU: 0.5 plus the exchange. Rebuilding whole fields for one plane gave 0.72 to 0.80."""
    one, reference = _step_seconds(None, graded)
    two, record = _step_seconds(list(gpu_pair), graded)
    record_property("two_over_one", two / one)
    peak = np.abs(reference).max()
    np.testing.assert_allclose(record, reference, rtol=0, atol=9 * np.spacing(np.float32(peak)))
    assert two / one < .66
