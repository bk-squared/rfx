"""A declared graded dielectric has the same sensitivity through both entries."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tests._one_device_parity import assert_multi_device
from tests.contracts.path_equivalence.comparison import compare
from tests.contracts.run_forward_census import invoke
from tests.unit.runners.test_distributed_packed_cotangent import scene


@pytest.mark.distributed
def test_graded_traced_permittivity_matches_between_entries():
    def probe_energy(eps_r, entry):
        sim = scene(eps_r, amplitude=1.0, graded=True, sigma=0.01)
        result = invoke(sim, entry, "multi-device-graded", n_steps=20)
        assert_multi_device(sim, result)
        trace = jnp.asarray(result.time_series)
        return jnp.sum(trace ** 2), trace

    sensitivity = jax.grad(probe_energy, has_aux=True)
    eps = jnp.float32(2.0)
    run_grad, run_trace = sensitivity(eps, "run")
    forward_grad, forward_trace = sensitivity(eps, "forward")
    assert run_trace.shape == (20, 1) and np.any(np.asarray(run_trace))
    assert float(run_grad) != 0 and float(forward_grad) != 0
    compare(run_trace, forward_trace, record="time_series", kind="step", measurements=[])
    compare(run_grad, forward_grad, record="d(probe energy)/d(eps_r)",
            kind="accumulated", measurements=[])
