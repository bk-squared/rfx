"""A batched ring-down finishes on two CPU threads (#2095).

Physical anchor: permittivity moves the PEC TM110 resonance as eps**(-1/2); batching moves nothing.
Before the repair the child process never returned with jaxlib 0.10.2.
"""
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
CHILD = """
import jax, jax.numpy as jnp, numpy as np
from tests.unit.sparams.test_ringdown_probe_channels_traced import evaluator, losses
evaluate = evaluator(900)
value = lambda p: jnp.sum(losses(evaluate(p))[0])
scales = jnp.asarray([1., 1.01], jnp.float32)
for transform, bar in ((lambda f: f, 1e-4), (jax.grad, 1e-3)):
    one = jax.jit(transform(value))
    single = np.asarray([one(p) for p in scales])
    batched = np.asarray(jax.jit(jax.vmap(transform(value)))(scales))
    assert np.all(np.isfinite(single)) and single[0] != single[1]
    assert np.all(np.abs(batched - single) <= bar*np.abs(single)), (batched, single)
print("finished")
"""


@pytest.mark.parametrize("threads", (1, 2))
def test_a_batched_ringdown_finishes_on_few_threads(threads):
    env = dict(os.environ, PJRT_NPROC=str(threads), JAX_PLATFORMS="cpu", PYTHONPATH=str(ROOT),
               XLA_FLAGS="--xla_force_host_platform_device_count=2")
    done = subprocess.run([sys.executable, "-c", CHILD], env=env, cwd=ROOT, timeout=300,
                          capture_output=True, text=True)
    assert done.returncode == 0 and "finished" in done.stdout, done.stderr[-2000:]
