"""A refused value ends in its message also when one compiled call solves several times on several devices."""
import os
from pathlib import Path
import re
import subprocess
import sys

import jax
import jax.numpy as jnp
import pytest

from tests.contracts.test_multidevice_refusals import solve

pytestmark = pytest.mark.distributed

REPEAT = """
import jax, jax.numpy as jnp
from tests.contracts.test_multidevice_refusals import solve
matrix = jax.jit(lambda v: solve(v, 'eps', 'graded', 2, ports=True))
jax.block_until_ready(matrix(jnp.float32(2.)))
for _ in range(80):
    try:
        jax.block_until_ready(matrix(jnp.float32(.2)))
    except Exception as exc:
        assert 'cell Courant limit' in str(exc)
    else:
        raise AssertionError('the value was not refused')
print('refused 80 times')
"""


def _calls_host(line):
    return ' custom-call(' in line and 'callback' in line


def test_each_refusal_of_a_port_matrix_shares_a_loop_with_an_exchange():
    """XLA orders whole loops that exchange; a refusal beside another solve's exchange can end the process."""
    text = jax.jit(lambda v: solve(v, 'eps', 'graded', 2, ports=True)).lower(jnp.float32(2.)).compile().as_text()
    bodies = [body.splitlines() for body in text.split('\n}')]
    entry, = [lines for lines in bodies if any(line.startswith('ENTRY ') for line in lines)]
    assert not any(_calls_host(line) for line in entry)
    both = [lines for lines in bodies if lines is not entry and any(map(_calls_host, lines))
            and any(re.search(r' collective-permute(-start)?\(', line) for line in lines)]
    assert len(both) >= 2


def test_a_refused_port_matrix_never_ends_the_process():
    """Four threads: on JAX 0.11.1 the process ended after 1 to 26 refusals before."""
    root = str(Path(__file__).resolve().parents[2])
    flags = '--xla_force_host_platform_device_count=2 --xla_cpu_collective_call_terminate_timeout_seconds=20'
    done = subprocess.run([sys.executable, '-c', REPEAT], cwd=root, capture_output=True, text=True, timeout=300, env={
        **os.environ, 'JAX_PLATFORMS': 'cpu', 'NPROC': '4', 'XLA_FLAGS': flags, 'PYTHONPATH': root})
    assert done.returncode == 0, done.stderr[-2000:]
    assert 'refused 80 times' in done.stdout
