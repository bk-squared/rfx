"""Independent exact judges and isolated precision processes for port controls."""
import os
from pathlib import Path
import subprocess
import sys

import jax
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]


def exact(actual, expected):
    """Require shape, dtype and storage bytes, with no numeric tolerance."""
    a, b = np.asarray(actual), np.asarray(expected)
    assert a.shape == b.shape, (a.shape, b.shape)
    assert a.dtype == b.dtype, (a.dtype, b.dtype)
    assert a.tobytes() == b.tobytes(), (a, b)


def rejects(check):
    """A falsifier must reach the mandatory assertion and make it fail."""
    jax.clear_caches()
    with pytest.raises(AssertionError):
        check()


def precision_process(module, function):
    """Run only the named control in a fresh x64 interpreter."""
    env = dict(os.environ, JAX_ENABLE_X64='1')
    code = f'from {module} import {function}; {function}()'
    result = subprocess.run([sys.executable, '-c', code], cwd=ROOT, env=env,
                            capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stdout + result.stderr
