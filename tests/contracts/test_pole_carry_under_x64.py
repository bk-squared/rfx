"""Pole media under JAX x64 with precision='float32': one carry dtype on every entry and path.

The Debye/Lorentz polarization carry follows the run's field dtype (float32),
not the ambient x64 default. A float64 carry on one entry or one device count
moved the probe record by 3.8e-6 (Debye) and 6.6e-6 (Lorentz) of its peak on
this box, rfx#3282.
"""
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tests.contracts.run_forward_census import BUILDERS, run_l2

PATHS = ('uniform', 'graded', 'multi-device-uniform', 'multi-device-graded')
POLES = ('M-debye', 'M-lorentz')


def probe_record(declaration, entry, path):
    with jax.enable_x64(True):
        outcome = run_l2(BUILDERS[declaration], entry, path)
    assert outcome['outcome'] == 'admitted', outcome
    return np.asarray(outcome['result'].time_series)


@pytest.mark.parametrize('path', PATHS)
@pytest.mark.parametrize('declaration', POLES)
def test_run_and_forward_bit_identical_under_x64(declaration, path):
    ran = probe_record(declaration, 'run', path)
    forward = probe_record(declaration, 'forward', path)
    assert ran.dtype == forward.dtype == np.float32
    assert ran.tobytes() == forward.tobytes()


@pytest.mark.parametrize('declaration', POLES)
def test_one_and_two_devices_bit_identical_under_x64(declaration):
    one = probe_record(declaration, 'run', 'uniform')
    two = probe_record(declaration, 'run', 'multi-device-uniform')
    assert one.tobytes() == two.tobytes()


@pytest.mark.parametrize('entry', ('run', 'forward'))
@pytest.mark.parametrize('declaration', POLES)
def test_multi_device_graded_carry_follows_fields_under_x64(declaration, entry):
    from rfx.runners import distributed_nu
    states = []
    step = distributed_nu.run_nonuniform_distributed_pec

    def spy(*args, **kwargs):
        for name in ('debye', 'lorentz'):
            if kwargs.get(name) is not None:
                states.append(kwargs[name][1])
        return step(*args, **kwargs)

    with patch.object(distributed_nu, 'run_nonuniform_distributed_pec', spy):
        probe_record(declaration, entry, 'multi-device-graded')
    assert states
    dtypes = {leaf.dtype for state in states for leaf in jax.tree.leaves(state)}
    assert dtypes == {jnp.dtype(jnp.float32)}, dtypes


def test_graded_debye_decay_uses_float32_under_x64():
    from rfx.materials import debye

    update = debye.debye_e_component
    products = set()

    def observe(coeffs, c, e_old, curl, p, *args, **kwargs):
        products.add((coeffs.alpha * p).dtype)
        return update(coeffs, c, e_old, curl, p, *args, **kwargs)

    with patch.object(debye, 'debye_e_component', observe):
        for path in ('graded', 'multi-device-graded'):
            products.clear()
            probe_record('M-debye', 'run', path)
            assert products == {jnp.dtype(jnp.float32)}, path
