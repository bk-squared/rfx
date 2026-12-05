"""Answer-7 eager SParamProbe updates retain bit-exact time-ordered direct sums."""
from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import pytest

from rfx.measurement import probes
from tests.contracts import port_accumulator_assertions as judge


@pytest.mark.parametrize('wire', [False, True])
def test_eager_helpers_are_bit_exact_direct_sums(monkeypatch, wire):
    zero = jnp.zeros(1, jnp.complex64)
    probe = probes.SParamProbe(zero, zero, zero, np.asarray([0.], np.float32),
                              (1, 1, 1), 'ez', 4, 'rect', .25, zero, zero)
    assert probe._fields == ('v_dft', 'i_dft', 'v_inc_dft', 'freqs', 'port_index',
                             'component', 'total_steps', 'window', 'window_alpha',
                             'v_port_dft', 'v_ref_dft')
    physical = probes.update_wire_sparam_probe if wire else probes.update_sparam_probe
    reference = probes.update_wire_drive_ref_probe if wire else probes.update_lumped_drive_ref_probe
    expected = {key: np.zeros(1, np.complex64) for key in
                ('v_dft', 'i_dft', 'v_inc_dft', 'v_port_dft', 'v_ref_dft')}
    for n, value in enumerate((2**24*(1+1j), 1+1j, 1+1j, -2**24*(1+1j))):
        sample = jnp.asarray(value, jnp.complex64)
        monkeypatch.setattr(probes, '_project_port', lambda *args, **kwargs: (sample, sample, sample))
        monkeypatch.setattr(probes, 'port_voltage', lambda *args, **kwargs: sample)
        monkeypatch.setattr(probes, 'wire_port_voltage', lambda *args, **kwargs: sample)
        state, grid = SimpleNamespace(step=jnp.int32(n+1)), SimpleNamespace()
        port = SimpleNamespace(excitation=lambda t: sample)
        probe = reference(probe, state, grid, port, 1.)
        probe = physical(probe, state, grid, port, 1., **({'n_live': 1} if wire else {}))
        for key in expected:
            if key == 'v_port_dft' and not wire:
                continue
            expected[key] = (expected[key]+np.asarray(value, np.complex64)).astype(np.complex64)
        for key, want in expected.items():
            judge.exact(getattr(probe, key), want)
    for key in expected:
        judge.exact(getattr(probe, key), np.zeros(1, np.complex64))
    assert not any('comp' in field and field != 'component' for field in probe._fields)
