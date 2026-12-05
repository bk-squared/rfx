"""W0's replay compensates the identical terms without changing its publication."""
from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import pytest

from rfx.measurement import port_sampler
from rfx.stepping import ringdown_emulation
from tests.contracts import port_accumulator_assertions as judge


def check_replay(patch):
    samples = np.asarray([2**24, 1, 1, -2**24], np.float32)[:, None]
    fields = {name: np.zeros_like(samples) for name in ('hx', 'hy', 'hz')}
    zero = jnp.zeros(1, jnp.complex64)
    pm = SimpleNamespace(freqs=np.asarray([0.], np.float32), accs=(zero, zero, zero))
    def vi(lane, meta, metrics, e, hx, hy, hz):
        value = e*(1+1j)
        return value, value, value
    patch.setattr(ringdown_emulation, '_port_vi', vi)
    totals, per_step = ringdown_emulation._emulate_accumulators('uniform', pm, samples, fields, 1.)
    assert isinstance(totals, tuple) and len(totals) == 3
    assert isinstance(per_step, tuple) and len(per_step) == 2
    for total in totals:
        judge.exact(total, np.asarray([2+2j], np.complex64))
    for channel in per_step:
        judge.exact(channel, (samples.astype(np.complex64)*(1+1j)).astype(np.complex64))


def test_w0_identical_term_replay(monkeypatch):
    check_replay(monkeypatch)


def test_w0_direct_restoration_is_detected(monkeypatch):
    monkeypatch.setattr(port_sampler, 'compensated_add', lambda t, c, x: (t+x, c))
    judge.rejects(lambda: check_replay(monkeypatch))


def test_w0_two_mutation_meta_check(monkeypatch):
    monkeypatch.setattr(port_sampler, 'compensated_add', lambda t, c, x: (t+x, c))
    judge.rejects(lambda: check_replay(monkeypatch))
    monkeypatch.setattr(judge, 'exact', lambda *a: None)
    with pytest.raises(pytest.fail.Exception):
        judge.rejects(lambda: check_replay(monkeypatch))
