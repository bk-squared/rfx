"""The settling witness checks its own record copies against the identification bound before making them."""

import tracemalloc

import numpy as np

from rfx import ringdown as rd
from rfx.sparams._tail_witness import tail_share_witness

N, C = 4000, 50


def records():
    t = np.arange(N)[:, None]
    phase = np.linspace(0, np.pi, C)[None, :]
    y = (np.exp(-t / 900.) * np.cos(2 * np.pi * .1 * t + phase)).astype(np.float32)
    y[:200] *= np.linspace(0, 1, 200, dtype=np.float32)[:, None]
    return [('probes', y)]


def run(bound, monkeypatch):
    monkeypatch.setattr(rd, 'IDENTIFY_MEMORY_BOUND_BYTES', bound)
    data = records()
    tracemalloc.start()
    try:
        result = tail_share_witness(data, 1., 200, [.1], freq_max=.45)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return result, peak


def test_witness_over_the_bound_makes_no_record_copy(monkeypatch):
    needed = 5 * 16 * N * C
    result, peak = run(needed - 1, monkeypatch)
    assert result.status == 'undetermined'
    assert f'({needed} bytes) at stage 0 (record copies, samples={N}, C={C})' in result.reason
    assert peak < 16 * N * C / 2, peak


def test_witness_at_the_bound_identifies(monkeypatch):
    result, peak = run(2**80, monkeypatch)
    assert 'at stage 0' not in (result.reason or '')
    assert result.status != 'undetermined', result.reason
    assert peak >= 16 * N * C
