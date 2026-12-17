"""The settling witness's record storage: admitted from shapes, skipped when nothing reads it."""

import dataclasses
import tracemalloc
from unittest.mock import Mock

import jax.numpy as jnp
import numpy as np
import pytest

import rfx.sparams._tail_witness as tail_witness
from rfx import ringdown as rd
from rfx import Simulation
from rfx.measurement.record_end import _WITNESS_RECORD_COPIES

N, C = 4000, 50


def probe_block():
    t = np.arange(N)[:, None] * 1e-4
    return (np.exp(-t) * np.cos(2 * np.pi * .4 * t + np.linspace(0, 1, C)[None, :])).astype(np.float32)


def witness(records, **kw):
    return tail_witness.tail_share_witness(records, 1e-4, 0, [.4], freq_max=.5, **kw)


@pytest.mark.parametrize('shape', ['block', 'noncontiguous', 'rounding group'])
def test_record_copies_are_refused_before_any_is_made(monkeypatch, shape):
    """Over the bound, the witness allocates under a quarter of one complex128 record."""
    y = probe_block()
    records = [('block', y)]
    kw = {}
    if shape == 'noncontiguous':
        records = [('block', np.asfortranarray(y.reshape(N, 5, 10)))]
    if shape == 'rounding group':
        records = [('block', y), ('weak', y[:, :1] * 1e-12)]
        kw = dict(rounding_groups={'block': 'cell', 'weak': 'cell'})
    samples = sum(r.size for _, r in records)
    needed = _WITNESS_RECORD_COPIES * 16 * samples
    pencil = Mock(side_effect=AssertionError('pencil allocated'))
    monkeypatch.setattr(rd, '_pencil', pencil)
    monkeypatch.setattr(rd, 'IDENTIFY_MEMORY_BOUND_BYTES', needed - 1)
    tracemalloc.start()
    result = witness(records, **kw)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    pencil.assert_not_called()
    assert result.status == 'undetermined'
    assert f'({needed} bytes) at stage 0 (record copies; {_WITNESS_RECORD_COPIES} x {samples} complex samples)' in result.reason
    assert 'record fewer steps or probes, or raise rfx.ringdown.IDENTIFY_MEMORY_BOUND_BYTES' in result.reason
    assert peak < 16 * samples / 4


def test_admitted_record_copies_stay_inside_the_stage0_estimate(monkeypatch):
    """Two record lengths identify, and the copies alive when each identification starts fit the stage-0 estimate."""
    y = probe_block()
    records = [('block', y), ('short', y[: N // 2, : C // 2].copy())]
    samples = sum(r.size for _, r in records)
    needed = _WITNESS_RECORD_COPIES * 16 * samples
    alive = []
    identify = tail_witness._IDENTIFICATION.identify

    def spy(*args, **kwargs):
        alive.append(tracemalloc.get_traced_memory()[0])
        return identify(*args, **kwargs)

    monkeypatch.setattr(tail_witness, '_IDENTIFICATION',
                        dataclasses.replace(tail_witness._IDENTIFICATION, identify=spy))
    monkeypatch.setattr(rd, 'IDENTIFY_MEMORY_BOUND_BYTES', 2**33)
    tracemalloc.start()
    result = witness(records)
    tracemalloc.stop()
    assert 'identification would need' not in (result.reason or '')
    assert len(alive) == 4, result.reason
    assert max(alive) <= needed * (_WITNESS_RECORD_COPIES - 1) / _WITNESS_RECORD_COPIES


def _probed_box(dft_plane):
    sim = Simulation(freq_max=10e9, domain=(.012, .011, .006), dx=.001, boundary='pec')
    sim.add_source((.006, .005, .003), 'ez')
    for x in (.003, .006, .009):
        sim.add_probe((x, .004, .003), 'ez')
    if dft_plane:
        sim.add_dft_plane_probe(axis='z', coordinate=.003, component='ez',
                                freqs=jnp.linspace(3e9, 9e9, 4))
    return sim


@pytest.mark.parametrize('dft_plane', [False, True], ids=['time_series only', 'dft plane read'])
def test_forward_runs_the_witness_only_for_outputs_it_guards(dft_plane):
    """A forward() that returns only probe series computes no settling witness."""
    sim = _probed_box(dft_plane)
    run_witness = Mock(wraps=sim._run_settling_witness)
    sim._run_settling_witness = run_witness
    result = sim.forward(n_steps=200, skip_preflight=True)
    assert np.asarray(result.time_series).shape == (200, 3)
    assert run_witness.call_count == int(dft_plane)
