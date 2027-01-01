"""The settling witness's record storage: admitted from shapes, skipped when nothing reads it."""

import dataclasses
import tracemalloc
from unittest.mock import Mock

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import rfx.measurement.record_end as record_end
import rfx.sparams._tail_witness as tail_witness
from rfx import ringdown as rd
from rfx import Simulation
from rfx.measurement.record_storage import WITNESS_RECORD_COPIES

N, C = 4000, 50


def probe_block():
    t = np.arange(N)[:, None] * 1e-4
    return (np.exp(-t) * np.cos(2 * np.pi * .4 * t + np.linspace(0, 1, C)[None, :])).astype(np.float32)


def witness(records, freqs=(.4,), **kw):
    return tail_witness.tail_share_witness(records, 1e-4, 0, freqs, freq_max=.5, **kw)


@pytest.mark.parametrize('shape', ['block', 'noncontiguous', 'rounding group', 'list',
                                   'list of 0-d rows', 'list of 2-D rows'])
def test_record_copies_are_refused_before_any_is_made(monkeypatch, shape):
    """Over the bound, the witness allocates under a quarter of one complex128 record.

    A first unmeasured call keeps the modules it loads, half a megabyte, out of the peak.
    """
    y = probe_block()
    records = [('block', y)]
    kw = {}
    if shape == 'noncontiguous':
        records = [('block', np.asfortranarray(y.reshape(N, 5, 10)))]
    if shape == 'rounding group':
        records = [('block', y), ('weak', y[:, :1] * 1e-12)]
        kw = dict(rounding_groups={'block': 'cell', 'weak': 'cell'})
    if shape == 'list':
        records = [('probe', y[:, 0].tolist())]
    if shape == 'list of 0-d rows':
        records = [('probe', [np.array(v) for v in y[:, 0]])]
    if shape == 'list of 2-D rows':
        records = [('block', [row.reshape(5, 10) for row in y])]
    samples = sum(np.size(r) for _, r in records)
    needed = WITNESS_RECORD_COPIES * 16 * samples
    pencil = Mock(side_effect=AssertionError('pencil allocated'))
    monkeypatch.setattr(rd, '_pencil', pencil)
    monkeypatch.setattr(rd, 'IDENTIFY_MEMORY_BOUND_BYTES', needed - 1)
    witness(records, **kw)
    tracemalloc.start()
    result = witness(records, **kw)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    pencil.assert_not_called()
    assert result.status == 'undetermined'
    assert f'({needed} bytes) at stage 0 (record copies; {WITNESS_RECORD_COPIES} x {samples} complex samples)' in result.reason
    assert 'record fewer steps or probes, or raise rfx.ringdown.IDENTIFY_MEMORY_BOUND_BYTES' in result.reason
    assert peak < 16 * samples / 4


def test_traced_bins_read_no_record_over_the_bound(monkeypatch):
    """With traced read bins, a refused witness never runs the rounding check on concrete records."""
    y = probe_block()
    records = [('block', y), ('weak', y[:, :1] * 1e-12)]
    monkeypatch.setattr(record_end, '_rounding_only_records', Mock(side_effect=AssertionError('records read')))
    monkeypatch.setattr(rd, 'IDENTIFY_MEMORY_BOUND_BYTES', 1)
    out = []

    def traced(freqs):
        out.append(witness(records, freqs=freqs, rounding_groups={'block': 'cell', 'weak': 'cell'}))
        return freqs

    jax.make_jaxpr(traced)(jnp.array([.4]))
    assert out[0].status == 'undetermined' and out[0].reason == 'read bins are traced'


def test_unreadable_record_keeps_its_conversion_verdict():
    """A ragged record still reads undetermined with its conversion error, at the default bound."""
    result = witness([('ragged', [[1., 2.], [3.]])])
    assert result.status == 'undetermined'
    assert result.reason.startswith('ragged: ') and 'inhomogeneous' in result.reason


def _two_lengths():
    y = probe_block()
    return [('block', y), ('short', y[: N // 2, : C // 2].copy())], dict()


def _full_rank(n):
    noise = np.random.default_rng(42).normal(size=(n, 2))
    return [('noise', noise)], dict(dt=1., freqs=[.1], freq_max=.45)


def _alive_at_identification(records, kw):
    """Traced bytes alive as each identification starts, and the poles each one returns."""
    alive, poles = [], []
    identify = tail_witness._IDENTIFICATION.identify

    def spy(*args, **kwargs):
        alive.append(tracemalloc.get_traced_memory()[0])
        model = identify(*args, **kwargs)
        poles.append(len(model.s) + len(model.s_growing))
        return model

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(tail_witness, '_IDENTIFICATION',
                      dataclasses.replace(tail_witness._IDENTIFICATION, identify=spy))
        patch.setattr(rd, 'IDENTIFY_MEMORY_BOUND_BYTES', 2**33)
        tracemalloc.start()
        try:
            result = tail_witness.tail_share_witness(records, kw.get('dt', 1e-4), 0, kw.get('freqs', [.4]),
                                                     freq_max=kw.get('freq_max', .5))
        finally:
            tracemalloc.stop()
    assert 'identification would need' not in (result.reason or '')
    return alive, poles, result


def test_two_record_lengths_keep_their_copies_inside_the_stage0_estimate():
    """At 250,000 samples, the copies alive as each identification starts leave one record copy of the estimate for its window.

    A first unmeasured run keeps first-use imports out.
    """
    _alive_at_identification(*_full_rank(256))
    records, kw = _two_lengths()
    samples = sum(r.size for _, r in records)
    alive, _, result = _alive_at_identification(records, kw)
    assert len(alive) == 4, result.reason
    assert max(alive) <= 16 * samples * (WITNESS_RECORD_COPIES - 1)


def test_full_rank_records_add_at_most_eight_copies_per_added_sample():
    """With poles over a quarter of the rows, each added sample adds at most eight complex copies alive as an identification starts.

    The slope from 256 to 512 rows leaves out what does not grow with the record
    (Python objects and single-bin arrays), which at a few hundred rows is over a
    record copy by itself. A first unmeasured run keeps first-use imports out.
    """
    small, large = _full_rank(256), _full_rank(512)
    _alive_at_identification(*small)
    alive_small, _, _ = _alive_at_identification(*small)
    alive_large, poles, result = _alive_at_identification(*large)
    assert len(alive_small) == len(alive_large) == 2, result.reason
    assert min(poles) > 512 // 4, poles
    samples = [sum(r.size for _, r in records) for records, _ in (small, large)]
    copies = [(b - a) / (16 * (samples[1] - samples[0])) for a, b in zip(alive_small, alive_large)]
    assert max(copies) <= WITNESS_RECORD_COPIES - 1, copies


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
