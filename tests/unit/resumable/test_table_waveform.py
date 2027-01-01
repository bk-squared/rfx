"""Durable table recipes and unchanged sampled stepping."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from rfx.sources.sources import CustomWaveform

import rfx.resumable as rs
from rfx.resumable.digest import digest
from rfx.resumable.objects import array_template
from .observers import bits
from .fixtures import model, TOTAL_STEPS


def fixture(values=None, dt=None, *, opaque=False):
    sim = model(driven=False, streaming=True)
    clock_dt = sim._build_realized_grid().dt if dt is None else dt
    values = np.sin(np.arange(TOTAL_STEPS, dtype=np.float32)) if values is None else values
    table = rs.TableWaveform(values, clock_dt)
    func = (lambda t: table.values[jnp.rint(t / table.dt).astype(jnp.int32)]) if opaque else table
    sim.add_source((12e-3, 11e-3, 9e-3), 'ez', waveform=CustomWaveform(func), amplitude_kind='field')
    return sim, table


def prepared(**kwargs):
    sim, table = fixture(**kwargs)
    return rs.prepare(sim, total_steps=TOTAL_STEPS, checkpoint=False), table


@pytest.mark.slow
def test_digest_binds_table_and_dt():
    values = np.arange(37, dtype=np.float32)
    source = CustomWaveform(rs.TableWaveform(values, 1e-12))
    opaque = []
    binding = digest(source, opaque=opaque)
    assert not opaque
    assert binding == digest(CustomWaveform(rs.TableWaveform(values.copy(), 1e-12)))
    values[5] += 1
    assert binding != digest(CustomWaveform(rs.TableWaveform(values, 1e-12)))
    assert binding != digest(CustomWaveform(rs.TableWaveform(np.arange(37), 2e-12)))


@pytest.mark.parametrize('change', ['values', 'dt'])
def test_load_refuses_changed_recipe(tmp_path, change):
    p, table = prepared()
    c, chunk = rs.advance(p, None, rs.initialize(p), 7)
    rs.save_segment(tmp_path, p, c, chunk)
    values = np.asarray(table.values).copy()
    dt = table.dt
    if change == 'values':
        values[5] += 1
    else:
        dt = dt * jnp.float32(1.01)
    other, _ = prepared(values=values, dt=dt)
    with pytest.raises(rs.BindingMismatchError):
        rs.load_segment(tmp_path, other)


@pytest.mark.slow
def test_record_resumes_bitwise(tmp_path):
    p, _ = prepared()
    whole, all_chunk = rs.advance(p, None, rs.initialize(p), TOTAL_STEPS)
    expected = rs.finalize(p, whole, (all_chunk,))
    c, first = rs.advance(p, None, rs.initialize(p), 7)
    rs.save_segment(tmp_path, p, c, first)
    fresh, _ = prepared()
    c = rs.load_segment(tmp_path, fresh).continuation
    c, last = rs.advance(fresh, None, c, TOTAL_STEPS - 7)
    rs.save_segment(tmp_path, fresh, c, last)
    actual = rs.finalize(fresh, c, tmp_path)
    bits(whole.carry, c.carry)
    bits(expected.final_fields, actual.final_fields)
    bits(array_template(expected.result)[0], array_template(actual.result)[0])
    assert np.any(np.asarray(actual.final_fields.ez) != 0)


@pytest.mark.slow
def test_samples_match_lambda_at_record_times():
    _, table = fixture()
    values, clock_dt = table.values, table.dt
    original = CustomWaveform(lambda t: values[jnp.rint(t / clock_dt).astype(jnp.int32)])
    named = CustomWaveform(table)
    times = jnp.arange(TOTAL_STEPS, dtype=jnp.float32) * clock_dt
    bits(jax.jit(jax.vmap(original))(times), jax.jit(jax.vmap(named))(times))


@pytest.mark.slow
def test_lambda_still_refused(tmp_path):
    p, _ = prepared(opaque=True)
    assert p.opaque_sources
    c, chunk = rs.advance(p, None, rs.initialize(p), 7)
    with pytest.raises(rs.UnsupportedOpaqueSourceError):
        rs.save_segment(tmp_path, p, c, chunk)


@pytest.mark.parametrize("graded", [False, True], ids=["uniform", "graded"])
def test_exact_length_table_and_first_outside_sample(graded):
    sim = model(graded=graded, driven=False)
    dt = sim._build_realized_grid().dt
    values = jnp.arange(1, TOTAL_STEPS + 1, dtype=jnp.float32)
    table = rs.TableWaveform(values, dt)
    sim.add_source((12e-3, 11e-3, 9e-3), "ez", waveform=CustomWaveform(table), amplitude_kind="field")
    plan = rs.prepare(sim, total_steps=TOTAL_STEPS, checkpoint=False)
    _, inputs = plan.bind_step({})
    bits(values, inputs[1][:, 0])
    extended = rs.prepare(sim, total_steps=TOTAL_STEPS + 1, checkpoint=False)
    _, inputs = extended.bind_step({})
    bits(jnp.pad(values, (0, 1)), inputs[1][:, 0])
    times = jnp.arange(-1, TOTAL_STEPS + 1, dtype=jnp.float32) * dt
    bits(jnp.pad(values, (1, 1)), jax.jit(jax.vmap(table))(times))
