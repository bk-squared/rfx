"""A host computation longer than JAX's limit for an exchange does not end a run on several devices.

Nor may such a call copy an array: a copy needs a worker thread, and with no more threads than devices the
waiting devices can hold them all.
"""
import os
from pathlib import Path
import subprocess
import sys

import pytest

pytestmark = pytest.mark.distributed

SLOW = """
import sys, threading, time
import jax, jax.numpy as jnp, numpy as np
from jax._src import callback
from jax.sharding import Mesh, NamedSharding, PartitionSpec
import rfx.ringdown._jax as rj
from rfx._traced_check import _callback_transport, host_flag, section_callback

SECONDS, POLE = 2.5, -1e9 + 2j * np.pi * 5e9
calls = []
mesh = Mesh(np.array(jax.devices()), ('d',))
whole = NamedSharding(mesh, PartitionSpec())
record = np.exp(-np.arange(64) / 9.)[:, None].astype(np.float32)
assert len(jax.devices()) == 3
put = jax.device_put


def copied(*args, **kwargs):
    raise AssertionError('a host call copied its arguments')


def put_outside_host_calls(*args, **kwargs):
    assert threading.current_thread() is threading.main_thread(), 'a host call copied an array'
    return put(*args, **kwargs)


callback.pure_callback_impl = copied
jax.device_put = put_outside_host_calls


def identify(window):
    calls.append(1)
    time.sleep(SECONDS)
    if window[0, 0] > 10:
        raise TimeoutError('the host refused this window')
    return np.array([POLE * window[0, 0]])


def poles(window):
    s, mask, *_ = rj.host_poles(identify, window, 2, 1e-12, np.array([5e9]))
    return s * mask


def check(program, window, expected, count):
    calls.clear()
    found = jax.jit(program)(jax.device_put(window, whole))
    for shard in found.addressable_shards:
        np.testing.assert_allclose(np.asarray(shard.data)[..., 0], expected, rtol=1e-6)
    assert len(calls) == count, calls


def one_window():
    check(poles, record, POLE, 1)


def batch():
    check(jax.vmap(poles), np.stack([record, 2 * record]), [POLE, 2 * POLE], 2)


def fixed_window():
    fixed = jax.device_put(record, whole)
    check(lambda scale: poles(fixed) * scale, np.float32(2), 2 * POLE, 1)


def equal_windows_at_once():
    long = np.exp(-np.arange(200000) / 9999.)[:, None].astype(np.float32)
    shared = jax.jit(poles)
    check(lambda w: sum(shared(w * jnp.sign(w[k])) for k in range(4)), long, 4 * POLE, 4)


def one_window_in_a_loop():
    check(lambda w: jax.lax.map(lambda scale: poles(w) * scale, jnp.arange(1., 6.)), record, np.arange(1, 6) * POLE, 1)


def port_section():
    def solve(value):
        calls.append(1)
        time.sleep(SECONDS)
        return np.asarray(value) * 3
    split = jax.device_put(np.arange(6, dtype=np.float32), NamedSharding(mesh, PartitionSpec('d')))


    def section(value):
        return section_callback(solve, jax.ShapeDtypeStruct(value.shape, value.dtype), value)

    np.testing.assert_array_equal(jax.jit(section)(split), 3 * np.arange(6))
    assert len(calls) == 1, calls
    np.testing.assert_array_equal(section(split), 3 * np.arange(6))
    assert len(calls) == 2, calls


def port_section_float64():
    with jax.enable_x64(True):
        value = jax.device_put(np.arange(6.) + 1e-12, whole)
        found = jax.jit(lambda v: section_callback(
            lambda u: (calls.append(1), np.asarray(u) * 3)[1], jax.ShapeDtypeStruct(v.shape, v.dtype), v))(value)
        assert found.dtype == np.float64
        np.testing.assert_array_equal(np.asarray(found), 3 * (np.arange(6.) + 1e-12))
    assert len(calls) == 1, calls


def material_check():
    def judge(value):
        calls.append(1)
        return np.int32(np.sum(np.asarray(value, np.float64)) > 0)

    def ask(value):
        receive, staged = _callback_transport(judge, (value,))
        return host_flag(receive, *staged) * value

    def each(value):
        return jax.shard_map(ask, mesh=mesh, in_specs=PartitionSpec('d'), out_specs=PartitionSpec('d'))(value)

    for wide in (False, True):
        with jax.enable_x64(wide):
            value = jax.device_put(np.ones(30000, np.float64 if wide else np.float32), whole)
            for program, count in ((ask, 1), (each, 3)):
                calls.clear()
                found = jax.jit(program)(value)
                np.testing.assert_array_equal(np.asarray(found), np.ones(30000))
                assert len(calls) == count, calls


def refusal():
    try:
        jax.block_until_ready(jax.jit(poles)(jax.device_put(20 * record, whole)))
    except Exception as error:
        assert 'the host refused this window' in str(error)
    else:
        raise AssertionError('the refusal was lost')
    assert len(calls) == 1, calls


for name in sys.argv[1:]:
    calls.clear()
    globals()[name]()
    print(name, flush=True)
"""


@pytest.mark.parametrize('threads,cases', [
    ('1', ['one_window', 'batch']),
    ('4', ['fixed_window', 'one_window_in_a_loop', 'port_section', 'port_section_float64', 'material_check', 'refusal']),
    ('3', ['equal_windows_at_once', 'material_check', 'one_window']),
], ids=['one_thread', 'four_threads', 'as_many_threads_as_devices'])
def test_a_slow_host_call_gives_its_result_on_three_devices(threads, cases):
    """JAX ends the process after 2 s in an exchange here; each host call takes 2.5 s and runs once."""
    root = str(Path(__file__).resolve().parents[2])
    flags = ('--xla_force_host_platform_device_count=3 --xla_cpu_collective_call_warn_stuck_timeout_seconds=1 '
             '--xla_cpu_collective_call_terminate_timeout_seconds=1')
    done = subprocess.run([sys.executable, '-c', SLOW, *cases], cwd=root, capture_output=True, text=True, timeout=120,
                          env={**os.environ, 'JAX_PLATFORMS': 'cpu', 'NPROC': threads, 'XLA_FLAGS': flags,
                               'PYTHONPATH': root})
    assert done.returncode == 0, done.stdout + done.stderr[-2000:]
    assert done.stdout.split() == cases
