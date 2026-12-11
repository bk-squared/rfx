"""C falsifiers at actual setup, chunk, vector-pad and slab-wrap boundaries."""
from functools import wraps

import jax
import jax.numpy as jnp
import pytest

from tests.contracts import port_accumulator_assertions as judge
from tests.contracts import port_accumulator_live as live
from tests.contracts.test_port_accumulator_distributed import check_distributed
from tests.contracts.test_port_accumulator_transport import check_route


def _reset(carry):
    result = dict(carry)
    for key in live.COMPANIONS.values():
        if key in result:
            result[key] = jax.tree.map(lambda a: jnp.where(carry['fdtd'].step == 2, jnp.zeros_like(a), a), result[key])
    return result


@pytest.mark.parametrize('graded', [False, True])
@pytest.mark.parametrize('kind', ['wire', 'lumped'])
@pytest.mark.parametrize('entry', ['run', 'forward'])
def test_actual_setup_companion_deletion(monkeypatch, graded, kind, entry):
    from rfx.stepping import uniform_loop, graded_loop
    module, name = (graded_loop, '_build_nu_scan') if graded else (uniform_loop, '_build_step_setup')
    original = getattr(module, name)
    def setup(*args, **kwargs):
        product = original(*args, **kwargs)
        key = '_graded_sparam_comp' if graded else f'_{kind}_sparam_comp'
        assert key in product.carry_init
        del product.carry_init[key]
        return product
    monkeypatch.setattr(module, name, setup)
    with pytest.raises(KeyError):
        check_route(monkeypatch, (kind, graded, entry, 'fixed'))


@pytest.mark.parametrize('kind', ['wire', 'lumped'])
def test_actual_uniform_host_chunk_boundary_reset(monkeypatch, kind):
    from rfx.stepping import uniform_loop
    original = uniform_loop.scan_with_progress
    reached = []
    def host_scan(body, carry, xs, **kwargs):
        chunk_scan = kwargs.get('chunk_scan')
        def chunk(initial, chunk_xs, lo):
            if lo == 2:
                reached.append(lo)
                initial = _reset(initial)
            if chunk_scan is None:
                return jax.lax.scan(body, initial, chunk_xs)
            return chunk_scan(initial, chunk_xs, lo)
        return original(body, carry, xs, **dict(kwargs, chunk_scan=chunk))
    monkeypatch.setattr(uniform_loop, 'scan_with_progress', host_scan)
    judge.rejects(lambda: check_route(monkeypatch, (kind, False, 'run', 'chunked')))
    assert reached == [2]


@pytest.mark.parametrize('kind', ['wire', 'lumped'])
@pytest.mark.parametrize('mode', ['chunked', 'decay', 'graded_segments'])
def test_actual_graded_chunk_scan_boundary_reset(monkeypatch, kind, mode):
    from rfx.stepping import graded_loop
    original = graded_loop.recorded_scan
    def scan(body, carry, xs=None, **kwargs):
        if mode == 'graded_segments':
            def segment(initial, segment_xs):
                return body(_reset(initial), segment_xs)
            return original(segment, carry, xs, **kwargs)
        return original(body, _reset(carry), xs, **kwargs)
    monkeypatch.setattr(graded_loop, 'recorded_scan', scan)
    entry = 'forward' if mode == 'graded_segments' else 'run'
    judge.rejects(lambda: check_route(monkeypatch, (kind, True, entry, mode)))


@pytest.mark.parametrize('graded', [False, True])
@pytest.mark.parametrize('kind', ['wire', 'lumped'])
def test_actual_distributed_setup_deletion(monkeypatch, graded, kind):
    from rfx.stepping import slab_ports, slab_wrap_uniform
    if graded:
        original = slab_ports.setup_ports
        def setup(context, carry, *args, **kwargs):
            result = original(context, carry, *args, **kwargs)
            del carry['_graded_sparam_comp']
            return result
        monkeypatch.setattr(slab_ports, 'setup_ports', setup)
    else:
        original = slab_wrap_uniform.prepare_uniform
        def prepare(*args, **kwargs):
            result = original(*args, **kwargs)
            del result[0][f'_{kind}_sparam_comp']
            return result
        monkeypatch.setattr(slab_wrap_uniform, 'prepare_uniform', prepare)
    with pytest.raises(KeyError):
        check_distributed(monkeypatch, kind, graded, 'run')


@pytest.mark.parametrize('graded', [False, True])
@pytest.mark.parametrize('kind', ['wire', 'lumped'])
def test_actual_rank_wrap_boundary_reset(monkeypatch, graded, kind):
    from rfx.stepping import slab_wrap, slab_wrap_uniform
    module, name = (slab_wrap, 'wrap') if graded else (slab_wrap_uniform, 'wrap_uniform')
    original = getattr(module, name)
    def factory(*args, **kwargs):
        mapped = original(*args, **kwargs)
        @wraps(mapped)
        def changed(carry, *xs, **kw):
            return mapped(_reset(carry), *xs, **kw)
        return changed
    monkeypatch.setattr(module, name, factory)
    if graded:
        from rfx.runners import _distributed_nu_wrapped
        monkeypatch.setattr(_distributed_nu_wrapped, 'wrap', factory)
    judge.rejects(lambda: check_distributed(monkeypatch, kind, graded, 'run'))


@pytest.mark.parametrize('kind', ['wire', 'lumped'])
def test_actual_vector_pad_filter_deletion(monkeypatch, kind):
    from rfx.stepping import vector_pad
    key = f'_{kind}_sparam_comp'
    original = vector_pad.pad_carry
    def changed(carry, plan):
        result = original(carry, plan)
        del result[key]
        return result
    monkeypatch.setattr(vector_pad, 'pad_carry', changed)
    with pytest.raises(KeyError):
        check_route(monkeypatch, (kind, False, 'run', 'padded'))


@pytest.mark.parametrize('kind', ['wire', 'lumped'])
def test_actual_uniform_remat_segment_boundary_reset(monkeypatch, kind):
    from rfx.stepping import uniform_loop
    original = uniform_loop.recorded_scan
    def scan(body, carry, xs=None, **kwargs):
        def segment(initial, segment_xs):
            return body(_reset(initial), segment_xs)
        return original(segment, carry, xs, **kwargs)
    monkeypatch.setattr(uniform_loop, 'recorded_scan', scan)
    judge.rejects(lambda: check_route(monkeypatch, (kind, False, 'forward', 'segments')))


@pytest.mark.parametrize('kind', ['wire', 'lumped'])
def test_actual_until_decay_chunk_boundary_reset(monkeypatch, kind):
    original = jax.lax.scan
    def reset_initial(value):
        if isinstance(value, dict) and 'fdtd' in value:
            return _reset(value)
        if isinstance(value, tuple):
            return tuple(reset_initial(v) for v in value)
        return value
    def scan(body, init, xs=None, **kwargs):
        return original(body, reset_initial(init), xs, **kwargs)
    monkeypatch.setattr(jax.lax, 'scan', scan)
    judge.rejects(lambda: check_route(monkeypatch, (kind, False, 'run', 'decay')))
