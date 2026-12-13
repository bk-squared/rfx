"""C/F: two-rank DU/DG owner carry, totals-only reduction and publication."""
import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import numpy as np
import pytest

from rfx.stepping.slab_measurements import sum_partials
from tests.contracts import port_accumulator_assertions as judge
from tests.contracts import port_accumulator_live as live


def devices():
    result = jax.devices('cpu')[:2]
    assert len(result) == 2, 'UNAVAILABLE: start with XLA_FLAGS=--xla_force_host_platform_device_count=2'
    return result


def check_distributed(patch, kind, graded, entry, mutation=None, *, expected=2+2j, mode='fixed'):
    selected = devices()
    sim = live.scene(kind, graded)
    grid = sim._build_nonuniform_grid() if graded else sim._build_grid()
    live.inject_terms(patch, grid.dt, distributed=True)
    events = live.observe_steps(patch, graded=graded, distributed=True, mutation=mutation)
    if mutation == 'packing':
        live.corrupt_packing(patch, kind)
    if graded:
        from rfx.measurement import port_s
        assemble_graded = port_s.assemble_graded_ports_result
        def assembled_graded(*args, **kwargs):
            result = assemble_graded(*args, **kwargs)
            if mutation == 'assembled':
                field = f'{kind}_port_sparams'
                result[field] = live.corrupt_records(result[field])
            live.no_companions(result)
            live.judge_publication(live.published_totals(result), kind, expected=expected)
            return result
        patch.setattr(port_s, 'assemble_graded_ports_result', assembled_graded)
    if not graded:
        from rfx.stepping import slab_wrap_uniform, uniform_slab_ports
        original = slab_wrap_uniform.run_prepared
        def published(*args, **kwargs):
            result = original(*args, **kwargs)
            live.no_companions(result)
            return result
        patch.setattr(slab_wrap_uniform, 'run_prepared', published)
        assemble = uniform_slab_ports.UniformPortPlan.assemble
        def assembled(self, final, **kwargs):
            live.no_companions(final)
            result = assemble(self, final, multi_process=True)
            if mutation == 'assembled':
                field = f'{kind}_port_sparams'
                result[field] = live.corrupt_records(result[field])
            live.no_companions(result)
            live.judge_publication(live.published_totals(result), kind, expected=expected)
            return result
        patch.setattr(uniform_slab_ports.UniformPortPlan, 'assemble', assembled)
    from jax.experimental import multihost_utils
    gather = multihost_utils.process_allgather
    calls = []
    def allgather(value, *args, **kwargs):
        live.no_companions(value)
        result = gather(value, *args, **kwargs)
        if isinstance(result, dict) and any(key in result for key in ('wire_sparam_accs', 'lumped_sparam_accs')):
            if mutation == 'post_gather':
                key = f'{kind}_sparam_accs'
                result = dict(result, **{key: jax.tree.map(jnp.zeros_like, result[key])})
            totals = {field: result[key] for key, field in (
                ('wire_sparam_accs', 'wire_port_sparams'),
                ('lumped_sparam_accs', 'lumped_port_sparams')) if key in result}
            live.judge_publication(totals, kind, expected=expected)
        live.no_companions(result)
        calls.append(True)
        return result
    patch.setattr(multihost_utils, 'process_allgather', allgather)
    result = live.call(sim, kind, entry, mode=mode, devices=selected)
    jax.effects_barrier()
    live.no_companions(result)
    live.judge_events(events, distributed=True, expected_final=expected)
    live.judge_publication(live.published_totals(result), kind, expected=expected)
    if not graded:
        assert calls, 'UNAVAILABLE: post-process_allgather publication not reached'
    return events


@pytest.mark.parametrize('kind', ['wire', 'lumped'])
@pytest.mark.parametrize('graded', [False, True])
@pytest.mark.parametrize('entry', ['run', 'forward'])
def test_whole_owner_live(monkeypatch, kind, graded, entry):
    check_distributed(monkeypatch, kind, graded, entry)


@pytest.mark.parametrize('kind', ['wire', 'lumped'])
@pytest.mark.parametrize('graded,mutation', [(graded, mutation) for graded in (False, True)
                                          for mutation in ('packing', 'assembled')]
                         + [(False, 'post_gather')])
@pytest.mark.parametrize('entry', ['run', 'forward'])
def test_distributed_publication_corruption(monkeypatch, kind, graded, mutation, entry):
    judge.rejects(lambda: check_distributed(monkeypatch, kind, graded, entry, mutation))


@pytest.mark.parametrize('kind', ['wire', 'lumped'])
@pytest.mark.parametrize('graded', [False, True])
@pytest.mark.parametrize('entry', ['run', 'forward'])
def test_whole_owner_single_reset_is_one_and_rejected(kind, graded, entry):
    with pytest.MonkeyPatch.context() as patch:
        check_distributed(patch, kind, graded, entry, 'reset', expected=1+1j)
    with pytest.MonkeyPatch.context() as patch:
        judge.rejects(lambda: check_distributed(patch, kind, graded, entry, 'reset'))


@pytest.mark.parametrize('graded', [False, True])
@pytest.mark.parametrize('kind', ['wire', 'lumped'])
def test_distributed_missing_companion(monkeypatch, graded, kind):
    with pytest.raises(KeyError):
        check_distributed(monkeypatch, kind, graded, 'run', 'delete')


@pytest.mark.parametrize('kind', ['wire', 'lumped'])
def test_dg_segmented_and_warmup_transport(kind):
    results = []
    for mode in ('fixed', 'graded_segments', 'warmup'):
        with pytest.MonkeyPatch.context() as patch:
            results.append(check_distributed(patch, kind, True, 'forward', mode=mode))
    for actual in results[1:]:
        for rank in (0, 1):
            for n in (1, 3):
                a = next(row for r, step, row in actual if r == rank and step == n)
                b = next(row for r, step, row in results[0] if r == rank and step == n)
                for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b), strict=True):
                    judge.exact(x, y)


@pytest.mark.parametrize('key,comp', [('wire_sparam_accs', '_wire_sparam_comp'),
                                     ('lumped_sparam_accs', '_lumped_sparam_comp'),
                                     ('wire_sparams', '_graded_sparam_comp')])
def test_split_partials_reduce_totals_only(key, comp):
    mesh = Mesh(np.asarray(devices()), ('x',))
    from rfx.stepping.rank import mesh_ranks
    sharding = NamedSharding(mesh, P('x'))
    total = jax.device_put(jnp.asarray([[8388608*(1+1j)], [-8388607*(1+1j)]], jnp.complex64), sharding)
    correction = jax.device_put(jnp.asarray([[-1-1j], [0j]], jnp.complex64), sharding)
    expected = {0: 1+1j, -1: 2+2j, 1: 0j}
    for sign in (0, -1, 1):
        partial = total if sign == 0 else total+sign*correction
        final = sum_partials({key: ((partial,),), comp: ((correction,),)}, mesh, mesh_ranks(mesh))
        output = final[key][0][0]
        judge.exact(output, np.asarray([expected[sign]], np.complex64))
        judge.exact(final[comp][0][0], correction)
        if sign:
            judge.rejects(lambda: judge.exact(output, np.asarray([1+1j], np.complex64)))


@pytest.mark.parametrize('graded', [False, True])
@pytest.mark.parametrize('kind', ['wire', 'lumped'])
@pytest.mark.parametrize('entry', ['run', 'forward'])
def test_distributed_direct_restoration(monkeypatch, graded, kind, entry):
    from rfx.measurement import port_sampler
    monkeypatch.setattr(port_sampler, 'compensated_add', lambda t, c, x: (t+x, c))
    judge.rejects(lambda: check_distributed(monkeypatch, kind, graded, entry))


def test_split_reduction_two_mutation_meta_check(monkeypatch):
    import sys
    module = sys.modules[__name__]
    original = sum_partials
    mesh = Mesh(np.asarray(devices()), ('x',))
    from rfx.stepping.rank import mesh_ranks
    sharding = NamedSharding(mesh, P('x'))
    total = jax.device_put(jnp.asarray([[8388608*(1+1j)], [-8388607*(1+1j)]], jnp.complex64), sharding)
    correction = jax.device_put(jnp.asarray([[-1-1j], [0j]], jnp.complex64), sharding)
    def changed(final, mesh, ranks):
        partial = jax.tree.map(lambda t, c: t-c, final['wire_sparams'], final['_graded_sparam_comp'])
        return original(dict(final, wire_sparams=partial), mesh, ranks)
    monkeypatch.setattr(module, 'sum_partials', changed)
    def control():
        result = sum_partials({'wire_sparams': ((total,),), '_graded_sparam_comp': ((correction,),)}, mesh, mesh_ranks(mesh))
        judge.exact(result['wire_sparams'][0][0], np.asarray([1+1j], np.complex64))
    judge.rejects(control)
    monkeypatch.setattr(judge, 'exact', lambda *a: None)
    with pytest.raises(pytest.fail.Exception):
        judge.rejects(control)


@pytest.mark.parametrize('owner', [0, 1])
def test_reference_reduction_preserves_owner_signed_zero(owner):
    from rfx.stepping.rank import mesh_ranks

    mesh = Mesh(np.asarray(devices()), ('x',))
    partial = np.zeros((2, 2, 2), dtype=np.float32)
    partial[owner, :, 0] = [3., -4.]
    partial[owner, 0, 1] = -0.
    partial[owner, 1, 1] = 2.
    values = jax.device_put(partial, NamedSharding(mesh, P('x')))
    actual = np.asarray(sum_partials({'sparam_time_records': (values,)}, mesh,
                                     mesh_ranks(mesh))['sparam_time_records'][0])
    np.testing.assert_array_equal(actual, [[3., 0.], [-4., 2.]])
    assert np.signbit(actual[0, 1])
    assert not np.signbit(actual[1, 1])
