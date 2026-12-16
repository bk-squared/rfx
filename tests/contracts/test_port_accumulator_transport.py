"""C: live uniform/graded run and forward, scan boundaries and publication."""
from contextlib import nullcontext

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx.measurement import coax_port, port_sampler, subgrid_lumped_dft
from rfx.stepping import vector_pad
from tests.contracts import port_accumulator_assertions as judge
from tests.contracts import port_accumulator_live as live

ROUTES = [(kind, graded, entry, 'fixed') for kind in ('wire', 'lumped')
          for graded in (False, True) for entry in ('run', 'forward')] + [
    ('refplane', False, 'run', 'fixed'),
    ('refplane', False, 'run', 'padded'),
    ('refplane', False, 'run', 'chunked'),
    ('refplane', False, 'run', 'decay'),
    ('wire', False, 'run', 'chunked'),
    ('lumped', True, 'run', 'chunked'),
    ('wire', False, 'run', 'decay'),
    ('lumped', True, 'run', 'decay'),
    ('wire', False, 'forward', 'remat'),
    ('lumped', False, 'forward', 'segments'),
    ('wire', True, 'forward', 'graded_segments'),
    ('lumped', True, 'forward', 'warmup'),
    ('wire', False, 'run', 'padded'),
    ('lumped', False, 'forward', 'padded'),
] + [(kind, graded, 'forward', form) for kind in ('wire', 'lumped')
     for graded in (False, True) for form in ('jit', 'vmap', 'jvp')]


def check_route(patch, route, mutation=None, *, target=None, channel=None):
    """Observe live transport; identical manufactured plane totals have zero beta.

    For reference planes the unchanged extractor rejects that manufactured
    zero-beta input after the completed SimResult has been inspected. The
    canonical nonsingular S construction is tested separately in check G.
    """
    kind, graded, entry, mode = route
    sim = live.scene(kind, graded, boundary='cpml' if mode == 'decay' else 'pec')
    grid = sim._build_nonuniform_grid() if graded else sim._build_grid()
    live.inject_terms(patch, grid.dt)
    events = live.observe_steps(patch, graded=graded, mutation=mutation, target=target, channel=channel,
                                require_pad=mode == 'padded')
    if mutation == 'publication' and kind != 'refplane':
        live.corrupt_packing(patch, kind)
    completed_records = []
    if kind == 'refplane':
        from rfx.stepping import uniform_loop
        result_type = uniform_loop.SimResult
        def capture(*args, **kwargs):
            result = result_type(*args, **kwargs)
            if kind == 'refplane' and result.wire_refplane_sparams is None:
                return result
            if mutation == 'publication':
                result = result._replace(wire_refplane_sparams=live.corrupt_records(result.wire_refplane_sparams))
            live.no_companions(result)
            live.judge_publication(live.published_totals(result), kind)
            completed_records.append(result)
            return result
        patch.setattr(uniform_loop, 'SimResult', capture)
    with vector_pad.force_pad(live.forced_pad_target(grid)) if mode == 'padded' else nullcontext():
        if mode in ('jit', 'vmap', 'jvp'):
            eps = jnp.ones(grid.shape, jnp.float32)
            def compute(e):
                out = live.call(sim, kind, entry, mode=mode, eps=e)
                live.no_companions(out)
                return out.s_params, live.published_totals(out)
            if mode == 'jit':
                result = jax.jit(compute)(eps)
            elif mode == 'vmap':
                result = jax.vmap(compute)(jnp.stack((eps, eps*2)))
            else:
                result = jax.jvp(compute, (eps,), (jnp.zeros_like(eps),))[0]
        else:
            try:
                result = live.call(sim, kind, entry, mode=mode)
            except ValueError as error:
                if kind != 'refplane' or 'the measured per-bin beta is non-positive' not in str(error):
                    raise
                assert completed_records, 'reference-plane transport did not complete a scan'
                result = completed_records[-1]
    if kind == 'refplane':
        assert completed_records, 'UNAVAILABLE: reference-plane publication not reached'
    if mode in ('jit', 'vmap', 'jvp'):
        result, totals = result
    else:
        totals = live.published_totals(result)
    jax.effects_barrier()
    live.no_companions(result)
    live.judge_events(events)
    live.judge_publication(totals, kind, batch_shape=(2,) if mode == 'vmap' else ())
    return events


@pytest.mark.parametrize('route', ROUTES)
def test_live_transport(monkeypatch, route):
    check_route(monkeypatch, route)


@pytest.mark.parametrize('route', ROUTES)
def test_each_route_detects_lost_companion(monkeypatch, route):
    judge.rejects(lambda: check_route(monkeypatch, route, 'reset'))


@pytest.mark.parametrize('route', ROUTES)
def test_each_route_detects_publication_corruption(monkeypatch, route):
    judge.rejects(lambda: check_route(monkeypatch, route, 'publication'))


@pytest.mark.parametrize('kind,graded', [('wire', False), ('lumped', False),
                                         ('wire', True), ('lumped', True), ('refplane', False)])
def test_missing_companion_raises(monkeypatch, kind, graded):
    with pytest.raises(KeyError):
        check_route(monkeypatch, (kind, graded, 'run', 'fixed'), 'delete')


@pytest.mark.parametrize('kind,graded', [('wire', False), ('lumped', False),
                                         ('wire', True), ('lumped', True)])
def test_chunked_carry_is_byte_identical_to_uninterrupted(kind, graded):
    rows = []
    for mode in ('fixed', 'chunked'):
        with pytest.MonkeyPatch.context() as patch:
            rows.append(check_route(patch, (kind, graded, 'run', mode)))
    for step in (1, 3):
        expected = next(row for r, n, row in rows[0] if r == 0 and n == step)
        actual = next(row for r, n, row in rows[1] if r == 0 and n == step)
        assert expected.keys() == actual.keys()
        for a, b in zip(jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True):
            judge.exact(a, b)


@pytest.mark.parametrize('graded', [False, True])
def test_disabled_ports_allocate_no_companion(monkeypatch, graded):
    sim = live.scene('disabled', graded)
    events = live.observe_steps(monkeypatch, graded=graded)
    result = live.call(sim, 'disabled', 'run')
    jax.effects_barrier()
    assert events
    assert all(not row for _, _, row in events)
    live.no_companions(result)


@pytest.mark.parametrize('route', ROUTES)
def test_direct_restoration_with_term_helpers_intact(monkeypatch, route):
    monkeypatch.setattr(port_sampler, 'compensated_add', lambda t, c, x: (t+x, c))
    judge.rejects(lambda: check_route(monkeypatch, route))


def test_live_two_mutation_meta_check(monkeypatch):
    monkeypatch.setattr(port_sampler, 'compensated_add', lambda t, c, x: (t+x, c))
    route = ('wire', False, 'run', 'fixed')
    judge.rejects(lambda: check_route(monkeypatch, route))
    monkeypatch.setattr(live, 'judge_events', lambda *a, **k: None)
    monkeypatch.setattr(live, 'judge_publication', lambda *a, **k: None)
    with pytest.raises(pytest.fail.Exception):
        judge.rejects(lambda: check_route(monkeypatch, route))


def check_coax(patch, mutation=None, channel=None, *, padded=False, entry='run', mode='fixed'):
    from rfx.stepping import uniform_loop
    from tests.contracts.test_coax_port_model_and_drive import scene
    sim = scene()
    grid = sim._build_grid()
    live.inject_terms(patch, grid.dt)
    events = live.observe_steps(patch, mutation=mutation, channel=channel, target='_coax_sparam_comp', require_pad=padded)
    result_type = uniform_loop.SimResult
    publications = []
    def published(*args, **kwargs):
        result = result_type(*args, **kwargs)
        if mutation == 'publication':
            result = result._replace(coax_sparam_accs=jnp.zeros_like(result.coax_sparam_accs))
        live.no_companions(result)
        publications.append(live.published_totals(result))
        live.judge_publication(publications[-1], 'coax')
        return result
    patch.setattr(uniform_loop, 'SimResult', published)
    with vector_pad.force_pad(live.forced_pad_target(grid)) if padded else nullcontext():
        result = live.call(sim, 'coax', entry, mode=mode)
    jax.effects_barrier()
    live.no_companions(result)
    live.judge_events(events)
    assert publications, 'UNAVAILABLE: coax publication not reached'
    for totals in publications:
        live.judge_publication(totals, 'coax')


def test_coax_run(monkeypatch):
    check_coax(monkeypatch)


@pytest.mark.parametrize('padded', [False, True])
def test_coax_publication_corruption(monkeypatch, padded):
    judge.rejects(lambda: check_coax(monkeypatch, 'publication', padded=padded))


def test_coax_reset_and_missing_companion():
    for mutation in ('reset', 'delete', 'direct'):
        with pytest.MonkeyPatch.context() as patch:
            if mutation == 'delete':
                with pytest.raises(KeyError):
                    check_coax(patch, 'delete')
            else:
                if mutation == 'direct':
                    patch.setattr(coax_port, 'compensated_add', lambda t, c, x: (t+x, c))
                judge.rejects(lambda: check_coax(patch, mutation))


def check_subgrid(patch, mutation=None, row=None, selected=None, *, enabled=True):
    from functools import wraps
    from rfx.core.yee import init_materials
    from rfx.grid import Grid
    from rfx.subgridding.sbp_sat_3d import init_subgrid_3d
    from rfx.subgridding import jit_runner as sg
    from rfx.stepping import subgrid_jit
    grid = Grid(freq_max=1e9, domain=(.012,)*3, dx=.001, cpml_layers=0, cpml_axes='')
    config, _ = init_subgrid_3d(grid.shape, .001, (3, 7, 3, 7, 3, 7), ratio=2)
    live.inject_terms(patch, config.dt, subgrid=True)
    original = subgrid_jit.accumulate_lumped_sparam_dft
    events = []
    def record(n, data):
        events.append((0, int(n), jax.tree.map(np.asarray, data)))
    @wraps(original)
    def adapter(**kwargs):
        carry, step = dict(kwargs['carry']), kwargs['step_idx']
        for key in ('_lumped_sparam_v_comp', '_lumped_sparam_i_comp'):
            if selected is not None and key != selected:
                continue
            if mutation == 'delete':
                del carry[key]
            elif mutation == 'reset':
                if row is None:
                    carry[key] = jnp.where(step == 2, jnp.zeros_like(carry[key]), carry[key])
                else:
                    carry[key] = carry[key].at[row].set(jnp.where(
                        step == 2, jnp.zeros_like(carry[key][row]), carry[key][row]))
        out = original(**dict(kwargs, carry=carry))
        jax.debug.callback(record, step, {'lumped_sparam_v': (out[0], out[2]),
                                         'lumped_sparam_i': (out[1], out[3])})
        return out
    patch.setattr(subgrid_jit, 'accumulate_lumped_sparam_dft', adapter)
    if mutation == 'direct':
        patch.setattr(subgrid_lumped_dft, 'compensated_add', lambda t, c, x: (t+x, c))
    options = sg.SubgridRunOptions(lumped_sparam_indices_f=[(3, 3, 3), (4, 4, 4)],
        lumped_sparam_components_f=['ez', 'ex'], lumped_sparam_impedances_f=[50., 75.],
        lumped_sparam_freqs_f=live.BINS)
    if not enabled:
        options = sg.SubgridRunOptions()
        scan = sg.run_subgridded_scan
        def disabled_scan(**kwargs):
            assert not set(kwargs['carry_init']).intersection(live.COMPANIONS.values())
            return scan(**kwargs)
        patch.setattr(sg, 'run_subgridded_scan', disabled_scan)
    result = sg.run_subgridded_jit(grid, init_materials(grid.shape),
        init_materials((config.nx_f, config.ny_f, config.nz_f)), config, 4, opts=options)
    jax.effects_barrier()
    live.no_companions(result)
    if not enabled:
        assert not events
        assert result.lumped_sparam_v_dft_f is None and result.lumped_sparam_i_dft_f is None
        return
    live.judge_events(events)
    for total in (result.lumped_sparam_v_dft_f, result.lumped_sparam_i_dft_f):
        judge.exact(total, np.full((2, 1), 2+2j, np.complex64))


def test_indexed_subgrid_live(monkeypatch):
    check_subgrid(monkeypatch)


@pytest.mark.parametrize('mutation', ['reset', 'delete', 'direct'])
def test_indexed_subgrid_mutations(monkeypatch, mutation):
    if mutation == 'delete':
        with pytest.raises(KeyError):
            check_subgrid(monkeypatch, mutation)
    else:
        judge.rejects(lambda: check_subgrid(monkeypatch, mutation))


CHANNEL_ROUTES = [(kind, graded, entry, channel) for kind, channels in
                  (('wire', (0, 1, 3, 4)), ('lumped', (0, 1, 2)))
                  for graded in (False, True) for entry in ('run', 'forward')
                  for channel in ((0, 1, 3, 4) if graded else channels)]


@pytest.mark.parametrize('kind,graded,entry,channel', CHANNEL_ROUTES)
def test_each_physical_and_reference_channel_retains_its_own_companion(monkeypatch, kind, graded, entry, channel):
    target = '_graded_sparam_comp' if graded else f'_{kind}_sparam_comp'
    judge.rejects(lambda: check_route(monkeypatch, (kind, graded, entry, 'fixed'),
                                     'reset', target=target, channel=channel))


@pytest.mark.parametrize('channel', [0, 1, 2])
def test_each_neighbour_plane_channel_retains_its_companion(monkeypatch, channel):
    judge.rejects(lambda: check_route(monkeypatch, ('refplane', False, 'run', 'fixed'),
                                     'reset', target='_wire_refplane_comp', channel=channel))


@pytest.mark.parametrize('channel', [0, 1, 2])
def test_each_coax_plane_companion(monkeypatch, channel):
    judge.rejects(lambda: check_coax(monkeypatch, 'reset', channel))


@pytest.mark.parametrize('row', [0, 1])
@pytest.mark.parametrize('selected', ['_lumped_sparam_v_comp', '_lumped_sparam_i_comp'])
def test_each_subgrid_row_and_channel_companion(monkeypatch, row, selected):
    judge.rejects(lambda: check_subgrid(monkeypatch, 'reset', row, selected))


def test_actual_subgrid_setup_deletion(monkeypatch):
    original = subgrid_lumped_dft._init_lumped_sparam_dft
    def initial(shape, *, dtype):
        values = original(shape, dtype=dtype)
        del values['_lumped_sparam_v_comp']
        return values
    monkeypatch.setattr(subgrid_lumped_dft, '_init_lumped_sparam_dft', initial)
    with pytest.raises(KeyError, match='_lumped_sparam_v_comp'):
        check_subgrid(monkeypatch)


def test_disabled_subgrid_allocates_no_companion(monkeypatch):
    check_subgrid(monkeypatch, enabled=False)


def test_padded_coax_run(monkeypatch):
    check_coax(monkeypatch, padded=True)


def test_padded_coax_reset_mutation(monkeypatch):
    judge.rejects(lambda: check_coax(monkeypatch, 'reset', padded=True))


COAX_TRANSPORT_ROUTES = [('forward', 'fixed'), ('run', 'chunked'), ('run', 'decay')]


@pytest.mark.parametrize('entry,mode', COAX_TRANSPORT_ROUTES)
def test_coax_additional_live_transport(monkeypatch, entry, mode):
    check_coax(monkeypatch, entry=entry, mode=mode)


@pytest.mark.parametrize('entry,mode', COAX_TRANSPORT_ROUTES)
@pytest.mark.parametrize('mutation', ['reset', 'delete'])
def test_coax_additional_transport_mutations(monkeypatch, entry, mode, mutation):
    if mutation == 'delete':
        with pytest.raises(KeyError):
            check_coax(monkeypatch, mutation, entry=entry, mode=mode)
    else:
        judge.rejects(lambda: check_coax(monkeypatch, mutation, entry=entry, mode=mode))


@pytest.mark.parametrize('mode', ['chunked', 'decay'])
def test_refplane_additional_transport_missing_companion(monkeypatch, mode):
    with pytest.raises(KeyError):
        check_route(monkeypatch, ('refplane', False, 'run', mode), 'delete')
