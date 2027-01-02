"""C: live uniform/graded run and forward, scan boundaries and publication."""
from contextlib import nullcontext

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx.measurement import subgrid_lumped_dft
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


def check_route(patch, route, *, delete=False):
    """Observe live transport of manufactured totals.

    For reference planes both drives get the same totals, so the matrix of
    their waves has rank one. Whether the solve stops on it depends on the
    processor's rounding. The completed SimResult has been inspected by then;
    the canonical nonsingular S construction is tested separately in check G.
    """
    kind, graded, entry, mode = route
    sim = live.scene(kind, graded, boundary='cpml' if mode == 'decay' else 'pec')
    grid = sim._build_nonuniform_grid() if graded else sim._build_grid()
    live.inject_terms(patch, grid.dt)
    events = live.observe_steps(patch, graded=graded, delete=delete, require_pad=mode == 'padded')
    completed_records = []
    if kind == 'refplane':
        from rfx.stepping import uniform_loop
        result_type = uniform_loop.SimResult
        def capture(*args, **kwargs):
            result = result_type(*args, **kwargs)
            if kind == 'refplane' and result.wire_refplane_sparams is None:
                return result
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
            except np.linalg.LinAlgError:
                if not completed_records:
                    raise
            if kind == 'refplane':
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


@pytest.mark.parametrize('kind,graded', [('wire', False), ('lumped', False),
                                         ('wire', True), ('lumped', True), ('refplane', False)])
def test_missing_companion_raises(monkeypatch, kind, graded):
    with pytest.raises(KeyError):
        check_route(monkeypatch, (kind, graded, 'run', 'fixed'), delete=True)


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


def check_coax(patch, *, delete=False, padded=False, entry='run', mode='fixed'):
    from rfx.stepping import uniform_loop
    from tests.contracts.test_coax_port_model_and_drive import scene
    sim = scene()
    grid = sim._build_grid()
    live.inject_terms(patch, grid.dt)
    events = live.observe_steps(patch, delete=delete, require_pad=padded)
    result_type = uniform_loop.SimResult
    publications = []
    def published(*args, **kwargs):
        result = result_type(*args, **kwargs)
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


def test_coax_missing_companion(monkeypatch):
    with pytest.raises(KeyError):
        check_coax(monkeypatch, delete=True)


def check_subgrid(patch, *, delete=False, enabled=True):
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
        if delete:
            del carry['_lumped_sparam_v_comp'], carry['_lumped_sparam_i_comp']
        out = original(**dict(kwargs, carry=carry))
        jax.debug.callback(record, step, {'lumped_sparam_v': (out[0], out[2]),
                                         'lumped_sparam_i': (out[1], out[3])})
        return out
    patch.setattr(subgrid_jit, 'accumulate_lumped_sparam_dft', adapter)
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


def test_indexed_subgrid_missing_companion(monkeypatch):
    with pytest.raises(KeyError):
        check_subgrid(monkeypatch, delete=True)


def test_actual_subgrid_setup_deletion(monkeypatch):
    original = subgrid_lumped_dft._init_lumped_sparam_dft
    def initial(shape):
        values = original(shape)
        del values['_lumped_sparam_v_comp']
        return values
    monkeypatch.setattr(subgrid_lumped_dft, '_init_lumped_sparam_dft', initial)
    with pytest.raises(KeyError, match='_lumped_sparam_v_comp'):
        check_subgrid(monkeypatch)


def test_disabled_subgrid_allocates_no_companion(monkeypatch):
    check_subgrid(monkeypatch, enabled=False)


def test_padded_coax_run(monkeypatch):
    check_coax(monkeypatch, padded=True)


COAX_TRANSPORT_ROUTES = [('forward', 'fixed'), ('run', 'chunked'), ('run', 'decay')]


@pytest.mark.parametrize('entry,mode', COAX_TRANSPORT_ROUTES)
def test_coax_additional_live_transport(monkeypatch, entry, mode):
    check_coax(monkeypatch, entry=entry, mode=mode)


@pytest.mark.parametrize('entry,mode', COAX_TRANSPORT_ROUTES)
def test_coax_additional_transport_missing_companion(monkeypatch, entry, mode):
    with pytest.raises(KeyError):
        check_coax(monkeypatch, delete=True, entry=entry, mode=mode)


@pytest.mark.parametrize('mode', ['chunked', 'decay'])
def test_refplane_additional_transport_missing_companion(monkeypatch, mode):
    with pytest.raises(KeyError):
        check_route(monkeypatch, ('refplane', False, 'run', mode), delete=True)
