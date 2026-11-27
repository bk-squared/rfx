"""Shared coax metal, prepared-product isolation and solver-field equality."""
import copy
from dataclasses import FrozenInstanceError, replace
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rfx import Simulation
from rfx.errors import RfxRefusal
from rfx.model.coax_metal import CoaxMetal
from rfx.model.conductors import PreparedSolve
from tests.contracts.test_coax_junction_advisory import a1
from tests.contracts.test_coax_port_model_and_drive import scene
from tests.contracts.test_coax_port_s import short_scene


def check_seam(metal, root):
    for axis, (actual, expected) in enumerate(zip(metal.edges, root.pec_edges, strict=True)):
        expected = np.asarray(expected)
        assert actual.dtype == expected.dtype == np.dtype(bool)
        assert actual.shape == expected.shape
        assert actual.tobytes() == expected.tobytes(), axis


@pytest.mark.parametrize('builder', [a1, short_scene], ids=['a1', 'short_scene'])
@pytest.mark.parametrize('route', ['standalone', 'lent'])
def test_metal_matches_run_seam(monkeypatch, builder, route):
    sim = builder()
    seen = []
    if route == 'standalone':
        seen.append(sim._campaign_ctx().metal())
    else:
        original = Simulation._validate_simulation_config

        def capture(reader):
            ctx = reader._campaign_ctx()
            assert ctx._assembly_lent
            seen.append(ctx.metal())
            return original(reader)

        monkeypatch.setattr(Simulation, '_validate_simulation_config', capture)
    sim.run(n_steps=1, compute_s_params=False)
    assert len(seen) == 1
    check_seam(seen[0], sim._coax_geometry[1])


def check_isolation(sim, root, before, containers, tables, table_rows, record, record_before):
    assert vars(sim).keys() == before.keys()
    for name, expected in before.items():
        assert getattr(sim, name) is expected, name
    for name, expected in containers.items():
        actual = getattr(sim, name)
        assert len(actual) == len(expected), name
        assert all(a is b for a, b in zip(actual, expected)), name
    assert root._realization_tables is tables
    assert len(tables) == len(table_rows)
    for actual, (expected, lane, rows, findings) in zip(tables, table_rows):
        assert actual is expected
        assert actual.lane == lane
        assert actual.rows == rows
        assert actual.findings == findings
    assert root._realization_record is record
    assert vars(record) == record_before


def test_staging_preserves_prepared_input():
    sim = a1()
    prepared = PreparedSolve(sim)
    root = prepared.realized()
    ctx = sim._campaign_ctx()
    ctx._realized = root
    before = vars(sim).copy()
    containers = {name: tuple(value) for name, value in before.items() if isinstance(value, list)}
    tables = root._realization_tables
    table_rows = tuple((table, table.lane, table.rows, list(table.findings)) for table in tables)
    record = root._realization_record
    assert tables and record is not None
    record_before = {name: copy.copy(value) for name, value in vars(record).items()}
    cells = np.asarray(root.pec_cells).copy()
    edges = tuple(edge.copy() for edge in root.edges)
    materials = tuple(np.asarray(value).copy() for value in jax.tree.leaves(root.materials))
    ctx.metal()
    check_isolation(sim, root, before, containers, tables, table_rows, record, record_before)
    assert prepared.take() is root
    assert root.coax_bore_release is None
    np.testing.assert_array_equal(root.pec_cells, cells)
    for actual, expected in zip(root.edges, edges, strict=True):
        np.testing.assert_array_equal(actual, expected)
    for actual, expected in zip(jax.tree.leaves(root.materials), materials, strict=True):
        np.testing.assert_array_equal(actual, expected)


def check_cached(first, second):
    assert first is second


def test_metal_cached_and_preflight_idempotent():
    sim = a1()
    ctx = sim._campaign_ctx()
    check_cached(ctx.metal(), ctx.metal())
    assert sim.preflight() == sim.preflight()


def check_product_identity(metal, root):
    assert metal is root


def test_no_coax_returns_product():
    sim = scene()
    sim._coaxial_ports.clear()
    ctx = sim._campaign_ctx()
    check_product_identity(ctx.metal(), ctx.realized())


def test_metal_refuses_product_reads():
    metal = a1()._campaign_ctx().metal()
    assert isinstance(metal, CoaxMetal)
    for name in ('materials', 'sheet_impedance', 'realization_table', '_realization_tables',
                 '_realization_record', 'assembly_entries', 'stamped_entities'):
        with pytest.raises(AttributeError):
            getattr(metal, name)
    with pytest.raises(FrozenInstanceError):
        metal.lane = 'other'


def check_refusal_fallback(metal, root):
    assert metal is root


def test_base_refusal_returns_product(monkeypatch):
    sim = a1()
    ctx = sim._campaign_ctx()
    root = ctx.realized()

    def refuse(*args, **kwargs):
        raise RfxRefusal('coax stage refusal')

    monkeypatch.setattr('rfx.model.coax_port.coax_port_stage', refuse)
    check_refusal_fallback(ctx.metal(), root)


@pytest.mark.parametrize('case', ['nonuniform', 'none', 'stamped'])
def test_other_product_fallbacks(monkeypatch, case):
    if case == 'nonuniform':
        sim = scene(dz_profile=np.full(80, .0005))
        ctx = sim._campaign_ctx()
        assert ctx.lane == 'nonuniform'
    else:
        sim = a1()
        ctx = sim._campaign_ctx()
        if case == 'none':
            monkeypatch.setattr(ctx, 'realized', lambda: None)
        else:
            sim.run(n_steps=1, compute_s_params=False)
            ctx._realized = sim._coax_geometry[1]
            assert any(stage.stage == 'coax stamp' for stage in ctx._realized.provenance)
    assert ctx.metal() is ctx.realized()


@pytest.mark.parametrize('array', ['cell', 'edge'])
@pytest.mark.parametrize('transform', ['grad', 'vmap', 'jit'])
def test_traced_arrays_return_product(array, transform):
    sim = a1()
    original = sim._campaign_ctx()
    root = original.realized()

    def read(value):
        ctx = copy.copy(original)
        traced = jnp.full(root.grid.shape, value > 0)
        ctx._realized = replace(root, **({'pec_cells': traced} if array == 'cell'
            else {'pec_edges': (traced, *root.edges[1:])}))
        assert ctx.metal() is ctx.realized()
        return value * value

    value = jnp.ones(2) if transform == 'vmap' else jnp.asarray(1.)
    jax.block_until_ready(getattr(jax, transform)(read)(value))


def test_unexpected_stage_exception_propagates(monkeypatch):
    ctx = a1()._campaign_ctx()

    def fail(*args, **kwargs):
        raise RuntimeError('stage fault')

    monkeypatch.setattr('rfx.model.coax_port.coax_port_stage', fail)
    with pytest.raises(RuntimeError, match='stage fault'):
        ctx.metal()


def test_same_commit_fields_bit_identical():
    results = [a1().run(n_steps=20, compute_s_params=False, skip_preflight=skip)
               for skip in (False, True)]
    jax.block_until_ready([result.state for result in results])
    for component in ('ex', 'ey', 'ez', 'hx', 'hy', 'hz'):
        left, right = [np.asarray(getattr(result.state, component)) for result in results]
        difference = float(np.max(np.abs(left - right)))
        print(f'same-commit {component}: max |difference| = {difference}', file=sys.stderr)
        assert left.tobytes() == right.tobytes()


def test_coax_metal_mutation_table():
    from tests.contracts.coax_port_mutations import METAL_CASES, run_metal_mutation
    for case in METAL_CASES:
        for mode in ('check_off', 'defect_restored'):
            run_metal_mutation(case, mode)
